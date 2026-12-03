"""QPP error predictors (B0-B4, GEOM_ONLY, PDQPP) with leak-free inner CV (Sections 5.4-5.5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from geo_qpp.metrics import compute_brier_score
from geo_qpp.pdqpp import pdqpp_column_name


@dataclass(frozen=True)
class PredictorOutput:
    """Predictions for a target collection along with fitted model metadata."""

    risk_scores: np.ndarray  # ranking risk scores (higher = more likely error)
    probs: np.ndarray  # calibrated error probabilities in [0, 1]
    metadata: dict[str, Any]


def compute_equal_collection_weights(collection_labels: Sequence[str]) -> np.ndarray:
    """Assign equal total weight to each training collection without class re-balancing.

    Every query within collection c receives weight N_total / (|S| * N_c), so:
      - all queries inside a collection have equal weight;
      - every collection contributes the same total weight N_total / |S|;
      - total sum of weights equals N_total (preserving standard LogisticRegression C scaling).
    """
    labels = [str(c) for c in collection_labels]
    n_total = len(labels)
    if n_total == 0:
        raise ValueError("collection_labels must be non-empty")

    counts: dict[str, int] = {}
    for c in labels:
        counts[c] = counts.get(c, 0) + 1

    n_collections = len(counts)
    weights = np.array(
        [n_total / float(n_collections * counts[c]) for c in labels],
        dtype=np.float64,
    )
    return weights


class WeightedStandardizer:
    """Z-score standardizer fit strictly on weighted training observations."""

    def __init__(self, min_std: float = 1e-12) -> None:
        self.min_std = min_std
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray, sample_weight: np.ndarray | None = None) -> WeightedStandardizer:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D feature matrix, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Training features contain NaN or Inf values")

        if sample_weight is None:
            w = np.ones(arr.shape[0], dtype=np.float64)
        else:
            w = np.asarray(sample_weight, dtype=np.float64)
            if w.shape != (arr.shape[0],) or np.any(w <= 0) or not np.all(np.isfinite(w)):
                raise ValueError("sample_weight must be positive finite 1D array matching rows")

        w_sum = float(np.sum(w))
        w_norm = w / w_sum
        mean = np.sum(arr * w_norm[:, None], axis=0)
        var = np.sum(((arr - mean[None, :]) ** 2) * w_norm[:, None], axis=0)
        std = np.sqrt(np.maximum(var, 0.0))
        std = np.where(std <= self.min_std, 1.0, std)

        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("WeightedStandardizer must be fit before calling transform")
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"Expected shape (*, {self.mean_.shape[0]}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Features passed to transform contain NaN or Inf values")
        return (arr - self.mean_[None, :]) / self.std_[None, :]


class ConstantB0Predictor:
    """Constant baseline B0: unweighted mean of source-collection error rates (Section 5.4)."""

    def __init__(self) -> None:
        self.base_prob_: float | None = None
        self.source_rates_: dict[str, float] = {}

    def fit(self, source_df: pd.DataFrame, target_col: str = "error_y") -> ConstantB0Predictor:
        if source_df.empty:
            raise ValueError("source_df must be non-empty")
        rates: dict[str, float] = {}
        for coll, grp in source_df.groupby("collection", sort=True):
            rates[str(coll)] = float(np.mean(grp[target_col].to_numpy(dtype=np.float64)))
        self.source_rates_ = rates
        self.base_prob_ = float(np.mean(list(rates.values())))
        return self

    def predict(self, target_df: pd.DataFrame) -> PredictorOutput:
        if self.base_prob_ is None:
            raise RuntimeError("ConstantB0Predictor must be fit before predict")
        n = len(target_df)
        probs = np.full(n, self.base_prob_, dtype=np.float64)
        return PredictorOutput(
            risk_scores=probs.copy(),
            probs=probs,
            metadata={
                "predictor_type": "constant_b0",
                "base_prob": self.base_prob_,
                "source_error_rates": dict(self.source_rates_),
            },
        )


class RegularizedLogisticPredictor:
    """L2-regularized Logistic Regression with inner leave-one-collection-out CV (Sections 5.4-5.5)."""

    def __init__(
        self,
        feature_cols: Sequence[str],
        c_grid: Sequence[float] = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
        max_iter: int = 1000,
    ) -> None:
        if not feature_cols:
            raise ValueError("feature_cols must be non-empty")
        if not c_grid:
            raise ValueError("c_grid must be non-empty")
        self.feature_cols = tuple(str(c) for c in feature_cols)
        self.c_grid = tuple(sorted(float(c) for c in c_grid))
        self.max_iter = int(max_iter)
        self.standardizer_: WeightedStandardizer | None = None
        self.model_: LogisticRegression | None = None
        self.best_c_: float | None = None
        self.cv_summary_: list[dict[str, float]] = []

    def _fit_single(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        w_train: np.ndarray,
        c_val: float,
    ) -> tuple[WeightedStandardizer, LogisticRegression]:
        std = WeightedStandardizer().fit(x_train, sample_weight=w_train)
        x_scaled = std.transform(x_train)
        clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=self.max_iter)
        clf.fit(x_scaled, y_train, sample_weight=w_train)
        return std, clf

    def fit(self, source_df: pd.DataFrame, target_col: str = "error_y") -> RegularizedLogisticPredictor:
        collections = sorted(source_df["collection"].astype(str).unique().tolist())
        if len(collections) < 2:
            raise ValueError(f"Need at least 2 source collections for inner LOCO CV; got {collections}")

        cv_records: list[dict[str, float]] = []
        for c_val in self.c_grid:
            fold_aurocs: list[float] = []
            fold_briers: list[float] = []
            for val_coll in collections:
                tr_mask = (source_df["collection"].astype(str) != val_coll).to_numpy()
                va_mask = ~tr_mask

                tr_df = source_df.loc[tr_mask]
                va_df = source_df.loc[va_mask]

                x_tr = tr_df[list(self.feature_cols)].to_numpy(dtype=np.float64)
                y_tr = tr_df[target_col].to_numpy(dtype=np.int64)
                w_tr = compute_equal_collection_weights(tr_df["collection"].astype(str).tolist())

                x_va = va_df[list(self.feature_cols)].to_numpy(dtype=np.float64)
                y_va = va_df[target_col].to_numpy(dtype=np.int64)

                std, clf = self._fit_single(x_tr, y_tr, w_tr, c_val)
                p_va = clf.predict_proba(std.transform(x_va))[:, 1]

                if len(np.unique(y_va)) >= 2:
                    fold_aurocs.append(float(roc_auc_score(y_va, p_va)))
                fold_briers.append(compute_brier_score(y_va, p_va))

            mean_auroc = float(np.mean(fold_aurocs)) if fold_aurocs else float("nan")
            mean_brier = float(np.mean(fold_briers))
            cv_records.append(
                {
                    "C": float(c_val),
                    "mean_inner_auroc": mean_auroc,
                    "mean_inner_brier": mean_brier,
                }
            )

        # Select C maximizing mean inner AUROC; break ties within 1e-12 by lowest inner Brier, then smaller C.
        max_auroc = max(rec["mean_inner_auroc"] for rec in cv_records)
        best_candidates = [
            rec for rec in cv_records if abs(rec["mean_inner_auroc"] - max_auroc) <= 1e-12
        ]
        best_rec = min(best_candidates, key=lambda rec: (rec["mean_inner_brier"], rec["C"]))
        self.best_c_ = float(best_rec["C"])
        self.cv_summary_ = cv_records

        # Refit on all source collections with equal collection total weight.
        x_all = source_df[list(self.feature_cols)].to_numpy(dtype=np.float64)
        y_all = source_df[target_col].to_numpy(dtype=np.int64)
        w_all = compute_equal_collection_weights(source_df["collection"].astype(str).tolist())
        self.standardizer_, self.model_ = self._fit_single(x_all, y_all, w_all, self.best_c_)
        return self

    def predict(self, target_df: pd.DataFrame) -> PredictorOutput:
        if self.standardizer_ is None or self.model_ is None or self.best_c_ is None:
            raise RuntimeError("RegularizedLogisticPredictor must be fit before predict")
        x_target = target_df[list(self.feature_cols)].to_numpy(dtype=np.float64)
        probs = self.model_.predict_proba(self.standardizer_.transform(x_target))[:, 1].astype(np.float64)
        coef_map = {
            col: float(val)
            for col, val in zip(self.feature_cols, self.model_.coef_[0].tolist(), strict=True)
        }
        return PredictorOutput(
            risk_scores=probs.copy(),
            probs=probs,
            metadata={
                "predictor_type": "logistic_regression_l2",
                "feature_cols": list(self.feature_cols),
                "best_c": self.best_c_,
                "intercept": float(self.model_.intercept_[0]),
                "standardized_coefs": coef_map,
                "feature_means": {
                    col: float(val)
                    for col, val in zip(self.feature_cols, self.standardizer_.mean_.tolist(), strict=True)
                },
                "feature_stds": {
                    col: float(val)
                    for col, val in zip(self.feature_cols, self.standardizer_.std_.tolist(), strict=True)
                },
                "inner_cv": self.cv_summary_,
            },
        )


class PDQPPTransferPredictor:
    """Published geometric baseline PDQPP (Datta et al., 2025) adapted for cross-collection transfer.

    Per Section 5.4 (pp. 29-30):
      - Hyperparameters (k2, k3) and risk scale direction (sign in {-1, +1}) are selected strictly
        on source collections via inner leave-one-collection-out CV.
      - Raw signed risk score `sign * q_PDQPP` is returned in `risk_scores` for ranking metrics.
      - Separate 1D logistic probability calibrator is fit strictly on source collections to map
        `risk_scores` into calibrated probabilities `probs` for Brier score and reliability plots.
    """

    def __init__(
        self,
        k1: int = 5,
        k2_grid: Sequence[int] = (5, 10, 50, 100),
        k3_grid: Sequence[int] = (5, 10, 50, 100),
        calibration_c_grid: Sequence[float] = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
        max_iter: int = 1000,
    ) -> None:
        self.k1 = int(k1)
        self.k2_grid = tuple(sorted(int(v) for v in k2_grid))
        self.k3_grid = tuple(sorted(int(v) for v in k3_grid))
        self.calibration_c_grid = tuple(sorted(float(c) for c in calibration_c_grid))
        self.max_iter = int(max_iter)

        self.best_k2_: int | None = None
        self.best_k3_: int | None = None
        self.best_col_: str | None = None
        self.risk_sign_: float | None = None
        self.calibrator_: RegularizedLogisticPredictor | None = None
        self.cv_summary_: list[dict[str, float | int]] = []

    @staticmethod
    def _select_risk_sign(
        scores: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
    ) -> float:
        """Choose sign in {-1.0, +1.0} maximizing weighted AUROC for error Y=1 on source data."""
        if len(np.unique(y)) < 2:
            return -1.0
        auc_neg = float(roc_auc_score(y, -scores, sample_weight=sample_weight))
        auc_pos = float(roc_auc_score(y, scores, sample_weight=sample_weight))
        # Default to -1.0 on tie (original Datta et al. direction: higher PDQPP = higher quality = lower risk).
        return -1.0 if auc_neg >= auc_pos else 1.0

    def fit(self, source_df: pd.DataFrame, target_col: str = "error_y") -> PDQPPTransferPredictor:
        collections = sorted(source_df["collection"].astype(str).unique().tolist())
        if len(collections) < 2:
            raise ValueError(f"Need at least 2 source collections for PDQPP inner CV; got {collections}")

        cv_records: list[dict[str, float | int]] = []
        for k2 in self.k2_grid:
            for k3 in self.k3_grid:
                col = pdqpp_column_name(self.k1, k2, k3)
                if col not in source_df.columns:
                    raise ValueError(f"Missing PDQPP column {col!r} in source_df")

                fold_aurocs: list[float] = []
                for val_coll in collections:
                    tr_mask = (source_df["collection"].astype(str) != val_coll).to_numpy()
                    va_mask = ~tr_mask

                    tr_df = source_df.loc[tr_mask]
                    va_df = source_df.loc[va_mask]

                    s_tr = tr_df[col].to_numpy(dtype=np.float64)
                    y_tr = tr_df[target_col].to_numpy(dtype=np.int64)
                    w_tr = compute_equal_collection_weights(tr_df["collection"].astype(str).tolist())
                    sign = self._select_risk_sign(s_tr, y_tr, w_tr)

                    s_va = va_df[col].to_numpy(dtype=np.float64)
                    y_va = va_df[target_col].to_numpy(dtype=np.int64)
                    if len(np.unique(y_va)) >= 2:
                        fold_aurocs.append(float(roc_auc_score(y_va, sign * s_va)))

                mean_auroc = float(np.mean(fold_aurocs)) if fold_aurocs else float("nan")
                cv_records.append(
                    {
                        "k1": self.k1,
                        "k2": k2,
                        "k3": k3,
                        "mean_inner_auroc": mean_auroc,
                    }
                )

        max_auroc = max(float(rec["mean_inner_auroc"]) for rec in cv_records)
        best_candidates = [
            rec for rec in cv_records if abs(float(rec["mean_inner_auroc"]) - max_auroc) <= 1e-12
        ]
        best_rec = min(best_candidates, key=lambda rec: (int(rec["k2"]), int(rec["k3"])))

        self.best_k2_ = int(best_rec["k2"])
        self.best_k3_ = int(best_rec["k3"])
        self.best_col_ = pdqpp_column_name(self.k1, self.best_k2_, self.best_k3_)
        self.cv_summary_ = cv_records

        s_all = source_df[self.best_col_].to_numpy(dtype=np.float64)
        y_all = source_df[target_col].to_numpy(dtype=np.int64)
        w_all = compute_equal_collection_weights(source_df["collection"].astype(str).tolist())
        self.risk_sign_ = self._select_risk_sign(s_all, y_all, w_all)

        # Fit separate 1D logistic probability calibrator on source collections (Section 5.4).
        cal_df = pd.DataFrame(
            {
                "collection": source_df["collection"].astype(str).to_numpy(),
                "pdqpp_risk_raw": self.risk_sign_ * s_all,
                target_col: y_all,
            }
        )
        self.calibrator_ = RegularizedLogisticPredictor(
            feature_cols=("pdqpp_risk_raw",),
            c_grid=self.calibration_c_grid,
            max_iter=self.max_iter,
        ).fit(cal_df, target_col=target_col)
        return self

    def predict(self, target_df: pd.DataFrame) -> PredictorOutput:
        if self.best_col_ is None or self.risk_sign_ is None or self.calibrator_ is None:
            raise RuntimeError("PDQPPTransferPredictor must be fit before predict")
        raw_qpp = target_df[self.best_col_].to_numpy(dtype=np.float64)
        risk_scores = self.risk_sign_ * raw_qpp
        cal_input = pd.DataFrame({"pdqpp_risk_raw": risk_scores})
        cal_out = self.calibrator_.predict(cal_input)
        return PredictorOutput(
            risk_scores=risk_scores,
            probs=cal_out.probs,
            metadata={
                "predictor_type": "pdqpp",
                "k1": self.k1,
                "best_k2": self.best_k2_,
                "best_k3": self.best_k3_,
                "best_col": self.best_col_,
                "risk_sign": self.risk_sign_,
                "calibrator": cal_out.metadata,
                "inner_cv": self.cv_summary_,
            },
        )
