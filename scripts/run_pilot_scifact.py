#!/usr/bin/env python3
"""Pilot run ("Первый рабочий запуск") on SciFact with intfloat/e5-small-v2.

Executes all 7 verification items from План_дальнейшей_работы.docx:
  1. Lock environment, library versions, and pinned HF revisions.
  2. Download & validate SciFact; benchmark encoding on 1,000 docs (discarded for quality).
  3. Encode full SciFact corpus & test queries; validate L2 norms and duplicate-free top-100.
  4. Cross-check error labels Y(q) against top-100 ranks and output a 10-query inspection table.
  5. Verify local geometry features on 4 hand-verifiable synthetic vector configurations.
  6. Verify Equation (5.7) algebraic identities across all real SciFact test queries.
  7. Persist all artifacts and confirm reproducibility across an independent second pass.
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import platform
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from geo_qpp.artifacts import (
    build_and_save_eval_labels,
    load_embeddings_npz,
    load_features_parquet,
    load_retrieval_npz,
    save_embeddings_npz,
    save_features_parquet,
    save_retrieval_artifacts,
    sha256_file,
)
from geo_qpp.config import load_passport
from geo_qpp.data import (
    CollectionData,
    download_and_load_collection,
    get_split_queries,
    validate_collection,
)
from geo_qpp.encoder import DenseEncoder
from geo_qpp.features import (
    FEATURE_GROUPS,
    build_feature_table,
    compute_local_geometry,
    verify_geometry_identities,
)
from geo_qpp.retrieval import exact_cosine_search

REPO_ROOT = Path(__file__).resolve().parents[1]
PASSPORT_PATH = REPO_ROOT / "configs" / "experiment_passport.yaml"
HF_CACHE_DIR = REPO_ROOT / "data" / "hf_cache"
OUTPUT_DIR = REPO_ROOT / "outputs" / "pilot_scifact_e5_small_v2"

EXPECTED_TABLE_3_3 = [
    ("1", "31715818", 1.0),
    ("3", "14717500", 1.0),
    ("5", "13734012", 1.0),
    ("13", "1606628", 1.0),
    ("36", "5152028", 1.0),
]

TOTAL_BEIR_DOCS_ESTIMATE = 124_000


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def read_memory_stats(device: torch.device) -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = float(ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else float(ru / 1024.0)
    stats: dict[str, float] = {"peak_rss_mb": round(peak_rss_mb, 2)}
    if device.type == "mps":
        stats["mps_current_allocated_mb"] = round(torch.mps.current_allocated_memory() / (1024.0 * 1024.0), 2)
        stats["mps_driver_allocated_mb"] = round(torch.mps.driver_allocated_memory() / (1024.0 * 1024.0), 2)
    return stats


def collect_environment_info(device: torch.device) -> dict[str, Any]:
    packages = [
        "torch",
        "transformers",
        "huggingface-hub",
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "pyyaml",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": str(device),
        "mps_available": bool(torch.backends.mps.is_available()),
        "packages": versions,
    }


def run_synthetic_geometry_checks() -> list[dict[str, Any]]:
    """Step 5: Hand-verifiable analytical checks on 4 synthetic vector configurations."""
    checks: list[dict[str, Any]] = []

    # 1. Identical unit vectors (K=50, m=384)
    k, m = 50, 384
    z_id = np.zeros((k, m), dtype=np.float64)
    z_id[:, 0] = 1.0
    g_id = compute_local_geometry(z_id, k=k)
    exp_id = {"coherence": 1.0, "pairwise_sim_var": 0.0, "erank_norm": 0.0, "pc1_share": 0.0, "cov_trace": 0.0}
    max_err_id = max(abs(g_id[key] - val) for key, val in exp_id.items())
    assert max_err_id < 1e-12 and verify_geometry_identities(g_id, k=k, atol=1e-12)
    checks.append(
        {
            "case": "Одинаковые векторы (K=50, m=384)",
            "expected": exp_id,
            "computed": {key: g_id[key] for key in exp_id},
            "max_abs_err": float(max_err_id),
            "identities_ok": True,
        }
    )

    # 2. Two antipodal directions (+e1, -e1; K=50, m=384)
    z_anti = np.zeros((k, m), dtype=np.float64)
    z_anti[: k // 2, 0] = 1.0
    z_anti[k // 2 :, 0] = -1.0
    g_anti = compute_local_geometry(z_anti, k=k)
    c_anti = -1.0 / (k - 1)
    exp_anti = {
        "coherence": c_anti,
        "pairwise_sim_var": 1.0 - c_anti**2,
        "erank_norm": 1.0 / min(m, k - 1),
        "pc1_share": 1.0,
        "cov_trace": k / (k - 1),
    }
    max_err_anti = max(abs(g_anti[key] - val) for key, val in exp_anti.items())
    assert max_err_anti < 1e-12 and verify_geometry_identities(g_anti, k=k, atol=1e-12)
    checks.append(
        {
            "case": "Два противоположных направления ±e1 (K=50, m=384)",
            "expected": exp_anti,
            "computed": {key: g_anti[key] for key in exp_anti},
            "max_abs_err": float(max_err_anti),
            "identities_ok": True,
        }
    )

    # 3. Two equal orthogonal axes (±e1, ±e2; K=48, m=384)
    k_axes = 48
    z_axes = np.zeros((k_axes, m), dtype=np.float64)
    z_axes[0:12, 0] = 1.0
    z_axes[12:24, 0] = -1.0
    z_axes[24:36, 1] = 1.0
    z_axes[36:48, 1] = -1.0
    g_axes = compute_local_geometry(z_axes, k=k_axes)
    exp_axes = {
        "coherence": -1.0 / (k_axes - 1),
        "pairwise_sim_var": float(g_axes["pairwise_sim_var"]),  # checked via closed form below
        "erank_norm": 2.0 / min(m, k_axes - 1),
        "pc1_share": 0.5,
        "cov_trace": k_axes / (k_axes - 1),
    }
    # Closed-form E[a_ij^2] for 4 groups of 12 (±e1, ±e2):
    # non-zero pairs (a_ij = ±1): within e1 (24*23/2=276) + within e2 (276) = 552; total pairs = 48*47/2 = 1128.
    e_a2_axes = (2 * (24 * 23 // 2)) / (k_axes * (k_axes - 1) // 2)
    exp_axes["pairwise_sim_var"] = e_a2_axes - exp_axes["coherence"] ** 2
    max_err_axes = max(abs(g_axes[key] - val) for key, val in exp_axes.items())
    assert max_err_axes < 1e-12 and verify_geometry_identities(g_axes, k=k_axes, atol=1e-12)
    checks.append(
        {
            "case": "Две равные ортогональные оси ±e1, ±e2 (K=48, m=384)",
            "expected": exp_axes,
            "computed": {key: g_axes[key] for key in exp_axes},
            "max_abs_err": float(max_err_axes),
            "identities_ok": True,
        }
    )

    # 4. Uniformly distributed orthonormal directions (e1..e50; K=50, m=384)
    z_orth = np.eye(k, m, dtype=np.float64)
    g_orth = compute_local_geometry(z_orth, k=k)
    exp_orth = {
        "coherence": 0.0,
        "pairwise_sim_var": 0.0,
        "erank_norm": 1.0,
        "pc1_share": 1.0 / (k - 1),
        "cov_trace": 1.0,
    }
    max_err_orth = max(abs(g_orth[key] - val) for key, val in exp_orth.items())
    assert max_err_orth < 1e-12 and verify_geometry_identities(g_orth, k=k, atol=1e-12)
    checks.append(
        {
            "case": "Ортонормированный набор e1..e50 (K=50, m=384)",
            "expected": exp_orth,
            "computed": {key: g_orth[key] for key in exp_orth},
            "max_abs_err": float(max_err_orth),
            "identities_ok": True,
        }
    )

    return checks


def execute_full_pass(
    out_dir: Path,
    scifact: CollectionData,
    doc_ids: list[str],
    doc_texts: list[str],
    query_ids: list[str],
    query_texts: list[str],
    encoder: DenseEncoder,
    symmetry: str,
    top_k_retrieval: int,
    geometry_k: int,
    error_cutoff: int,
    zero_cov_tol: float,
) -> dict[str, Any]:
    """Execute full corpus encoding, query encoding, retrieval, feature extraction, and artifact saving."""
    out_dir.mkdir(parents=True, exist_ok=True)

    sync_device(encoder.device)
    t0 = time.perf_counter()
    doc_embeddings, doc_token_lens = encoder.encode_documents(doc_texts, symmetry=symmetry, show_progress=False)
    sync_device(encoder.device)
    t_docs = time.perf_counter() - t0

    sync_device(encoder.device)
    t0 = time.perf_counter()
    query_embeddings, query_token_lens = encoder.encode_queries(query_texts, symmetry=symmetry, show_progress=False)
    sync_device(encoder.device)
    t_queries = time.perf_counter() - t0

    # Norm checks
    max_doc_norm_err = float(np.max(np.abs(np.linalg.norm(doc_embeddings.astype(np.float64), axis=1) - 1.0)))
    max_query_norm_err = float(np.max(np.abs(np.linalg.norm(query_embeddings.astype(np.float64), axis=1) - 1.0)))
    assert max_doc_norm_err < 1e-5, f"Doc embeddings not unit normalized: {max_doc_norm_err}"
    assert max_query_norm_err < 1e-5, f"Query embeddings not unit normalized: {max_query_norm_err}"

    # Exact cosine search (top-100)
    t0 = time.perf_counter()
    retrieval = exact_cosine_search(
        query_embeddings=query_embeddings,
        query_ids=query_ids,
        doc_embeddings=doc_embeddings,
        doc_ids=doc_ids,
        top_k=top_k_retrieval,
    )
    t_retrieval = time.perf_counter() - t0

    # Duplicate, self-match, and monotonicity checks
    n_dup_queries = 0
    n_self_matches = 0
    n_non_monotonic = 0
    for i, qid in enumerate(retrieval.query_ids):
        retrieved = retrieval.doc_ids[i]
        if len(set(retrieved)) != len(retrieved):
            n_dup_queries += 1
        if qid in retrieved:
            n_self_matches += 1
        if np.any(np.diff(retrieval.scores[i]) > 1e-6):
            n_non_monotonic += 1
    assert n_dup_queries == 0 and n_self_matches == 0 and n_non_monotonic == 0

    # Feature extraction (strictly without qrels)
    t0 = time.perf_counter()
    features_df = build_feature_table(
        retrieval=retrieval,
        doc_embeddings=doc_embeddings,
        query_token_lens=query_token_lens,
        doc_token_lens=doc_token_lens,
        collection_name=scifact.name,
        encoder_name=encoder.spec.name,
        k=geometry_k,
        zero_cov_tol=zero_cov_tol,
    )
    t_features = time.perf_counter() - t0

    # Persist all retrieval and feature artifacts first (before touching qrels)
    save_embeddings_npz(out_dir / "corpus_embeddings.npz", doc_ids, doc_embeddings, doc_token_lens)
    save_embeddings_npz(out_dir / "query_embeddings.npz", query_ids, query_embeddings, query_token_lens)
    save_retrieval_artifacts(
        out_dir / "retrieval_top100.npz",
        out_dir / "retrieval_top100.parquet",
        retrieval,
    )
    save_features_parquet(out_dir / "features_top50.parquet", features_df)

    # Separate evaluation label computation
    eval_df, n_excluded_empty_rq = build_and_save_eval_labels(
        out_dir / "eval_labels.parquet",
        retrieval=retrieval,
        data=scifact,
        cutoff=error_cutoff,
    )

    return {
        "timings_sec": {
            "encode_corpus": round(t_docs, 3),
            "encode_queries": round(t_queries, 3),
            "exact_retrieval_top100": round(t_retrieval, 4),
            "feature_extraction_top50": round(t_features, 4),
        },
        "throughput_full_corpus_docs_per_sec": round(len(doc_ids) / t_docs, 2),
        "norm_checks": {
            "max_doc_norm_err": max_doc_norm_err,
            "max_query_norm_err": max_query_norm_err,
        },
        "retrieval_checks": {
            "n_dup_queries": n_dup_queries,
            "n_self_matches": n_self_matches,
            "n_non_monotonic": n_non_monotonic,
        },
        "n_excluded_empty_rq": n_excluded_empty_rq,
        "retrieval": retrieval,
        "features_df": features_df,
        "eval_df": eval_df,
    }


def build_manual_audit_table(
    scifact: CollectionData,
    retrieval_doc_ids_by_qid: dict[str, list[str]],
    eval_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], int]:
    """Step 4: Independent cross-check on all 300 queries + 10-query inspection table."""
    eval_map = eval_df.set_index("query_id").to_dict(orient="index")

    # Independent check on every single evaluatable query
    n_verified = 0
    for qid, row in eval_map.items():
        retrieved = retrieval_doc_ids_by_qid[qid]
        rel_docs = {d for d, s in scifact.qrels[qid].items() if d != qid and s > 0}
        ranks = [rank for rank, d in enumerate(retrieved, start=1) if d in rel_docs]
        best_rank = min(ranks) if ranks else -1
        expected_error = 1 if (best_rank == -1 or best_rank > 10) else 0
        assert best_rank == int(row["best_relevant_rank_top100"]), f"Rank mismatch for {qid}"
        assert expected_error == int(row["error_y"]), f"Error label mismatch for {qid}"
        n_verified += 1

    # Select 5 Table-3.3 queries + 5 error queries (mix of rank 11..100 near-misses and >100 misses)
    table33_qids = [qid for qid, _, _ in EXPECTED_TABLE_3_3 if qid in eval_map]
    near_miss_qids = (
        eval_df[(eval_df["error_y"] == 1) & (eval_df["best_relevant_rank_top100"] > 10)]["query_id"]
        .loc[lambda s: ~s.isin(table33_qids)]
        .head(3)
        .tolist()
    )
    deep_miss_qids = (
        eval_df[(eval_df["error_y"] == 1) & (eval_df["best_relevant_rank_top100"] == -1)]["query_id"]
        .loc[lambda s: ~s.isin(table33_qids)]
        .head(2)
        .tolist()
    )
    extra_errors = (
        eval_df[eval_df["error_y"] == 1]["query_id"]
        .loc[lambda s: ~s.isin(table33_qids + near_miss_qids + deep_miss_qids)]
        .tolist()
    )
    selected_qids = (table33_qids + near_miss_qids + deep_miss_qids + extra_errors)[:10]

    audit_rows: list[dict[str, Any]] = []
    for qid in selected_qids:
        row = eval_map[qid]
        retrieved = retrieval_doc_ids_by_qid[qid]
        rel_docs = sorted(d for d, s in scifact.qrels[qid].items() if d != qid and s > 0)
        ranks_in_100 = {
            d: (retrieved.index(d) + 1 if d in retrieved else ">100")
            for d in rel_docs
        }
        snippet = scifact.queries[qid].replace("\n", " ").strip()
        if len(snippet) > 85:
            snippet = snippet[:82] + "..."
        audit_rows.append(
            {
                "query_id": qid,
                "source_group": "Table 3.3" if qid in table33_qids else "Error sample",
                "query_snippet": snippet,
                "relevant_doc_ranks_top100": ranks_in_100,
                "best_relevant_rank_top100": int(row["best_relevant_rank_top100"]),
                "error_y": int(row["error_y"]),
                "ndcg_at_10": round(float(row["ndcg_at_10"]), 4),
            }
        )

    return audit_rows, n_verified


def render_markdown_report(manifest: dict[str, Any]) -> str:
    env = manifest["environment"]
    val = manifest["scifact_validation"]
    bench = manifest["benchmark_1000_docs"]
    full = manifest["full_run_metrics"]
    ident = manifest["geometry_identities_real_queries"]
    repro = manifest["reproducibility_run1_vs_run2"]

    lines: list[str] = [
        "# Отчёт пилотного запуска: SciFact × `intfloat/e5-small-v2`",
        "",
        f"- **Дата (UTC):** `{env['timestamp_utc']}`",
        f"- **Окружение:** Python `{env['python_version']}`, PyTorch `{env['packages']['torch']}`, "
        f"Transformers `{env['packages']['transformers']}`, устройство `{env['device']}` (`MPS={env['mps_available']}`)",
        f"- **Зафиксированные ревизии HF:** `BeIR/scifact@{manifest['revisions']['dataset_revision'][:10]}`, "
        f"`BeIR/scifact-qrels@{manifest['revisions']['qrels_revision'][:10]}`, "
        f"`intfloat/e5-small-v2@{manifest['revisions']['encoder_revision'][:10]}`",
        "",
        "## 1. Проверка данных SciFact (шаг 2)",
        "",
        f"- Документов в корпусе: **{val['n_documents']}** (пустых заголовков: {val['n_empty_titles']}, пустых текстов: {val['n_empty_docs']})",
        f"- Всего запросов в `queries.parquet`: **{val['n_queries']}**, в тестовом сплите (`test.tsv`): **{val['n_qrel_queries']}**",
        f"- Пар в `test.tsv`: **{val['n_qrel_pairs']}** (положительных: {val['n_positive_qrel_pairs']}, совпадений `doc_id == query_id`: {val['n_self_qrel_pairs']})",
        f"- Запросов, исключённых из оценки из-за пустого $R(q)$: **{full['n_excluded_empty_rq']}**",
        f"- Сверка первых 5 записей `test.tsv` с Таблицей 3.3 курсовой: **{'OK (5/5)' if manifest['table_3_3_verified'] else 'MISMATCH'}**",
        "",
        "## 2. Замер производительности и прогноз затрат (шаги 2–3)",
        "",
        f"- **Изолированный бенчмарк (1 000 документов, результаты отброшены):** `{bench['elapsed_sec']} с` "
        f"(`{bench['docs_per_sec']} док/с`), пиковый RSS `{bench['memory']['peak_rss_mb']} МиБ`, "
        f"MPS driver `{bench['memory'].get('mps_driver_allocated_mb', 'n/a')} МиБ`.",
        f"- **Полный корпус SciFact ({val['n_documents']} док.):** кодирование `{full['timings_sec']['encode_corpus']} с` "
        f"(`{full['throughput_full_corpus_docs_per_sec']} док/с`), 300 запросов `{full['timings_sec']['encode_queries']} с`, "
        f"точный поиск топ-100 `{full['timings_sec']['exact_retrieval_top100']} с`, "
        f"расчёт признаков топ-50 `{full['timings_sec']['feature_extraction_top50']} с`.",
        f"- **Прогноз кодирования всех ~124 000 документов BEIR:** "
        f"~**{bench['extrapolated_124k_1_encoder_min']} мин** (1 энкодер по замеру 1 000 док.) / "
        f"~**{full['extrapolated_124k_1_encoder_full_rate_min']} мин** (по темпу полного корпуса); "
        f"для 2 энкодеров (`e5-small-v2` + `bge-small-en-v1.5`) — **~{bench['extrapolated_124k_2_encoders_min']} мин** "
        f"(~**{full['extrapolated_124k_2_encoders_full_rate_min']} мин** по полному темпу).",
        "",
        "## 3. Проверки нормирования, выдачи и качества поиска (шаги 3–4)",
        "",
        f"- Макс. отклонение нормы $L_2$: документы `{full['norm_checks']['max_doc_norm_err']:.2e}`, "
        f"запросы `{full['norm_checks']['max_query_norm_err']:.2e}`",
        f"- Повторы `doc_id` в топ-100: **{full['retrieval_checks']['n_dup_queries']}**, "
        f"самосовпадения `doc_id == query_id`: **{full['retrieval_checks']['n_self_matches']}**, "
        f"нарушения монотонности: **{full['retrieval_checks']['n_non_monotonic']}**",
        f"- Оценено запросов: **{full['retrieval_quality']['n_queries']}**, "
        f"ошибок $Y(q)=1$ (нет релевантного в топ-10): **{full['retrieval_quality']['n_errors']}** "
        f"(доля ошибок: **{full['retrieval_quality']['error_rate']:.4f}**)",
        f"- Средний линейный `nDCG@10` (`trec_eval`): **{full['retrieval_quality']['mean_ndcg_at_10']:.4f}**",
        f"- Диагностический `AUROC(-s1)` (без обучения, проверка знака): **{full['retrieval_quality']['untrained_neg_s1_auroc']:.4f}**",
        f"- Независимая сверка меток $Y(q)$ с рангами релевантных в топ-100: **{manifest['manual_audit_verified_count']}/{full['retrieval_quality']['n_queries']} (100%)**",
        "",
        "### Выборочная сверка 10 запросов (5 из Таблицы 3.3 + 5 ошибочных)",
        "",
        "| `query_id` | Группа | Запрос | Ранги $R(q)$ в топ-100 | Лучший ранг | $Y(q)$ | `nDCG@10` |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]

    for row in manifest["manual_audit_sample_10"]:
        ranks_str = ", ".join(f"`{d}`→{r}" for d, r in row["relevant_doc_ranks_top100"].items())
        best = row["best_relevant_rank_top100"]
        best_str = str(best) if best > 0 else ">100"
        lines.append(
            f"| `{row['query_id']}` | {row['source_group']} | {row['query_snippet']} | "
            f"{ranks_str} | {best_str} | `{row['error_y']}` | {row['ndcg_at_10']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Аналитическая проверка синтетических конфигураций (шаг 5)",
            "",
            "| Конфигурация | $C(q)$ | $V(q)$ | $e_r(q)$ | $h(q)$ | $\\operatorname{tr}(S)$ | Макс. ошибка vs формула |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for chk in manifest["synthetic_geometry_checks"]:
        c = chk["computed"]
        lines.append(
            f"| {chk['case']} | {c['coherence']:.6f} | {c['pairwise_sim_var']:.6f} | "
            f"{c['erank_norm']:.6f} | {c['pc1_share']:.6f} | {c['cov_trace']:.6f} | `{chk['max_abs_err']:.2e}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Проверка тождеств (5.7) и распределение признаков на реальных 300 запросах (шаг 6)",
            "",
            f"- Тождества пройдены на **{ident['n_passed']}/{ident['n_total']}** запросах (`atol=1e-5`)",
            f"- $\\max |C(q) - (50\\|\\mu\\|^2 - 1)/49|$ = `{ident['max_coherence_identity_err']:.2e}`",
            f"- $\\max |\\operatorname{{tr}}(S) - (1 - C(q))|$ = `{ident['max_trace_identity_err']:.2e}`",
            "",
            "| Признак | min | p25 | median | mean | std | p75 | max |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for feat_name, stats in manifest["feature_summary_b4"].items():
        lines.append(
            f"| `{feat_name}` | {stats['min']:.4f} | {stats['p25']:.4f} | {stats['median']:.4f} | "
            f"{stats['mean']:.4f} | {stats['std']:.4f} | {stats['p75']:.4f} | {stats['max']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 6. Проверка воспроизводимости повторного запуска (шаг 7)",
            "",
            f"- Совпадение `doc_ids`, `query_ids`, всех `300 × 100` позиций выдачи, длин токенов и меток $Y(q)$: "
            f"**{'100% точно' if repro['exact_ids_and_labels_match'] else 'FAIL'}**",
            f"- `max |Δ corpus_embeddings|`: `{repro['max_abs_diff_corpus_embeddings']:.2e}`",
            f"- `max |Δ query_embeddings|`: `{repro['max_abs_diff_query_embeddings']:.2e}`",
            f"- `max |Δ retrieval_scores|`: `{repro['max_abs_diff_retrieval_scores']:.2e}`",
            f"- `max |Δ features_B4|`: `{repro['max_abs_diff_features_b4']:.2e}`",
            f"- `max |Δ ndcg_at_10|`: `{repro['max_abs_diff_ndcg_at_10']:.2e}`",
            "",
            "### Сохранённые артефакты (`outputs/pilot_scifact_e5_small_v2/`)",
            "",
            "| Файл | Размер (КиБ) | SHA-256 (первые 16 симв.) |",
            "| :--- | :---: | :--- |",
        ]
    )
    for fname, info in manifest["artifact_files"].items():
        lines.append(f"| `{fname}` | {info['size_kb']:.1f} | `{info['sha256'][:16]}` |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    passport = load_passport(PASSPORT_PATH)
    scifact_spec = passport.collections["scifact"]
    e5_spec = passport.encoders["e5_small_v2"]

    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading SciFact from Hugging Face Hub (pinned SHAs)...")
    scifact = download_and_load_collection(scifact_spec, cache_dir=HF_CACHE_DIR)
    val_report = validate_collection(scifact)
    split_queries = get_split_queries(scifact)

    # Verify Table 3.3 of the coursework against first 5 rows of test.tsv
    first_5_actual: list[tuple[str, str, float]] = []
    for qid, doc_map in scifact.qrels.items():
        for cid, score in doc_map.items():
            first_5_actual.append((qid, cid, score))
            if len(first_5_actual) == 5:
                break
        if len(first_5_actual) == 5:
            break
    table_3_3_ok = first_5_actual == EXPECTED_TABLE_3_3
    assert table_3_3_ok, f"Table 3.3 mismatch: expected {EXPECTED_TABLE_3_3}, got {first_5_actual}"
    print(
        f"    Validated SciFact: {val_report.n_documents} docs, {val_report.n_queries} total queries, "
        f"{len(split_queries)} test queries, Table 3.3 verified (5/5)."
    )

    doc_ids = sorted(scifact.corpus.keys())
    doc_texts = [scifact.corpus[did].merged_text for did in doc_ids]
    query_ids = sorted(split_queries.keys())
    query_texts = [split_queries[qid] for qid in query_ids]

    print("[2/7] Initializing DenseEncoder (intfloat/e5-small-v2) & running isolated 1,000-doc benchmark...")
    encoder = DenseEncoder(e5_spec, batch_size=64, cache_dir=str(HF_CACHE_DIR))
    env_info = collect_environment_info(encoder.device)
    print(f"    Device: {encoder.device}, Torch: {env_info['packages']['torch']}")

    # Warmup on 16 texts
    _warm_emb, _warm_len = encoder.encode_documents(doc_texts[:16], symmetry=scifact_spec.symmetry)
    sync_device(encoder.device)
    del _warm_emb, _warm_len

    # Isolated 1,000-doc timing benchmark (explicitly discarded, never used for quality metrics)
    n_bench = min(1000, len(doc_texts))
    sync_device(encoder.device)
    t0 = time.perf_counter()
    _bench_emb, _bench_len = encoder.encode_documents(doc_texts[:n_bench], symmetry=scifact_spec.symmetry)
    sync_device(encoder.device)
    t_bench = time.perf_counter() - t0
    bench_mem = read_memory_stats(encoder.device)
    del _bench_emb, _bench_len

    bench_docs_per_sec = n_bench / t_bench
    bench_summary = {
        "n_docs": n_bench,
        "elapsed_sec": round(t_bench, 3),
        "docs_per_sec": round(bench_docs_per_sec, 2),
        "memory": bench_mem,
        "extrapolated_124k_1_encoder_min": round((TOTAL_BEIR_DOCS_ESTIMATE / bench_docs_per_sec) / 60.0, 2),
        "extrapolated_124k_2_encoders_min": round((2 * TOTAL_BEIR_DOCS_ESTIMATE / bench_docs_per_sec) / 60.0, 2),
        "discarded_for_quality_eval": True,
    }
    print(
        f"    1,000-doc benchmark: {bench_summary['elapsed_sec']}s "
        f"({bench_summary['docs_per_sec']} docs/s), peak RSS {bench_mem['peak_rss_mb']} MiB."
    )

    print("[3/7] Running full SciFact encoding, top-100 retrieval, and feature extraction (Run 1)...")
    run1 = execute_full_pass(
        out_dir=OUTPUT_DIR,
        scifact=scifact,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        query_ids=query_ids,
        query_texts=query_texts,
        encoder=encoder,
        symmetry=scifact_spec.symmetry,
        top_k_retrieval=passport.top_k_retrieval,
        geometry_k=passport.geometry_k,
        error_cutoff=passport.error_cutoff,
        zero_cov_tol=passport.zero_covariance_tolerance,
    )
    full_mem = read_memory_stats(encoder.device)
    full_rate = run1["throughput_full_corpus_docs_per_sec"]
    print(
        f"    Full corpus ({len(doc_ids)} docs) encoded in {run1['timings_sec']['encode_corpus']}s "
        f"({full_rate} docs/s); retrieval {run1['timings_sec']['exact_retrieval_top100']}s; "
        f"features {run1['timings_sec']['feature_extraction_top50']}s."
    )

    print("[4/7] Performing independent rank-vs-error audit on all 300 queries + 10-query table...")
    retrieval = run1["retrieval"]
    eval_df: pd.DataFrame = run1["eval_df"]
    features_df: pd.DataFrame = run1["features_df"]
    retrieval_by_qid = dict(zip(retrieval.query_ids, retrieval.doc_ids, strict=True))
    audit_sample_10, n_verified = build_manual_audit_table(scifact, retrieval_by_qid, eval_df)

    merged_sanity = features_df[["query_id", "s1"]].merge(eval_df, on="query_id", how="inner")
    untrained_neg_s1_auroc = float(roc_auc_score(merged_sanity["error_y"], -merged_sanity["s1"]))
    mean_ndcg10 = float(eval_df["ndcg_at_10"].mean())
    n_errors = int(eval_df["error_y"].sum())
    error_rate = float(eval_df["error_y"].mean())
    print(
        f"    SciFact e5-small-v2: mean nDCG@10 = {mean_ndcg10:.4f}, "
        f"errors = {n_errors}/{len(eval_df)} ({error_rate:.4f}), "
        f"untrained AUROC(-s1) = {untrained_neg_s1_auroc:.4f}."
    )

    print("[5/7] Running synthetic analytical geometry checks...")
    synth_checks = run_synthetic_geometry_checks()

    print("[6/7] Checking Eq. (5.7) algebraic identities across all 300 real SciFact queries...")
    k_geom = passport.geometry_k
    coherence_vals = features_df["coherence"].to_numpy(dtype=np.float64)
    mu_sq_vals = features_df["mean_norm_sq"].to_numpy(dtype=np.float64)
    trace_vals = features_df["cov_trace"].to_numpy(dtype=np.float64)

    coherence_identity_errs = np.abs(coherence_vals - (k_geom * mu_sq_vals - 1.0) / float(k_geom - 1))
    trace_identity_errs = np.abs(trace_vals - (1.0 - coherence_vals))
    identities_passed = sum(
        verify_geometry_identities(row, k=k_geom, atol=1e-5)
        for row in features_df[["coherence", "mean_norm_sq", "cov_trace"]].to_dict(orient="records")
    )
    assert identities_passed == len(features_df), f"Only {identities_passed}/{len(features_df)} passed Eq. 5.7!"
    print(
        f"    Eq. (5.7) verified on {identities_passed}/{len(features_df)} queries: "
        f"max|ΔC|={coherence_identity_errs.max():.2e}, max|Δtr(S)|={trace_identity_errs.max():.2e}."
    )

    feature_summary: dict[str, dict[str, float]] = {}
    for col in FEATURE_GROUPS["B4"]:
        vals = features_df[col].to_numpy(dtype=np.float64)
        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        feature_summary[col] = {
            "min": float(np.min(vals)),
            "p25": float(q25),
            "median": float(q50),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)),
            "p75": float(q75),
            "max": float(np.max(vals)),
        }

    print("[7/7] Re-instantiating encoder for independent Run 2 reproducibility check...")
    del encoder
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    repro_dir = OUTPUT_DIR / "_repro_check"
    try:
        encoder_run2 = DenseEncoder(e5_spec, batch_size=64, cache_dir=str(HF_CACHE_DIR))
        execute_full_pass(
            out_dir=repro_dir,
            scifact=scifact,
            doc_ids=doc_ids,
            doc_texts=doc_texts,
            query_ids=query_ids,
            query_texts=query_texts,
            encoder=encoder_run2,
            symmetry=scifact_spec.symmetry,
            top_k_retrieval=passport.top_k_retrieval,
            geometry_k=passport.geometry_k,
            error_cutoff=passport.error_cutoff,
            zero_cov_tol=passport.zero_covariance_tolerance,
        )
        del encoder_run2

        # Reload both Run 1 and Run 2 from disk and compare
        d_ids_1, d_emb_1, d_len_1 = load_embeddings_npz(OUTPUT_DIR / "corpus_embeddings.npz")
        d_ids_2, d_emb_2, d_len_2 = load_embeddings_npz(repro_dir / "corpus_embeddings.npz")
        q_ids_1, q_emb_1, q_len_1 = load_embeddings_npz(OUTPUT_DIR / "query_embeddings.npz")
        q_ids_2, q_emb_2, q_len_2 = load_embeddings_npz(repro_dir / "query_embeddings.npz")
        ret_1 = load_retrieval_npz(OUTPUT_DIR / "retrieval_top100.npz")
        ret_2 = load_retrieval_npz(repro_dir / "retrieval_top100.npz")
        f_1 = load_features_parquet(OUTPUT_DIR / "features_top50.parquet")
        f_2 = load_features_parquet(repro_dir / "features_top50.parquet")
        e_1 = pd.read_parquet(OUTPUT_DIR / "eval_labels.parquet")
        e_2 = pd.read_parquet(repro_dir / "eval_labels.parquet")

        exact_ids_and_labels = (
            d_ids_1 == d_ids_2
            and q_ids_1 == q_ids_2
            and np.array_equal(d_len_1, d_len_2)
            and np.array_equal(q_len_1, q_len_2)
            and ret_1.query_ids == ret_2.query_ids
            and ret_1.doc_ids == ret_2.doc_ids
            and np.array_equal(ret_1.doc_indices, ret_2.doc_indices)
            and e_1["query_id"].tolist() == e_2["query_id"].tolist()
            and e_1["error_y"].tolist() == e_2["error_y"].tolist()
            and e_1["best_relevant_rank_top100"].tolist() == e_2["best_relevant_rank_top100"].tolist()
        )
        max_diff_corpus = float(np.max(np.abs(d_emb_1 - d_emb_2)))
        max_diff_queries = float(np.max(np.abs(q_emb_1 - q_emb_2)))
        max_diff_scores = float(np.max(np.abs(ret_1.scores - ret_2.scores)))
        b4_cols = list(FEATURE_GROUPS["B4"])
        max_diff_feats = float(np.max(np.abs(f_1[b4_cols].to_numpy() - f_2[b4_cols].to_numpy())))
        max_diff_ndcg = float(np.max(np.abs(e_1["ndcg_at_10"].to_numpy() - e_2["ndcg_at_10"].to_numpy())))

        assert exact_ids_and_labels, "Run 1 and Run 2 diverged in IDs, rankings, or labels!"
        assert max(max_diff_corpus, max_diff_queries, max_diff_scores, max_diff_feats, max_diff_ndcg) < 1e-6

        repro_summary = {
            "exact_ids_and_labels_match": True,
            "max_abs_diff_corpus_embeddings": max_diff_corpus,
            "max_abs_diff_query_embeddings": max_diff_queries,
            "max_abs_diff_retrieval_scores": max_diff_scores,
            "max_abs_diff_features_b4": max_diff_feats,
            "max_abs_diff_ndcg_at_10": max_diff_ndcg,
        }
        print(
            f"    Reproducibility verified! max|Δcorpus|={max_diff_corpus:.2e}, "
            f"max|Δscores|={max_diff_scores:.2e}, max|Δfeatures|={max_diff_feats:.2e}."
        )
    finally:
        if repro_dir.exists():
            shutil.rmtree(repro_dir)

    artifact_names = [
        "corpus_embeddings.npz",
        "query_embeddings.npz",
        "retrieval_top100.npz",
        "retrieval_top100.parquet",
        "features_top50.parquet",
        "eval_labels.parquet",
    ]
    artifact_files = {
        fname: {
            "size_kb": round((OUTPUT_DIR / fname).stat().st_size / 1024.0, 2),
            "sha256": sha256_file(OUTPUT_DIR / fname),
        }
        for fname in artifact_names
    }

    manifest: dict[str, Any] = {
        "environment": env_info,
        "revisions": {
            "dataset_repo": scifact_spec.hf_dataset,
            "dataset_revision": scifact.dataset_revision,
            "qrels_repo": scifact_spec.hf_qrels,
            "qrels_revision": scifact.qrels_revision,
            "encoder_repo": e5_spec.hf_name,
            "encoder_revision": e5_spec.revision,
        },
        "scifact_validation": {
            "n_documents": val_report.n_documents,
            "n_queries": val_report.n_queries,
            "n_qrel_queries": val_report.n_qrel_queries,
            "n_qrel_pairs": val_report.n_qrel_pairs,
            "n_positive_qrel_pairs": val_report.n_positive_qrel_pairs,
            "n_self_qrel_pairs": val_report.n_self_qrel_pairs,
            "n_empty_titles": val_report.n_empty_titles,
            "n_empty_docs": val_report.n_empty_docs,
            "n_empty_queries": val_report.n_empty_queries,
        },
        "table_3_3_verified": table_3_3_ok,
        "benchmark_1000_docs": bench_summary,
        "full_run_metrics": {
            "timings_sec": run1["timings_sec"],
            "throughput_full_corpus_docs_per_sec": full_rate,
            "extrapolated_124k_1_encoder_full_rate_min": round((TOTAL_BEIR_DOCS_ESTIMATE / full_rate) / 60.0, 2),
            "extrapolated_124k_2_encoders_full_rate_min": round((2 * TOTAL_BEIR_DOCS_ESTIMATE / full_rate) / 60.0, 2),
            "memory": full_mem,
            "norm_checks": run1["norm_checks"],
            "retrieval_checks": run1["retrieval_checks"],
            "n_excluded_empty_rq": run1["n_excluded_empty_rq"],
            "retrieval_quality": {
                "n_queries": int(len(eval_df)),
                "n_errors": n_errors,
                "error_rate": error_rate,
                "mean_ndcg_at_10": mean_ndcg10,
                "untrained_neg_s1_auroc": untrained_neg_s1_auroc,
            },
        },
        "manual_audit_verified_count": n_verified,
        "manual_audit_sample_10": audit_sample_10,
        "synthetic_geometry_checks": synth_checks,
        "geometry_identities_real_queries": {
            "n_passed": int(identities_passed),
            "n_total": int(len(features_df)),
            "max_coherence_identity_err": float(np.max(coherence_identity_errs)),
            "max_trace_identity_err": float(np.max(trace_identity_errs)),
        },
        "feature_summary_b4": feature_summary,
        "reproducibility_run1_vs_run2": repro_summary,
        "artifact_files": artifact_files,
    }

    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = OUTPUT_DIR / "pilot_report.md"
    report_path.write_text(render_markdown_report(manifest), encoding="utf-8")
    print(f"Pilot complete! Wrote {manifest_path} and {report_path}.")


if __name__ == "__main__":
    main()
