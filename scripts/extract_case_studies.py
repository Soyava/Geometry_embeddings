"""Extract offline query-level case studies and top-10 retrieval examples for Chapter 7."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from geo_qpp.config import CollectionSpec, load_passport
from geo_qpp.data import CollectionData, load_collection_from_files
from geo_qpp.features import FEATURE_GROUPS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PASSPORT_PATH = PROJECT_ROOT / "configs" / "experiment_passport.yaml"
DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "data" / "hf_cache"
DEFAULT_COLLECTIONS_DIR = PROJECT_ROOT / "outputs" / "collections"
DEFAULT_TRANSFER_DIR = PROJECT_ROOT / "outputs" / "transfer"
DEFAULT_ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"

SNIPPET_LIMIT = 220


def truncate_snippet(text: str, limit: int = SNIPPET_LIMIT) -> str:
    """Collapse whitespace and truncate text cleanly for compact tabular reports."""
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def format_rank(rank: int) -> str:
    """Format best_relevant_rank_top100 sentinel -1 as '>100'."""
    return ">100" if int(rank) < 0 else str(int(rank))


def load_collection_offline(
    spec: CollectionSpec,
    cache_dir: Path,
) -> CollectionData:
    """Load a BEIR collection strictly from local Hugging Face cache."""
    cache_str = str(cache_dir)
    corpus_path = hf_hub_download(
        repo_id=spec.hf_dataset,
        filename=spec.corpus_file,
        repo_type="dataset",
        revision=spec.dataset_revision,
        cache_dir=cache_str,
        local_files_only=True,
    )
    queries_path = hf_hub_download(
        repo_id=spec.hf_dataset,
        filename=spec.queries_file,
        repo_type="dataset",
        revision=spec.dataset_revision,
        cache_dir=cache_str,
        local_files_only=True,
    )
    qrels_path = hf_hub_download(
        repo_id=spec.hf_qrels,
        filename=spec.qrels_file,
        repo_type="dataset",
        revision=spec.qrels_revision,
        cache_dir=cache_str,
        local_files_only=True,
    )
    return load_collection_from_files(
        name=spec.name,
        corpus_parquet=corpus_path,
        queries_parquet=queries_path,
        qrels_tsv=qrels_path,
        dataset_revision=spec.dataset_revision,
        qrels_revision=spec.qrels_revision,
        strict_corpus_links=False,
    )


def build_joined_query_frame(
    encoder: str,
    collection: str,
    collections_dir: Path,
    transfer_dir: Path,
) -> tuple[pd.DataFrame, str]:
    """Inner-join LOCO predictions with features, PDQPP, and eval labels, adding risk percentiles."""
    cdir = collections_dir / encoder / collection
    feat_df = pd.read_parquet(cdir / "features_top50.parquet")
    pdqpp_df = pd.read_parquet(cdir / "pdqpp_grid.parquet")
    lbl_df = pd.read_parquet(cdir / "eval_labels.parquet")

    pred_df = pd.read_parquet(transfer_dir / "loco" / encoder / "predictions" / f"{collection}.parquet")
    model_meta = json.loads(
        (transfer_dir / "loco" / encoder / "models" / f"{collection}.json").read_text(encoding="utf-8")
    )
    pdqpp_col = str(model_meta["models"]["PDQPP"]["best_col"])
    pdqpp_sign = float(model_meta["models"]["PDQPP"]["risk_sign"])

    base = (
        lbl_df.merge(feat_df, on="query_id", how="inner", validate="one_to_one")
        .merge(pdqpp_df[["query_id", pdqpp_col]], on="query_id", how="inner", validate="one_to_one")
        .sort_values("query_id")
        .reset_index(drop=True)
    )
    base["pdqpp_raw_risk"] = pdqpp_sign * base[pdqpp_col].astype(np.float64)
    base["pdqpp_best_col"] = pdqpp_col

    eval_qids = set(base["query_id"].astype(str))
    pred_eval = pred_df[pred_df["query_id"].astype(str).isin(eval_qids)].copy()

    for pname in ("B2", "B3", "B4", "GEOM_ONLY", "PDQPP"):
        sub = (
            pred_eval[pred_eval["predictor"] == pname][["query_id", "risk_score", "prob"]]
            .copy()
            .sort_values("query_id")
            .reset_index(drop=True)
        )
        sub[f"rank_pct_{pname}"] = sub["risk_score"].rank(method="average", pct=True)
        sub = sub.rename(
            columns={
                "risk_score": f"risk_{pname}",
                "prob": f"prob_{pname}",
            }
        )
        base = base.merge(sub, on="query_id", how="inner", validate="one_to_one")

    base["delta_pct_b4_b3"] = base["rank_pct_B4"] - base["rank_pct_B3"]
    base["delta_pct_pdqpp_b3"] = base["rank_pct_PDQPP"] - base["rank_pct_B3"]
    base["encoder"] = encoder
    base["collection"] = collection
    return base, pdqpp_col


def select_case_studies(
    collections_dir: Path,
    transfer_dir: Path,
) -> pd.DataFrame:
    """Deterministically select representative queries across all four analytical categories."""
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for encoder in ("e5_small_v2", "bge_small_en_v1_5"):
        for coll in ("scifact", "nfcorpus", "fiqa", "arguana", "scidocs", "cqadupstack_android"):
            df, _ = build_joined_query_frame(encoder, coll, collections_dir, transfer_dir)
            frames[(encoder, coll)] = df

    chosen_keys: set[tuple[str, str, str]] = set()
    selected_rows: list[dict[str, Any]] = []

    def pick_one(
        category: str,
        encoder: str,
        coll: str,
        candidates: pd.DataFrame,
        sort_col: str,
        ascending: bool,
        rationale: str,
    ) -> None:
        pool = candidates.copy()
        pool = pool[
            ~pool["query_id"].astype(str).apply(lambda q: (encoder, coll, q) in chosen_keys)
        ]
        if pool.empty:
            raise RuntimeError(f"No eligible candidate for {category} on {encoder}/{coll}")
        row = pool.sort_values([sort_col, "query_id"], ascending=[ascending, True]).iloc[0]
        qid = str(row["query_id"])
        chosen_keys.add((encoder, coll, qid))
        rec = row.to_dict()
        rec["category"] = category
        rec["rationale"] = rationale
        selected_rows.append(rec)

    # Category 1: B4 improves error detection over B3 (error_y == 1, largest upward shift in risk percentile)
    for encoder, coll in [
        ("e5_small_v2", "cqadupstack_android"),
        ("e5_small_v2", "nfcorpus"),
        ("bge_small_en_v1_5", "scifact"),
    ]:
        df = frames[(encoder, coll)]
        cand = df[(df["error_y"] == 1) & (df["rank_pct_B3"] <= 0.70) & (df["delta_pct_b4_b3"] > 0.0)]
        pick_one(
            category="b4_improves_over_b3",
            encoder=encoder,
            coll=coll,
            candidates=cand,
            sort_col="delta_pct_b4_b3",
            ascending=False,
            rationale="Ошибочный запрос, для которого добавление геометрических признаков в B4 заметно повышает перцентиль риска относительно B3.",
        )

    # Category 2: B4 degrades ranking relative to B3 on SCIDOCS / NFCorpus (wrong-direction percentile shift)
    df_bge_scidocs = frames[("bge_small_en_v1_5", "scidocs")]
    cand_scidocs_fn = df_bge_scidocs[
        (df_bge_scidocs["error_y"] == 1) & (df_bge_scidocs["rank_pct_B3"] >= 0.55)
    ]
    pick_one(
        category="b4_degrades_vs_b3",
        encoder="bge_small_en_v1_5",
        coll="scidocs",
        candidates=cand_scidocs_fn,
        sort_col="delta_pct_b4_b3",
        ascending=True,
        rationale="Ошибочный запрос на SCIDOCS (BGE), где геометрия B4 неоправданно снижает перцентиль риска по сравнению с B3.",
    )
    cand_scidocs_fp = df_bge_scidocs[
        (df_bge_scidocs["error_y"] == 0) & (df_bge_scidocs["rank_pct_B3"] <= 0.55)
    ]
    pick_one(
        category="b4_degrades_vs_b3",
        encoder="bge_small_en_v1_5",
        coll="scidocs",
        candidates=cand_scidocs_fp,
        sort_col="delta_pct_b4_b3",
        ascending=False,
        rationale="Успешный запрос на SCIDOCS (BGE), которому B4 присваивает завышенный перцентиль риска относительно B3.",
    )
    df_bge_nf = frames[("bge_small_en_v1_5", "nfcorpus")]
    cand_nf_fn = df_bge_nf[(df_bge_nf["error_y"] == 1) & (df_bge_nf["rank_pct_B3"] >= 0.50)]
    pick_one(
        category="b4_degrades_vs_b3",
        encoder="bge_small_en_v1_5",
        coll="nfcorpus",
        candidates=cand_nf_fn,
        sort_col="delta_pct_b4_b3",
        ascending=True,
        rationale="Ошибочный запрос на NFCorpus (BGE), где B4 понижает оценку риска относительно B3.",
    )

    # Category 3: Symmetric ArguAna where PDQPP and GEOM_ONLY outperform B2/B3
    for encoder in ("e5_small_v2", "bge_small_en_v1_5"):
        df_arg = frames[(encoder, "arguana")]
        cand_arg = df_arg[
            (df_arg["error_y"] == 1)
            & (df_arg["rank_pct_B3"] <= 0.40)
            & (df_arg["rank_pct_GEOM_ONLY"] >= 0.70)
        ]
        pick_one(
            category="arguana_geometry_advantage",
            encoder=encoder,
            coll="arguana",
            candidates=cand_arg,
            sort_col="delta_pct_pdqpp_b3",
            ascending=False,
            rationale="Ошибочный запрос симметричного поиска контраргументов ArguAna: высокие оценки маскируют ошибку для B3, тогда как PDQPP и GEOM_ONLY относят запрос к зоне высокого риска.",
        )
    df_arg_e5 = frames[("e5_small_v2", "arguana")]
    cand_arg_ok = df_arg_e5[
        (df_arg_e5["error_y"] == 0)
        & (df_arg_e5["rank_pct_B3"] >= 0.65)
        & (df_arg_e5["rank_pct_PDQPP"] <= 0.30)
    ]
    pick_one(
        category="arguana_geometry_advantage",
        encoder="e5_small_v2",
        coll="arguana",
        candidates=cand_arg_ok,
        sort_col="delta_pct_pdqpp_b3",
        ascending=True,
        rationale="Успешный запрос ArguAna (E5), который B3 ошибочно относит к высокому риску, а PDQPP верно помещает в нижнюю часть шкалы риска.",
    )

    # Category 4: Cutoff boundary (rank 11-20) vs complete miss (>100)
    df_e5_scifact = frames[("e5_small_v2", "scifact")]
    cand_near_sf = df_e5_scifact[
        (df_e5_scifact["error_y"] == 1)
        & (df_e5_scifact["best_relevant_rank_top100"] >= 11)
        & (df_e5_scifact["best_relevant_rank_top100"] <= 15)
    ]
    pick_one(
        category="cutoff_and_qrels_boundary",
        encoder="e5_small_v2",
        coll="scifact",
        candidates=cand_near_sf,
        sort_col="best_relevant_rank_top100",
        ascending=True,
        rationale="Пограничный промах отсечения топ-10 на SciFact (E5): релевантный документ находится сразу за границей (ранг 11–15).",
    )
    df_bge_scidocs_b = frames[("bge_small_en_v1_5", "scidocs")]
    cand_near_sd = df_bge_scidocs_b[
        (df_bge_scidocs_b["error_y"] == 1)
        & (df_bge_scidocs_b["best_relevant_rank_top100"] >= 11)
        & (df_bge_scidocs_b["best_relevant_rank_top100"] <= 15)
        & (df_bge_scidocs_b["n_relevant_in_corpus"] >= 3)
    ]
    pick_one(
        category="cutoff_and_qrels_boundary",
        encoder="bge_small_en_v1_5",
        coll="scidocs",
        candidates=cand_near_sd,
        sort_col="rank_pct_B4",
        ascending=True,
        rationale="Пограничный промах топ-10 на SCIDOCS (BGE) с низким предсказанным риском и релевантным документом в позициях 11–15 (эффект неполноты qrels и порога отсечения).",
    )
    cand_miss_sf = df_e5_scifact[
        (df_e5_scifact["error_y"] == 1) & (df_e5_scifact["best_relevant_rank_top100"] == -1)
    ]
    pick_one(
        category="cutoff_and_qrels_boundary",
        encoder="e5_small_v2",
        coll="scifact",
        candidates=cand_miss_sf,
        sort_col="rank_pct_B4",
        ascending=False,
        rationale="Полный промах на SciFact (E5): ни один релевантный документ не попал в топ-100 (ранг >100), при этом предикторы относят запрос к группе высокого риска.",
    )

    out_df = pd.DataFrame(selected_rows)
    out_df.insert(0, "case_id", [f"C{i:02d}" for i in range(1, len(out_df) + 1)])
    out_df["best_relevant_rank_display"] = out_df["best_relevant_rank_top100"].apply(format_rank)
    return out_df


def build_case_study_artifacts(
    passport_path: Path = DEFAULT_PASSPORT_PATH,
    cache_dir: Path = DEFAULT_HF_CACHE_DIR,
    collections_dir: Path = DEFAULT_COLLECTIONS_DIR,
    transfer_dir: Path = DEFAULT_TRANSFER_DIR,
    analysis_dir: Path = DEFAULT_ANALYSIS_DIR,
) -> dict[str, Any]:
    """Select case studies, extract top-10 and relevant docs offline, and write outputs."""
    passport = load_passport(passport_path)
    queries_df = select_case_studies(collections_dir, transfer_dir)

    needed_collections = sorted(queries_df["collection"].unique().tolist())
    coll_data_map: dict[str, CollectionData] = {
        coll: load_collection_offline(passport.collections[coll], cache_dir=cache_dir)
        for coll in needed_collections
    }

    query_texts: list[str] = []
    top10_rows: list[dict[str, Any]] = []
    rel_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []

    retrieval_cache: dict[tuple[str, str], pd.DataFrame] = {}
    emb_npz_cache: dict[tuple[str, str], tuple[np.ndarray, dict[str, int], np.ndarray, np.ndarray]] = {}

    for _, qrow in queries_df.iterrows():
        case_id = str(qrow["case_id"])
        encoder = str(qrow["encoder"])
        coll = str(qrow["collection"])
        qid = str(qrow["query_id"])
        cdata = coll_data_map[coll]
        query_texts.append(truncate_snippet(cdata.queries[qid], limit=300))

        key = (encoder, coll)
        if key not in retrieval_cache:
            retrieval_cache[key] = pd.read_parquet(
                collections_dir / encoder / coll / "retrieval_top100.parquet"
            )
        if key not in emb_npz_cache:
            ce = np.load(collections_dir / encoder / coll / "corpus_embeddings.npz", allow_pickle=False)
            rt = np.load(collections_dir / encoder / coll / "retrieval_top100.npz", allow_pickle=False)
            q_idx_map = {str(q): idx for idx, q in enumerate(rt["query_ids"])}
            emb_npz_cache[key] = (
                np.asarray(ce["embeddings"], dtype=np.float64),
                q_idx_map,
                np.asarray(rt["doc_indices"], dtype=np.int64),
                np.asarray(rt["scores"], dtype=np.float64),
            )
        ret_q = retrieval_cache[key]
        ret_q = ret_q[ret_q["query_id"].astype(str) == qid].sort_values("rank")
        rank_by_doc = {str(r["doc_id"]): int(r["rank"]) for _, r in ret_q.iterrows()}
        score_by_doc = {str(r["doc_id"]): float(r["score"]) for _, r in ret_q.iterrows()}

        qrel_map = cdata.qrels.get(qid, {})

        # Extract top-50 score profile and normalized covariance eigenspectrum for geometric visualization.
        corpus_emb, q_idx_map, doc_indices_mat, _scores_mat = emb_npz_cache[key]
        q_pos = q_idx_map[qid]
        top50_doc_idx = doc_indices_mat[q_pos, :50]
        vecs = corpus_emb[top50_doc_idx]
        centered = vecs - np.mean(vecs, axis=0, keepdims=True)
        # Dual KxK Gram eigenvalues equal non-zero eigenvalues of covariance S = (1/K) centered^T centered.
        gram = (centered @ centered.T) / float(vecs.shape[0])
        eigvals = np.linalg.eigvalsh(gram)[::-1]
        eigvals = np.maximum(eigvals, 0.0)
        tr_s = float(np.sum(eigvals))
        eig_norm = eigvals / tr_s if tr_s > 0.0 else np.zeros_like(eigvals)

        ret_top50 = ret_q[ret_q["rank"] <= 50].reset_index(drop=True)
        for pos_i, rrow in ret_top50.iterrows():
            did = str(rrow["doc_id"])
            qrel_sc = float(qrel_map.get(did, 0.0))
            profile_rows.append(
                {
                    "case_id": case_id,
                    "encoder": encoder,
                    "collection": coll,
                    "query_id": qid,
                    "rank": int(rrow["rank"]),
                    "doc_id": did,
                    "score": float(rrow["score"]),
                    "is_relevant": bool(qrel_sc > 0.0 and did != qid),
                    "cov_eigval_norm": float(eig_norm[pos_i]),
                }
            )

        for _, rrow in ret_q[ret_q["rank"] <= 10].iterrows():
            did = str(rrow["doc_id"])
            doc = cdata.corpus[did]
            qrel_score = float(qrel_map.get(did, 0.0))
            top10_rows.append(
                {
                    "case_id": case_id,
                    "category": str(qrow["category"]),
                    "encoder": encoder,
                    "collection": coll,
                    "query_id": qid,
                    "rank": int(rrow["rank"]),
                    "doc_id": did,
                    "retrieval_score": float(rrow["score"]),
                    "qrel_score": qrel_score,
                    "is_relevant": bool(qrel_score > 0.0 and did != qid),
                    "title": truncate_snippet(doc.title, limit=140),
                    "text_snippet": truncate_snippet(doc.text, limit=SNIPPET_LIMIT),
                }
            )

        rel_doc_ids = sorted(
            [did for did, sc in qrel_map.items() if sc > 0.0 and did != qid and did in cdata.corpus],
            key=lambda d: (rank_by_doc.get(d, 10**9), d),
        )
        for did in rel_doc_ids:
            doc = cdata.corpus[did]
            r_in_100 = rank_by_doc.get(did, -1)
            rel_rows.append(
                {
                    "case_id": case_id,
                    "category": str(qrow["category"]),
                    "encoder": encoder,
                    "collection": coll,
                    "query_id": qid,
                    "doc_id": did,
                    "qrel_score": float(qrel_map[did]),
                    "rank_in_top100": int(r_in_100),
                    "rank_display": format_rank(r_in_100),
                    "retrieval_score": float(score_by_doc[did]) if did in score_by_doc else float("nan"),
                    "title": truncate_snippet(doc.title, limit=140),
                    "text_snippet": truncate_snippet(doc.text, limit=SNIPPET_LIMIT),
                }
            )

    queries_df.insert(5, "query_text", query_texts)

    keep_cols = [
        "case_id",
        "category",
        "encoder",
        "collection",
        "query_id",
        "query_text",
        "error_y",
        "ndcg_at_10",
        "n_relevant_in_corpus",
        "best_relevant_rank_top100",
        "best_relevant_rank_display",
        *FEATURE_GROUPS["B4"],
        "pdqpp_best_col",
        "pdqpp_raw_risk",
        "prob_B2",
        "prob_B3",
        "prob_B4",
        "prob_GEOM_ONLY",
        "prob_PDQPP",
        "rank_pct_B2",
        "rank_pct_B3",
        "rank_pct_B4",
        "rank_pct_GEOM_ONLY",
        "rank_pct_PDQPP",
        "delta_pct_b4_b3",
        "delta_pct_pdqpp_b3",
        "rationale",
    ]
    queries_out = queries_df[keep_cols].copy()
    top10_out = pd.DataFrame(top10_rows)
    rel_out = pd.DataFrame(rel_rows)
    profiles_out = pd.DataFrame(profile_rows)

    analysis_dir.mkdir(parents=True, exist_ok=True)
    queries_out.to_csv(analysis_dir / "case_studies_queries.csv", index=False)
    queries_out.to_parquet(analysis_dir / "case_studies_queries.parquet", index=False)
    top10_out.to_csv(analysis_dir / "case_studies_top10_docs.csv", index=False)
    top10_out.to_parquet(analysis_dir / "case_studies_top10_docs.parquet", index=False)
    rel_out.to_csv(analysis_dir / "case_studies_relevant_docs.csv", index=False)
    rel_out.to_parquet(analysis_dir / "case_studies_relevant_docs.parquet", index=False)
    profiles_out.to_csv(analysis_dir / "case_studies_profiles.csv", index=False)
    profiles_out.to_parquet(analysis_dir / "case_studies_profiles.parquet", index=False)

    report_md = render_case_studies_markdown(queries_out, top10_out, rel_out)
    (analysis_dir / "case_studies_report.md").write_text(report_md, encoding="utf-8")

    return {
        "n_cases": int(len(queries_out)),
        "n_top10_rows": int(len(top10_out)),
        "n_relevant_rows": int(len(rel_out)),
        "n_profile_rows": int(len(profiles_out)),
    }


def render_case_studies_markdown(
    queries_df: pd.DataFrame,
    top10_df: pd.DataFrame,
    rel_df: pd.DataFrame,
) -> str:
    """Render structured Russian report of selected case studies for Chapter 7."""
    cat_titles = {
        "b4_improves_over_b3": "1. Улучшение выявления ошибки в B4 относительно B3",
        "b4_degrades_vs_b3": "2. Ухудшение ранжирования риска в B4 относительно B3",
        "arguana_geometry_advantage": "3. Симметричная задача ArguAna: преимущество геометрических методов",
        "cutoff_and_qrels_boundary": "4. Пограничные случаи отсечения топ-10 и неполноты разметки",
    }
    lines = [
        "# Качественный разбор отобранных запросов и поисковых выдач",
        "",
        "Отбор выполнен строго офлайн по внутриколлекционным перцентилям риска `rank_pct` "
        "в основном режиме `LOCO` (чтобы исключить влияние переключения `C_reg` на сырую вероятность). "
        "Значение `>100` обозначает отсутствие известного релевантного документа в сохранённой выдаче топ-100.",
        "",
        "## Сводная таблица отобранных случаев",
        "",
        "| ID | Категория | Энкодер | Коллекция | `query_id` | $Y(q)$ | Лучший ранг | `s1` | `C(q)` | `V(q)` | `e_r(q)` | `h(q)` | Перц. `B3` | Перц. `B4` | Перц. `GEOM` | Перц. `PDQPP` |",
        "| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in queries_df.iterrows():
        lines.append(
            f"| `{r['case_id']}` | `{r['category']}` | `{r['encoder']}` | `{r['collection']}` | "
            f"`{r['query_id']}` | {int(r['error_y'])} | `{r['best_relevant_rank_display']}` | "
            f"{r['s1']:.4f} | {r['coherence']:.4f} | {r['pairwise_sim_var']:.5f} | "
            f"{r['erank_norm']:.4f} | {r['pc1_share']:.4f} | "
            f"{r['rank_pct_B3']:.3f} | {r['rank_pct_B4']:.3f} | "
            f"{r['rank_pct_GEOM_ONLY']:.3f} | {r['rank_pct_PDQPP']:.3f} |"
        )
    lines.append("")

    for cat_key, cat_title in cat_titles.items():
        lines.extend([f"## {cat_title}", ""])
        sub = queries_df[queries_df["category"] == cat_key]
        for _, r in sub.iterrows():
            cid = str(r["case_id"])
            lines.extend(
                [
                    f"### {cid}: `{r['encoder']}` / `{r['collection']}` / `query_id={r['query_id']}`",
                    f"- **Запрос:** {r['query_text']}",
                    f"- **Исход:** `Y(q) = {int(r['error_y'])}`, `nDCG@10 = {r['ndcg_at_10']:.4f}`, "
                    f"релевантных в корпусе: `{int(r['n_relevant_in_corpus'])}`, лучший ранг: `{r['best_relevant_rank_display']}`.",
                    f"- **Признаки:** `s1 = {r['s1']:.4f}`, `gap_1_2 = {r['gap_1_2']:.4f}`, `std_top10 = {r['std_top10']:.4f}`, "
                    f"`C(q) = {r['coherence']:.4f}`, `V(q) = {r['pairwise_sim_var']:.5f}`, "
                    f"`e_r(q) = {r['erank_norm']:.4f}`, `h(q) = {r['pc1_share']:.4f}`.",
                    f"- **Перцентили риска:** `B2 = {r['rank_pct_B2']:.3f}`, `B3 = {r['rank_pct_B3']:.3f}`, "
                    f"`B4 = {r['rank_pct_B4']:.3f}` (`Δ = {r['delta_pct_b4_b3']:+.3f}`), "
                    f"`GEOM_ONLY = {r['rank_pct_GEOM_ONLY']:.3f}`, `PDQPP = {r['rank_pct_PDQPP']:.3f}`.",
                    f"- **Комментарий:** {r['rationale']}",
                ]
            )
            t10 = top10_df[top10_df["case_id"] == cid].head(3)
            lines.append("- **Первые 3 документа выдачи:**")
            for _, drow in t10.iterrows():
                rel_flag = "рел." if drow["is_relevant"] else "не разм."
                title_part = f"«{drow['title']}» — " if drow["title"] else ""
                lines.append(
                    f"  - Ранг `{int(drow['rank'])}` (`score={drow['retrieval_score']:.4f}`, {rel_flag}, `doc_id={drow['doc_id']}`): "
                    f"{title_part}{drow['text_snippet']}"
                )
            rels = rel_df[rel_df["case_id"] == cid].head(3)
            if not rels.empty:
                lines.append("- **Известные релевантные документы (до 3 ближайших):**")
                for _, rdoc in rels.iterrows():
                    title_part = f"«{rdoc['title']}» — " if rdoc["title"] else ""
                    lines.append(
                        f"  - `doc_id={rdoc['doc_id']}` (`qrel={rdoc['qrel_score']:g}`, ранг `{rdoc['rank_display']}`): "
                        f"{title_part}{rdoc['text_snippet']}"
                    )
            lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract offline query-level case studies and retrieval examples."
    )
    parser.add_argument("--passport", type=Path, default=DEFAULT_PASSPORT_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_HF_CACHE_DIR)
    parser.add_argument("--collections-dir", type=Path, default=DEFAULT_COLLECTIONS_DIR)
    parser.add_argument("--transfer-dir", type=Path, default=DEFAULT_TRANSFER_DIR)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_case_study_artifacts(
        passport_path=args.passport,
        cache_dir=args.cache_dir,
        collections_dir=args.collections_dir,
        transfer_dir=args.transfer_dir,
        analysis_dir=args.analysis_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
