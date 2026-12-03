#!/usr/bin/env python3
"""Encode all 6 BEIR collections with 2 encoders, run exact top-100 retrieval, and build feature tables."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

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
from geo_qpp.config import CollectionSpec, EncoderSpec, PassportConfig, load_passport
from geo_qpp.data import download_and_load_collection, get_split_queries, validate_collection
from geo_qpp.encoder import DenseEncoder
from geo_qpp.features import build_feature_table, verify_geometry_identities
from geo_qpp.pdqpp import build_pdqpp_grid_table
from geo_qpp.retrieval import exact_cosine_search

REPO_ROOT = Path(__file__).resolve().parents[1]
PASSPORT_PATH = REPO_ROOT / "configs" / "experiment_passport.yaml"
HF_CACHE_DIR = REPO_ROOT / "data" / "hf_cache"
COLLECTIONS_OUT_DIR = REPO_ROOT / "outputs" / "collections"
PILOT_SCIFACT_DIR = REPO_ROOT / "outputs" / "pilot_scifact_e5_small_v2"

ARTIFACT_FILES = (
    "corpus_embeddings.npz",
    "query_embeddings.npz",
    "retrieval_top100.npz",
    "retrieval_top100.parquet",
    "features_top50.parquet",
    "pdqpp_grid.parquet",
    "eval_labels.parquet",
)


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def is_collection_verified(out_dir: Path) -> bool:
    manifest_path = out_dir / "collection_manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files_meta = manifest.get("artifact_files", {})
        for fname in ARTIFACT_FILES:
            fpath = out_dir / fname
            if not fpath.exists() or fname not in files_meta:
                return False
            if sha256_file(fpath) != files_meta[fname]["sha256"]:
                return False
        return True
    except Exception:
        return False


def try_reuse_scifact_pilot(
    out_dir: Path,
    passport: PassportConfig,
    coll_spec: CollectionSpec,
    enc_spec: EncoderSpec,
) -> bool:
    """Reuse verified SciFact x e5_small_v2 pilot artifacts if all SHA-256 digests match."""
    pilot_manifest_path = PILOT_SCIFACT_DIR / "manifest.json"
    if not pilot_manifest_path.exists():
        return False

    pilot_manifest = json.loads(pilot_manifest_path.read_text(encoding="utf-8"))
    pilot_files = pilot_manifest.get("artifact_files", {})
    reusable_files = [f for f in ARTIFACT_FILES if f != "pdqpp_grid.parquet"]
    for fname in reusable_files:
        src = PILOT_SCIFACT_DIR / fname
        if not src.exists() or fname not in pilot_files:
            return False
        if sha256_file(src) != pilot_files[fname]["sha256"]:
            return False

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in reusable_files:
        shutil.copy2(PILOT_SCIFACT_DIR / fname, out_dir / fname)

    # Compute PDQPP grid from copied verified artifacts (no qrels accessed)
    _, doc_emb, _ = load_embeddings_npz(out_dir / "corpus_embeddings.npz")
    q_ids, q_emb, _ = load_embeddings_npz(out_dir / "query_embeddings.npz")
    retrieval = load_retrieval_npz(out_dir / "retrieval_top100.npz")

    pdqpp_cfg = passport.training_and_evaluation["pdqpp"]
    t0 = time.perf_counter()
    pdqpp_df = build_pdqpp_grid_table(
        query_ids=q_ids,
        query_embeddings=q_emb,
        retrieval=retrieval,
        doc_embeddings=doc_emb,
        collection_name=coll_spec.name,
        encoder_name=enc_spec.name,
        k1=int(pdqpp_cfg["k1_pivots"]),
        k2_grid=[int(v) for v in pdqpp_cfg["k2_score_std_grid"]],
        k3_grid=[int(v) for v in pdqpp_cfg["k3_top_docs_grid"]],
    )
    t_pdqpp = time.perf_counter() - t0
    save_features_parquet(out_dir / "pdqpp_grid.parquet", pdqpp_df)

    artifact_files = {
        fname: {
            "size_kb": round((out_dir / fname).stat().st_size / 1024.0, 2),
            "sha256": sha256_file(out_dir / fname),
        }
        for fname in ARTIFACT_FILES
    }
    timings = dict(pilot_manifest["full_run_metrics"]["timings_sec"])
    timings["pdqpp_grid"] = round(t_pdqpp, 4)

    val_dict = dict(pilot_manifest["scifact_validation"])
    val_dict.setdefault("n_missing_qrel_docs", 0)

    collection_manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reused_from_pilot": True,
        "collection": coll_spec.name,
        "encoder": enc_spec.name,
        "symmetry": coll_spec.symmetry,
        "revisions": pilot_manifest["revisions"],
        "validation": val_dict,
        "timings_sec": timings,
        "norm_checks": pilot_manifest["full_run_metrics"]["norm_checks"],
        "retrieval_checks": pilot_manifest["full_run_metrics"]["retrieval_checks"],
        "geometry_identities": pilot_manifest["geometry_identities_real_queries"],
        "n_excluded_empty_rq": int(pilot_manifest["full_run_metrics"]["n_excluded_empty_rq"]),
        "retrieval_quality": {
            "n_queries": int(pilot_manifest["full_run_metrics"]["retrieval_quality"]["n_queries"]),
            "n_errors": int(pilot_manifest["full_run_metrics"]["retrieval_quality"]["n_errors"]),
            "error_rate": float(pilot_manifest["full_run_metrics"]["retrieval_quality"]["error_rate"]),
            "mean_ndcg_at_10": float(pilot_manifest["full_run_metrics"]["retrieval_quality"]["mean_ndcg_at_10"]),
        },
        "artifact_files": artifact_files,
    }
    (out_dir / "collection_manifest.json").write_text(
        json.dumps(collection_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return True


def process_collection(
    passport: PassportConfig,
    coll_spec: CollectionSpec,
    enc_spec: EncoderSpec,
    encoder: DenseEncoder,
    out_dir: Path,
) -> dict[str, Any]:
    """Download/validate collection, encode, retrieve top-100, compute features + PDQPP, and save."""
    print(f"  -> [{enc_spec.name} | {coll_spec.name}] Loading & validating dataset...")
    data = download_and_load_collection(coll_spec, cache_dir=HF_CACHE_DIR, strict_corpus_links=False)
    val_report = validate_collection(data, strict_corpus_links=False)
    split_queries = get_split_queries(data)

    doc_ids = sorted(data.corpus.keys())
    doc_texts = [data.corpus[did].merged_text for did in doc_ids]
    query_ids = sorted(split_queries.keys())
    query_texts = [split_queries[qid] for qid in query_ids]

    print(
        f"     Corpus={len(doc_ids)} docs, Test queries={len(query_ids)}, "
        f"symmetry={coll_spec.symmetry}. Encoding..."
    )

    sync_device(encoder.device)
    t0 = time.perf_counter()
    doc_embeddings, doc_token_lens = encoder.encode_documents(
        doc_texts,
        symmetry=coll_spec.symmetry,
        show_progress=False,
    )
    sync_device(encoder.device)
    t_docs = time.perf_counter() - t0

    sync_device(encoder.device)
    t0 = time.perf_counter()
    query_embeddings, query_token_lens = encoder.encode_queries(
        query_texts,
        symmetry=coll_spec.symmetry,
        show_progress=False,
    )
    sync_device(encoder.device)
    t_queries = time.perf_counter() - t0

    max_doc_norm_err = float(np.max(np.abs(np.linalg.norm(doc_embeddings.astype(np.float64), axis=1) - 1.0)))
    max_query_norm_err = float(np.max(np.abs(np.linalg.norm(query_embeddings.astype(np.float64), axis=1) - 1.0)))
    assert max_doc_norm_err < 1e-5, f"Doc norm error too high: {max_doc_norm_err}"
    assert max_query_norm_err < 1e-5, f"Query norm error too high: {max_query_norm_err}"

    t0 = time.perf_counter()
    retrieval = exact_cosine_search(
        query_embeddings=query_embeddings,
        query_ids=query_ids,
        doc_embeddings=doc_embeddings,
        doc_ids=doc_ids,
        top_k=passport.top_k_retrieval,
    )
    t_retrieval = time.perf_counter() - t0

    n_dup = 0
    n_self = 0
    n_non_mono = 0
    for i, qid in enumerate(retrieval.query_ids):
        rdocs = retrieval.doc_ids[i]
        if len(set(rdocs)) != len(rdocs):
            n_dup += 1
        if qid in rdocs:
            n_self += 1
        if np.any(np.diff(retrieval.scores[i]) > 1e-6):
            n_non_mono += 1
    assert n_dup == 0 and n_self == 0 and n_non_mono == 0

    t0 = time.perf_counter()
    features_df = build_feature_table(
        retrieval=retrieval,
        doc_embeddings=doc_embeddings,
        query_token_lens=query_token_lens,
        doc_token_lens=doc_token_lens,
        collection_name=coll_spec.name,
        encoder_name=enc_spec.name,
        k=passport.geometry_k,
        zero_cov_tol=passport.zero_covariance_tolerance,
    )
    t_features = time.perf_counter() - t0

    k_geom = passport.geometry_k
    c_vals = features_df["coherence"].to_numpy(dtype=np.float64)
    mu_sq = features_df["mean_norm_sq"].to_numpy(dtype=np.float64)
    tr_vals = features_df["cov_trace"].to_numpy(dtype=np.float64)
    max_c_err = float(np.max(np.abs(c_vals - (k_geom * mu_sq - 1.0) / float(k_geom - 1))))
    max_tr_err = float(np.max(np.abs(tr_vals - (1.0 - c_vals))))
    n_ident_ok = sum(
        verify_geometry_identities(row, k=k_geom, atol=1e-5)
        for row in features_df[["coherence", "mean_norm_sq", "cov_trace"]].to_dict(orient="records")
    )
    assert n_ident_ok == len(features_df), (
        f"Eq. (5.7) failed on {len(features_df) - n_ident_ok} queries in {coll_spec.name}/{enc_spec.name}"
    )

    pdqpp_cfg = passport.training_and_evaluation["pdqpp"]
    t0 = time.perf_counter()
    pdqpp_df = build_pdqpp_grid_table(
        query_ids=query_ids,
        query_embeddings=query_embeddings,
        retrieval=retrieval,
        doc_embeddings=doc_embeddings,
        collection_name=coll_spec.name,
        encoder_name=enc_spec.name,
        k1=int(pdqpp_cfg["k1_pivots"]),
        k2_grid=[int(v) for v in pdqpp_cfg["k2_score_std_grid"]],
        k3_grid=[int(v) for v in pdqpp_cfg["k3_top_docs_grid"]],
    )
    t_pdqpp = time.perf_counter() - t0

    # Save non-label artifacts first
    out_dir.mkdir(parents=True, exist_ok=True)
    save_embeddings_npz(out_dir / "corpus_embeddings.npz", doc_ids, doc_embeddings, doc_token_lens)
    save_embeddings_npz(out_dir / "query_embeddings.npz", query_ids, query_embeddings, query_token_lens)
    save_retrieval_artifacts(out_dir / "retrieval_top100.npz", out_dir / "retrieval_top100.parquet", retrieval)
    save_features_parquet(out_dir / "features_top50.parquet", features_df)
    save_features_parquet(out_dir / "pdqpp_grid.parquet", pdqpp_df)

    # Separately compute and persist evaluation labels
    eval_df, n_excluded_empty_rq = build_and_save_eval_labels(
        out_dir / "eval_labels.parquet",
        retrieval=retrieval,
        data=data,
        cutoff=passport.error_cutoff,
    )

    artifact_files = {
        fname: {
            "size_kb": round((out_dir / fname).stat().st_size / 1024.0, 2),
            "sha256": sha256_file(out_dir / fname),
        }
        for fname in ARTIFACT_FILES
    }

    mean_ndcg = float(eval_df["ndcg_at_10"].mean())
    n_errors = int(eval_df["error_y"].sum())
    error_rate = float(eval_df["error_y"].mean())

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reused_from_pilot": False,
        "collection": coll_spec.name,
        "encoder": enc_spec.name,
        "symmetry": coll_spec.symmetry,
        "revisions": {
            "dataset_repo": coll_spec.hf_dataset,
            "dataset_revision": data.dataset_revision,
            "qrels_repo": coll_spec.hf_qrels,
            "qrels_revision": data.qrels_revision,
            "encoder_repo": enc_spec.hf_name,
            "encoder_revision": enc_spec.revision,
        },
        "validation": {
            "n_documents": val_report.n_documents,
            "n_queries": val_report.n_queries,
            "n_qrel_queries": val_report.n_qrel_queries,
            "n_qrel_pairs": val_report.n_qrel_pairs,
            "n_positive_qrel_pairs": val_report.n_positive_qrel_pairs,
            "n_self_qrel_pairs": val_report.n_self_qrel_pairs,
            "n_empty_titles": val_report.n_empty_titles,
            "n_empty_docs": val_report.n_empty_docs,
            "n_empty_queries": val_report.n_empty_queries,
            "n_missing_qrel_docs": val_report.n_missing_qrel_docs,
        },
        "timings_sec": {
            "encode_corpus": round(t_docs, 3),
            "encode_queries": round(t_queries, 3),
            "exact_retrieval_top100": round(t_retrieval, 4),
            "feature_extraction_top50": round(t_features, 4),
            "pdqpp_grid": round(t_pdqpp, 4),
        },
        "norm_checks": {
            "max_doc_norm_err": max_doc_norm_err,
            "max_query_norm_err": max_query_norm_err,
        },
        "retrieval_checks": {
            "n_dup_queries": n_dup,
            "n_self_matches": n_self,
            "n_non_monotonic": n_non_mono,
        },
        "geometry_identities": {
            "n_passed": int(n_ident_ok),
            "n_total": int(len(features_df)),
            "max_coherence_identity_err": max_c_err,
            "max_trace_identity_err": max_tr_err,
        },
        "n_excluded_empty_rq": int(n_excluded_empty_rq),
        "retrieval_quality": {
            "n_queries": int(len(eval_df)),
            "n_errors": n_errors,
            "error_rate": error_rate,
            "mean_ndcg_at_10": mean_ndcg,
        },
        "artifact_files": artifact_files,
    }
    (out_dir / "collection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"     Done in {t_docs:.1f}s ({len(doc_ids) / t_docs:.1f} docs/s) | "
        f"nDCG@10={mean_ndcg:.4f}, errors={n_errors}/{len(eval_df)} ({error_rate:.4f}), "
        f"excl_empty_Rq={n_excluded_empty_rq}, Eq5.7={n_ident_ok}/{len(features_df)}."
    )
    return manifest


def write_overview_if_complete(passport: PassportConfig) -> None:
    rows: list[dict[str, Any]] = []
    for enc_name in passport.encoders:
        for coll_name in passport.collections:
            mpath = COLLECTIONS_OUT_DIR / enc_name / coll_name / "collection_manifest.json"
            if not mpath.exists():
                return
            m = json.loads(mpath.read_text(encoding="utf-8"))
            rows.append(
                {
                    "encoder": enc_name,
                    "collection": coll_name,
                    "symmetry": m["symmetry"],
                    "n_documents": int(m["validation"]["n_documents"]),
                    "n_test_queries": int(m["validation"]["n_qrel_queries"]),
                    "n_excluded_empty_rq": int(m["n_excluded_empty_rq"]),
                    "n_eval_queries": int(m["retrieval_quality"]["n_queries"]),
                    "n_errors": int(m["retrieval_quality"]["n_errors"]),
                    "error_rate": float(m["retrieval_quality"]["error_rate"]),
                    "mean_ndcg_at_10": float(m["retrieval_quality"]["mean_ndcg_at_10"]),
                    "max_coherence_identity_err": float(m["geometry_identities"]["max_coherence_identity_err"]),
                    "max_trace_identity_err": float(m["geometry_identities"]["max_trace_identity_err"]),
                    "encode_corpus_sec": float(m["timings_sec"]["encode_corpus"]),
                }
            )

    overview_df = pd.DataFrame(rows)
    overview_df.to_parquet(COLLECTIONS_OUT_DIR / "retrieval_overview.parquet", index=False)
    overview_df.to_csv(COLLECTIONS_OUT_DIR / "retrieval_overview.csv", index=False)

    md_lines = [
        "# Сводка кодирования и качества поиска (6 коллекций BEIR × 2 энкодера)",
        "",
        "| Энкодер | Коллекция | Симметрия | Документов | Тест. запросов | Искл. $R(q)=\\varnothing$ | Оценено | Ошибок | Доля ошибок | `nDCG@10` | Время код. (с) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['encoder']}` | `{r['collection']}` | `{r['symmetry']}` | {r['n_documents']} | "
            f"{r['n_test_queries']} | {r['n_excluded_empty_rq']} | {r['n_eval_queries']} | "
            f"{r['n_errors']} | {r['error_rate']:.4f} | {r['mean_ndcg_at_10']:.4f} | {r['encode_corpus_sec']:.1f} |"
        )
    md_lines.append("")
    (COLLECTIONS_OUT_DIR / "retrieval_overview.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote combined overview to {COLLECTIONS_OUT_DIR / 'retrieval_overview.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build embeddings, retrieval runs, and features for BEIR.")
    parser.add_argument("--encoder", default="all", help="Encoder name ('all', 'e5_small_v2', 'bge_small_en_v1_5')")
    parser.add_argument("--collection", default="all", help="Collection name or 'all'")
    parser.add_argument("--batch-size", type=int, default=64, help="Encoding batch size")
    parser.add_argument("--force", action="store_true", help="Recompute even if verified artifacts exist")
    args = parser.parse_args()

    passport = load_passport(PASSPORT_PATH)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    COLLECTIONS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    enc_names = list(passport.encoders.keys()) if args.encoder == "all" else [args.encoder]
    coll_names = list(passport.collections.keys()) if args.collection == "all" else [args.collection]

    for enc_name in enc_names:
        if enc_name not in passport.encoders:
            raise ValueError(f"Unknown encoder {enc_name!r}")
        enc_spec = passport.encoders[enc_name]
        print(f"=== Encoder: {enc_name} ({enc_spec.hf_name}) ===")

        encoder: DenseEncoder | None = None
        for coll_name in coll_names:
            if coll_name not in passport.collections:
                raise ValueError(f"Unknown collection {coll_name!r}")
            coll_spec = passport.collections[coll_name]
            out_dir = COLLECTIONS_OUT_DIR / enc_name / coll_name

            if not args.force and is_collection_verified(out_dir):
                print(f"  -> [{enc_name} | {coll_name}] Verified artifacts already exist; skipping.")
                continue

            if (
                not args.force
                and enc_name == "e5_small_v2"
                and coll_name == "scifact"
                and try_reuse_scifact_pilot(out_dir, passport, coll_spec, enc_spec)
            ):
                print(f"  -> [{enc_name} | {coll_name}] Reused verified pilot artifacts + computed PDQPP grid.")
                continue

            if encoder is None:
                print(f"  Loading encoder {enc_spec.hf_name}@{enc_spec.revision[:10]}...")
                encoder = DenseEncoder(enc_spec, batch_size=args.batch_size, cache_dir=str(HF_CACHE_DIR))
                print(f"  Encoder loaded on device: {encoder.device}")

            process_collection(passport, coll_spec, enc_spec, encoder, out_dir)
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        if encoder is not None:
            del encoder
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    write_overview_if_complete(passport)


if __name__ == "__main__":
    main()
