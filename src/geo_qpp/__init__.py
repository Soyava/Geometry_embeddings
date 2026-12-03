"""Local embedding geometry for query performance prediction on unseen collections."""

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
from geo_qpp.data import (
    CollectionData,
    DocumentRecord,
    ValidationReport,
    download_and_load_collection,
    filter_evaluatable_queries,
    get_split_queries,
    load_collection_from_files,
    merge_title_text,
    validate_collection,
)
from geo_qpp.encoder import (
    DenseEncoder,
    count_tokens_pre_truncation,
    l2_normalize,
    pool_hidden_states,
    select_device,
)
from geo_qpp.features import (
    FEATURE_GROUPS,
    build_feature_table,
    compute_local_geometry,
    compute_score_features,
    verify_geometry_identities,
)
from geo_qpp.metrics import (
    compute_brier_score,
    compute_error_label,
    compute_ndcg_at_k,
    compute_qpp_summary,
    compute_reliability_bins,
    compute_risk_at_coverage,
    compute_risk_coverage_curve,
    compute_spearman_neg_ndcg,
    paired_bootstrap_diff,
)
from geo_qpp.retrieval import RetrievalResult, exact_cosine_search

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "sha256_file",
    "save_embeddings_npz",
    "load_embeddings_npz",
    "save_retrieval_artifacts",
    "load_retrieval_npz",
    "save_features_parquet",
    "load_features_parquet",
    "build_and_save_eval_labels",
    "CollectionSpec",
    "EncoderSpec",
    "PassportConfig",
    "load_passport",
    "DocumentRecord",
    "CollectionData",
    "ValidationReport",
    "merge_title_text",
    "validate_collection",
    "get_split_queries",
    "filter_evaluatable_queries",
    "load_collection_from_files",
    "download_and_load_collection",
    "l2_normalize",
    "count_tokens_pre_truncation",
    "pool_hidden_states",
    "select_device",
    "DenseEncoder",
    "RetrievalResult",
    "exact_cosine_search",
    "FEATURE_GROUPS",
    "compute_score_features",
    "compute_local_geometry",
    "verify_geometry_identities",
    "build_feature_table",
    "compute_error_label",
    "compute_ndcg_at_k",
    "compute_brier_score",
    "compute_risk_at_coverage",
    "compute_risk_coverage_curve",
    "compute_reliability_bins",
    "compute_spearman_neg_ndcg",
    "compute_qpp_summary",
    "paired_bootstrap_diff",
]
