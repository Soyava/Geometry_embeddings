"""Experiment passport loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_SYMMETRIES = frozenset({"asymmetric", "symmetric"})
VALID_POOLINGS = frozenset({"mean", "cls"})


@dataclass(frozen=True)
class CollectionSpec:
    """Configuration for a single BEIR collection."""

    name: str
    hf_dataset: str
    corpus_file: str
    queries_file: str
    hf_qrels: str
    qrels_file: str
    split: str
    domain_family: str
    symmetry: str
    task_description: str
    dataset_revision: str | None = None
    qrels_revision: str | None = None


@dataclass(frozen=True)
class EncoderSpec:
    """Configuration for a dense text encoder."""

    name: str
    hf_name: str
    embedding_dim: int
    pooling: str
    max_length: int
    asymmetric_query_prefix: str
    asymmetric_doc_prefix: str
    symmetric_query_prefix: str
    symmetric_doc_prefix: str
    revision: str | None = None

    def query_prefix(self, symmetry: str) -> str:
        """Return the query prefix for the given task symmetry."""
        if symmetry not in VALID_SYMMETRIES:
            raise ValueError(f"Unsupported symmetry {symmetry!r}; expected one of {sorted(VALID_SYMMETRIES)}")
        return self.symmetric_query_prefix if symmetry == "symmetric" else self.asymmetric_query_prefix

    def document_prefix(self, symmetry: str) -> str:
        """Return the document prefix for the given task symmetry."""
        if symmetry not in VALID_SYMMETRIES:
            raise ValueError(f"Unsupported symmetry {symmetry!r}; expected one of {sorted(VALID_SYMMETRIES)}")
        return self.symmetric_doc_prefix if symmetry == "symmetric" else self.asymmetric_doc_prefix

    def format_query(self, text: str, symmetry: str) -> str:
        """Apply model-specific query prefix according to task symmetry."""
        return f"{self.query_prefix(symmetry)}{text}"

    def format_document(self, text: str, symmetry: str) -> str:
        """Apply model-specific document prefix according to task symmetry."""
        return f"{self.document_prefix(symmetry)}{text}"


@dataclass(frozen=True)
class PassportConfig:
    """Validated experiment passport configuration."""

    title: str
    seed: int
    top_k_retrieval: int
    geometry_k: int
    error_cutoff: int
    max_seq_length: int
    token_length_mode: str
    collections: dict[str, CollectionSpec]
    encoders: dict[str, EncoderSpec]
    feature_groups: dict[str, tuple[str, ...]]
    score_stats: dict[str, Any]
    zero_covariance_tolerance: float
    training_and_evaluation: dict[str, Any]


def load_passport(path: str | Path) -> PassportConfig:
    """Load and validate configs/experiment_passport.yaml."""
    passport_path = Path(path)
    with passport_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Passport at {passport_path} must be a YAML mapping")

    project = raw["project"]
    top_k_retrieval = int(project["top_k_retrieval"])
    geometry_k = int(project["geometry_k"])
    error_cutoff = int(project["error_cutoff"])
    max_seq_length = int(project["max_seq_length"])
    seed = int(project["seed"])

    if geometry_k < 10:
        raise ValueError(f"geometry_k must be >= 10 (got {geometry_k})")
    if top_k_retrieval < geometry_k:
        raise ValueError(f"top_k_retrieval ({top_k_retrieval}) must be >= geometry_k ({geometry_k})")
    if not (1 <= error_cutoff <= top_k_retrieval):
        raise ValueError(f"error_cutoff ({error_cutoff}) must be in [1, {top_k_retrieval}]")
    if max_seq_length < 1:
        raise ValueError(f"max_seq_length must be >= 1 (got {max_seq_length})")

    collections: dict[str, CollectionSpec] = {}
    for name, cfg in raw["collections"].items():
        symmetry = str(cfg["symmetry"])
        if symmetry not in VALID_SYMMETRIES:
            raise ValueError(f"Collection {name!r} has invalid symmetry {symmetry!r}")
        collections[name] = CollectionSpec(
            name=name,
            hf_dataset=str(cfg["hf_dataset"]),
            corpus_file=str(cfg["corpus_file"]),
            queries_file=str(cfg["queries_file"]),
            hf_qrels=str(cfg["hf_qrels"]),
            qrels_file=str(cfg["qrels_file"]),
            split=str(cfg["split"]),
            domain_family=str(cfg["domain_family"]),
            symmetry=symmetry,
            task_description=str(cfg["task_description"]),
            dataset_revision=(
                str(cfg["dataset_revision"]) if cfg.get("dataset_revision") is not None else None
            ),
            qrels_revision=(
                str(cfg["qrels_revision"]) if cfg.get("qrels_revision") is not None else None
            ),
        )

    encoders: dict[str, EncoderSpec] = {}
    for name, cfg in raw["encoders"].items():
        pooling = str(cfg["pooling"])
        if pooling not in VALID_POOLINGS:
            raise ValueError(f"Encoder {name!r} has invalid pooling {pooling!r}")
        embedding_dim = int(cfg["embedding_dim"])
        max_length = int(cfg["max_length"])
        if embedding_dim < 1 or max_length < 1:
            raise ValueError(f"Encoder {name!r} must have positive embedding_dim and max_length")
        if max_length > max_seq_length:
            raise ValueError(
                f"Encoder {name!r} max_length ({max_length}) exceeds project.max_seq_length ({max_seq_length})"
            )
        encoders[name] = EncoderSpec(
            name=name,
            hf_name=str(cfg["hf_name"]),
            embedding_dim=embedding_dim,
            pooling=pooling,
            max_length=max_length,
            asymmetric_query_prefix=str(cfg["asymmetric_query_prefix"]),
            asymmetric_doc_prefix=str(cfg["asymmetric_doc_prefix"]),
            symmetric_query_prefix=str(cfg["symmetric_query_prefix"]),
            symmetric_doc_prefix=str(cfg["symmetric_doc_prefix"]),
            revision=str(cfg["revision"]) if cfg.get("revision") is not None else None,
        )

    features_cfg = raw["features"]
    zero_cov_tol = float(features_cfg["zero_covariance_tolerance"])
    if zero_cov_tol < 0.0:
        raise ValueError(f"zero_covariance_tolerance must be >= 0 (got {zero_cov_tol})")
    feature_groups = {
        group_name: tuple(str(col) for col in cols)
        for group_name, cols in features_cfg["groups"].items()
    }

    train_eval = dict(raw["training_and_evaluation"])
    holdout = train_eval.get("scientific_medical_holdout", [])
    unknown_holdout = set(holdout) - set(collections.keys())
    if unknown_holdout:
        raise ValueError(f"Unknown collections in scientific_medical_holdout: {sorted(unknown_holdout)}")

    return PassportConfig(
        title=str(project["title"]),
        seed=seed,
        top_k_retrieval=top_k_retrieval,
        geometry_k=geometry_k,
        error_cutoff=error_cutoff,
        max_seq_length=max_seq_length,
        token_length_mode=str(project["token_length_mode"]),
        collections=collections,
        encoders=encoders,
        feature_groups=feature_groups,
        score_stats=dict(features_cfg["score_stats"]),
        zero_covariance_tolerance=zero_cov_tol,
        training_and_evaluation=train_eval,
    )
