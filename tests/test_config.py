"""Tests for experiment passport loading and encoder prompt formatting."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from geo_qpp.config import load_passport
from geo_qpp.features import FEATURE_GROUPS

PASSPORT_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment_passport.yaml"


def test_load_default_passport_structure() -> None:
    passport = load_passport(PASSPORT_PATH)

    assert passport.seed == 42
    assert passport.top_k_retrieval == 100
    assert passport.geometry_k == 50
    assert passport.error_cutoff == 10
    assert passport.max_seq_length == 512
    assert passport.token_length_mode == "raw_text_no_special_tokens"

    expected_collections = {
        "scifact",
        "nfcorpus",
        "fiqa",
        "arguana",
        "scidocs",
        "cqadupstack_android",
    }
    assert set(passport.collections.keys()) == expected_collections
    assert set(passport.encoders.keys()) == {"e5_small_v2", "bge_small_en_v1_5"}

    assert passport.collections["arguana"].symmetry == "symmetric"
    for name in expected_collections - {"arguana"}:
        assert passport.collections[name].symmetry == "asymmetric"

    assert set(passport.training_and_evaluation["scientific_medical_holdout"]) == {
        "scifact",
        "nfcorpus",
        "scidocs",
    }


def test_encoder_prompt_formatting_matches_section_5_2() -> None:
    passport = load_passport(PASSPORT_PATH)
    e5 = passport.encoders["e5_small_v2"]
    bge = passport.encoders["bge_small_en_v1_5"]

    assert e5.pooling == "mean"
    assert e5.embedding_dim == 384
    assert e5.format_query("hello", "asymmetric") == "query: hello"
    assert e5.format_document("world", "asymmetric") == "passage: world"
    assert e5.format_query("arg1", "symmetric") == "query: arg1"
    assert e5.format_document("arg2", "symmetric") == "query: arg2"

    assert bge.pooling == "cls"
    assert bge.embedding_dim == 384
    assert (
        bge.format_query("hello", "asymmetric")
        == "Represent this sentence for searching relevant passages: hello"
    )
    assert bge.format_document("world", "asymmetric") == "world"
    assert bge.format_query("arg1", "symmetric") == "arg1"
    assert bge.format_document("arg2", "symmetric") == "arg2"

    with pytest.raises(ValueError, match="Unsupported symmetry"):
        e5.format_query("hello", "unknown")


def test_feature_group_hierarchy_matches_table_5_1() -> None:
    passport = load_passport(PASSPORT_PATH)
    assert passport.feature_groups == FEATURE_GROUPS

    b1_max = set(FEATURE_GROUPS["B1_max_score"])
    b1_gap = set(FEATURE_GROUPS["B1_gap_1_2"])
    b2 = set(FEATURE_GROUPS["B2"])
    b3 = set(FEATURE_GROUPS["B3"])
    b4 = set(FEATURE_GROUPS["B4"])
    geom = set(FEATURE_GROUPS["GEOM_ONLY"])

    assert b1_max < b2
    assert b1_gap < b2
    assert b2 < b3
    assert b3 < b4
    assert b3 - b2 == {"coherence"}
    assert b4 - b3 == {"pairwise_sim_var", "erank_norm", "pc1_share"}
    assert geom == b4 - b2


def test_invalid_passport_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(PASSPORT_PATH.read_text(encoding="utf-8"))
    raw["encoders"]["e5_small_v2"]["pooling"] = "max"
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid pooling"):
        load_passport(bad_path)
