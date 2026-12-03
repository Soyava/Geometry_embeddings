"""Tests for BEIR collection loading, validation, and relevance filtering."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from geo_qpp.data import (
    CollectionData,
    DocumentRecord,
    filter_evaluatable_queries,
    load_collection_from_files,
    merge_title_text,
    read_corpus_parquet,
    read_qrels_tsv,
    read_queries_parquet,
    validate_collection,
)


def test_merge_title_text_rules() -> None:
    assert merge_title_text("Title", "Body text") == "Title Body text"
    assert merge_title_text("", "Body only") == "Body only"
    assert merge_title_text("   ", "Body only") == "Body only"
    assert merge_title_text(None, "Body only") == "Body only"
    assert merge_title_text("Title only", "") == "Title only"
    assert merge_title_text(None, None) == ""


def test_parquet_and_tsv_roundtrip_and_filtering(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.parquet"
    queries_path = tmp_path / "queries.parquet"
    qrels_path = tmp_path / "test.tsv"

    pq.write_table(
        pa.table(
            {
                "_id": ["d1", "d2", "q_self"],
                "title": ["Doc One", "", "Self Doc"],
                "text": ["Alpha text", "Beta text", "Query text copy"],
            }
        ),
        corpus_path,
    )
    pq.write_table(
        pa.table(
            {
                "_id": ["q1", "q2", "q_self"],
                "text": ["first query", "zero rel query", "self matching query"],
            }
        ),
        queries_path,
    )
    qrels_path.write_text(
        "query-id\tcorpus-id\tscore\n"
        "q1\td1\t2\n"
        "q1\td2\t0\n"
        "q2\td1\t0\n"
        "q_self\tq_self\t1\n",
        encoding="utf-8",
    )

    data = load_collection_from_files(
        name="toy",
        corpus_parquet=corpus_path,
        queries_parquet=queries_path,
        qrels_tsv=qrels_path,
        dataset_revision="rev_ds",
        qrels_revision="rev_qrels",
    )
    report = validate_collection(data)
    assert report.n_documents == 3
    assert report.n_queries == 3
    assert report.n_qrel_queries == 3
    assert report.n_qrel_pairs == 4
    assert report.n_positive_qrel_pairs == 2
    assert report.n_self_qrel_pairs == 1
    assert report.n_empty_titles == 1
    assert data.corpus["d1"].merged_text == "Doc One Alpha text"
    assert data.corpus["d2"].merged_text == "Beta text"

    valid_qids, rel_sets, n_excluded = filter_evaluatable_queries(data)
    # q2 has only score=0; q_self has only self-match doc_id == query_id -> both excluded.
    assert valid_qids == ["q1"]
    assert rel_sets == {"q1": {"d1"}}
    assert n_excluded == 2


def test_duplicate_ids_rejected_in_raw_readers(tmp_path: Path) -> None:
    dup_corpus = tmp_path / "dup_corpus.parquet"
    pq.write_table(
        pa.table({"_id": ["d1", "d1"], "title": ["A", "B"], "text": ["x", "y"]}),
        dup_corpus,
    )
    with pytest.raises(ValueError, match="Duplicate document _id"):
        read_corpus_parquet(dup_corpus)

    dup_queries = tmp_path / "dup_queries.parquet"
    pq.write_table(
        pa.table({"_id": ["q1", "q1"], "text": ["a", "b"]}),
        dup_queries,
    )
    with pytest.raises(ValueError, match="Duplicate query _id"):
        read_queries_parquet(dup_queries)

    dup_qrels = tmp_path / "dup_qrels.tsv"
    dup_qrels.write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate qrels pair"):
        read_qrels_tsv(dup_qrels)


def test_validate_collection_catches_broken_qrels_links() -> None:
    corpus = {"d1": DocumentRecord(doc_id="d1", title="", text="doc")}
    queries = {"q1": "query"}

    bad_q = CollectionData(name="bad_q", corpus=corpus, queries=queries, qrels={"missing_q": {"d1": 1.0}})
    with pytest.raises(ValueError, match="missing query_id"):
        validate_collection(bad_q)

    bad_d = CollectionData(name="bad_d", corpus=corpus, queries=queries, qrels={"q1": {"missing_d": 1.0}})
    with pytest.raises(ValueError, match="missing corpus_id"):
        validate_collection(bad_d)
    # Non-strict mode records missing corpus_id count and filter_evaluatable_queries excludes query cleanly.
    rep = validate_collection(bad_d, strict_corpus_links=False)
    assert rep.n_missing_qrel_docs == 1
    valid_q, rel_s, n_excl = filter_evaluatable_queries(bad_d)
    assert valid_q == [] and rel_s == {} and n_excl == 1


def test_whitespace_id_stripping_and_qrels_bom_handling(tmp_path: Path) -> None:
    ws_corpus = tmp_path / "ws_corpus.parquet"
    pq.write_table(pa.table({"_id": ["   "], "title": [""], "text": ["x"]}), ws_corpus)
    with pytest.raises(ValueError, match="Empty document _id"):
        read_corpus_parquet(ws_corpus)

    collide_corpus = tmp_path / "collide_corpus.parquet"
    pq.write_table(pa.table({"_id": ["d1", "d1 "], "title": ["", ""], "text": ["a", "b"]}), collide_corpus)
    with pytest.raises(ValueError, match="Duplicate document _id"):
        read_corpus_parquet(collide_corpus)

    bom_qrels = tmp_path / "bom_qrels.tsv"
    bom_qrels.write_bytes(b"\xef\xbb\xbf\n\nquery-id\tcorpus-id\tscore\nq1\td1\t1\n")
    parsed = read_qrels_tsv(bom_qrels)
    assert parsed == {"q1": {"d1": 1.0}}

