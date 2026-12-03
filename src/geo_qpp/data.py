"""BEIR collection loading, validation, and relevance filtering (Sections 3.2-3.4, 5.1)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from geo_qpp.config import CollectionSpec


@dataclass(frozen=True)
class DocumentRecord:
    """Single corpus document with raw title, body text, and merged text."""

    doc_id: str
    title: str
    text: str

    @property
    def merged_text(self) -> str:
        """Title and text merged in fixed order without artificial placeholder text."""
        return merge_title_text(self.title, self.text)


@dataclass(frozen=True)
class CollectionData:
    """Validated BEIR collection containing corpus, queries, and qrels."""

    name: str
    corpus: dict[str, DocumentRecord]
    queries: dict[str, str]
    qrels: dict[str, dict[str, float]]
    dataset_revision: str | None = None
    qrels_revision: str | None = None


@dataclass(frozen=True)
class ValidationReport:
    """Integrity statistics for a loaded BEIR collection."""

    collection_name: str
    n_documents: int
    n_queries: int
    n_qrel_queries: int
    n_qrel_pairs: int
    n_positive_qrel_pairs: int
    n_self_qrel_pairs: int
    n_empty_titles: int
    n_empty_docs: int = 0
    n_empty_queries: int = 0
    n_missing_qrel_docs: int = 0


def merge_title_text(title: str | None, text: str | None) -> str:
    """Combine title and main text in fixed order without replacing an empty title."""
    clean_title = (title or "").strip()
    clean_text = (text or "").strip()
    if clean_title and clean_text:
        return f"{clean_title} {clean_text}"
    return clean_title or clean_text


def read_corpus_parquet(path: str | Path) -> dict[str, DocumentRecord]:
    """Read a BEIR corpus parquet file and enforce unique non-null document IDs."""
    table = pq.read_table(path)
    cols = set(table.column_names)
    if "_id" not in cols or "text" not in cols:
        raise ValueError(f"Corpus parquet {path} must contain '_id' and 'text' columns; got {sorted(cols)}")

    ids = table["_id"].to_pylist()
    texts = table["text"].to_pylist()
    titles = table["title"].to_pylist() if "title" in cols else [""] * len(ids)

    corpus: dict[str, DocumentRecord] = {}
    for row_idx, (raw_id, raw_title, raw_text) in enumerate(zip(ids, titles, texts, strict=True)):
        if raw_id is None:
            raise ValueError(f"Null document _id at row {row_idx} in {path}")
        doc_id = str(raw_id).strip()
        if not doc_id:
            raise ValueError(f"Empty document _id at row {row_idx} in {path}")
        if doc_id in corpus:
            raise ValueError(f"Duplicate document _id {doc_id!r} in {path}")
        title = "" if raw_title is None else str(raw_title)
        text = "" if raw_text is None else str(raw_text)
        corpus[doc_id] = DocumentRecord(doc_id=doc_id, title=title, text=text)

    return corpus


def read_queries_parquet(path: str | Path) -> dict[str, str]:
    """Read a BEIR queries parquet file and enforce unique non-null query IDs."""
    table = pq.read_table(path)
    cols = set(table.column_names)
    if "_id" not in cols or "text" not in cols:
        raise ValueError(f"Queries parquet {path} must contain '_id' and 'text' columns; got {sorted(cols)}")

    ids = table["_id"].to_pylist()
    texts = table["text"].to_pylist()

    queries: dict[str, str] = {}
    for row_idx, (raw_id, raw_text) in enumerate(zip(ids, texts, strict=True)):
        if raw_id is None:
            raise ValueError(f"Null query _id at row {row_idx} in {path}")
        query_id = str(raw_id).strip()
        if not query_id:
            raise ValueError(f"Empty query _id at row {row_idx} in {path}")
        if query_id in queries:
            raise ValueError(f"Duplicate query _id {query_id!r} in {path}")
        if raw_text is None:
            raise ValueError(f"Null text for query _id {query_id!r} in {path}")
        queries[query_id] = str(raw_text)

    return queries


def read_qrels_tsv(path: str | Path) -> dict[str, dict[str, float]]:
    """Read a BEIR qrels TSV file (`query-id`, `corpus-id`, `score`)."""
    qrels: dict[str, dict[str, float]] = {}
    qrels_path = Path(path)
    seen_first_non_empty = False
    with qrels_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for line_num, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) < 3:
                raise ValueError(f"Expected >= 3 TSV columns at line {line_num} in {qrels_path}; got {row!r}")
            if not seen_first_non_empty:
                seen_first_non_empty = True
                if row[0].strip().lower() in {"query-id", "query_id", "qid"}:
                    continue

            query_id = row[0].strip()
            corpus_id = row[1].strip()
            if not query_id or not corpus_id:
                raise ValueError(f"Empty query-id or corpus-id at line {line_num} in {qrels_path}")
            try:
                score = float(row[2].strip())
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric relevance score {row[2]!r} at line {line_num} in {qrels_path}"
                ) from exc
            if not math.isfinite(score):
                raise ValueError(f"Non-finite relevance score {score!r} at line {line_num} in {qrels_path}")

            query_map = qrels.setdefault(query_id, {})
            if corpus_id in query_map:
                raise ValueError(
                    f"Duplicate qrels pair ({query_id!r}, {corpus_id!r}) at line {line_num} in {qrels_path}"
                )
            query_map[corpus_id] = score

    return qrels


def validate_collection(
    data: CollectionData,
    strict_corpus_links: bool = True,
) -> ValidationReport:
    """Verify corpus/query non-emptiness and referential integrity of qrels (Section 3.4)."""
    if not data.corpus:
        raise ValueError(f"Collection {data.name!r} has an empty corpus")
    if not data.queries:
        raise ValueError(f"Collection {data.name!r} has no queries")
    if not data.qrels:
        raise ValueError(f"Collection {data.name!r} has empty qrels")

    n_empty_titles = 0
    n_empty_docs = 0
    for doc_id, doc in data.corpus.items():
        if doc.doc_id != doc_id:
            raise ValueError(f"Mismatched document key {doc_id!r} vs record doc_id {doc.doc_id!r}")
        if not doc.title.strip():
            n_empty_titles += 1
        if not doc.merged_text:
            n_empty_docs += 1

    n_empty_queries = sum(1 for q_text in data.queries.values() if not q_text.strip())

    n_pairs = 0
    n_positive = 0
    n_self = 0
    n_missing_docs = 0
    for query_id, doc_scores in data.qrels.items():
        if query_id not in data.queries:
            raise ValueError(f"qrels references missing query_id {query_id!r} in collection {data.name!r}")
        for corpus_id, score in doc_scores.items():
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for ({query_id!r}, {corpus_id!r})")
            if corpus_id not in data.corpus:
                n_missing_docs += 1
                if strict_corpus_links:
                    raise ValueError(
                        f"qrels references missing corpus_id {corpus_id!r} for query {query_id!r} "
                        f"in collection {data.name!r}"
                    )
                continue
            n_pairs += 1
            if score > 0:
                n_positive += 1
            if corpus_id == query_id:
                n_self += 1

    return ValidationReport(
        collection_name=data.name,
        n_documents=len(data.corpus),
        n_queries=len(data.queries),
        n_qrel_queries=len(data.qrels),
        n_qrel_pairs=n_pairs,
        n_positive_qrel_pairs=n_positive,
        n_self_qrel_pairs=n_self,
        n_empty_titles=n_empty_titles,
        n_empty_docs=n_empty_docs,
        n_empty_queries=n_empty_queries,
        n_missing_qrel_docs=n_missing_docs,
    )


def get_split_queries(data: CollectionData) -> dict[str, str]:
    """Return query texts for the split defined by qrels keys without exposing relevance grades.

    In BEIR, `queries.parquet` holds all splits (train/dev/test), whereas `test.tsv` identifies
    which query IDs belong to the test split. This helper exposes only `(query_id, query_text)`
    for those split query IDs without filtering on `score > 0`, keeping target labels isolated
    during retrieval and feature extraction (Section 5.1).
    """
    return {qid: data.queries[qid] for qid in sorted(data.qrels.keys())}


def filter_evaluatable_queries(
    data: CollectionData,
) -> tuple[list[str], dict[str, set[str]], int]:
    """Select queries with at least one positive relevant candidate document (d != q).

    Per Sections 3.4 and 5.1, queries whose relevant set R(q) is empty are excluded only
    at evaluation/label-construction time, and their count is reported separately.
    """
    valid_query_ids: list[str] = []
    relevant_sets: dict[str, set[str]] = {}
    n_excluded_empty_rq = 0

    for query_id in sorted(data.qrels.keys()):
        doc_scores = data.qrels[query_id]
        rel_docs = {
            doc_id
            for doc_id, score in doc_scores.items()
            if doc_id != query_id and score > 0 and doc_id in data.corpus
        }
        if rel_docs:
            valid_query_ids.append(query_id)
            relevant_sets[query_id] = rel_docs
        else:
            n_excluded_empty_rq += 1

    return valid_query_ids, relevant_sets, n_excluded_empty_rq


def load_collection_from_files(
    name: str,
    corpus_parquet: str | Path,
    queries_parquet: str | Path,
    qrels_tsv: str | Path,
    dataset_revision: str | None = None,
    qrels_revision: str | None = None,
    strict_corpus_links: bool = True,
) -> CollectionData:
    """Load and validate a collection from local BEIR parquet and TSV files."""
    corpus = read_corpus_parquet(corpus_parquet)
    queries = read_queries_parquet(queries_parquet)
    qrels = read_qrels_tsv(qrels_tsv)
    data = CollectionData(
        name=name,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        dataset_revision=dataset_revision,
        qrels_revision=qrels_revision,
    )
    validate_collection(data, strict_corpus_links=strict_corpus_links)
    return data


def _is_commit_sha(rev: str | None) -> bool:
    return bool(rev is not None and len(rev) == 40 and all(ch in "0123456789abcdefABCDEF" for ch in rev))


def download_and_load_collection(
    spec: CollectionSpec,
    cache_dir: str | Path | None = None,
    dataset_revision: str | None = None,
    qrels_revision: str | None = None,
    strict_corpus_links: bool = False,
) -> CollectionData:
    """Download BEIR parquet/TSV files from Hugging Face Hub and load a validated collection."""
    from huggingface_hub import HfApi, hf_hub_download

    ds_rev = dataset_revision if dataset_revision is not None else spec.dataset_revision
    qrels_rev = qrels_revision if qrels_revision is not None else spec.qrels_revision

    api: HfApi | None = None
    if not _is_commit_sha(ds_rev):
        api = HfApi()
        ds_rev = api.dataset_info(spec.hf_dataset, revision=ds_rev).sha
    if not _is_commit_sha(qrels_rev):
        if api is None:
            api = HfApi()
        qrels_rev = api.dataset_info(spec.hf_qrels, revision=qrels_rev).sha

    cache_str = str(cache_dir) if cache_dir is not None else None
    corpus_path = hf_hub_download(
        repo_id=spec.hf_dataset,
        filename=spec.corpus_file,
        repo_type="dataset",
        revision=ds_rev,
        cache_dir=cache_str,
    )
    queries_path = hf_hub_download(
        repo_id=spec.hf_dataset,
        filename=spec.queries_file,
        repo_type="dataset",
        revision=ds_rev,
        cache_dir=cache_str,
    )
    qrels_path = hf_hub_download(
        repo_id=spec.hf_qrels,
        filename=spec.qrels_file,
        repo_type="dataset",
        revision=qrels_rev,
        cache_dir=cache_str,
    )
    return load_collection_from_files(
        name=spec.name,
        corpus_parquet=corpus_path,
        queries_parquet=queries_path,
        qrels_tsv=qrels_path,
        dataset_revision=ds_rev,
        qrels_revision=qrels_rev,
        strict_corpus_links=strict_corpus_links,
    )
