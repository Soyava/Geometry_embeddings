"""Dense encoder utilities: L2 normalization, pooling, and pre-truncation token counting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from geo_qpp.config import EncoderSpec


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize vectors by Euclidean norm (Eq. 5.2).

    Raises ValueError on NaN/Inf values or vectors with norm <= eps.
    Preserves float64 dtype if given float64; otherwise returns float32.
    """
    arr = np.asarray(vectors)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D array for l2_normalize, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Cannot L2-normalize an empty array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input vectors contain NaN or Inf values")

    out_dtype = np.float64 if arr.dtype == np.float64 else np.float32
    arr64 = arr.astype(np.float64, copy=False)
    scale = np.max(np.abs(arr64), axis=-1, keepdims=True)
    if np.any(scale <= 0.0):
        raise ValueError(f"Encountered zero-norm vector (norm <= {eps}); cannot L2-normalize")

    scaled = arr64 / scale
    scaled_norms = np.linalg.norm(scaled, axis=-1, keepdims=True)
    raw_norms = scaled_norms * scale
    if np.any(raw_norms <= eps):
        raise ValueError(f"Encountered zero-norm vector (norm <= {eps}); cannot L2-normalize")

    normalized = scaled / scaled_norms
    return normalized.astype(out_dtype, copy=False)


def count_tokens_pre_truncation(
    tokenizer: Any,
    raw_texts: Sequence[str],
    batch_size: int = 1024,
) -> np.ndarray:
    """Count tokens per text using the encoder tokenizer BEFORE truncation (Section 5.3)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1 (got {batch_size})")
    if not raw_texts:
        return np.empty(0, dtype=np.int32)

    lengths: list[int] = []
    for start in range(0, len(raw_texts), batch_size):
        batch = list(raw_texts[start : start + batch_size])
        kwargs: dict[str, Any] = {
            "add_special_tokens": False,
            "truncation": False,
            "padding": False,
            "return_attention_mask": False,
            "return_token_type_ids": False,
        }
        try:
            encoded = tokenizer(batch, verbose=False, **kwargs)
        except TypeError:
            encoded = tokenizer(batch, **kwargs)
        input_ids = encoded["input_ids"]
        lengths.extend(len(seq) for seq in input_ids)

    return np.asarray(lengths, dtype=np.int32)


def pool_hidden_states(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    """Pool transformer token hidden states via CLS token or attention-masked mean."""
    if last_hidden_state.ndim != 3:
        raise ValueError(f"last_hidden_state must be 3D (B, L, H), got shape {tuple(last_hidden_state.shape)}")
    if attention_mask.ndim != 2 or attention_mask.shape != last_hidden_state.shape[:2]:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} does not match "
            f"last_hidden_state prefix {tuple(last_hidden_state.shape[:2])}"
        )

    if pooling == "cls":
        return last_hidden_state[:, 0]

    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
        denom = mask.sum(dim=1)
        if torch.any(denom <= 0):
            raise ValueError("Encountered sequence with zero active attention_mask tokens in mean pooling")
        return (last_hidden_state * mask).sum(dim=1) / denom

    raise ValueError(f"Unsupported pooling method {pooling!r}; expected 'mean' or 'cls'")


def select_device(preferred: str | None = None) -> torch.device:
    """Select computation device: explicit preference, else MPS -> CUDA -> CPU."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DenseEncoder:
    """Wrapper around Hugging Face AutoTokenizer/AutoModel with deterministic L2 normalization."""

    def __init__(
        self,
        spec: EncoderSpec,
        device: str | None = None,
        batch_size: int = 64,
        revision: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.spec = spec
        self.batch_size = batch_size
        self.device = select_device(device)
        self.revision = revision if revision is not None else spec.revision
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.hf_name,
            revision=self.revision,
            cache_dir=cache_dir,
        )
        self.model = AutoModel.from_pretrained(
            spec.hf_name,
            revision=self.revision,
            cache_dir=cache_dir,
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def encode_texts(
        self,
        raw_texts: Sequence[str],
        prefix: str = "",
        show_progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode texts into unit-norm float32 embeddings and pre-truncation token counts."""
        token_lengths = count_tokens_pre_truncation(self.tokenizer, raw_texts)
        n_texts = len(raw_texts)
        if n_texts == 0:
            return np.empty((0, self.spec.embedding_dim), dtype=np.float32), token_lengths

        formatted = [f"{prefix}{text}" for text in raw_texts] if prefix else list(raw_texts)
        # Deterministic length-sorted batching cuts padding overhead while restoring exact input order.
        sort_order = sorted(range(n_texts), key=lambda idx: (len(formatted[idx]), idx))
        sorted_texts = [formatted[idx] for idx in sort_order]

        embeddings = np.empty((n_texts, self.spec.embedding_dim), dtype=np.float32)

        iterator = range(0, n_texts, self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Encoding ({self.spec.name})")

        for start in iterator:
            end = min(start + self.batch_size, n_texts)
            batch = sorted_texts[start:end]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.spec.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.model(**encoded)
            pooled = pool_hidden_states(outputs.last_hidden_state, encoded["attention_mask"], self.spec.pooling)
            pooled_np = pooled.detach().cpu().numpy().astype(np.float32, copy=False)
            normed = l2_normalize(pooled_np)
            if normed.shape[1] != self.spec.embedding_dim:
                raise ValueError(
                    f"Unexpected embedding dimension {normed.shape[1]}; expected {self.spec.embedding_dim}"
                )
            batch_orig_indices = sort_order[start:end]
            embeddings[batch_orig_indices] = normed

        return embeddings, token_lengths

    def encode_queries(
        self,
        raw_queries: Sequence[str],
        symmetry: str,
        show_progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode queries using task-specific prefix from EncoderSpec."""
        prefix = self.spec.query_prefix(symmetry)
        return self.encode_texts(raw_queries, prefix=prefix, show_progress=show_progress)

    def encode_documents(
        self,
        raw_documents: Sequence[str],
        symmetry: str,
        show_progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode documents using task-specific prefix from EncoderSpec."""
        prefix = self.spec.document_prefix(symmetry)
        return self.encode_texts(raw_documents, prefix=prefix, show_progress=show_progress)
