from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class SentimentPrediction:
    label: str
    confidence: float
    model_id: str


def select_device(torch_module: Any) -> str:
    """Choose MPS on Apple Silicon when supported and allowed, otherwise CPU."""
    override = os.getenv("INFERENCE_DEVICE", "auto").strip().lower()
    if override == "cpu":
        return "cpu"
    if override == "mps":
        if getattr(torch_module.backends, "mps", None) and torch_module.backends.mps.is_available():
            return "mps"
        return "cpu"
    if getattr(torch_module.backends, "mps", None) and torch_module.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_max_length(tokenizer: Any, config: Any, fallback: int = 512) -> int:
    """Resolve a safe truncation length from tokenizer and model config."""
    candidates: list[int] = []

    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and 0 < tok_max < 100_000:
        candidates.append(tok_max)

    max_pos = getattr(config, "max_position_embeddings", None)
    model_type = str(getattr(config, "model_type", "")).lower()
    if isinstance(max_pos, int) and max_pos > 0:
        # RoBERTa/XLM-R reserve 2 padding positions inside max_position_embeddings (514 -> 512).
        offset = 2 if model_type in {"roberta", "xlm-roberta", "camembert"} else 0
        if max_pos - offset > 0:
            candidates.append(max_pos - offset)

    return min(candidates) if candidates else fallback


def build_label_map(config: Any) -> dict[int, str]:
    """Build normalized index -> label mapping directly from model config."""
    raw = getattr(config, "id2label", None) or {}
    if not raw:
        raise ValueError("Model config does not define id2label mapping.")
    return {int(idx): str(label).strip().lower() for idx, label in raw.items()}


class SentimentAnalyzer:
    """Lazy-loading cached batch sentiment analyzer with MPS/CPU auto-selection."""

    def __init__(self, model_id: str, device: str | None = None) -> None:
        self.model_id = model_id
        self._requested_device = device
        self._lock = threading.Lock()
        self._torch: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._id2label: dict[int, str] = {}
        self._max_length: int = 512

    @property
    def device_name(self) -> str:
        return self._device

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_id, local_files_only=True
                )
            except OSError:
                tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                model = AutoModelForSequenceClassification.from_pretrained(self.model_id)

            device = self._requested_device or select_device(torch)
            model.to(torch.device(device))
            model.eval()

            self._torch = torch
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            self._id2label = build_label_map(model.config)
            self._max_length = resolve_max_length(tokenizer, model.config)

    def _infer_chunk(self, chunk_texts: list[str]) -> list[SentimentPrediction]:
        torch = self._torch
        assert self._tokenizer is not None and self._model is not None

        encoded = self._tokenizer(
            chunk_texts,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        if self._device != "cpu":
            encoded = {key: tensor.to(self._device) for key, tensor in encoded.items()}

        with torch.inference_mode():
            logits = self._model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)
            confidences, indices = torch.max(probs, dim=-1)

        predictions: list[SentimentPrediction] = []
        for idx_val, conf_val in zip(indices.tolist(), confidences.tolist()):
            label = self._id2label.get(int(idx_val))
            if label is None:
                raise ValueError(f"Unknown label index from model output: {idx_val}")
            predictions.append(
                SentimentPrediction(
                    label=label,
                    confidence=round(float(conf_val), 6),
                    model_id=self.model_id,
                )
            )
        return predictions

    def predict_batch(
        self,
        texts: Sequence[str],
        internal_batch_size: int | None = None,
    ) -> list[SentimentPrediction]:
        if not texts:
            return []
        self._ensure_loaded()

        text_list = list(texts)
        if len(text_list) == 1:
            return self._infer_chunk(text_list)

        # Length-sort to minimize padding overhead, then restore original order.
        order = sorted(range(len(text_list)), key=lambda i: len(text_list[i]))
        step = max(1, internal_batch_size or len(text_list))
        restored: list[SentimentPrediction | None] = [None] * len(text_list)

        for start in range(0, len(order), step):
            batch_indices = order[start : start + step]
            batch_texts = [text_list[i] for i in batch_indices]
            preds = self._infer_chunk(batch_texts)
            for orig_idx, pred in zip(batch_indices, preds):
                restored[orig_idx] = pred

        return [p for p in restored if p is not None]
