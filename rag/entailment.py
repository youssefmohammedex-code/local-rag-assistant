"""Meaning check for cited sentences: does the passage say the opposite?

The word check (rag.citations) can't see meaning: "Lt(x) means greater than x" uses only words its
passage contains, and so does "h2 is now strictly required" for a passage saying it is optional. A
small natural-language-inference model reads the passage and the sentence together and says whether
the passage entails it, contradicts it or neither.

Only the passage line the sentence copies is given to the model: its 1-3 consecutive lines or
sentences with the highest word overlap (rag.citations.best_span). Given a whole changelog passage,
the model called a bullet copied word for word ("Increase the allowable HTTP header size to 100kB.")
a contradiction of its own list. And only a confident contradiction flags a sentence: paraphrases
and short imperative bullets often get "neutral", which says little. See docs/EVALUATION.md.

Runs on CPU with onnxruntime and tokenizers, like the re-ranker. The model (~87 MB) is downloaded
once from Hugging Face into its usual cache, then used offline.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rag.rerank import _download

REPO = "cross-encoder/nli-deberta-v3-xsmall"  # 22M-parameter DeBERTa-v3 trained on SNLI and MultiNLI
ONNX_FILE = "onnx/model_quint8_avx2.onnx"  # int8-quantized, ~87 MB
CONTRADICTION = 0.7  # chosen on the dev documents; 0.5-0.9 gave nearly the same results
MAX_TOKENS = 512
BATCH = 16


class EntailmentUnavailable(RuntimeError):
    """The model couldn't be downloaded or loaded; citations then get the word check only."""


class Entailment:
    def __init__(self) -> None:
        # onnxruntime.InferenceSession and tokenizers.Tokenizer, imported on first use
        self._session: Any = None
        self._tokenizer: Any = None
        self._cache: dict[tuple[str, str], tuple[float, float]] = {}  # (contradiction, entailment)

    def _load(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(_download(REPO, "tokenizer.json"))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._session = ort.InferenceSession(_download(REPO, ONNX_FILE), providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

    def contradiction(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Probability that each (passage text, sentence) pair is a contradiction."""
        return [p[0] for p in self._read(pairs)]

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Probability that each passage text says what its sentence says."""
        return [p[1] for p in self._read(pairs)]

    def _read(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        todo = list(dict.fromkeys(p for p in pairs if p not in self._cache))
        if todo:
            if self._session is None:
                try:
                    self._load()
                except Exception as exc:  # no network, missing package, corrupt download, ...
                    raise EntailmentUnavailable(f"couldn't load {REPO} ({exc})") from exc
            for i in range(0, len(todo), BATCH):
                batch = todo[i : i + BATCH]
                encoded = self._tokenizer.encode_batch(batch)
                feed = {"input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                        "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64)}
                if "token_type_ids" in self._inputs:
                    feed["token_type_ids"] = np.array([e.type_ids for e in encoded], dtype=np.int64)
                logits = self._session.run(None, feed)[0]
                probs = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                for pair, p in zip(batch, probs):  # labels: contradiction, entailment, neutral
                    self._cache[pair] = (float(p[0]), float(p[1]))
        return [self._cache[p] for p in pairs]
