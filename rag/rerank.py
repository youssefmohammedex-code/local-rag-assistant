"""Cross-encoder re-ranking: score each (question, passage) pair with a small model that reads
both together, instead of comparing two separately computed embeddings.

Runs on CPU with onnxruntime and tokenizers (both already installed with Chroma). The model is
downloaded once from Hugging Face into its usual cache, then used offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RerankModel:
    repo: str
    onnx_file: str


RERANKERS = {
    # 22M parameters, trained on MS MARCO web search. ~91 MB.
    "minilm": RerankModel("Xenova/ms-marco-MiniLM-L-6-v2", "onnx/model.onnx"),
    # 278M parameters, int8 quantized. ~280 MB.
    "bge": RerankModel("Xenova/bge-reranker-base", "onnx/model_quantized.onnx"),
}
MAX_TOKENS = 512
BATCH = 8


class RerankUnavailable(RuntimeError):
    """The model couldn't be downloaded or loaded; search then keeps its own ranking."""


def _download(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except Exception:  # not cached yet: fetch it once
        return hf_hub_download(repo, filename)


class CrossEncoder:
    def __init__(self, name: str):
        if name not in RERANKERS:
            raise ValueError(f"reranker must be one of {sorted(RERANKERS)}")
        self.name = name
        # onnxruntime.InferenceSession and tokenizers.Tokenizer, imported on first use
        self._session: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model = RERANKERS[self.name]
        self._tokenizer = Tokenizer.from_file(_download(model.repo, "tokenizer.json"))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._session = ort.InferenceSession(_download(model.repo, model.onnx_file),
                                             providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the query (a logit: higher is more relevant)."""
        if not texts:
            return []
        if self._session is None:
            try:
                self._load()
            except Exception as exc:  # no network, missing package, corrupt download, ...
                raise RerankUnavailable(f"couldn't load {RERANKERS[self.name].repo} ({exc})") from exc
        scores: list[float] = []
        for i in range(0, len(texts), BATCH):
            encoded = self._tokenizer.encode_batch([(query, t) for t in texts[i : i + BATCH]])
            feed = {"input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64)}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in encoded], dtype=np.int64)
            scores.extend(float(x) for x in self._session.run(None, feed)[0][:, 0])
        return scores
