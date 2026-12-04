"""Pinned CPU embeddings, loaded lazily so BM25 needs no optional dependency."""

from functools import lru_cache
from pathlib import Path

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
MODEL_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
MODEL_VERSION = f"{MODEL_NAME} ({MODEL_REPO}@{MODEL_REVISION}, FastEmbed 0.9.1)"
MODEL_FILES = ["*.json", "model_optimized.onnx", "vocab.txt"]


class EmbeddingUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=2)
def load_model(local_files_only):
    try:
        from fastembed import TextEmbedding
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            path = snapshot_download(MODEL_REPO, revision=MODEL_REVISION,
                                     allow_patterns=MODEL_FILES, local_files_only=True)
            if not (Path(path) / "model_optimized.onnx").is_file():
                raise LocalEntryNotFoundError("The cached snapshot has no ONNX model")
        except LocalEntryNotFoundError:
            if local_files_only:
                raise
            path = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, allow_patterns=MODEL_FILES)
        return TextEmbedding(MODEL_NAME, specific_model_path=path, providers=["CPUExecutionProvider"],
                             threads=2)
    except Exception as exc:
        raise EmbeddingUnavailable(f"Cannot load {MODEL_NAME}: {type(exc).__name__}") from exc


class LocalEmbedder:
    def __init__(self, *, local_files_only=False):
        self.local_files_only = local_files_only

    def embed(self, texts):
        model = load_model(self.local_files_only)
        return [vector.tolist() for vector in model.embed(texts, batch_size=32)]
