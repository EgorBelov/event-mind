"""Локальные модели в формате ONNX. Не меняют кодировщик сервиса."""
from __future__ import annotations

import hashlib
from importlib import import_module
from pathlib import Path
from typing import ClassVar

from eval.real.encoders import ENCODERS, EncoderSpec

REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
FILES = {
    "model.onnx": "10f7a088420252b26caf819236ca2c9d2987afd0fc06fec7553b542a5655a05a",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}
SPEC = EncoderSpec(f"minilm-onnx-{REVISION}", ENCODERS["minilm"].model)


E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_SPEC = EncoderSpec(
    f"e5-small-onnx-{E5_REVISION}", "intfloat/multilingual-e5-small", "query: ", "passage: ",
)


class _MeanPooling:
    files: ClassVar[dict[str, str]]
    max_length: int

    def __init__(self, model: Path) -> None:
        for name, digest in self.files.items():
            with (model / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Файл {name} отличается от эталонной версии")
        # Две зависимости нужны только при вычислении векторов для этого эксперимента.
        runtime = import_module("onnxruntime")
        self.tokenizer = import_module("tokenizers").Tokenizer.from_file(
            str(model / "tokenizer.json")
        )
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = runtime.SessionOptions()
        options.intra_op_num_threads = 2
        self.engine = runtime.InferenceSession(
            str(model / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    async def encode(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        batch = self.tokenizer.encode_batch(texts)
        mask = np.array([t.attention_mask for t in batch], dtype=np.int64)
        inputs = {
            "input_ids": np.array([t.ids for t in batch], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([t.type_ids for t in batch], dtype=np.int64),
        }
        hidden = self.engine.run(["last_hidden_state"], inputs)[0]
        vectors = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
            raise ValueError("Некорректный результат кодировщика")
        return [list(map(float, row)) for row in vectors]


class MiniLM(_MeanPooling):
    files = FILES
    max_length = 128


class E5Small(_MeanPooling):
    files: ClassVar[dict[str, str]] = {
        "model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
        "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    }
    max_length = 512
