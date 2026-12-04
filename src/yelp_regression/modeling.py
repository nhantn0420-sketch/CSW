"""Model / tokenizer construction and tokenisation helpers.

Two regression heads are supported (``training.head``):

* ``native`` (main experiments E03-E08): ``AutoModelForSequenceClassification`` with
  ``num_labels=1`` / ``problem_type="regression"``. These heads are *not* identical across
  architectures (BERT: pooler + dropout + linear; RoBERTa: dense + tanh + dropout + linear on
  <s>; DistilBERT: pre_classifier + ReLU + dropout + linear).
* ``linear`` (follow-up E09-E11): the same head for every encoder - first-token hidden state
  ([CLS] / <s>) -> Dropout -> ``Linear(hidden_size, 1)``; no pooler, no hidden dense layer.

Logits ``[B, 1]`` are converted to predictions ``[B]`` with ``squeeze(-1)`` only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

REGRESSION_META_FILE = "regression_meta.json"
LINEAR_HEAD_CONFIG = "regression_head.json"
LINEAR_HEAD_WEIGHTS = "regression_head.safetensors"
HEADS = ("native", "linear")


def load_tokenizer(model_id: str, revision: str | None = None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, revision=revision)


class LinearHeadRegressor(nn.Module):
    """Transformer encoder + uniform linear regression head on the first token.

    ``forward`` returns a ``SequenceClassifierOutput`` with ``logits`` of shape ``[B, 1]`` so it is a
    drop-in replacement for the native models in the Trainer, evaluation and inference code.
    """

    regression_head = "linear"
    pooling = "first_token"

    def __init__(self, encoder, dropout: float = 0.1):
        super().__init__()
        import inspect

        self.encoder = encoder
        self.config = encoder.config  # used by Trainer / provenance helpers
        self.dropout_p = float(dropout)
        self.dropout = nn.Dropout(self.dropout_p)
        self.regressor = nn.Linear(encoder.config.hidden_size, 1)
        self._accepts_token_type_ids = "token_type_ids" in inspect.signature(encoder.forward).parameters

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None, **kwargs):
        from transformers.modeling_outputs import SequenceClassifierOutput

        enc_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and self._accepts_token_type_ids:
            enc_kwargs["token_type_ids"] = token_type_ids
        hidden = self.encoder(**enc_kwargs).last_hidden_state  # [B, T, H]
        logits = self.regressor(self.dropout(hidden[:, 0]))  # [B, 1]
        return SequenceClassifierOutput(logits=logits)

    # ---- persistence: encoder via save_pretrained (+ key conversion on load), head separately
    def save_pretrained(self, out_dir: str | Path) -> None:
        from safetensors.torch import save_file

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out_dir)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.regressor.state_dict().items()},
                  str(out_dir / LINEAR_HEAD_WEIGHTS), metadata={"format": "pt"})
        (out_dir / LINEAR_HEAD_CONFIG).write_text(json.dumps({
            "head": "linear", "pooling": self.pooling, "dropout": self.dropout_p,
            "hidden_size": int(self.config.hidden_size), "out_features": 1,
        }, indent=2), encoding="utf-8")

    @classmethod
    def from_saved(cls, model_dir: str | Path) -> "LinearHeadRegressor":
        from safetensors.torch import load_file
        from transformers import AutoModel

        model_dir = Path(model_dir)
        meta = json.loads((model_dir / LINEAR_HEAD_CONFIG).read_text(encoding="utf-8"))
        # no pooler (as in training): otherwise transformers creates an unused, randomly initialised one
        model = cls(AutoModel.from_pretrained(model_dir, **_encoder_kwargs(str(model_dir), None)),
                    dropout=meta["dropout"])
        model.regressor.load_state_dict(load_file(str(model_dir / LINEAR_HEAD_WEIGHTS)), strict=True)
        return model


def _encoder_kwargs(model_id: str, revision: str | None) -> dict[str, Any]:
    """Drop BERT/RoBERTa's pooler (unused by the first-token linear head)."""
    from transformers import AutoConfig

    model_type = AutoConfig.from_pretrained(model_id, revision=revision).model_type
    return {"add_pooling_layer": False} if model_type in ("bert", "roberta") else {}


def build_linear_head_model(model_id: str, revision: str | None = None, dropout: float = 0.1) -> LinearHeadRegressor:
    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(model_id, revision=revision, **_encoder_kwargs(model_id, revision))
    return LinearHeadRegressor(encoder, dropout=dropout)


def build_model(model_id: str, revision: str | None = None, head: str = "native", dropout: float = 0.1):
    if head == "linear":
        return build_linear_head_model(model_id, revision, dropout)
    if head != "native":
        raise ValueError(f"Unknown head {head!r}; expected one of {HEADS}")
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=1, problem_type="regression"
    )
    check_regression_head(model)
    return model


def is_linear_head_dir(model_dir: str | Path) -> bool:
    return (Path(model_dir) / LINEAR_HEAD_CONFIG).is_file()


def load_saved_model(model_dir: str | Path):
    """Load a saved best_model directory of either head type."""
    if is_linear_head_dir(model_dir):
        return LinearHeadRegressor.from_saved(model_dir)
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    check_regression_head(model)
    return model


def check_regression_head(model) -> None:
    if getattr(model, "regression_head", None) == "linear":
        if model.regressor.out_features != 1:
            raise ValueError("Linear regression head must have exactly one output")
        return
    cfg = model.config
    if cfg.num_labels != 1 or getattr(cfg, "problem_type", None) != "regression":
        raise ValueError(f"Model is not a scalar regression model (num_labels={cfg.num_labels}, "
                         f"problem_type={getattr(cfg, 'problem_type', None)})")


def regression_output(logits: torch.Tensor) -> torch.Tensor:
    """``[B, 1]`` -> ``[B]``. Only the last dim is squeezed so that B=1 stays 1-D."""
    if logits.ndim != 2 or logits.shape[-1] != 1:
        raise ValueError(f"Expected logits of shape [B, 1], got {tuple(logits.shape)}")
    return logits.squeeze(-1)


def count_parameters(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def resolved_revision(model, model_id: str | None = None) -> str | None:
    """Commit hash of the Hub snapshot the weights came from (None for local paths)."""
    commit = getattr(model.config, "_commit_hash", None)
    if commit or not model_id:
        return commit
    from pathlib import Path

    if Path(model_id).exists():
        return None
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_id, "config.json")
        if isinstance(cached, str):
            return Path(cached).parent.name  # .../snapshots/<commit>/config.json
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    return None


def tokenize_frame(df: pd.DataFrame, tokenizer, max_length: int, with_labels: bool = True):
    """Return a ``datasets.Dataset`` with model inputs (unpadded) and float32 ``labels``."""
    from datasets import Dataset

    enc = tokenizer(df["text"].tolist(), truncation=True, max_length=max_length, padding=False)
    columns: dict[str, Any] = {k: enc[k] for k in tokenizer.model_input_names if k in enc}
    if with_labels:
        columns["labels"] = df["rating"].to_numpy(dtype=np.float32).tolist()
    ds = Dataset.from_dict(columns)
    if with_labels:
        from datasets import Value

        ds = ds.cast_column("labels", Value("float32"))
    return ds


def resolve_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("training.device=cuda requested but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def native_bf16_supported(device: torch.device | None = None) -> bool:
    """True only for GPUs with hardware bf16 (compute capability >= 8.0: Ampere/Ada/Hopper, e.g. A100, L4).

    ``torch.cuda.is_bf16_supported()`` defaults to ``including_emulation=True`` and returns True on a T4
    (sm_75), where bf16 is emulated and slow - so it must not drive the automatic precision choice.
    """
    if not torch.cuda.is_available():
        return False
    idx = device.index if device is not None and device.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_properties(idx).major >= 8


def resolve_precision(preference: str, device: torch.device) -> str:
    """auto -> bf16 on GPUs with native bf16, else fp16 (e.g. T4); fp32 on CPU. Never both."""
    if device.type != "cuda":
        if preference in ("bf16", "fp16"):
            raise ValueError(f"precision={preference} requires CUDA; use fp32 or auto on CPU")
        return "fp32"
    if preference == "auto":
        return "bf16" if native_bf16_supported(device) else "fp16"
    if preference == "bf16" and not native_bf16_supported(device):
        raise ValueError("bf16 requested but this GPU has no native bf16 support (e.g. T4); use fp16 or auto")
    return preference
