"""Configuration and structured return types for Halo Voice."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Mode = Literal["normal", "fast_think"]

DEFAULT_REPO_ID = "edwixx/halo-1.1b"
EOS_TOKEN_IDS = (248046, 248044)


@dataclass
class Config:
    """Inference settings for the Halo Voice engine."""

    repo_id: str = DEFAULT_REPO_ID
    model_dir: str | Path | None = None
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    dtype: str = "auto"   # "auto" | "bfloat16" | "float16" | "float32"
    mode: Mode = "normal"  # "normal" (instant) | "fast_think" (concise burst thinking)
    use_mtp: bool = True
    mtp_steps: int = 2
    kv_cache: Literal["static", "dynamic"] = "static"
    compile_model: bool = False
    warmup: bool = True
    max_new_tokens: int = 128
    temperature: float = 0.55
    top_p: float = 0.90
    repetition_penalty: float = 1.08


@dataclass
class TurnResult:
    """Output of the built-in 0.82M 8-way 320 ms turn-taking & VAD head."""

    token: str
    label: str
    confidence: float
    is_speech: bool
    is_turn_end: bool
    is_barge_in: bool
    latency_ms: float
    probs: dict[str, float] = field(default_factory=dict)


@dataclass
class Result:
    """Structured inference output."""

    output: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return str(self.output.get("text", ""))

    @property
    def heard(self) -> str:
        return str(self.output.get("heard", ""))

    @property
    def thought(self) -> str:
        return str(self.output.get("thought", ""))
