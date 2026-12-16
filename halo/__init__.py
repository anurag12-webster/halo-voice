"""Halo Voice — Compact 1.1B full-duplex voice model with built-in 8-way turn detection."""
from __future__ import annotations

from halo.config import Config, Mode, Result, TurnResult
from halo.engine import Halo, HaloEngine
from halo.model import ATD_TURN_NAMES, AUDIO_PAD_TOKEN_ID, AudioProjector, HaloModel, UnifiedATDHead

__all__ = [
    "Halo",
    "HaloEngine",
    "HaloModel",
    "AudioProjector",
    "UnifiedATDHead",
    "Config",
    "Mode",
    "Result",
    "TurnResult",
    "ATD_TURN_NAMES",
    "AUDIO_PAD_TOKEN_ID",
]

__version__ = "0.1.0"
