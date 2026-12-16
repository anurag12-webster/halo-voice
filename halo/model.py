"""Halo 1.1B — Unified Audio-Language & Built-In 8-Way Turn-Detection Model (Inference Only).

Architecture (~1.11B total parameters):
  - Language backbone: Vision-free Qwen3_5ForCausalLM (752.4M, 24 hybrid layers)
  - Audio encoder:     FastConformer encoder (357.8M, 128-bin mel, ~12.5-13 tok/s)
  - Audio projector:   LayerNorm -> Linear(768, 2048) -> SiLU -> Linear(2048, 1024) (3.67M)
  - Built-in ATD head: 0.82M 8-way 320 ms semantic VAD / turn-taking / barge-in head
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

AUDIO_PAD_TOKEN_ID = 248076

ATD_TURN_NAMES: tuple[str, ...] = (
    "<|background_user_silent|>",
    "<|background_user_speak|>",
    "<|background_third_party|>",
    "<|user_turn_taken|>",
    "<|user_backchannel|>",
    "<|user_turn_end_eager|>",
    "<|user_turn_resumed|>",
    "<|user_turn_end|>",
)


class AudioProjector(nn.Module):
    """Projects FastConformer encoder frames into the language backbone embedding space."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 2048, out_dim: int = 1024):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(self.norm(x))))


class UnifiedATDHead(nn.Module):
    """Built-in 0.82M 8-way streaming VAD, turn-end, and barge-in detector on the shared audio encoder."""

    def __init__(self, d_model: int = 768, num_classes: int = 8):
        super().__init__()
        self.playing_emb = nn.Embedding(2, d_model)
        self.gru = nn.GRU(d_model, 256, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        enc_h: torch.Tensor,
        playing_tok: torch.Tensor,
        h_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = enc_h + self.playing_emb(playing_tok.clamp(0, 1))
        out, new_h = self.gru(x.float(), h_state)
        return self.head(out), new_h


class HaloModel(nn.Module):
    """Single unified Halo 1.1B full-duplex audio-language and turn-detection model."""

    def __init__(
        self,
        qwen_lm: nn.Module,
        audio_encoder: nn.Module,
        projector: Optional[AudioProjector] = None,
        atd_head: Optional[UnifiedATDHead] = None,
        audio_pad_token_id: int = AUDIO_PAD_TOKEN_ID,
    ):
        super().__init__()
        self.qwen = qwen_lm
        self.audio_encoder = audio_encoder
        d_enc = getattr(audio_encoder.config, "hidden_size", 768)
        self.projector = projector or AudioProjector(
            in_dim=d_enc,
            hidden_dim=2048,
            out_dim=qwen_lm.config.hidden_size,
        )
        self.atd_head = atd_head or UnifiedATDHead(d_model=d_enc, num_classes=len(ATD_TURN_NAMES))
        self.audio_pad_token_id = audio_pad_token_id

    def encode_audio_features(
        self,
        input_features: torch.Tensor,
        feature_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.audio_encoder(
            input_features=input_features,
            attention_mask=feature_attention_mask,
        ).last_hidden_state

    def encode_audio(
        self,
        input_features: torch.Tensor,
        feature_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.projector(self.encode_audio_features(input_features, feature_attention_mask))

    def predict_turn_state(
        self,
        enc_h: torch.Tensor,
        playing: bool = False,
        h_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pl = torch.full((enc_h.shape[0], enc_h.shape[1]), int(playing), dtype=torch.long, device=enc_h.device)
        return self.atd_head(enc_h, pl, h_state=h_state)

    def inject_audio_embeds(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        audio_embeds: torch.Tensor,
        audio_lens: Optional[list[int]] = None,
    ) -> torch.Tensor:
        out = inputs_embeds.clone()
        batch_size = input_ids.shape[0]
        for i in range(batch_size):
            pos = (input_ids[i] == self.audio_pad_token_id).nonzero(as_tuple=False).squeeze(-1)
            if pos.numel() == 0:
                continue
            lim = audio_lens[i] if audio_lens is not None else audio_embeds.shape[1]
            n = min(pos.numel(), lim, audio_embeds.shape[1])
            out[i, pos[:n]] = audio_embeds[i, :n].to(out.dtype)
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        input_features: Optional[torch.Tensor] = None,
        feature_attention_mask: Optional[torch.Tensor] = None,
        audio_lens: Optional[list[int]] = None,
        **lm_kwargs,
    ):
        inputs_embeds = self.qwen.get_input_embeddings()(input_ids)
        if input_features is not None:
            audio_embeds = self.encode_audio(input_features, feature_attention_mask)
            inputs_embeds = self.inject_audio_embeds(
                input_ids, inputs_embeds, audio_embeds, audio_lens=audio_lens
            )
        return self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **lm_kwargs,
        )
