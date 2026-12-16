"""Nano-vLLM–inspired optimized inference engine for Halo Voice 1.1B.

Features:
  - Hybrid KV + recurrent state decoding with explicit cache reuse (zero full-prefix recompute)
  - Optional Multi-Token Prediction (MTP) speculative lookahead verification
  - Optional torch.compile(mode="reduce-overhead") graph capture and startup warmup
  - Dual-speed thinking: `normal` (instant zero-think) and `fast_think` (concise burst thinking)
  - Built-in 0.82M 8-way 320 ms semantic VAD / turn-end / barge-in detection
  - Clause-level streaming for low time-to-first-audio with any TTS speaker
"""
from __future__ import annotations

import json
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterator, Union

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    CohereAsrV2ForConditionalGeneration,
)

from halo.config import (
    DEFAULT_REPO_ID,
    EOS_TOKEN_IDS,
    Config,
    Mode,
    Result,
    TurnResult,
)
from halo.model import ATD_TURN_NAMES, AUDIO_PAD_TOKEN_ID, HaloModel

AudioInput = Union[str, Path, np.ndarray]

ASR_PROMPT = "Transcribe the spoken audio accurately."

MODE_PROMPTS: dict[Mode, tuple[str, bool]] = {
    "normal": (
        "You are Halo, a clear, smart, natural real-time voice assistant. "
        "Answer the user directly and concisely in 1 to 3 short spoken sentences. "
        "Never use markdown, lists, emojis, or bracket tags.",
        False,
    ),
    "fast_think": (
        "You are Halo, a sharp, fast reasoning voice assistant. "
        "Briefly reason inside <think> (under 25 words), then give a clear, accurate spoken answer "
        "in 1 to 3 short sentences. Never use markdown, emojis, or bracket tags.",
        True,
    ),
}

_SPEECH_TOKENS = frozenset(
    ("<|background_user_speak|>", "<|user_turn_taken|>", "<|user_turn_resumed|>")
)
_TURN_END_TOKENS = frozenset(("<|user_turn_end|>", "<|user_turn_end_eager|>"))
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _resolve_device_and_dtype(device: str, dtype: str) -> tuple[str, torch.dtype]:
    if device == "auto":
        if torch.cuda.is_available():
            resolved_device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    else:
        resolved_device = device

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype == "auto":
        if resolved_device == "cuda":
            resolved_dtype = torch.bfloat16
        elif resolved_device == "mps":
            resolved_dtype = torch.float16
        else:
            resolved_dtype = torch.float32
    else:
        resolved_dtype = dtype_map.get(dtype.lower(), torch.float32)

    return resolved_device, resolved_dtype


def _load_audio_16k(audio: AudioInput, sample_rate: int = 16000) -> np.ndarray:
    if isinstance(audio, (str, Path)):
        wav, sr = sf.read(str(audio), dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        sample_rate = int(sr)
    else:
        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)

    if sample_rate != 16000 and wav.size > 0:
        target_len = max(1, int(round(wav.size * 16000.0 / float(sample_rate))))
        x_old = np.linspace(0.0, 1.0, num=wav.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        wav = np.interp(x_new, x_old, wav).astype(np.float32)

    return wav


def _preprocess_voice_turn(wav: np.ndarray) -> np.ndarray:
    """Remove DC bias, trim leading/trailing silence, and normalize RMS."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return wav
    wav = wav - float(np.mean(wav))
    win = 320
    if wav.size > win * 4:
        n_frames = wav.size // win
        frame_rms = np.sqrt(
            np.mean(wav[: n_frames * win].reshape(n_frames, win) ** 2, axis=1) + 1e-12
        )
        thresh = max(0.008, float(frame_rms.max()) * 0.12)
        active = np.where(frame_rms > thresh)[0]
        if active.size > 0:
            start = max(0, (int(active[0]) - 10) * win)
            end = min(wav.size, (int(active[-1]) + 12) * win)
            wav = wav[start:end]
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms > 0.003:
        wav = np.clip(wav * min(10.0, 0.085 / rms), -0.98, 0.98)
    return wav


def _sample_next_token(
    logits: torch.Tensor,
    generated: list[int],
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> int:
    """Fast token sampler with repetition penalty and nucleus (top-p) filtering."""
    scores = logits.float()
    if repetition_penalty != 1.0 and generated:
        seen = torch.tensor(list(set(generated)), device=scores.device, dtype=torch.long)
        seen_scores = scores.index_select(0, seen)
        seen_scores = torch.where(
            seen_scores < 0,
            seen_scores * repetition_penalty,
            seen_scores / repetition_penalty,
        )
        scores.index_copy_(0, seen, seen_scores)

    if temperature <= 0.0:
        return int(torch.argmax(scores).item())

    probs = torch.softmax(scores / max(temperature, 1e-5), dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs - sorted_probs > top_p
        sorted_probs[remove_mask] = 0.0
        sorted_probs /= sorted_probs.sum().clamp_min(1e-8)
        next_rel = int(torch.multinomial(sorted_probs, num_samples=1).item())
        return int(sorted_idx[next_rel].item())

    return int(torch.multinomial(probs, num_samples=1).item())


class _DecodeRunner:
    """Lightweight nano-vLLM–style step runner with KV/state caching and optional MTP lookahead."""

    def __init__(
        self,
        lm: torch.nn.Module,
        device: str,
        dtype: torch.dtype,
        use_mtp: bool = True,
        mtp_steps: int = 2,
    ):
        self.lm = lm
        self.device = device
        self.dtype = dtype
        self.use_mtp = use_mtp
        self.mtp_steps = max(1, int(mtp_steps))
        self._mtp_module = self._detect_mtp_module(lm)
        self.mtp_available = self._mtp_module is not None

    @staticmethod
    def _detect_mtp_module(lm: torch.nn.Module):
        for attr in ("mtp", "mtp_head", "mtp_layers"):
            mod = getattr(lm, attr, None)
            if mod is not None:
                return mod
            inner = getattr(lm, "model", None)
            if inner is not None and getattr(inner, attr, None) is not None:
                return getattr(inner, attr)
        return None

    def _autocast(self):
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=self.dtype)
        return nullcontext()

    def _speculate_mtp_token(self, hidden_state: torch.Tensor, next_token_id: int) -> int | None:
        """Attempt 1-step MTP lookahead if the backbone exposes an MTP head."""
        if not (self.use_mtp and self.mtp_available and self._mtp_module is not None):
            return None
        try:
            tok_tensor = torch.tensor([[next_token_id]], device=self.device, dtype=torch.long)
            tok_emb = self.lm.get_input_embeddings()(tok_tensor)
            mtp_out = self._mtp_module(hidden_state[:, -1:, :], tok_emb)
            logits = mtp_out[0] if isinstance(mtp_out, tuple) else mtp_out
            if logits.shape[-1] != self.lm.config.vocab_size:
                logits = self.lm.lm_head(logits)
            return int(torch.argmax(logits[0, -1, :]).item())
        except Exception:
            self.mtp_available = False
            return None

    @torch.inference_mode()
    def stream_tokens(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.55,
        top_p: float = 0.90,
        repetition_penalty: float = 1.08,
        eos_token_ids: tuple[int, ...] = EOS_TOKEN_IDS,
    ) -> Iterator[tuple[int, dict[str, int]]]:
        """Prefill once, then stream tokens step-by-step reusing hybrid KV/recurrent cache."""
        eos_set = set(eos_token_ids)
        generated: list[int] = []
        stats = {"mtp_proposed": 0, "mtp_accepted": 0}
        need_hidden = bool(self.use_mtp and self.mtp_available and temperature <= 0.0)

        with self._autocast():
            prefill_kwargs = {"use_cache": True, "output_hidden_states": need_hidden}
            if inputs_embeds is not None:
                out = self.lm(inputs_embeds=inputs_embeds, **prefill_kwargs)
            else:
                out = self.lm(input_ids=input_ids, **prefill_kwargs)

            past = out.past_key_values
            next_tok = _sample_next_token(
                out.logits[0, -1, :], generated, temperature, top_p, repetition_penalty
            )
            last_hidden = out.hidden_states[-1] if (need_hidden and out.hidden_states) else None

            while len(generated) < max_new_tokens:
                if next_tok in eos_set:
                    break
                generated.append(next_tok)
                yield next_tok, stats

                if len(generated) >= max_new_tokens:
                    break

                # Optional greedy MTP 1-token speculative verify when MTP module is present
                draft_tok = None
                if need_hidden and last_hidden is not None:
                    draft_tok = self._speculate_mtp_token(last_hidden, next_tok)

                if draft_tok is not None and draft_tok not in eos_set:
                    stats["mtp_proposed"] += 1
                    pair = torch.tensor([[next_tok, draft_tok]], device=self.device, dtype=torch.long)
                    step_out = self.lm(
                        input_ids=pair,
                        past_key_values=past,
                        use_cache=True,
                        output_hidden_states=need_hidden,
                    )
                    past = step_out.past_key_values
                    verified_tok = _sample_next_token(
                        step_out.logits[0, 0, :], generated, temperature, top_p, repetition_penalty
                    )
                    if verified_tok == draft_tok:
                        stats["mtp_accepted"] += 1
                        generated.append(draft_tok)
                        yield draft_tok, stats
                        next_tok = _sample_next_token(
                            step_out.logits[0, 1, :], generated, temperature, top_p, repetition_penalty
                        )
                        last_hidden = (
                            step_out.hidden_states[-1][:, -1:, :]
                            if (need_hidden and step_out.hidden_states)
                            else None
                        )
                        continue
                    # Speculation missed: emit verified token and continue cleanly
                    next_tok = verified_tok
                    last_hidden = None
                    continue

                step_in = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
                step_out = self.lm(
                    input_ids=step_in,
                    past_key_values=past,
                    use_cache=True,
                    output_hidden_states=need_hidden,
                )
                past = step_out.past_key_values
                next_tok = _sample_next_token(
                    step_out.logits[0, -1, :], generated, temperature, top_p, repetition_penalty
                )
                last_hidden = (
                    step_out.hidden_states[-1]
                    if (need_hidden and step_out.hidden_states)
                    else None
                )


class Halo:
    """High-level inference API for Halo Voice 1.1B."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.device, self.dtype = _resolve_device_and_dtype(self.config.device, self.config.dtype)
        self.model_dir = self._resolve_model_dir()

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        qwen = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            dtype=self.dtype,
            trust_remote_code=True,
        ).to(self.device).eval()

        audio_cfg_path = self.model_dir / "audio_config.json"
        audio_cfg = json.loads(audio_cfg_path.read_text()) if audio_cfg_path.exists() else {}
        enc_repo = audio_cfg.get("encoder_repo", "CohereLabs/cohere-transcribe-2.0-nano")
        proc_dir = self.model_dir / "audio_processor"
        self.processor = AutoProcessor.from_pretrained(str(proc_dir) if proc_dir.exists() else enc_repo)

        cohere_cfg = AutoConfig.from_pretrained(enc_repo)
        shell = CohereAsrV2ForConditionalGeneration(cohere_cfg)
        encoder = shell.get_encoder().to(device=self.device, dtype=self.dtype).eval()
        del shell

        self.model = HaloModel(qwen, encoder).to(device=self.device, dtype=self.dtype).eval()
        audio_weights_path = self.model_dir / "cohere_audio_encoder.safetensors"
        state_dict = load_file(str(audio_weights_path))
        self.model.audio_encoder.load_state_dict(
            {k[len("audio_encoder.") :]: v for k, v in state_dict.items() if k.startswith("audio_encoder.")},
            strict=True,
        )
        self.model.projector.load_state_dict(
            {k[len("projector.") :]: v for k, v in state_dict.items() if k.startswith("projector.")},
            strict=True,
        )
        atd_sd = {k[len("atd_head.") :]: v for k, v in state_dict.items() if k.startswith("atd_head.")}
        if atd_sd:
            self.model.atd_head.load_state_dict(atd_sd, strict=True)
        self.model.to(device=self.device, dtype=self.dtype).eval()

        if self.config.compile_model and self.device == "cuda":
            self.model.qwen = torch.compile(self.model.qwen, mode="reduce-overhead")

        self.runner = _DecodeRunner(
            self.model.qwen,
            device=self.device,
            dtype=self.dtype,
            use_mtp=self.config.use_mtp,
            mtp_steps=self.config.mtp_steps,
        )

        self._asr_prefix = self.tokenizer.encode(
            f"<|im_start|>system\n{ASR_PROMPT}<|im_end|>\n<|im_start|>user\n",
            add_special_tokens=False,
        )
        self._asr_suffix = self.tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )

        if self.config.warmup:
            self._warmup()

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        **kwargs,
    ) -> "Halo":
        """Load Halo Voice 1.1B from Hugging Face or a local directory."""
        path = Path(repo_id)
        if path.exists() and path.is_dir():
            cfg = Config(model_dir=path, **kwargs)
        else:
            cfg = Config(repo_id=repo_id, **kwargs)
        return cls(cfg)

    def _resolve_model_dir(self) -> Path:
        if self.config.model_dir is not None:
            return Path(self.config.model_dir)
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(self.config.repo_id))

    def _autocast(self):
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=self.dtype)
        return nullcontext()

    @torch.inference_mode()
    def _warmup(self) -> None:
        dummy = np.zeros(5120, dtype=np.float32)  # 320 ms chunk
        self.detect_turn(dummy, playing=False)

    def _extract_features(self, wav: np.ndarray) -> tuple[torch.Tensor, torch.Tensor | None]:
        fe = self.processor(wav.astype(np.float32), sampling_rate=16000, return_tensors="pt")
        feats = fe["input_features"].to(device=self.device, dtype=self.dtype)
        fmask = fe.get("attention_mask")
        if fmask is not None:
            fmask = fmask.to(device=self.device)
        return feats, fmask

    @torch.inference_mode()
    def detect_turn(
        self,
        audio: AudioInput,
        *,
        playing: bool = False,
        sample_rate: int = 16000,
        h_state: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> TurnResult | tuple[TurnResult, torch.Tensor]:
        """Run the built-in 0.82M 8-way semantic VAD / turn-end / barge-in detector."""
        t0 = time.perf_counter()
        wav = _load_audio_16k(audio, sample_rate=sample_rate)
        feats, fmask = self._extract_features(wav)
        with self._autocast():
            enc_h = self.model.encode_audio_features(feats, fmask)
            logits, new_h = self.model.predict_turn_state(enc_h, playing=playing, h_state=h_state)
        probs_t = torch.softmax(logits[0, -1, :].float(), dim=-1)
        cid = int(probs_t.argmax().item())
        token = ATD_TURN_NAMES[cid]
        label = token.replace("<|", "").replace("|>", "")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        turn = TurnResult(
            token=token,
            label=label,
            confidence=float(probs_t[cid].item()),
            is_speech=token in _SPEECH_TOKENS,
            is_turn_end=token in _TURN_END_TOKENS,
            is_barge_in=token == "<|user_turn_taken|>",
            latency_ms=round(elapsed_ms, 2),
            probs={name: round(float(probs_t[i].item()), 4) for i, name in enumerate(ATD_TURN_NAMES)},
        )
        if return_state:
            return turn, new_h
        return turn

    @torch.inference_mode()
    def transcribe(
        self,
        audio: AudioInput,
        *,
        sample_rate: int = 16000,
        max_new_tokens: int = 96,
    ) -> Result:
        """Transcribe spoken audio accurately using the unified audio-language backbone."""
        t0 = time.perf_counter()
        wav = _preprocess_voice_turn(_load_audio_16k(audio, sample_rate=sample_rate))
        audio_sec = wav.size / 16000.0
        if wav.size < 400:
            return Result(
                output={"text": "", "heard": ""},
                metrics={"audio_s": round(audio_sec, 3), "encode_ms": 0.0, "decode_ms": 0.0, "total_ms": 0.0},
            )

        feats, fmask = self._extract_features(wav)
        t_enc = time.perf_counter()
        with self._autocast():
            ae = self.model.encode_audio(feats, fmask)
            nt = ae.shape[1]
            ids = torch.tensor(
                [self._asr_prefix + [AUDIO_PAD_TOKEN_ID] * nt + self._asr_suffix],
                device=self.device,
                dtype=torch.long,
            )
            emb = self.model.inject_audio_embeds(
                ids,
                self.model.qwen.get_input_embeddings()(ids),
                ae,
                audio_lens=[nt],
            )
        enc_ms = (time.perf_counter() - t_enc) * 1000.0

        t_dec = time.perf_counter()
        toks: list[int] = []
        mtp_stats = {"mtp_proposed": 0, "mtp_accepted": 0}
        for tok_id, st in self.runner.stream_tokens(
            inputs_embeds=emb,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.05,
        ):
            toks.append(tok_id)
            mtp_stats = st
        dec_ms = (time.perf_counter() - t_dec) * 1000.0

        raw = self.tokenizer.decode(toks, skip_special_tokens=True)
        heard = re.sub(r"<think>.*?</think>|</?think>", "", raw, flags=re.S).strip()
        total_ms = (time.perf_counter() - t0) * 1000.0
        return Result(
            output={"text": heard, "heard": heard},
            metrics={
                "audio_s": round(audio_sec, 3),
                "audio_tokens": nt,
                "encode_ms": round(enc_ms, 1),
                "decode_ms": round(dec_ms, 1),
                "tokens": len(toks),
                "tok_per_s": round(len(toks) / max(dec_ms / 1000.0, 1e-6), 1),
                "total_ms": round(total_ms, 1),
                "mtp_accepted": mtp_stats["mtp_accepted"],
            },
        )

    def _build_chat_prompt(
        self,
        user_text: str,
        mode: Mode,
        history: list[tuple[str, str]] | None = None,
    ) -> tuple[str, bool]:
        sys_prompt, use_fast_think = MODE_PROMPTS.get(mode, MODE_PROMPTS["normal"])
        parts = [f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"]
        if history:
            for u_prev, a_prev in history[-6:]:
                parts.append(
                    f"<|im_start|>user\n{u_prev}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{a_prev}<|im_end|>\n"
                )
        suffix = (
            "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            if use_fast_think
            else "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        parts.append(f"<|im_start|>user\n{user_text}{suffix}")
        return "".join(parts), use_fast_think

    @staticmethod
    def _clean_reply(text: str) -> str:
        return re.sub(r"\[[^\]]+\]\s*", "", text).strip()

    @torch.inference_mode()
    def chat(
        self,
        text: str,
        *,
        mode: Mode | None = None,
        history: list[tuple[str, str]] | None = None,
        stream: bool = False,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> Result | Iterator[Result]:
        """Generate a voice-ready reply in `normal` (instant) or `fast_think` mode."""
        active_mode: Mode = mode or self.config.mode
        prompt, use_fast_think = self._build_chat_prompt(text, active_mode, history)
        ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        max_toks = max_new_tokens or (140 if use_fast_think else self.config.max_new_tokens)
        temp = self.config.temperature if temperature is None else temperature
        tp = self.config.top_p if top_p is None else top_p

        if stream:
            return self._stream_chat(
                ids=ids,
                heard=text,
                mode=active_mode,
                use_fast_think=use_fast_think,
                max_new_tokens=max_toks,
                temperature=temp,
                top_p=tp,
            )

        t0 = time.perf_counter()
        toks: list[int] = []
        mtp_stats = {"mtp_proposed": 0, "mtp_accepted": 0}
        for tok_id, st in self.runner.stream_tokens(
            input_ids=ids,
            max_new_tokens=max_toks,
            temperature=temp,
            top_p=tp,
            repetition_penalty=self.config.repetition_penalty,
        ):
            toks.append(tok_id)
            mtp_stats = st
        dec_ms = (time.perf_counter() - t0) * 1000.0

        raw = self.tokenizer.decode(toks, skip_special_tokens=True).strip()
        if use_fast_think and "</think>" in raw:
            thought, reply = raw.split("</think>", 1)
            thought, reply = thought.strip(), self._clean_reply(reply)
        else:
            thought = ""
            reply = self._clean_reply(re.sub(r"<think>.*?</think>|</?think>", "", raw, flags=re.S))

        output: dict[str, object] = {
            "heard": text,
            "text": reply,
            "thought": thought,
            "mode": active_mode,
        }
        metrics: dict[str, object] = {
            "decode_ms": round(dec_ms, 1),
            "tokens": len(toks),
            "tok_per_s": round(len(toks) / max(dec_ms / 1000.0, 1e-6), 1),
            "mtp_accepted": mtp_stats["mtp_accepted"],
        }

        return Result(output=output, metrics=metrics)

    def _stream_chat(
        self,
        *,
        ids: torch.Tensor,
        heard: str,
        mode: Mode,
        use_fast_think: bool,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Iterator[Result]:
        """Yield spoken clauses incrementally as soon as each sentence boundary completes."""
        t0 = time.perf_counter()
        toks: list[int] = []
        emitted_len = 0
        thought_text = ""
        in_thought = use_fast_think

        for tok_id, _ in self.runner.stream_tokens(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=self.config.repetition_penalty,
        ):
            toks.append(tok_id)
            decoded = self.tokenizer.decode(toks, skip_special_tokens=True)
            if in_thought:
                if "</think>" not in decoded:
                    continue
                thought_text, spoken_so_far = decoded.split("</think>", 1)
                thought_text = thought_text.strip()
                in_thought = False
            else:
                spoken_so_far = (
                    decoded.split("</think>", 1)[1] if (use_fast_think and "</think>" in decoded) else decoded
                )

            spoken_so_far = self._clean_reply(
                re.sub(r"<think>.*?</think>|</?think>", "", spoken_so_far, flags=re.S)
            )
            pending = spoken_so_far[emitted_len:]
            parts = _CLAUSE_SPLIT_RE.split(pending)
            if len(parts) > 1:
                ready = " ".join(parts[:-1]).strip()
                if ready:
                    emitted_len += len(pending) - len(parts[-1])
                    yield self._make_stream_chunk(ready, heard, thought_text, mode, t0)

        decoded = self.tokenizer.decode(toks, skip_special_tokens=True)
        if use_fast_think and "</think>" in decoded:
            thought_text, spoken_all = decoded.split("</think>", 1)
            thought_text = thought_text.strip()
        else:
            spoken_all = re.sub(r"<think>.*?</think>|</?think>", "", decoded, flags=re.S)
        spoken_all = self._clean_reply(spoken_all)
        tail = spoken_all[emitted_len:].strip()
        if tail:
            yield self._make_stream_chunk(tail, heard, thought_text, mode, t0)

    def _make_stream_chunk(
        self,
        chunk_text: str,
        heard: str,
        thought: str,
        mode: Mode,
        t0: float,
    ) -> Result:
        return Result(
            output={
                "heard": heard,
                "text": chunk_text,
                "thought": thought,
                "mode": mode,
            },
            metrics={"elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)},
        )

    def respond(
        self,
        audio: AudioInput,
        *,
        sample_rate: int = 16000,
        mode: Mode | None = None,
        history: list[tuple[str, str]] | None = None,
        stream: bool = False,
    ) -> Result | Iterator[Result]:
        """End-to-end voice turn: hear spoken audio and generate a spoken-ready reply."""
        asr = self.transcribe(audio, sample_rate=sample_rate)
        heard = asr.heard
        if not heard:
            if stream:
                return iter(())
            return Result(
                output={"heard": "", "text": "", "thought": "", "mode": mode or self.config.mode},
                metrics=asr.metrics,
            )

        if stream:
            return self.chat(
                heard,
                mode=mode,
                history=history,
                stream=True,
            )

        reply = self.chat(
            heard,
            mode=mode,
            history=history,
            stream=False,
        )
        assert isinstance(reply, Result)
        reply.metrics["encode_ms"] = asr.metrics.get("encode_ms", 0.0)
        reply.metrics["hear_ms"] = asr.metrics.get("total_ms", 0.0)
        reply.metrics["total_ms"] = round(
            float(asr.metrics.get("total_ms", 0.0)) + float(reply.metrics.get("decode_ms", 0.0)),
            1,
        )
        return reply


HaloEngine = Halo
