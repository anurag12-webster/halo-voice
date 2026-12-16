"""FastAPI + WebSocket full-duplex voice server for Halo Voice.

TTS-agnostic by design: pass any `tts_fn(text) -> tuple[np.ndarray, int]` to
`create_app()` to attach your preferred TTS backend, or run directly with
built-in browser speech synthesis / captions.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from halo.config import DEFAULT_REPO_ID
from halo.engine import Halo

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
TTSCallback = Callable[[str], tuple[np.ndarray, int]]


class ConfigResponse(BaseModel):
    model: str
    device: str
    has_server_tts: bool
    modes: list[dict[str, str]]


def _encode_wav_b64(wav: np.ndarray, sample_rate: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0), int(sample_rate), format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def create_app(
    repo_id: str | None = None,
    device: str = "auto",
    compile_model: bool = False,
    tts_fn: TTSCallback | None = None,
) -> FastAPI:
    target = repo_id or os.environ.get("HALO_MODEL_PATH") or os.environ.get("HALO_REPO_ID", DEFAULT_REPO_ID)
    engine = Halo.from_pretrained(
        target,
        device=device,
        compile_model=compile_model,
    )

    app = FastAPI(title="Halo Voice")

    @app.get("/")
    def serve_index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/config")
    def get_config() -> ConfigResponse:
        return ConfigResponse(
            model=str(target),
            device=engine.device,
            has_server_tts=tts_fn is not None,
            modes=[
                {"id": "normal", "name": "Normal (Instant)"},
                {"id": "fast_think", "name": "Fast Think"},
            ],
        )

    @app.websocket("/ws/voice")
    async def voice_ws(ws: WebSocket):
        await ws.accept()
        state = {
            "mode": "normal",
            "playing": False,
            "playback_ended_at": 0.0,
            "speaking_turn": False,
            "ring": np.zeros(0, dtype=np.float32),
            "turn_buf": [],
            "silent_chunks": 0,
            "speech_chunks": 0,
            "history": [],
            "busy": False,
        }
        lock = asyncio.Lock()

        async def process_turn(wav_np: np.ndarray, user_text: str | None = None):
            async with lock:
                state["busy"] = True
                await ws.send_json({"type": "state", "state": "thinking"})
                try:
                    if user_text is not None:
                        heard, hear_ms = user_text, 0.0
                    else:
                        asr = await asyncio.to_thread(engine.transcribe, wav_np)
                        heard = asr.heard
                        hear_ms = float(asr.metrics.get("total_ms", 0.0))
                        if not heard or len(heard) < 2:
                            await ws.send_json({"type": "state", "state": "idle"})
                            return
                        await ws.send_json({"type": "user_transcript", "text": heard})

                    reply_res = await asyncio.to_thread(
                        engine.chat,
                        heard,
                        mode=state["mode"],
                        history=state["history"],
                    )
                    reply = reply_res.text
                    thought = reply_res.thought
                    gen_ms = float(reply_res.metrics.get("decode_ms", 0.0))

                    if reply:
                        state["history"].append((heard, reply))

                    audio_b64, tts_ms = (None, 0.0)
                    if tts_fn is not None and reply:
                        t_tts = time.perf_counter()
                        wav, sr = await asyncio.to_thread(tts_fn, reply)
                        audio_b64 = _encode_wav_b64(wav, sr)
                        tts_ms = (time.perf_counter() - t_tts) * 1000.0

                    await ws.send_json(
                        {
                            "type": "assistant_reply",
                            "heard": heard,
                            "text": reply,
                            "thought": thought,
                            "audio_b64": audio_b64,
                            "enc_ms": round(hear_ms, 1),
                            "gen_ms": round(gen_ms, 1),
                            "tts_ms": round(tts_ms, 1),
                        }
                    )
                except Exception as exc:
                    await ws.send_json({"type": "error", "message": str(exc)})
                finally:
                    state["busy"] = False

        try:
            await ws.send_json({"type": "ready", "device": engine.device})
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("text"):
                    data = json.loads(msg["text"])
                    kind = data.get("type")
                    if kind == "config":
                        if data.get("mode") in ("normal", "fast_think"):
                            state["mode"] = data["mode"]
                    elif kind == "playback":
                        was_playing = state["playing"]
                        state["playing"] = bool(data.get("playing", False))
                        if was_playing and not state["playing"]:
                            state["playback_ended_at"] = time.time()
                            state["turn_buf"].clear()
                            state["speaking_turn"] = False
                            state["speech_chunks"] = 0
                            state["silent_chunks"] = 0
                    elif kind == "clear":
                        state["history"].clear()
                        state["turn_buf"].clear()
                        state["speaking_turn"] = False
                    elif kind == "text_turn":
                        txt = (data.get("text") or "").strip()
                        if txt and not state["busy"]:
                            asyncio.create_task(process_turn(np.zeros(0, dtype=np.float32), user_text=txt))
                    elif kind == "force_commit":
                        if state["turn_buf"] and not state["busy"]:
                            wav_np = np.concatenate(state["turn_buf"])
                            state["turn_buf"].clear()
                            state["speaking_turn"] = False
                            state["speech_chunks"] = 0
                            state["silent_chunks"] = 0
                            if len(wav_np) >= 6400:
                                asyncio.create_task(process_turn(wav_np))
                    continue

                if msg.get("bytes"):
                    pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                    if pcm.size == 0 or time.time() - state["playback_ended_at"] < 0.40:
                        continue
                    rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-12))
                    ring = np.concatenate([state["ring"], pcm])
                    if ring.size > 16000 * 4:
                        ring = ring[-16000 * 4 :]
                    state["ring"] = ring

                    turn = await asyncio.to_thread(engine.detect_turn, ring, playing=state["playing"])
                    await ws.send_json(
                        {
                            "type": "atd",
                            "token": turn.token,
                            "conf": round(turn.confidence, 3),
                            "rms": round(rms, 4),
                        }
                    )

                    if state["playing"]:
                        if turn.is_barge_in and rms > 0.060:
                            state["playing"] = False
                            await ws.send_json({"type": "barge_in"})
                        else:
                            continue
                    if state["busy"]:
                        continue

                    is_voice = rms > 0.014
                    if is_voice and (turn.is_speech or rms > 0.022):
                        if not state["speaking_turn"]:
                            state["speaking_turn"] = True
                            state["turn_buf"] = [ring[-min(ring.size, 10240) :]]
                            state["speech_chunks"] = 1
                            state["silent_chunks"] = 0
                            await ws.send_json({"type": "state", "state": "listening"})
                        else:
                            state["turn_buf"].append(pcm)
                            state["speech_chunks"] += 1
                            state["silent_chunks"] = 0
                    elif state["speaking_turn"]:
                        state["turn_buf"].append(pcm)
                        state["silent_chunks"] += 1
                        atd_end = turn.is_turn_end and state["silent_chunks"] >= 2
                        quiet_end = state["silent_chunks"] >= 3
                        max_len = sum(x.size for x in state["turn_buf"]) >= 16000 * 14
                        if (atd_end or quiet_end or max_len) and state["speech_chunks"] >= 2:
                            wav_np = np.concatenate(state["turn_buf"])
                            state["turn_buf"].clear()
                            state["speaking_turn"] = False
                            state["speech_chunks"] = 0
                            state["silent_chunks"] = 0
                            asyncio.create_task(process_turn(wav_np))
                        elif state["silent_chunks"] >= 4 and state["speech_chunks"] < 2:
                            state["turn_buf"].clear()
                            state["speaking_turn"] = False
                            state["speech_chunks"] = 0
                            state["silent_chunks"] = 0
                            await ws.send_json({"type": "state", "state": "idle"})
        except WebSocketDisconnect:
            pass

    return app
