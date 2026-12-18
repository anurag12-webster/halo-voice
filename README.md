<p align="center"><img src="assets/banner.png" alt="Halo Voice 1.1B" width="100%"></p>

<p align="center">
  <a href="https://huggingface.co/edwixx/halo-1.1b"><img src="https://img.shields.io/badge/🤗%20Model-halo--1.1b-3b82f6" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/params-1.11B-0b1b3a" alt="1.11B params">
  <img src="https://img.shields.io/badge/WER-2.68%25-1d4ed8" alt="2.68% WER">
  <img src="https://img.shields.io/badge/code-Apache%202.0-2563eb" alt="Apache 2.0">
</p>

# Halo Voice 1.1B

**Compact, unified realtime voice AI.** 1.11B parameters in a single model, built-in 8-way semantic turn detection, dual-speed thinking (`Normal` and `Fast Think`), and **2.68% unseen speech WER**. Runs locally on a single GPU, Apple Silicon (8 GB RAM), or mobile-class hardware (~605 MB at 4-bit) — pair it with any TTS engine you prefer.

- **Hears cleanly:** native FastConformer audio front-end at ~12.5–13 audio tokens/sec (variable length, no 30-second padding), reaching **2.68% WER** on unseen LibriSpeech test-clean.
- **Built-in 8-way turn detection:** a fused **0.82M** causal head on the shared audio encoder predicts silence, speech, third-party speech, backchannels, interruptions (barge-in), and eager/final turn-end every **320 ms** — no separate VAD model needed.
- **Two clean thinking speeds:** **Normal** for instant zero-think voice replies, and **Fast Think** for concise burst reasoning (`<think>` under 25 words) before answering.
- **Lightweight inference engine:** nano-vLLM–inspired cached step decoder with hybrid KV/recurrent state reuse, optional Multi-Token Prediction (MTP) lookahead, `torch.compile` support, clause-level streaming, and a pluggable realtime web UI.

## Install

```bash
git clone https://github.com/anurag12-webster/halo-voice && cd halo-voice
pip install -r requirements.txt
```

Requires Python 3.10+.

## Use

```python
from halo import Halo

model = Halo.from_pretrained()  # downloads edwixx/halo-1.1b once; CUDA / MPS / CPU auto

result = model.respond("question.wav")
print(result.heard)             # what Halo heard
print(result.text)              # spoken-ready reply (pass to any TTS)
print(result.metrics)           # encode_ms, decode_ms, tok_per_s, total_ms
```

`respond()`, `transcribe()`, and `chat()` return a `Result`:

- `result.output["heard"]` is the recognized speech transcript.
- `result.output["text"]` is the concise spoken-ready response.
- `result.output["thought"]` holds the short reasoning trace when `mode="fast_think"`.
- `result.metrics` holds audio encoding latency, decode latency, token throughput, and MTP speculation count.

### Normal vs. Fast Think

```python
# Instant zero-think reply (default)
fast = model.chat("Give me a one-sentence tip for better sleep.", mode="normal")

# Concise burst reasoning before answering
reasoned = model.chat("If a train goes 90 km/h for 40 minutes, how far does it travel?", mode="fast_think")
print(reasoned.thought)
print(reasoned.text)
```

### Streaming into Any TTS

```python
for chunk in model.respond("question.wav", stream=True):
    wav = my_tts.synthesize(chunk.text)  # plug in Kokoro, Piper, Cartesia, ElevenLabs, etc.
    play(wav)
```

Each chunk is yielded as soon as a sentence or clause completes, minimizing time to first spoken audio.

### Built-in 8-Way Turn Detection

```python
turn = model.detect_turn(pcm_320ms, playing=False)
print(turn.label, turn.confidence)
# e.g. user_turn_end 0.91 | user_turn_taken (barge-in) | user_backchannel | background_user_silent
```

All 8 states run directly on Halo's shared audio encoder with no second model to load:
`background_user_silent`, `background_user_speak`, `background_third_party`, `user_turn_taken`, `user_backchannel`, `user_turn_end_eager`, `user_turn_resumed`, `user_turn_end`.

### Live Realtime Voice UI

```bash
python -m halo --serve --port 8000
```

Opens a real-time voice interface at `http://127.0.0.1:8000` with live 320 ms turn detection, automatic barge-in interruption, and Normal / Fast Think switching. To attach your own server-side TTS, pass `tts_fn` to `create_app(tts_fn=...)` in `halo/server.py`.

### Settings

```python
from halo import Halo, Config

model = Halo(Config(
    repo_id="edwixx/halo-1.1b",
    device="auto",           # "cuda", "mps", "cpu", or "auto"
    mode="normal",           # "normal" or "fast_think"
    use_mtp=True,            # enable MTP lookahead when supported
    compile_model=False,     # torch.compile(mode="reduce-overhead") on CUDA
    max_new_tokens=128,
    temperature=0.55,
    top_p=0.90,
))
```

| Setting | Default | Description |
|---|---|---|
| `repo_id` | `"edwixx/halo-1.1b"` | Hugging Face model ID or local checkpoint directory |
| `device` | `"auto"` | `"cuda"`, `"mps"`, `"cpu"`, or `"auto"` |
| `dtype` | `"auto"` | `bfloat16` on CUDA, `float16` on MPS, `float32` on CPU |
| `mode` | `"normal"` | `"normal"` (instant) or `"fast_think"` (concise burst thinking) |
| `use_mtp` | `True` | Multi-Token Prediction speculative lookahead when available |
| `compile_model` | `False` | `torch.compile` CUDA graph acceleration |

### Command line

```bash
python -m halo clip.wav                              # hear + reply
python -m halo clip.wav --mode fast_think            # concise burst thinking
python -m halo clip.wav --transcribe                 # speech-to-text only
python -m halo --chat "Why is the sky blue?"         # text turn
python -m halo --serve --port 8000                   # live realtime web UI
```

## Benchmarks

Evaluated on unseen held-out speech and turn-taking benchmarks with greedy decoding:

| Metric | Halo 1.1B |
|---|---|
| Unseen speech WER (LibriSpeech test-clean) ↓ | **2.68%** |
| 8-way turn-state validation accuracy ↑ | **86.4%** |
| Active turn-event recall ↑ | **71.2%** |
| Total parameters (LLM + Audio + Projector + ATD) | **1.11B** |

## Speed & Footprint

Measured on a single GPU in `bfloat16` (eager PyTorch, without custom fused conv kernels) and on Apple M2 (8 GB) with MLX:

| Variant | Footprint | Speed |
|---|---|---|
| **BF16** ([`edwixx/halo-1.1b`](https://huggingface.co/edwixx/halo-1.1b)) | **2.31 GB** GPU VRAM | **29.2 ms** 3s audio encode · **30.3 ms** 320 ms turn step |
| **MLX 8-bit** ([`edwixx/halo-1.1b-mlx-8bit`](https://huggingface.co/edwixx/halo-1.1b-mlx-8bit)) | **1.14 GB** total (`763 MB` LM + `407 MB` audio/ATD) | **66.2 tok/s** on Apple M2 |
| **MLX 4-bit** ([`edwixx/halo-1.1b-mlx-4bit`](https://huggingface.co/edwixx/halo-1.1b-mlx-4bit)) | **659 MB** total (`404 MB` LM + `255 MB` audio/ATD) | **82.2 tok/s** on Apple M2 |

## How it works

1. **Audio Front-End (`357.8M`):** A 24-layer FastConformer encodes variable-length 128-bin mel spectrograms directly at ~12.5–13 tokens/sec.
2. **Audio Projector (`3.67M`):** `LayerNorm → Linear(768 → 2048) → SiLU → Linear(2048 → 1024)` maps acoustic representations into the language space.
3. **Built-In Turn Detector (`0.82M`):** A lightweight causal GRU + MLP head reads the shared encoder states conditioned on playback status to classify all 8 conversational turn states every 320 ms.
4. **Language Backbone (`752.4M`):** A vision-free 24-layer hybrid Gated DeltaNet + Attention language model (`Qwen3.5-0.8B` architecture) handles speech understanding, multi-turn memory, and dual-speed (`Normal` / `Fast Think`) response generation.

## Limitations

- **English-first conversational tuning.** While the FastConformer front-end supports multilingual acoustics, conversational responses are tuned primarily for English.
- **TTS-agnostic by design.** Halo outputs spoken-ready text and turn-state signals; pair it with any local or cloud TTS engine for audio output.
- **Small-model reasoning ceiling.** At 1.11B total parameters, Halo is built for fast everyday voice interaction rather than deep multi-step coding or research tasks.
- **Disclose AI audio.** Inform listeners when interacting with an AI voice assistant.

## Acknowledgements

Built on top of the open [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) language architecture and the [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) FastConformer encoder.

## License

[Apache 2.0](LICENSE).

## Citation

```bibtex
@misc{halo2026,
  title        = {Halo Voice 1.1B: Compact Unified Realtime Audio-Language Model with Built-In 8-Way Turn Detection},
  author       = {Kanade, Anurag},
  year         = {2026},
  howpublished = {\url{https://github.com/anurag12-webster/halo-voice}}
}
```
