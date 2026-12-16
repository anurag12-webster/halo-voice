"""Command-line interface for Halo Voice."""
from __future__ import annotations

import argparse
import sys

from halo.config import DEFAULT_REPO_ID
from halo.engine import Halo


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="halo",
        description="Halo Voice 1.1B — full-duplex audio-language model with built-in 8-way turn detection.",
    )
    p.add_argument("audio", nargs="?", help="Path to an input audio file (.wav, .flac, .ogg)")
    p.add_argument("--model", default=DEFAULT_REPO_ID, help="Hugging Face repo ID or local directory")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--mode", default="normal", choices=["normal", "fast_think"])
    p.add_argument("--transcribe", action="store_true", help="Only transcribe the input audio")
    p.add_argument("--chat", type=str, default=None, help="Run a text turn instead of audio")
    p.add_argument("--stream", action="store_true", help="Stream reply clauses as they are generated")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    p.add_argument("--serve", action="store_true", help="Launch the live full-duplex web voice UI")
    p.add_argument("--host", default="127.0.0.1", help="Server host (with --serve)")
    p.add_argument("--port", type=int, default=8000, help="Server port (with --serve)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.serve:
        import uvicorn
        from halo.server import create_app

        app = create_app(repo_id=args.model, device=args.device, compile_model=args.compile)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if not args.audio and not args.chat:
        build_parser().print_help()
        return 1

    model = Halo.from_pretrained(
        args.model,
        device=args.device,
        mode=args.mode,
        compile_model=args.compile,
    )

    if args.chat is not None:
        if args.stream:
            for chunk in model.chat(args.chat, mode=args.mode, stream=True):
                print(chunk.text, flush=True)
            return 0
        res = model.chat(args.chat, mode=args.mode)
        if res.thought:
            print(f"[think] {res.thought}")
        print(res.text)
        return 0

    if args.transcribe:
        res = model.transcribe(args.audio)
        print(res.heard)
        return 0

    if args.stream:
        for chunk in model.respond(args.audio, mode=args.mode, stream=True):
            print(chunk.text, flush=True)
        return 0

    res = model.respond(args.audio, mode=args.mode)
    print(f"Heard: {res.heard}")
    if res.thought:
        print(f"Think: {res.thought}")
    print(f"Halo:  {res.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
