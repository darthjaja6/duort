"""Command-line entry point for 'duort' ('duort serve' and 'duort bench')."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from typing import Optional, Sequence

from . import bench, serve


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="duort",
        description="DuoRT: Fast serving engine for System 1 + System 2 robot policies",
    )
    parser.add_argument("--version", action="version", version=f"duort {version('duort')}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_p = subparsers.add_parser(
        "serve",
        help="Launch an OpenPI-compatible multi-stream WebSocket policy server",
    )
    serve.add_serve_args(serve_p)

    bench_p = subparsers.add_parser(
        "bench",
        help="Run a standalone multi-stream latency, throughput, and VRAM benchmark",
    )
    bench.add_bench_args(bench_p)

    args = parser.parse_args(argv)
    if args.command == "serve":
        serve.run_from_args(args)
    elif args.command == "bench":
        bench.run_from_args(args)


if __name__ == "__main__":
    main()
