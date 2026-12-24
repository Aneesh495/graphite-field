"""Graphite Field command-line entry points."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .core import Drawing, FieldError, atomic_write, read_json
from .operator import DEMO_PROMPT, apply_edit, demo, engine_for, export, generate
from .render import Renderer


def require_port(port):
    if not 0 <= port <= 65535:
        raise FieldError("port", "Use a port between 0 and 65535.")


def output(value):
    print(json.dumps(value, indent=2, sort_keys=True))


def read_drawing(path):
    return Drawing.decode(read_json(path))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, data)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphite", description="Build and edit layered pencil drawings.")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text, checkpoint=False):
        p = sub.add_parser(name, help=help_text)
        if checkpoint:
            p.add_argument("--checkpoint", type=Path)
        return p

    p = command("generate", "Generate a drawing from a constrained prompt.", True)
    p.add_argument("prompt", nargs="?", default=DEMO_PROMPT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-o", "--out", type=Path, required=True)

    p = command("render", "Export a drawing as PNG, PDF or SVG centerlines.")
    p.add_argument("drawing", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--dpi", type=int, default=300)

    p = command("edit", "Apply a JSON edit to a saved drawing.", True)
    p.add_argument("drawing", type=Path)
    p.add_argument("edit", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)

    p = command("demo", "Run and record the one-region shadow edit.", True)
    p.add_argument("-o", "--out", type=Path, required=True)

    p = command("serve", "Start the local browser editor.", True)
    p.add_argument("--port", type=int, default=8711)
    p.add_argument("--store", type=Path, default=Path("runs/studio"))

    p = command("train", "Fit the layout and stroke models on original synthetic recipes.")
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--simple", action="store_true")
    p.add_argument("--pretrain-steps", type=int, default=0, help="Quick, Draw! decoder warm-start updates.")

    command("audit-corpus", "Audit silhouette similarity and training-only mask baselines.")
    command("audit-subject-transfer", "Compare seen-subject and subject-disjoint mask transfer.")

    p = command("acceptance", "Record render, prompt and synthetic training evidence.", True)
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--runs", type=Path)
    p.add_argument("--source", required=True)

    p = command("verify", "Recompute evidence from its captured inputs.")
    p.add_argument("evidence", type=Path)
    p.add_argument("--source", required=True)
    p.add_argument("--portable-demo", action="store_true",
                   help="Check asset hashes and demo invariants while reporting cross-platform raster drift.")

    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            drawing = generate(args.prompt, {"seed": args.seed}, engine_for(args.checkpoint))
            save(args.out, drawing.encode())
            output({"drawing": drawing.identity, "engine": drawing.engine, "strokes": len(drawing.strokes)})
        elif args.command == "render":
            save(args.out, export(read_drawing(args.drawing), Renderer(), args.out.suffix.lstrip(".").lower(),
                                  args.width, args.height, args.dpi))
        elif args.command == "edit":
            edit = read_json(args.edit, 400_000)
            save(args.out, apply_edit(read_drawing(args.drawing), edit["action"], edit,
                                      engine_for(args.checkpoint)).encode())
        elif args.command == "demo":
            result = demo(args.out, engine_for(args.checkpoint))
            output({k: v for k, v in result.items() if not k.endswith("_ids")})
        elif args.command == "serve":
            from .server import serve
            require_port(args.port)
            serve(args.store, args.port, engine_for(args.checkpoint))
        elif args.command == "train":
            try:
                from .train import fit
            except ImportError as exc:
                raise FieldError("ml_dependency", "Install the learn extra to train the layout and stroke models.") from exc
            output(fit(args.out, args.seed, args.steps, not args.simple, args.pretrain_steps))
        elif args.command == "audit-corpus":
            from .corpus_audit import audit_corpus
            output(audit_corpus())
        elif args.command == "audit-subject-transfer":
            from .subject_transfer import audit_subject_transfer
            output(audit_subject_transfer())
        elif args.command == "acceptance":
            from .evidence import capture
            output(capture(args.out, args.source, args.checkpoint, args.runs))
        elif args.command == "verify":
            from .evidence import verify, verify_portable_demo
            verifier = verify_portable_demo if args.portable_demo else verify
            output(verifier(args.evidence, args.source))
    except KeyboardInterrupt:
        return 130
    except (FieldError, OSError, TypeError, KeyError, ValueError) as exc:
        output({"error": {"code": getattr(exc, "code", "input"), "message": str(exc)}})
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
