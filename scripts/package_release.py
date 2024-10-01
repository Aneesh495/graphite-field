"""Stage verified evidence and an installable wheel for a GitHub prerelease."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
import zipfile

from graphite_field.core import atomic_write, digest, read_json, require
from graphite_field.evidence import FIXED_REPORTS, read_evidence

CHART_COLORS = ("#9b412c", "#366b59", "#574687", "#34322e", "#136c93")


def learning_curves(training):
    """Plot compatible held-out validation observations on shared numeric axes."""
    reports = [read_json(training / f"{stem}.json") for stem in FIXED_REPORTS]
    longest = max(row["steps"] for row in reports)
    figure = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 440" role="img" '
              'aria-label="Validation learning curves for five training runs">',
              '<rect width="840" height="440" fill="#fffaf3"/>',
              '<g font-family="sans-serif" fill="#292420">',
              '<text x="28" y="37" font-size="23">Held-out synthetic validation</text>']
    for y, name, metric, low, high in (
        (92, "Mask intersection over union", "mask_iou", 0.60, 1.00),
        (254, "Stroke tokens · teacher-forced loss", "teacher_forced_loss", 0.5, 4.5),
    ):
        left, right, height = 82, 796, 105
        figure.append(f'<text x="{left}" y="{y-14}" font-size="15">{html.escape(name)}</text>')
        for i in range(5):
            track = y + height * i / 4
            label = high - i * (high - low) / 4
            figure += [
                f'<path d="M{left} {track}H{right}" stroke="#e1d6ca"/>',
                f'<text x="{left-9}" y="{track+4}" text-anchor="end" font-size="11">{label:.2f}</text>',
            ]
        for i in range(7):
            track = left + (right - left) * i / 6
            figure.append(f'<text x="{track}" y="{y+height+16}" text-anchor="middle" font-size="11">{i*longest//6}</text>')
        for report, color in zip(reports, CHART_COLORS):
            points = []
            for step in report["curves"]:
                x = left + step["step"] / longest * (right - left)
                value = step["validation"][metric]
                level = y + height * (high - min(max(value, low), high)) / (high - low)
                points.append(f"{x:.2f},{level:.2f}")
            figure.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.4"/>')
    figure.append('<text x="437" y="394" text-anchor="middle" font-size="12">Optimizer steps</text>')
    for i, (stem, color) in enumerate(zip(FIXED_REPORTS, CHART_COLORS)):
        x = 68 + i * 151
        figure += [f'<path d="M{x} 418h24" stroke="{color}" stroke-width="2.4"/>',
                   f'<text x="{x+31}" y="423" font-size="13">{html.escape(stem)}</text>']
    return ("\n".join([*figure, "</g></svg>"]) + "\n").encode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = read_evidence(args.evidence, args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    require(not any(args.out.iterdir()), "stage", "Use an empty release staging directory.")
    wheels = list(args.wheel_dir.glob("graphite_field-*.whl"))
    require(len(wheels) == 1, "wheel", "Build exactly one Graphite Field wheel.")
    shutil.copyfile(wheels[0], args.out / wheels[0].name)
    selected = report["selected"]
    shutil.copyfile(args.evidence / "training" / f"{selected}.pt",
                    args.out / f"graphite-field-{selected}.pt")
    evidence_zip = args.out / "graphite-field-evidence.zip"
    with zipfile.ZipFile(evidence_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(args.evidence / "evidence.json", "evidence.json")
        for relative in report["files"]:
            archive.write(args.evidence / relative, relative)
    transfer = read_json(args.evidence / "training" / "transfer-11.json")
    scratch = read_json(args.evidence / "training" / "local-11.json")
    summary = {"source": args.source, "checkpoint": selected, "counts": report["counts"],
               "prompt_summary": report["prompt_summary"],
               "quickdraw": {"samples": transfer["pretraining"]["samples"],
                             "pretraining_steps": transfer["pretraining"]["steps"],
                             "synthetic_steps_per_run": scratch["steps"],
                             "scratch_test": scratch["test"], "transfer_test": transfer["test"]},
               "hardware": read_json(args.evidence / "performance.json")["hardware"],
               "status": {"G01": "synthetic canvas acceptance", "G02": "bounded transfer and synthetic holdout",
                          "G03": "machine suite, human ratings open", "G04": "operator workflow",
                          "G05": "preview invariants", "stable": "open"}}
    atomic_write(args.out / "verification-summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    atomic_write(args.out / "learning-curves.svg", learning_curves(args.evidence / "training"))
    sums = [f"{digest(path.read_bytes())}  {path.name}\n" for path in sorted(args.out.iterdir())]
    atomic_write(args.out / "SHA256SUMS", "".join(sums).encode())


if __name__ == "__main__":
    main()
