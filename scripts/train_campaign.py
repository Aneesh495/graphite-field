"""Build the three seeded model runs and the matched simple decoder ablation."""
import argparse
from pathlib import Path

from graphite_field.train import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    for seed, local in ((11, True), (23, True), (47, True), (11, False)):
        run = fit(args.output, seed, args.steps, local)
        print(f"{run['checkpoint']} {run['steps']} steps {run['runtime_seconds']}s {run['test']}", flush=True)


if __name__ == "__main__":
    main()
