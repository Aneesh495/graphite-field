"""Build scratch seeds, the simple decoder control and a Quick, Draw! transfer run."""
import argparse
from pathlib import Path

from graphite_field.train import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    for seed, local, pretrain in ((11, True, 0), (23, True, 0), (47, True, 0), (11, False, 0), (11, True, 256)):
        run = fit(args.output, seed, args.steps, local, pretrain)
        print(f"{run['checkpoint']} {run['steps']} steps {run['runtime_seconds']}s {run['test']}", flush=True)


if __name__ == "__main__":
    main()
