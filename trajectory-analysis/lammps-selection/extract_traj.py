#!/usr/bin/env python3
"""Select LAMMPS trajectory files using the fifth column of model_devi.out."""

import argparse
import itertools
import math
from pathlib import Path
import shutil


def select_files(deviation, trajectory_dir, low, high, skip_lines):
    with deviation.open(encoding="utf-8") as source:
        for line in itertools.islice(source, skip_lines, None):
            fields = line.split()
            if len(fields) < 5 or not fields[0].isdecimal():
                continue
            try:
                indicator = float(fields[4])
            except ValueError:
                continue
            if low <= indicator <= high:
                path = trajectory_dir / f"{fields[0]}.lammpstrj"
                if path.is_file():
                    yield path
                else:
                    print(f"Trajectory file missing: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low", type=float, required=True)
    parser.add_argument("--high", type=float, required=True)
    parser.add_argument("--deviation", type=Path, default=Path("model_devi.out"))
    parser.add_argument("--traj-dir", type=Path, default=Path("traj"))
    parser.add_argument("--output", type=Path, default=Path("dump.lammpstrj"))
    parser.add_argument("--skip-lines", type=int, default=22)
    args = parser.parse_args()
    if not (math.isfinite(args.low) and math.isfinite(args.high) and args.low <= args.high):
        parser.error("Expected finite bounds with --low <= --high")
    if args.skip_lines < 0:
        parser.error("--skip-lines must be nonnegative")
    if not args.traj_dir.is_dir():
        parser.error(f"Directory does not exist: {args.traj_dir}")
    try:
        selected = list(select_files(args.deviation, args.traj_dir, args.low, args.high, args.skip_lines))
        if not selected:
            print("No matching trajectory files.")
            return
        target = args.output.open("xb")
        try:
            with target:
                for path in selected:
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, target)
        except (OSError, KeyboardInterrupt):
            args.output.unlink()
            raise
    except OSError as error:
        parser.error(str(error))
    print(f"Merged {len(selected)} files into {args.output}")


if __name__ == "__main__":
    main()
