#!/usr/bin/env python3
"""Write temperature annotations to a new extended XYZ file."""

import argparse
import csv
import math
from pathlib import Path
import re

TEMPERATURE = re.compile(rb"(?<!\S)temperature\s*=", re.IGNORECASE)
CONFIG_TYPE = re.compile(rb'(?<!\S)config_type\s*=\s*("(?:\\.|[^"\\])*"|[^\s]+)')
ESTIMATED_SUFFIX = b"_temperature_PCA_estimated"


def load_annotations(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        required = {"frame_one_based", "temperature_K", "temperature_estimated"}
        if not required <= set(rows.fieldnames or ()):
            raise ValueError(f"Annotation columns required: {', '.join(sorted(required))}")
        result = {}
        for row in rows:
            frame = int(row["frame_one_based"])
            temperature = float(row["temperature_K"])
            status = (row["temperature_estimated"] or "").strip().lower()
            if frame < 1 or frame in result:
                raise ValueError(f"Duplicate or invalid frame number: {frame}")
            if not math.isfinite(temperature) or temperature < 0 or status not in {"true", "false"}:
                raise ValueError(f"Invalid temperature or estimated flag in frame {frame}")
            result[frame] = (temperature, status == "true")
    if not result:
        raise ValueError("At least one annotation is required")
    return result


def edit_header(line, temperature, estimated):
    if TEMPERATURE.search(line):
        raise ValueError("Existing temperature field would be overwritten")
    ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
    header = line[:-len(ending)]
    if estimated:
        match = CONFIG_TYPE.search(header)
        if not match:
            raise ValueError("An estimated temperature requires an existing config_type")
        label = match.group(1)
        if label.startswith(b'"'):
            label = label[:-1] + ESTIMATED_SUFFIX + b'"'
        else:
            label += ESTIMATED_SUFFIX
        header = header[:match.start(1)] + label + header[match.end(1):]
    return header + f" temperature={temperature:.10g}".encode("ascii") + ending


def annotate(source, annotation_file, output):
    conditions = load_annotations(annotation_file)
    applied = set()
    with source.open("rb") as original:
        target = output.open("xb")
        try:
            with target:
                frame = 0
                while count := original.readline():
                    frame += 1
                    natoms = int(count)
                    header = original.readline()
                    if natoms <= 0 or not header.endswith(b"\n"):
                        raise ValueError(f"Incomplete XYZ frame {frame}")
                    if frame in conditions:
                        header = edit_header(header, *conditions[frame])
                        applied.add(frame)
                    target.write(count)
                    target.write(header)
                    for _ in range(natoms):
                        atom = original.readline()
                        if not atom:
                            raise ValueError(f"Incomplete XYZ atom section in frame {frame}")
                        target.write(atom)
                if missing := (set(conditions) - applied):
                    raise ValueError(f"Annotated frame numbers outside the input: {sorted(missing)}")
        except (OSError, ValueError, KeyboardInterrupt):
            output.unlink()
            raise
    return len(applied)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = annotate(args.input, args.annotations, args.output)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"Annotated {count} frames: {args.output}")


if __name__ == "__main__":
    main()
