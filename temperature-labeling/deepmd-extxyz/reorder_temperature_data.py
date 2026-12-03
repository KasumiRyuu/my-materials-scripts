#!/usr/bin/env python3
"""Reorder complete XYZ frames by mechanism, H content, then temperature.

The input is never rewritten. Contiguous source-set blocks are copied as raw
bytes, retaining headers, atomic lines, float spelling, whitespace and newlines.
Within equal mechanism/H/temperature groups, the original frame order is stable.
H4/ice18/water remain in exactly their original order after all Ca-pv frames.

Usage:
    python3 scripts/reorder_temperature_data.py
    python3 scripts/verify_temperature_reorder.py

Defaults use data/ below the project root: input train_temperature.xyz, output
train_temperature_sorted.xyz, and metadata below systems/. Python standard
library only. Existing outputs are refused.
"""

import argparse
from collections import Counter
import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import shlex
import tempfile
from project_paths import ROOT, DATA, result_path
from xyz_metadata import FrameSources, HEADER_FIELDS


MECHANISMS = ("Dry", "2H-Ca", "4H-Si", "Ca+2H-Si", "Al+H-Si")
TAIL_MECHANISMS = ("H4", "ice18", "water")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_metadata(root, source):
    folder = (root / source).resolve()
    require(root in folder.parents, f"Source outside systems: {source}")
    meta = json.loads((folder / "fparam_meta.json").read_text(encoding="utf-8"))
    formula = meta["formula"]
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    require("".join(symbol + count for symbol, count in parts) == formula, f"Bad formula: {formula}")
    composition = Counter()
    for symbol, count in parts:
        composition[symbol] += int(count or 1)
    names = (folder / "type_map.raw").read_text().split()
    types = [int(token) for token in (folder / "type.raw").read_text().split()]
    require(all(0 <= item < len(names) for item in types), f"Invalid types: {source}")
    require(Counter(names[item] for item in types) == composition, f"Formula/type mismatch: {source}")
    if meta["family"] == "hydrous_Ca-pv":
        require(meta["mechanism"] in MECHANISMS, f"Unknown Ca-pv mechanism: {source}")
    else:
        require(meta["family"] == "h2o" and meta["mechanism"] in TAIL_MECHANISMS,
                f"Unknown trailing family/mechanism: {source}")
    meta["H_count"] = composition.get("H", 0)
    meta["natoms"] = sum(composition.values())
    meta["H_atomic_fraction"] = meta["H_count"] / meta["natoms"]
    return meta


def scan_blocks(original, root, manifest):
    blocks = []
    metadata = {}
    seen_sets = set()
    frame_count = atom_rows = 0
    digest = hashlib.sha256()
    current = None
    provenance = FrameSources(manifest)
    with original.open("rb") as handle:
        while True:
            offset = handle.tell()
            first = handle.readline()
            if not first:
                break
            require(first.strip().isdigit(), f"Invalid atom count at byte {offset}")
            natoms = int(first)
            header = handle.readline()
            require(header, "Missing frame header")
            tokens = shlex.split(header.decode("utf-8"))
            fields = dict(token.split("=", 1) for token in tokens)
            require(len(fields) == len(tokens), "Repeated header field")
            record, local_index = provenance.at(frame_count)
            source, set_name = record["source"], record["set"]
            if "source" in fields:
                require(fields["source"] == source and fields["source_set"] == set_name,
                        "Header provenance disagrees with manifest")
            if manifest.get("xyz_header_fields"):
                expected_fields = [key for key in HEADER_FIELDS if key != "virial" or record["has_virial"]]
                require(list(fields) == expected_fields, "Unexpected compact header fields/order")
            if source not in metadata:
                metadata[source] = get_metadata(root, source)
            meta = metadata[source]
            require(float(fields["temperature"]) == meta["temperature_K"], f"Temperature mismatch: {source}")
            require(natoms == meta["natoms"], f"Atom count mismatch: {source}")
            key = (source, set_name)
            if current is None or key != (current["source"], current["set"]):
                require(key not in seen_sets, f"Noncontiguous set: {key}")
                seen_sets.add(key)
                current = {
                    "source": source, "set": set_name, "byte_start": offset,
                    "byte_stop": offset, "original_block_index": len(blocks),
                    "original_frame_start": frame_count, "nframes": 0,
                    "family": meta["family"], "mechanism": meta["mechanism"],
                    "formula": meta["formula"], "H_count": meta["H_count"],
                    "H_atomic_fraction": meta["H_atomic_fraction"],
                    "temperature_K": float(meta["temperature_K"]), "natoms": natoms,
                }
                blocks.append(current)
            require(local_index == current["nframes"], f"Unexpected manifest frame index: {key}")
            if "source_frame" in fields:
                require(int(fields["source_frame"]) == local_index, f"Unexpected header frame index: {key}")
            digest.update(first)
            digest.update(header)
            for _ in range(natoms):
                row = handle.readline()
                require(row and len(row.split()) == 7, f"Missing/malformed atom row in frame {frame_count}")
                digest.update(row)
            frame_count += 1
            atom_rows += natoms
            current["nframes"] += 1
            current["byte_stop"] = handle.tell()
            if frame_count % 10000 == 0:
                print(f"Indexed {frame_count} original frames", flush=True)
    require(frame_count == manifest["frames"] and atom_rows == manifest["atom_rows"], "Manifest frame/atom count mismatch")
    require(digest.hexdigest() == manifest["output_sha256"], "Original XYZ differs from its manifest")
    require(original.stat().st_size == manifest["output_bytes"], "Original XYZ size mismatch")
    require(len(blocks) == len(manifest["sets"]), "Manifest set count mismatch")
    for block, expected in zip(blocks, manifest["sets"]):
        require((block["source"], block["set"], block["nframes"], block["original_frame_start"]) ==
                (expected["source"], expected["set"], expected["nframes"], expected["frame_start"]),
                "Original set order differs from manifest")
        meta = metadata[block["source"]]
        require(meta["n_frames_per_set"][block["set"]] == block["nframes"], "Metadata set count mismatch")
    return blocks, digest.hexdigest()


def reorder(original, output, systems):
    original, output, systems = original.resolve(), output.resolve(), systems.resolve()
    require(original != output, "Input and output must differ")
    input_manifest = original.with_suffix(".manifest.json")
    output_manifest = output.with_suffix(".manifest.json")
    order_csv = result_path(output, ".order.csv")
    require(all(not path.exists() for path in (output, output_manifest, order_csv)), "An output already exists")
    manifest = json.loads(input_manifest.read_text(encoding="utf-8"))
    require(Path(manifest["input_root"]).resolve() == systems, "Systems path differs from original manifest")
    blocks, original_hash = scan_blocks(original, systems, manifest)
    ca = [block for block in blocks if block["family"] == "hydrous_Ca-pv"]
    tail = [block for block in blocks if block["family"] == "h2o"]
    require(ca and tail, "Expected both Ca-pv and trailing h2o data")
    require(blocks[len(ca):] == tail, "Original H4/ice18/water blocks are not a contiguous suffix")
    ca.sort(key=lambda block: (MECHANISMS.index(block["mechanism"]), block["H_count"], block["temperature_K"]))
    ordered = ca + tail
    expected_records = {(entry["source"], entry["set"]): entry for entry in manifest["sets"]}
    new_records = []
    permutation = []
    output_hash = hashlib.sha256()
    cursor = 0
    temporary = None
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with original.open("rb") as src, tempfile.NamedTemporaryFile(
            mode="wb", dir=output.parent, prefix=output.name + ".", suffix=".part", delete=False
        ) as dst:
            temporary = Path(dst.name)
            for block_index, block in enumerate(ordered, 1):
                src.seek(block["byte_start"])
                remaining = block["byte_stop"] - block["byte_start"]
                while remaining:
                    chunk = src.read(min(1024 * 1024, remaining))
                    require(chunk, "Unexpected EOF while copying source block")
                    dst.write(chunk)
                    output_hash.update(chunk)
                    remaining -= len(chunk)
                record = copy.deepcopy(expected_records[(block["source"], block["set"])])
                record["frame_start"] = cursor
                record["frame_stop"] = cursor + block["nframes"]
                record["original_frame_start"] = block["original_frame_start"]
                record["original_frame_stop"] = block["original_frame_start"] + block["nframes"]
                for key in ("family", "mechanism", "formula", "H_count", "H_atomic_fraction"):
                    record[key] = block[key]
                new_records.append(record)
                permutation.append({
                    "block_index_1based": block_index, "family": block["family"],
                    "mechanism": block["mechanism"], "formula": block["formula"],
                    "H_count": block["H_count"], "H_atomic_fraction": block["H_atomic_fraction"],
                    "temperature_K": format(block["temperature_K"], ".17g"),
                    "frames": block["nframes"], "new_first_frame_1based": cursor + 1,
                    "new_last_frame_1based": cursor + block["nframes"],
                    "original_first_frame_1based": block["original_frame_start"] + 1,
                    "original_last_frame_1based": block["original_frame_start"] + block["nframes"],
                    "source": block["source"], "set": block["set"],
                })
                cursor += block["nframes"]
                if block_index % 100 == 0 or block_index == len(ordered):
                    print(f"Copied {block_index}/{len(ordered)} blocks; {cursor} frames", flush=True)
        require(temporary.stat().st_size == original.stat().st_size, "Output byte count mismatch")
        require(cursor == manifest["frames"], "Output frame count mismatch")
        result = copy.deepcopy(manifest)
        result.update({
            "output": str(output), "output_sha256": output_hash.hexdigest(),
            "output_bytes": temporary.stat().st_size, "sets": new_records,
            "transformations": "Stable block permutation only; complete frame bytes copied verbatim",
            "reordering": {
                "original_xyz": str(original), "original_sha256": original_hash,
                "original_manifest": str(input_manifest), "original_manifest_sha256": sha256(input_manifest),
                "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
                "mechanism_order": list(MECHANISMS),
                "sort_keys": ["mechanism_rank", "H_atoms_per_formula_ascending", "temperature_K_ascending"],
                "equal_key_order": "original frame order",
                "tail_order": "original H4/ice18/water suffix retained byte-for-byte",
                "ca_pv_frames": sum(block["nframes"] for block in ca),
                "tail_frames": sum(block["nframes"] for block in tail),
            },
        })
        temporary.replace(output)
        temporary = None
        output_manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with order_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(permutation[0]))
            writer.writeheader()
            writer.writerows(permutation)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Reordered XYZ: {output}\nFrames: {cursor}; SHA-256: {output_hash.hexdigest()}")


def main():
    base = ROOT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DATA / "train_temperature.xyz")
    parser.add_argument("--output", type=Path, default=DATA / "train_temperature_sorted.xyz")
    parser.add_argument("--systems", type=Path, default=base / "systems")
    args = parser.parse_args()
    reorder(args.input, args.output, args.systems)


if __name__ == "__main__":
    main()
