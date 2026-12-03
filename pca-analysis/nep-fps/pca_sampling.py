#!/usr/bin/env python


"""
    Purpose:
        Select structures from orginal large reference dataset based on principal component Analysis (PCA) of
        descriptor space using farthest point sampling. We use the PbTe as a toy example to show how this script
        works. Locally adapted to split train/validation/test using explicit ratios,
        preserving original frame bytes and source order. The mean-descriptor PCA+FPS
        method and author attribution are retained.

    Ref:
        calorine: https://calorine.materialsmodeling.org/tutorials/visualize_descriptor_space_with_pca.html
        https://github.com/bigd4/PyNEP/blob/master/examples/plot_select_structure.py

    Author:
        Penghua Ying <hityingph(at)163.com>
        Zherui Chen <chenzherui0124@foxmail.com>
"""


import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import sys

from ase.io import read
from calorine.calculators import CPUNEP
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from tqdm import tqdm
import numpy as np
from scipy.spatial.distance import cdist

# Input/Output and Configuration
OUTPUT_FILES = ("selected_train.xyz", "selected_val.xyz", "selected_test.xyz")
OUTPUT_PLOT_FILE = "FPS.png"
PCA_COMPONENTS = 2
DEFAULT_RATIOS = ("0.90", "0.03", "0.07")


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def validate_ratios(values):
    """Validate decimal inputs exactly, without accepting a sum close to 1."""
    try:
        ratios = tuple(Decimal(str(value)) for value in values)
    except InvalidOperation as error:
        raise ValueError("Ratios must be finite numbers in [0, 1]") from error
    if len(ratios) != 3 or any(not value.is_finite() or not 0 <= value <= 1 for value in ratios):
        raise ValueError("Train/validation/test ratios must each be in [0, 1]")
    if sum(ratios, Decimal(0)) != Decimal(1):
        raise ValueError("Train/validation/test ratios must sum to exactly 1")
    return ratios


def split_counts(n_frames, ratios):
    """Largest-remainder rounding retains every frame and the closest counts."""
    exact = [Decimal(n_frames) * ratio for ratio in ratios]
    counts = [int(value) for value in exact]
    order = sorted(range(3), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[:n_frames - sum(counts)]:
        counts[i] += 1
    return counts


def index_xyz(path, show_progress=True):
    """Index original frame bytes; NEVER reserialize labels with ASE.write."""
    frames = []
    digest = hashlib.sha256()
    with path.open("rb") as stream, tqdm(total=path.stat().st_size, desc="Index XYZ",
            unit="B", unit_scale=True, dynamic_ncols=True, mininterval=0.5,
            disable=not show_progress) as progress:
        while True:
            start = stream.tell()
            first = stream.readline()
            if not first:
                break
            if not first.strip().isdigit() or int(first) < 1:
                raise ValueError(f"Invalid atom count at byte {start}")
            natoms = int(first)
            header = stream.readline()
            if not header:
                raise ValueError("Missing XYZ header")
            digest.update(first)
            digest.update(header)
            for _ in range(natoms):
                row = stream.readline()
                if not row.strip():
                    raise ValueError("Truncated XYZ atom block")
                digest.update(row)
            size = stream.tell() - start
            frames.append((start, size, natoms))
            progress.update(size)
    if not frames:
        raise ValueError("Input XYZ has no frames")
    return frames, digest.hexdigest()


def calculate_descriptors(input_path, model_path, frames, cache_path, input_hash, model_hash, show_progress):
    """Same Calorine NEP descriptors/atomic mean as the reference script.

    Reuse CPUNEP for equal atom counts, so the 89-element model is not parsed
    once per frame. Recreate it whenever the number of atoms changes.
    """
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if str(cached["input_sha256"]) == input_hash and str(cached["model_sha256"]) == model_hash:
                descriptors = cached["descriptors"]
                if descriptors.ndim != 2 or len(descriptors) != len(frames) or not np.isfinite(descriptors).all():
                    raise ValueError("Invalid descriptor cache")
                print(f"Loaded verified descriptor cache: {cache_path}", flush=True)
                return descriptors
    descriptors = []
    calculator = None
    previous_natoms = None
    with input_path.open("rb") as stream:
        for offset, size, natoms in tqdm(frames, total=len(frames), desc="NEP89 descriptors",
                unit="frame", dynamic_ncols=True, mininterval=0.5, disable=not show_progress):
            stream.seek(offset)
            atoms = read(io.StringIO(stream.read(size).decode("utf-8")), format="extxyz")
            if calculator is None or previous_natoms != natoms:
                calculator = CPUNEP(model_filename=str(model_path), atoms=atoms)
                previous_natoms = natoms
            d = calculator.get_descriptors(atoms)
            if d.shape[0] != natoms or not np.isfinite(d).all():
                raise ValueError("Invalid NEP89 descriptors")
            descriptors.append(np.mean(d, axis=0))
    descriptors = np.asarray(descriptors, dtype=np.float64)
    np.savez(cache_path, descriptors=descriptors, input_sha256=input_hash, model_sha256=model_hash)
    return descriptors


# Incremental Farthest Point Sampling with a requested count (replaces R2 stop).
def incremental_fps(pc, n_selected, rng, desc="FPS", show_progress=True):
    n_points = len(pc)
    if not 0 <= n_selected <= n_points:
        raise ValueError("FPS count must be between 0 and the number of points")
    if not np.isfinite(pc).all():
        raise ValueError("FPS coordinates contain NaN or infinity")
    if n_selected == 0:
        return np.empty(0, dtype=np.int64)
    selected_indices = np.empty(n_selected, dtype=np.int64)
    min_distances = np.full(n_points, np.inf)
    next_index = int(rng.integers(n_points))
    for i in tqdm(range(n_selected), total=n_selected, desc=desc, unit="frame",
                  dynamic_ncols=True, mininterval=0.5, disable=not show_progress):
        selected_indices[i] = next_index
        new_distances = cdist(pc, pc[[next_index]]).ravel()
        np.minimum(min_distances, new_distances, out=min_distances)
        # Prevent duplicates even when several frames have identical descriptors.
        min_distances[next_index] = -np.inf
        if i + 1 < n_selected:
            next_index = int(np.argmax(min_distances))
    return selected_indices


def write_raw_subset(input_path, frames, indices, output_path, show_progress):
    """Ascending source indices preserve the input's mechanism/H/temperature order."""
    digest = hashlib.sha256()
    with input_path.open("rb") as source, output_path.open("xb") as output:
        for index in tqdm(indices, total=len(indices), desc=f"Write {output_path.stem}",
                unit="frame", dynamic_ncols=True, mininterval=0.5, disable=not show_progress):
            offset, size, _ = frames[int(index)]
            source.seek(offset)
            raw = source.read(size)
            if len(raw) != size:
                raise ValueError("Input was truncated while writing")
            output.write(raw)
            digest.update(raw)
    return digest.hexdigest()


# Set figure properties for plotting (retained from the reference script).
def set_fig_properties(ax_list):
    for ax in ax_list:
        ax.tick_params(which="major", length=8, width=2)
        ax.tick_params(which="minor", length=4, width=2)
        ax.tick_params(which="both", axis="both", direction="out", right=False, top=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="NEP89 mean descriptors -> PCA -> FPS train/val/test split")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train-ratio", default=DEFAULT_RATIOS[0])
    parser.add_argument("--val-ratio", default=DEFAULT_RATIOS[1])
    parser.add_argument("--test-ratio", default=DEFAULT_RATIOS[2])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pca-components", type=int, default=PCA_COMPONENTS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm for logs/noninteractive runs")
    args = parser.parse_args(argv)
    try:
        ratios = validate_ratios((args.train_ratio, args.val_ratio, args.test_ratio))
    except ValueError as error:
        parser.error(str(error))
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    input_path, model_path, outdir = args.input.resolve(), args.model.resolve(), args.output_dir.resolve()
    if not input_path.is_file() or not model_path.is_file():
        parser.error("Input XYZ and NEP model must both exist")
    reportdir = args.report_dir.resolve() if args.report_dir else outdir
    cachedir = args.cache_dir.resolve() if args.cache_dir else outdir
    outputs = [outdir / name for name in OUTPUT_FILES]
    selection_path = cachedir / "pca_sampling.selection.npz"
    summary_path = reportdir / "pca_sampling.summary.json"
    plot_path = reportdir / OUTPUT_PLOT_FILE
    if any(path.exists() for path in outputs + [selection_path, summary_path, plot_path]):
        parser.error("A sampling output already exists; choose a new --output-dir")
    outdir.mkdir(parents=True, exist_ok=True)
    reportdir.mkdir(parents=True, exist_ok=True)
    cachedir.mkdir(parents=True, exist_ok=True)
    progress = not args.no_progress
    frames, input_hash = index_xyz(input_path, progress)
    model_hash = sha256_file(model_path)
    counts = split_counts(len(frames), ratios)
    print(f"Frames: {len(frames)}; train/val/test: {counts}; seed: {args.seed}", flush=True)
    if not 2 <= args.pca_components <= len(frames):
        parser.error("--pca-components must be >=2 and <= n_frames")
    cache_path = cachedir / "pca_sampling.descriptors.npz"
    descriptors = calculate_descriptors(input_path, model_path, frames, cache_path, input_hash, model_hash, progress)
    if args.pca_components > descriptors.shape[1]:
        parser.error("--pca-components exceeds the descriptor dimension")
    # PCA is unchanged scientifically: centered mean descriptors, no extra features/standardization.
    pca = PCA(n_components=args.pca_components, svd_solver="full")
    pc = pca.fit_transform(descriptors)
    print(f"Descriptor components: {descriptors.shape[1]}; PCA explained variance: {pca.explained_variance_ratio_}", flush=True)
    rng = np.random.default_rng(args.seed)
    train_fps = incremental_fps(pc, counts[0], rng, "FPS train", progress)
    remaining = np.setdiff1d(np.arange(len(frames)), train_fps)
    val_fps = remaining[incremental_fps(pc[remaining], counts[1], rng, "FPS validation", progress)]
    train_indices = np.sort(train_fps)
    val_indices = np.sort(val_fps)
    test_indices = np.setdiff1d(remaining, val_fps)
    splits = (train_indices, val_indices, test_indices)
    if not np.array_equal(np.sort(np.concatenate(splits)), np.arange(len(frames))):
        raise RuntimeError("Split indices contain duplicates or omissions")
    # Ensure the input/model did not change during descriptor calculation.
    if sha256_file(input_path) != input_hash or sha256_file(model_path) != model_hash:
        raise RuntimeError("Input XYZ or NEP model changed while sampling")
    output_hashes = [write_raw_subset(input_path, frames, indices, path, progress)
                     for indices, path in zip(splits, outputs)]
    np.savez(selection_path, train_indices=train_indices, val_indices=val_indices, test_indices=test_indices,
             train_fps_order=train_fps, val_fps_order=val_fps, pc=pc,
             pca_components=pca.components_, pca_mean=pca.mean_,
             pca_explained_variance_ratio=pca.explained_variance_ratio_, seed=args.seed,
             input_sha256=input_hash, model_sha256=model_hash)
    fig, ax = plt.subplots(figsize=(10, 8))
    set_fig_properties([ax])
    for name, color, indices in zip(("Train", "Validation", "Test"), ("C0", "C1", "C3"), splits):
        ax.scatter(pc[indices, 0], pc[indices, 1], s=8, alpha=0.5, c=color, label=f"{name}: {len(indices)}")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.legend()
    fig.savefig(plot_path, bbox_inches="tight", dpi=160)
    plt.close(fig)
    summary = {
        "input": str(input_path), "input_sha256": input_hash, "model": str(model_path), "model_sha256": model_hash,
        "script_sha256": sha256_file(__file__), "frames": len(frames), "seed": args.seed,
        "requested_ratios": [str(r) for r in ratios], "counts": dict(zip(("train", "val", "test"), counts)),
        "actual_ratios": dict(zip(("train", "val", "test"), [count / len(frames) for count in counts])),
        "rounding": "largest remainder, stable train/val/test tie order",
        "method": "NEP atomic-mean descriptors -> centered PCA -> FPS train -> FPS validation on remaining -> test remainder",
        "descriptor_dimension": int(descriptors.shape[1]), "pca_components": args.pca_components,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "temperature_handling": "Original headers copied verbatim; temperature is not an input to the NEP89 structural descriptor",
        "output_order": "Original frame indices strictly increasing within each split",
        "selection_file": str(selection_path), "selection_sha256": sha256_file(selection_path),
        "descriptor_cache": str(cache_path), "descriptor_cache_sha256": sha256_file(cache_path),
        "outputs": {name: {"path": str(path), "frames": len(indices), "sha256": digest, "bytes": path.stat().st_size}
                    for name, path, indices, digest in zip(("train", "val", "test"), outputs, splits, output_hashes)},
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {', '.join(str(path) for path in outputs)}\nSummary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
