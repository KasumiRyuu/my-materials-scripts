#!/usr/bin/env python3
"""Estimate nominal temperatures using known references in a fixed 2D PCA space."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


CANDIDATE_K = (1, 8, 16, 32)


def read_points(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as table:
        reader = csv.DictReader(table)
        if not set(columns) <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: required columns are {', '.join(columns)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: expected at least one data row")
    points = np.array([[float(row["pc1"]), float(row["pc2"])] for row in rows])
    if not np.isfinite(points).all():
        raise ValueError(f"{path}: PCA coordinates must be finite")
    return rows, points


def nearest(query, reference, values, k):
    """Get distances and temperatures with stable reference-order tie breaking."""
    distances = np.empty((len(query), k))
    selected = np.empty_like(distances)
    for index, point in enumerate(query):
        delta = reference - point
        squared = np.einsum("ij,ij->i", delta, delta)
        order = np.argsort(squared, kind="stable")[:k]
        distances[index] = np.sqrt(squared[order])
        selected[index] = values[order]
    return distances, selected


def weighted_values(distances, values):
    weights = 1 / np.maximum(distances, 1e-12)
    exact = distances <= 1e-12
    rows = exact.any(axis=1)
    weights[rows] = exact[rows]
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights * values).sum(axis=1), weights


def choose_k(reference, temperatures, groups, requested_k):
    counts = Counter(groups)
    if len(counts) < 2:
        raise ValueError("At least two independent source_group values are needed for source holdout")
    minimum_training_size = len(groups) - max(counts.values())
    options = (requested_k,) if requested_k is not None else CANDIDATE_K
    options = [k for k in options if 1 <= k <= minimum_training_size]
    if not options:
        raise ValueError(f"k must be in 1..{minimum_training_size} for every holdout fold")

    errors = {k: {} for k in options}
    for group in sorted(counts):
        mask = groups == group
        distances, values = nearest(
            reference[mask], reference[~mask], temperatures[~mask], max(options)
        )
        for k in options:
            predictions, _ = weighted_values(distances[:, :k], values[:, :k])
            errors[k][group] = float(np.mean(np.abs(predictions - temperatures[mask])))

    results = []
    for k in options:
        by_group = errors[k]
        results.append(
            {
                "k": k,
                "macro_source_mae_K": float(np.mean(list(by_group.values()))),
                "frame_mae_K": sum(mae * counts[g] for g, mae in by_group.items()) / len(groups),
                "source_mae_K": by_group,
            }
        )
    best = min(results, key=lambda r: (r["macro_source_mae_K"], r["frame_mae_K"], r["k"]))
    return best["k"], results


def run(reference_path, query_path, output, requested_k=None):
    ref_rows, reference = read_points(
        reference_path, ("pc1", "pc2", "temperature_K", "source_group")
    )
    query_rows, query = read_points(query_path, ("frame_one_based", "pc1", "pc2"))
    ids = [int(row["frame_one_based"]) for row in query_rows]
    if len(set(ids)) != len(ids) or min(ids) < 1:
        raise ValueError("Query frame numbers must be unique positive integers")
    temperatures = np.array([float(row["temperature_K"]) for row in ref_rows])
    if not np.isfinite(temperatures).all() or (temperatures < 0).any():
        raise ValueError("Reference temperatures must be finite and nonnegative in K")
    groups = np.array([(row["source_group"] or "").strip() for row in ref_rows])
    if any(g == "" for g in groups):
        raise ValueError("Each reference requires a source_group")

    k, measures = choose_k(reference, temperatures, groups, requested_k)
    distances, values = nearest(query, reference, temperatures, k)
    estimates, weights = weighted_values(distances, values)
    scatter = np.sqrt((weights * (values - estimates[:, None]) ** 2).sum(axis=1))
    fields = (
        "frame_one_based", "temperature_K", "temperature_estimated",
        "nearest_reference_distance", "neighbor_temperature_min_K",
        "neighbor_temperature_max_K", "neighbor_temperature_weighted_std_K",
    )
    with output.open("x", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(fields)
        for index, frame in enumerate(ids):
            writer.writerow(
                (frame, estimates[index], "true", distances[index, 0],
                 values[index].min(), values[index].max(), scatter[index])
            )
    print(json.dumps({"chosen_k": k, "leave_source_out": measures}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, help="Use a fixed k instead of comparing candidate sizes")
    args = parser.parse_args()
    try:
        run(args.reference, args.queries, args.output, args.k)
    except (TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
