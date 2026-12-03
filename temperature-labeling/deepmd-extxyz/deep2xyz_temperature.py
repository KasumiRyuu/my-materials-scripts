#!/usr/bin/env python3
"""Convert DeepMD npy/mixed data to temperature-dependent NEP extended XYZ.

Adapted from ~/scripts/deep2xyz.py: retain its species/position/force and total
energy/virial conventions, add temperature in K, and stream one set at a time.

Usage (from the project root; defaults use the organized layout):
    python3 scripts/deep2xyz_temperature.py
    python3 scripts/verify_deep2xyz_temperature.py

Temperature is the NOMINAL value in the system directory name (e.g. .5000k.).
When present, fparam_meta.json must agree with it and identify FD smearing.
For this ABACUS dataset fparam.npy stores rounded sigma in eV, NOT kelvin.
Its metadata is checked, but it is never copied into the temperature field.
Existing energy.npy and virial.npy are already total eV quantities: no energy
shift, entropy correction, per-atom division, stress conversion, or filtering
is performed. The downstream NEP configuration must use model_type 3.

Only NumPy is required. Output includes a manifest with every source-file hash
and every set's frame interval. Existing outputs require explicit --overwrite.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from project_paths import ROOT, DATA
from xyz_metadata import HEADER_FIELDS


TEMPERATURE_RE = re.compile(r"(?<![A-Za-z0-9])([0-9]+(?:\.[0-9]+)?)[kK](?![A-Za-z0-9])")
ELEMENTS = set((
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I "
    "Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md "
    "No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split())
SIGMA_RELATIVE_TOLERANCE = 0.005  # Allow the source's three-significant-digit sigma.


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def temperature_from_folder(folder):
    values = {float(value) for value in TEMPERATURE_RE.findall(str(folder))}
    if len(values) != 1:
        raise ValueError(f"{folder}: expected one unambiguous temperature in K; found {sorted(values)}")
    temperature = values.pop()
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError(f"{folder}: invalid temperature {temperature}")
    return temperature


def load_type(folder):
    map_path = folder / "type_map.raw"
    if not map_path.is_file():
        raise ValueError(f"{folder}: type_map.raw is required; element names cannot be guessed")
    names = map_path.read_text(encoding="utf-8").split()
    if not names or len(set(names)) != len(names) or any(name not in ELEMENTS for name in names):
        raise ValueError(f"{map_path}: invalid or repeated element symbols")
    types = np.loadtxt(folder / "type.raw", dtype=np.int64, ndmin=1).reshape(-1)
    if types.size == 0 or np.any(types < 0) or np.any(types >= len(names)):
        raise ValueError(f"{folder}: atom type outside type_map.raw")
    return names, types


def load_metadata(folder, temperature, names):
    path = folder / "fparam_meta.json"
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    if float(meta["temperature_K"]) != temperature:
        raise ValueError(f"{path}: temperature_K conflicts with directory name")
    if meta["smearing_method"].lower() not in {"fd", "fermi-dirac"}:
        raise ValueError(f"{path}: physical electronic temperature requires Fermi-Dirac smearing")
    if meta.get("type_map", names) != names:
        raise ValueError(f"{path}: metadata type_map conflicts with type_map.raw")
    for key in ("smearing_sigma_Ry", "eV2Ry", "kB_eV_per_K", "smearing_sigma_eV"):
        if not math.isfinite(float(meta[key])) or float(meta[key]) <= 0:
            raise ValueError(f"{path}: invalid {key}")
    sigma_ev = float(meta["smearing_sigma_Ry"]) / float(meta["eV2Ry"])
    kt = float(meta["kB_eV_per_K"]) * temperature
    if not math.isclose(sigma_ev, kt, rel_tol=SIGMA_RELATIVE_TOLERANCE, abs_tol=1e-12):
        raise ValueError(f"{path}: sigma/kB conflicts with nominal temperature beyond 0.5%")
    if "smearing_sigma_eV_raw" in meta and not math.isclose(
        sigma_ev, float(meta["smearing_sigma_eV_raw"]), rel_tol=1e-12, abs_tol=1e-12
    ):
        raise ValueError(f"{path}: inconsistent sigma unit conversion")
    if "fparam_sig_figs" in meta:
        rounded = float(format(sigma_ev, f".{int(meta['fparam_sig_figs'])}g"))
        if rounded != float(meta["smearing_sigma_eV"]):
            raise ValueError(f"{path}: stored fparam value does not match sigma rounding")
    return meta


def read_array(path):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype.kind not in "fiu" or (array.dtype.kind == "f" and array.dtype.itemsize > 8):
        raise ValueError(f"{path}: unsupported numeric dtype {array.dtype}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{path}: NaN or infinite value")
    return array


def load_set(folder, natoms, ntypes, meta):
    paths = {path.stem: path for path in sorted(folder.glob("*.npy"))}
    for name in ("box", "coord", "energy", "force"):
        if name not in paths:
            raise ValueError(f"{folder}: missing required {name}.npy")
    arrays = {name: read_array(path) for name, path in paths.items()
              if name in {"box", "coord", "energy", "force", "virial", "real_atom_types", "fparam"}}
    box = arrays["box"]
    if box.ndim not in (2, 3) or box.shape[1:] not in ((9,), (3, 3)) or box.shape[0] == 0:
        raise ValueError(f"{folder}: invalid box shape {box.shape}")
    nframes = box.shape[0]
    dimensions = {"box": (3, 3), "coord": (natoms, 3), "energy": (),
                  "force": (natoms, 3), "virial": (9,), "real_atom_types": (natoms,)}
    for name, tail in dimensions.items():
        if name not in arrays:
            continue
        array = arrays[name]
        expected_size = nframes * math.prod(tail)
        if array.ndim == 0 or array.shape[0] != nframes or array.size != expected_size:
            raise ValueError(f"{folder}/{name}.npy: frame/atom shape mismatch: {array.shape}")
        arrays[name] = array.reshape((nframes,) + tail)
    volumes = np.linalg.det(arrays["box"])
    if not np.all(np.isfinite(volumes)) or np.any(volumes <= 0):
        raise ValueError(f"{folder}: nonpositive or nonfinite cell volume")
    arrays["volume"] = volumes
    if "real_atom_types" in arrays:
        types = arrays["real_atom_types"]
        if np.any(types != np.floor(types)) or np.any(types < 0) or np.any(types >= ntypes):
            raise ValueError(f"{folder}: invalid mixed atom types; padded atoms are not supported")
    if "fparam" in arrays:
        values = arrays["fparam"]
        if values.ndim == 0 or values.shape[0] != nframes:
            raise ValueError(f"{folder}: fparam frame count mismatch")
        if meta is not None:
            if values.size != nframes:
                raise ValueError(f"{folder}: expected one sigma_eV fparam per frame")
            eps = np.finfo(values.dtype).eps if values.dtype.kind == "f" else 0
            tolerance = max(1e-12, 2 * eps * max(1, abs(float(meta["smearing_sigma_eV"]))))
            if not np.allclose(values, float(meta["smearing_sigma_eV"]), rtol=0, atol=tolerance):
                raise ValueError(f"{folder}: fparam.npy disagrees with metadata sigma_eV")
    if meta is not None and int(meta["n_frames_per_set"][folder.name]) != nframes:
        raise ValueError(f"{folder}: frame count disagrees with metadata")
    return arrays, paths


def numbers(values):
    # 17 significant digits preserve float64 values on a text round trip.
    return " ".join(format(float(value), ".17g") for value in np.asarray(values).reshape(-1))


def dump_frame(stream, arrays, index, names, types, temperature, source, set_name, meta, pbc):
    natoms = types.size
    fields = [f'Lattice="{numbers(arrays["box"][index])}"',
              f"energy={float(arrays['energy'][index]):.17g}"]
    if "virial" in arrays:
        fields.append(f'virial="{numbers(arrays["virial"][index])}"')
    fields.extend([f"volume={float(arrays['volume'][index]):.17g}",
                   f"temperature={temperature:.17g}", f'pbc="{pbc}"',
                   "config_type=deepmd_temperature", "Properties=species:S:1:pos:R:3:force:R:3"])
    stream.write(f"{natoms}\n{' '.join(fields)}\n")
    frame_types = arrays["real_atom_types"][index].astype(np.int64) if "real_atom_types" in arrays else types
    for symbol_id, coord, force in zip(frame_types, arrays["coord"][index], arrays["force"][index]):
        stream.write(f"{names[int(symbol_id)]} {numbers(coord)} {numbers(force)}\n")


def convert(input_root, output, overwrite=False):
    root = Path(input_root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    manifest_path = output.with_suffix(".manifest.json")
    if output == manifest_path:
        raise ValueError("Output must be an XYZ filename")
    if root == output or root in output.parents:
        raise ValueError("Write outputs outside the input systems directory")
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    systems = sorted({path.parent for path in root.rglob("type.raw")})
    if not systems:
        raise ValueError(f"No DeepMD type.raw files found in {root}")
    if not overwrite and (output.exists() or manifest_path.exists()):
        raise FileExistsError(f"Output already exists: {output} or {manifest_path}; use --overwrite explicitly")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1, "input_root": str(root), "output": str(output),
        "converter": str(Path(__file__).resolve()),
        "converter_sha256": sha256(__file__), "based_on": "~/scripts/deep2xyz.py",
        "temperature_source": "nominal directory temperature in K; cross-checked against metadata",
        "xyz_header_fields": list(HEADER_FIELDS),
        "frame_provenance": "Source/set/frame identities are stored in manifest set ranges, not XYZ headers",
        "units": {"temperature": "K", "energy": "eV, total", "force": "eV/Angstrom",
                  "virial": "eV, total", "position": "Angstrom", "lattice": "Angstrom"},
        "transformations": "No filtering, subsampling, shuffling, energy shifts, or unit conversion",
        "source_files": {}, "sets": [], "systems": len(systems),
    }
    by_temperature = Counter()
    frame_count = atom_count = metadata_count = fparam_count = virial_count = mixed_count = 0
    max_sigma_relative_difference = 0.0
    visited_coordinate_files = set()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=output.parent, prefix=output.name + ".", suffix=".part",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            for system_index, system in enumerate(systems, 1):
                temperature = temperature_from_folder(system)
                names, types = load_type(system)
                meta = load_metadata(system, temperature, names)
                metadata_count += int(meta is not None)
                if meta is not None:
                    effective = float(meta["smearing_sigma_Ry"]) / float(meta["eV2Ry"]) / float(meta["kB_eV_per_K"])
                    max_sigma_relative_difference = max(max_sigma_relative_difference, abs(effective / temperature - 1))
                source = system.relative_to(root).as_posix()
                files = [system / "type.raw", system / "type_map.raw"]
                if meta is not None:
                    files.append(system / "fparam_meta.json")
                if (system / "nopbc").is_file():
                    files.append(system / "nopbc")
                pbc = "F F F" if (system / "nopbc").is_file() else "T T T"
                sets = sorted(path for path in system.glob("set.*") if path.is_dir())
                if not sets:
                    raise ValueError(f"{system}: no set.* directories")
                system_frames = 0
                for set_dir in sets:
                    arrays, paths = load_set(set_dir, types.size, len(names), meta)
                    files.extend(paths.values())
                    visited_coordinate_files.add(set_dir / "coord.npy")
                    nframes = len(arrays["energy"])
                    record = {"source": source, "set": set_dir.name, "temperature_K": temperature,
                              "natoms": int(types.size), "nframes": nframes,
                              "frame_start": frame_count, "frame_stop": frame_count + nframes,
                              "type_map": names, "pbc": pbc,
                              "has_virial": "virial" in arrays, "has_mixed_types": "real_atom_types" in arrays}
                    if meta is not None:
                        record["smearing_sigma_Ry"] = float(meta["smearing_sigma_Ry"])
                        record["fparam_sigma_eV"] = float(meta["smearing_sigma_eV"])
                    manifest["sets"].append(record)
                    for frame in range(nframes):
                        dump_frame(stream, arrays, frame, names, types, temperature, source, set_dir.name, meta, pbc)
                    frame_count += nframes
                    system_frames += nframes
                    atom_count += nframes * int(types.size)
                    virial_count += nframes if "virial" in arrays else 0
                    mixed_count += nframes if "real_atom_types" in arrays else 0
                    fparam_count += nframes if "fparam" in arrays and meta is not None else 0
                    by_temperature[f"{temperature:.17g}"] += nframes
                if meta is not None and int(meta["n_frames"]) != system_frames:
                    raise ValueError(f"{system}: total frame count disagrees with metadata")
                for path in files:
                    manifest["source_files"][path.relative_to(root).as_posix()] = {
                        "sha256": sha256(path), "bytes": path.stat().st_size}
                if system_index % 50 == 0 or system_index == len(systems):
                    print(f"Converted {system_index}/{len(systems)} systems; {frame_count} frames", flush=True)
            if set(root.rglob("coord.npy")) != visited_coordinate_files:
                raise ValueError("Some coord.npy files were not assigned to a DeepMD system/set")
        manifest.update({"frames": frame_count, "atom_rows": atom_count,
                         "frames_by_temperature_K": dict(sorted(by_temperature.items(), key=lambda item: float(item[0]))),
                         "systems_with_temperature_metadata": metadata_count,
                         "frames_with_checked_fparam": fparam_count, "frames_with_virial": virial_count,
                         "frames_with_mixed_types": mixed_count,
                         "max_sigma_vs_nominal_temperature_relative_difference": max_sigma_relative_difference,
                         "output_sha256": sha256(temporary), "output_bytes": temporary.stat().st_size})
        temporary.replace(output)
        temporary = None
        with manifest_path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"XYZ: {output}\nManifest: {manifest_path}\nFrames: {frame_count}; atom rows: {atom_count}")
    return manifest


def main():
    base = ROOT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, nargs="?", default=base / "systems")
    parser.add_argument("output_directory", type=Path, nargs="?", default=DATA)
    parser.add_argument("--output", default="train_temperature.xyz", help="XYZ filename within output_directory")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".xyz"):
        parser.error("--output must be a filename ending in .xyz")
    try:
        convert(args.input, args.output_directory / args.output, args.overwrite)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"Conversion failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
