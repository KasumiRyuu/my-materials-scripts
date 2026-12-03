#!/usr/bin/env python3
# coding: utf-8
"""
Purpose:
    Shift total energy towards zero by least-squares elemental energy offsets.
    Only the energy number in each frame header is replaced. All other bytes,
    including temperature, field order, positions, forces and virials, are copied.
Run example:
    python shift_energy_to_zero.py your.xyz
    python shift_energy_to_zero.py val.xyz --offsets-in shifted.offsets.json --output val_shifted.xyz
Author:
    Nan Xu (tamas@zju.edu.cn); precision-preserving I/O adaptation.
"""
import argparse
from collections import Counter
from itertools import combinations
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np


ENERGY = re.compile(rb"(?<!\S)energy\s*=\s*(?P<quote>[\"']?)(?P<value>[^\s\"']+)(?P=quote)(?=\s|$)", re.I)
PROPERTIES = re.compile(rb"(?<!\S)Properties\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s]+))", re.I)


def energy_match(header):
    matches = list(ENERGY.finditer(header))
    if len(matches) != 1 or not np.isfinite(float(matches[0]['value'])):
        raise ValueError('Each frame needs exactly one finite energy field.')
    return matches[0]


def species_column(header):
    match = PROPERTIES.search(header)
    if match is None:
        return 0  # Traditional XYZ: species is the first column.
    parts = next(value for value in match.groups() if value is not None).decode().split(':')
    if len(parts) % 3:
        raise ValueError('Invalid Properties declaration.')
    column = 0
    for i in range(0, len(parts), 3):
        if parts[i].lower() == 'species':
            if int(parts[i + 2]) != 1:
                raise ValueError('species must have one column.')
            return column
        column += int(parts[i + 2])
    raise ValueError('Properties must contain species.')


def scan_input(path):
    compositions, energies = [], []
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while True:
            first = stream.readline()
            if not first:
                break
            if not first.strip().isdigit() or int(first) < 1:
                raise ValueError('Invalid atom count.')
            header = stream.readline()
            energies.append(float(energy_match(header)['value']))
            column = species_column(header)
            counts = Counter()
            digest.update(first)
            digest.update(header)
            for _ in range(int(first)):
                row = stream.readline()
                tokens = row.split()
                if len(tokens) <= column:
                    raise ValueError('Truncated atom block.')
                counts[tokens[column].decode('ascii')] += 1
                digest.update(row)
            compositions.append(counts)
    if not compositions:
        raise ValueError('Input has no frames.')
    elements = sorted({symbol for counts in compositions for symbol in counts})
    A = np.array([[counts[symbol] for symbol in elements] for counts in compositions], dtype=np.float64)
    return elements, A, np.asarray(energies, dtype=np.float64).reshape(-1, 1), digest.hexdigest()


def SVD_A(A, b):
    # Solve A*x=b without allocating the original full Nframes x Nframes U matrix.
    return np.linalg.lstsq(A, b, rcond=None)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('shifted.xyz'))
    parser.add_argument('--offsets-in', type=Path, help='Reuse training-set elemental offsets for validation/test data')
    parser.add_argument('--offsets-out', type=Path, help='Default: output filename with .offsets.json suffix')
    args = parser.parse_args(argv)
    input_path, output_path = args.input.resolve(), args.output.resolve()
    offsets_path = (args.offsets_out or output_path.with_suffix('.offsets.json')).resolve()
    if not input_path.is_file() or input_path.suffix.lower() != '.xyz':
        parser.error('Input must be an existing XYZ file.')
    if len({input_path, output_path, offsets_path}) != 3 or output_path.exists() or offsets_path.exists():
        parser.error('Choose new, distinct output files; existing files are not overwritten.')
    all_elements, coeff_matrix, energy_matrix, input_hash = scan_input(input_path)
    if args.offsets_in:
        saved = json.loads(args.offsets_in.read_text(encoding='utf-8'))
        shifts = saved['atomic_energy_shifts_eV']
        if not set(all_elements).issubset(shifts):
            parser.error('Offset file does not cover all input elements.')
        atomic_shifted_energy = np.array([shifts[s] for s in all_elements], dtype=np.float64).reshape(-1, 1)
    else:
        fit_matrix, fit_energies = coeff_matrix, energy_matrix
        if np.linalg.matrix_rank(coeff_matrix) < len(all_elements):
            # Retain the original script's pairwise equality penalty unchanged.
            constraints = []
            for i, j in combinations(range(len(all_elements)), 2):
                row = np.zeros(len(all_elements))
                row[i], row[j] = 1.0, -1.0
                constraints.append(row)
            fit_matrix = np.vstack((coeff_matrix, constraints))
            fit_energies = np.vstack((energy_matrix, np.zeros((len(constraints), 1))))
            print('Rank-deficient compositions: applying the original elemental equality constraints.')
        atomic_shifted_energy = SVD_A(fit_matrix, fit_energies)
        shifts = dict(zip(all_elements, atomic_shifted_energy.ravel().tolist()))
    if not np.isfinite(atomic_shifted_energy).all():
        raise ValueError('Nonfinite elemental energy offsets.')
    shifted_energy = (energy_matrix - coeff_matrix @ atomic_shifted_energy).ravel()
    if not np.isfinite(shifted_energy).all():
        raise ValueError('Nonfinite shifted energy.')
    print('Atomic energy offsets (eV):')
    for symbol, value in zip(all_elements, atomic_shifted_energy.ravel()):
        print(f'{symbol}: {value:.17g}')
    print(f'Averaged shifted energy: {shifted_energy.mean():.17g} eV')
    print(f'Maximum absolute shifted energy: {np.max(np.abs(shifted_energy)):.17g} eV')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        copied_hash = hashlib.sha256()
        with input_path.open('rb') as source, tempfile.NamedTemporaryFile(
            mode='wb', dir=output_path.parent, prefix=output_path.name + '.', suffix='.part', delete=False
        ) as output:
            temporary = Path(output.name)
            for value in shifted_energy:
                first, header = source.readline(), source.readline()
                match = energy_match(header)
                start, stop = match.span('value')
                output.write(first)
                output.write(header[:start] + format(float(value), '.17g').encode('ascii') + header[stop:])
                copied_hash.update(first)
                copied_hash.update(header)
                for _ in range(int(first)):
                    row = source.readline()
                    if not row:
                        raise ValueError('Input changed while writing.')
                    output.write(row)
                    copied_hash.update(row)
            if source.read() or copied_hash.hexdigest() != input_hash:
                raise ValueError('Input changed while shifting energies.')
        temporary.replace(output_path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    offsets_path.parent.mkdir(parents=True, exist_ok=True)
    offsets_path.write_text(json.dumps({
        'atomic_energy_shifts_eV': shifts, 'input': str(input_path), 'input_sha256': input_hash,
        'frames': len(shifted_energy), 'fit_rank': int(np.linalg.matrix_rank(coeff_matrix)),
        'fit_performed': args.offsets_in is None,
        'offsets_loaded_from': str(args.offsets_in.resolve()) if args.offsets_in else None,
        'temperature_independent': True, 'energy_output_precision': '17 significant digits; float64 round trip',
        'unchanged_bytes': 'All bytes except the energy numeric token in each frame header',
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Done: {output_path}\nOffsets: {offsets_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
