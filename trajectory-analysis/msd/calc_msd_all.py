import os
import re
import numpy as np
import matplotlib.pyplot as plt
import MDAnalysis as mda
import tidynamics
from tqdm import tqdm


def read_lattice_from_extxyz(xyz_file):
    with open(xyz_file, "r") as f:
        f.readline()
        second_line = f.readline().strip()

    match = re.search(r'Lattice="([^"]+)"', second_line)

    if match is None:
        raise ValueError(f"No Lattice information found in the second line of {xyz_file}")

    lattice_values = [float(x) for x in match.group(1).split()]

    if len(lattice_values) != 9:
        raise ValueError(f"The Lattice field in {xyz_file} does not contain 9 values")

    return lattice_values[0], lattice_values[4], lattice_values[8]


def get_atom_types_in_order(atom_names):
    atom_types = []

    for name in atom_names:
        if name not in atom_types:
            atom_types.append(name)

    return atom_types


def collect_all_positions_once(u):
    nframes = u.trajectory.n_frames
    natoms = len(u.atoms)

    positions = np.zeros((nframes, natoms, 3), dtype=np.float64)

    for iframe, ts in enumerate(
        tqdm(
            u.trajectory,
            total=nframes,
            desc="Reading full trajectory",
            unit="frame"
        )
    ):
        positions[iframe, :, :] = u.atoms.positions

    return positions


def calc_msd_from_positions(positions, atom_type):
    nframes, natoms, _ = positions.shape

    msd_x_all = np.zeros((natoms, nframes))
    msd_y_all = np.zeros((natoms, nframes))
    msd_z_all = np.zeros((natoms, nframes))

    for iatom in tqdm(
        range(natoms),
        total=natoms,
        desc=f"Calculating {atom_type} MSD",
        unit="atom"
    ):
        msd_x_all[iatom, :] = tidynamics.msd(positions[:, iatom, 0])
        msd_y_all[iatom, :] = tidynamics.msd(positions[:, iatom, 1])
        msd_z_all[iatom, :] = tidynamics.msd(positions[:, iatom, 2])

    msd_x = np.mean(msd_x_all, axis=0)
    msd_y = np.mean(msd_y_all, axis=0)
    msd_z = np.mean(msd_z_all, axis=0)

    msd_total = msd_x + msd_y + msd_z

    return msd_x, msd_y, msd_z, msd_total


def calc_msd_current_dump(xyz_file="dump.xyz", frame_time_ps=0.5):
    if not os.path.isfile(xyz_file):
        print(f"[Error] {xyz_file} does not exist in the current directory")
        return

    print("=" * 80)
    print(f"Processing file: {xyz_file}")

    lx, ly, lz = read_lattice_from_extxyz(xyz_file)
    print(f"Lx = {lx:.6f} Angstrom, Ly = {ly:.6f} Angstrom, Lz = {lz:.6f} Angstrom")

    u = mda.Universe(xyz_file)

    box = np.array([lx, ly, lz, 90.0, 90.0, 90.0])

    def set_box(ts):
        ts.dimensions = box
        return ts

    from MDAnalysis.transformations import nojump

    u.trajectory.add_transformations(
        set_box,
        nojump.NoJump()
    )

    nframes = u.trajectory.n_frames
    natoms = len(u.atoms)
    lagtimes = np.arange(nframes) * frame_time_ps

    atom_names = np.array(u.atoms.names)
    atom_types = get_atom_types_in_order(atom_names)

    print(f"Number of frames: {nframes}")
    print(f"Total number of atoms: {natoms}")
    print("Detected atom types:", atom_types)

    print("-" * 80)
    print("Reading all atomic coordinates only once ...")
    all_positions = collect_all_positions_once(u)

    msd_results = {}

    for atom_type in atom_types:
        atom_indices = np.where(atom_names == atom_type)[0]
        n_type_atoms = len(atom_indices)

        print("-" * 80)
        print(f"Number of {atom_type} atoms: {n_type_atoms}")

        if n_type_atoms == 0:
            print(f"[Skipped] No {atom_type} atoms found")
            continue

        positions_type = all_positions[:, atom_indices, :]

        print(f"Calculating MSD_x / MSD_y / MSD_z / MSD_total for {atom_type} ...")

        msd_x, msd_y, msd_z, msd_total = calc_msd_from_positions(
            positions_type,
            atom_type
        )

        msd_results[atom_type] = {
            "x": msd_x,
            "y": msd_y,
            "z": msd_z,
            "total": msd_total
        }

        out_dat = f"msd_{atom_type}.dat"

        data = np.column_stack([
            lagtimes,
            msd_x,
            msd_y,
            msd_z,
            msd_total
        ])

        header = (
            "Time(ps) "
            "MSD_x(A^2) "
            "MSD_y(A^2) "
            "MSD_z(A^2) "
            "MSD_total(A^2)"
        )

        np.savetxt(
            out_dat,
            data,
            fmt="%.8f",
            header=header
        )

        print(f"MSD data for {atom_type} saved to: {out_dat}")

    if not msd_results:
        print("[Skipped] No atom types available for MSD calculation")
        return

    out_png = "msd_all_atoms.png"
    n_types = len(msd_results)

    if n_types <= 6:
        fig, axes = plt.subplots(3, 2, figsize=(10, 12))
        axes = axes.flatten()

        for i, atom_type in enumerate(msd_results.keys()):
            axes[i].plot(
                lagtimes,
                msd_results[atom_type]["total"],
                "-",
                label=f"{atom_type}: x+y+z"
            )

            axes[i].set_xlabel("Time (ps)")
            axes[i].set_ylabel(r"MSD ($\mathrm{\AA^2}$)")
            axes[i].legend()

        for j in range(n_types, 6):
            axes[j].axis("off")

        plt.tight_layout()

    else:
        plt.figure(figsize=(8, 6))

        for atom_type, values in msd_results.items():
            plt.plot(
                lagtimes,
                values["total"],
                "-",
                label=f"{atom_type}: x+y+z"
            )

        plt.xlabel("Time (ps)")
        plt.ylabel(r"MSD ($\mathrm{\AA^2}$)")
        plt.legend()
        plt.tight_layout()

    plt.savefig(out_png, dpi=300)
    plt.close()

    print(f"MSD plot for all atom types saved to: {out_png}")
    print("=" * 80)
    print("Done")


def main():
    frame_time_ps = 0.0005 * 100

    calc_msd_current_dump(
        xyz_file="dump.xyz",
        frame_time_ps=frame_time_ps
    )


if __name__ == "__main__":
    main()
