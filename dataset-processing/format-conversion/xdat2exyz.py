import numpy as np

def read_xdatcar(filename):
    with open(filename) as f:
        lines = f.readlines()

    scale = float(lines[1].strip())
    cell = np.array([
        list(map(float, lines[2].split())),
        list(map(float, lines[3].split())),
        list(map(float, lines[4].split()))
    ]) * scale

    elements = lines[5].split()
    counts = list(map(int, lines[6].split()))
    natoms = sum(counts)

    symbols = []
    for e, c in zip(elements, counts):
        symbols += [e] * c

    frames = []
    i = 7
    while i < len(lines):
        if "Direct configuration" in lines[i]:
            coords = []
            for j in range(natoms):
                coords.append(list(map(float, lines[i+1+j].split()[:3])))
            frames.append(np.array(coords))
            i += natoms + 1
        else:
            i += 1

    return cell, symbols, frames


def write_extxyz(outfile, cell, symbols, frames):
    natoms = len(symbols)
    lattice_str = " ".join(map(str, cell.flatten()))

    with open(outfile, "w") as f:
        for step, frac in enumerate(frames):
            cart = frac @ cell
            f.write(f"{natoms}\n")
            f.write(
                f'Lattice="{lattice_str}" '
                f'Properties=species:S:1:pos:R:3 '
                f'comment="step {step}"\n'
            )
            for s, r in zip(symbols, cart):
                f.write(f"{s} {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}\n")


if __name__ == "__main__":
    cell, symbols, frames = read_xdatcar("XDATCAR")
    write_extxyz("traj.xyz", cell, symbols, frames)
