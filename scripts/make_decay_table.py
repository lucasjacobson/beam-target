"""Make src/beamtarget/data/decay.txt, the half-lives and decay branches of every nuclide in an
ENDF-6 decay library (see src/beamtarget/data/README.md).

    python scripts/make_decay_table.py C:/Software/ENDF/ENDF-B-VIII.1/decay

The directory holds one file for each nuclide or isomer (dec-*.endf), with its data in MF=8,
MT=457 (ENDF-102 section 8.4).
"""

import sys
from pathlib import Path

from beamtarget.endf import _Records, _sections

HEADER = """\
# Half-lives and decay branches from the ENDF/B-VIII.1 decay library (NNDC; mostly from ENSDF).
# Made by scripts/make_decay_table.py. One line for each nuclide or isomer:
#   Z  A  isomer (0: ground state)  half-life [s] (stable: "stable")  branches
# Each branch is mode/state/fraction. The mode has a digit for each particle or decay, in order:
# 1 beta-, 2 electron capture or beta+, 3 isomeric transition, 4 alpha, 5 neutron,
# 6 spontaneous fission, 7 proton, or is "?" if unknown. The state is the daughter's isomer number.
"""


def read(path):
    """The line of the table for one file, as (Z, A, isomer, text)."""
    r = _Records(_sections(path)[(8, 457)])
    c = r.cont()
    Z, A = divmod(int(c[0]), 1000)
    isomer, stable = int(c[3]), int(c[4]) == 1
    if stable:
        return Z, A, isomer, "stable"
    c = r.cont()
    half_life = c[0]
    if half_life <= 0:  # Decay not seen, such as the double beta decay of 46Ca
        return Z, A, isomer, "stable"
    r.values(int(c[4]))  # Average decay energies
    c = r.cont()
    count = int(c[5])
    values = r.values(int(c[4]))
    branches = []
    for k in range(count):
        mode, state, _, _, fraction, _ = values[6 * k : 6 * k + 6]
        digits = "?" if mode >= 10 or mode < 1 else f"{mode:.6f}".rstrip("0").replace(".", "")
        if fraction > 0:
            branches.append(f"{digits}/{int(state)}/{fraction:.7g}")
    return Z, A, isomer, " ".join([f"{half_life:.7g}", *branches])


def main(directory):
    rows = sorted(read(path) for path in Path(directory).glob("dec-*.endf"))
    rows = [row for row in rows if row[1] > 0]
    out = Path(__file__).parents[1] / "src" / "beamtarget" / "data" / "decay.txt"
    text = HEADER + "".join(f"{Z} {A} {m} {rest}\n" for Z, A, m, rest in rows)
    out.write_text(text, encoding="ascii", newline="\n")
    print(f"{out}: {len(rows)} nuclides, {len(text) / 1024:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1])
