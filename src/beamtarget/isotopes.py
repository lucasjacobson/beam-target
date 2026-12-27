"""Cross sections for making each nuclide in the target, from evaluated (ENDF-6) files.

A beam particle that reacts leaves a residual nucleus and may set light ions free, which stay in
the target too. Where they are given depends on the channel:

- **One reaction** (such as MT=16, (z,2n)): the emitted particles are known (EMITTED), and the
  residual nucleus is what is left of the protons and neutrons.
- **MT=5 (anything), and channels whose residual breaks up (LR in MF=3):** the products listed in
  MF=6, each with its yield.

Long-lived excited states (isomers) are nuclides of their own, such as 99mTc: MT=5 lists them as
products (LIP in MF=6), and for the other channels MF=10 gives their cross sections, as in TENDL.
Without either, all of a residual counts as its ground state.

Nuclei that fall apart at once are replaced by their parts (UNBOUND). Fission (MT=18) products are
not given by these files.
"""

import functools
import os
import re
from collections import defaultdict

import numpy as np

from .decay import ground_fraction
from .endf import NSUB_BEAMS, SUMS, ParticleProduction, _Records, _sections
from .nuclear import BEAMS, atom_name, parse_atom

N, P, D, T, H, A = (0, 1), (1, 1), (1, 2), (1, 3), (2, 3), (2, 4)
# The particles each reaction emits (ENDF-102 appendix B)
EMITTED = {
    4: (N,), 11: (N, N, D), 16: (N,) * 2, 17: (N,) * 3, 22: (N, A), 23: (N, A, A, A),
    24: (N, N, A), 25: (N, N, N, A), 28: (N, P), 29: (N, A, A), 30: (N, N, A, A), 32: (N, D),
    33: (N, T), 34: (N, H), 35: (N, D, A, A), 36: (N, T, A, A), 37: (N,) * 4, 41: (N, N, P),
    42: (N, N, N, P), 44: (N, P, P), 45: (N, P, A), 102: (), 103: (P,), 104: (D,), 105: (T,),
    106: (H,), 107: (A,), 108: (A, A), 109: (A, A, A), 111: (P, P), 112: (P, A), 113: (T, A, A),
    114: (D, A, A), 115: (P, D), 116: (P, T), 117: (D, A), 152: (N,) * 5, 153: (N,) * 6,
}  # fmt: skip
EMITTED.update({level: EMITTED[mt] for mt, levels in SUMS.items() for level in levels})
# Nuclei that break up within about 1e-15 s, and into what
UNBOUND = {
    (1, 4): (T, N), (2, 5): (A, N), (3, 4): (H, P), (3, 5): (A, P), (4, 6): (A, P, P),
    (4, 8): (A, A), (5, 9): (P, A, A), (9, 16): ((8, 15), P),
}  # fmt: skip
# Sections of MF=3 that are not a reaction of their own: totals, elastic scattering, sums, and
# production of a particle (from MT=201)
NOT_CHANNELS = {1, 2, 3, 10, 27, 101, *range(201, 600)}
_ISOMER = re.compile(r"^(\d+)m([2-9]?)([A-Z][a-z]?)$")


def nuclide_name(Z, A, isomer=0):
    """The name of a nuclide: "99Mo", or for its first and second isomers "99mTc" and
    "178m2Hf"."""
    name = atom_name(Z, A)
    if not isomer:
        return name
    symbol = atom_name(Z)
    return f"{A}m{isomer if isomer > 1 else ''}{symbol}"


def parse_nuclide(name):
    """The (Z, A, isomer) of a nuclide's name, the reverse of nuclide_name."""
    isomer = 0
    if m := _ISOMER.match(name):
        name, isomer = m.group(1) + m.group(3), int(m.group(2) or 1)
    Z, A = parse_atom(name)
    if A is None:
        raise ValueError(f"{name!r} needs a mass number")
    return Z, A, isomer


def read_cross_section(path):
    """Read a table of cross sections (see read_table): the beam energy [MeV] and the cross
    section [mb]. Returns (energies [MeV], cross sections [b])."""
    E, sigma = read_table(path, "cross section", " [mb]")
    return E, sigma / 1000


def read_table(path, what, unit=""):
    """Read a table of values (what, for messages, in unit) against energy: the energy [MeV] and
    the value at the start of each line, separated by spaces, tabs, commas, or semicolons. Further
    columns (such as uncertainties), blank lines, comments (#), and header lines before the first
    numbers are skipped. Returns (energies [MeV], values)."""
    points = []
    with open(path, encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            fields = re.split(r"[\s,;]+", line.split("#")[0].strip(" \t\r\n,;"))
            if fields == [""]:
                continue
            try:
                points.append((float(fields[0]), float(fields[1])))
            except (ValueError, IndexError):
                if points:
                    raise ValueError(
                        f"{path}, line {number}: expected an energy [MeV] and a {what}"
                        f"{unit}, got {line.strip()!r}"
                    ) from None
    if len(points) < 2:
        raise ValueError(f"{path}: needs at least two lines of energy [MeV], {what}{unit}")
    E, values = np.array(points).T
    if not (np.all(np.isfinite(points)) and np.all(np.diff(E) > 0) and E[0] >= 0):
        raise ValueError(f"{path}: the energies must increase from line to line")
    if np.any(values < 0) or not np.any(values > 0):
        raise ValueError(f"{path}: the {what}s must not be negative, or all zero")
    return E, values


def replace_cross_section(sigmas, nuclide, sigma):
    """Replace the cross section of making a nuclide in sigmas ({(Z, A, isomer): array}, changed in
    place) by sigma. The sum with the other states of the nuclide is kept for an isomer, since
    some evaluations count it as the ground state: what is left of it goes to the ground state."""
    ground = (*nuclide[:2], 0)
    if nuclide != ground and ground in sigmas:
        left = sigmas[ground] + sigmas.get(nuclide, 0) - sigma
        sigmas[ground] = np.maximum(left, 0)
    sigmas[nuclide] = sigma


def replace_cross_sections(sigmas, tables, totals=()):
    """Replace several cross sections in sigmas (see replace_cross_section) by those in tables, both
    {(Z, A, isomer): array}. totals: the ground states in tables whose cross sections include the
    isomers that decay to them; these replace the isomers that mostly do so too.

    The order in tables does not matter. The totals go first, so that such an isomer given as well
    is taken out of its total. Other ground states go last, so that they are kept as given.
    """

    def included(n):
        return n[2] and (*n[:2], 0) in totals and ground_fraction(n) > 0.5

    for nuclide in [n for n in sigmas if included(n)]:
        del sigmas[nuclide]
    for nuclide in sorted(tables, key=lambda n: (n not in totals, n[2] == 0)):
        if nuclide[2] and (*nuclide[:2], 0) in totals and not included(nuclide):
            sigmas[nuclide] = tables[nuclide]  # Not part of the total
        else:
            replace_cross_section(sigmas, nuclide, tables[nuclide])


class IsotopeProduction:
    """The nuclides one beam particle makes on one target nuclide, from an evaluation.

    Attributes: beam (BEAMS key), target (Z, A), emax [MeV], and unknown, the channels (MT) whose
    products are not known, with their cross sections (fission, for example), and elastic_only
    (whether the file gives elastic scattering and no reactions).
    """

    def __init__(self, path):
        self.path = str(path)
        sections = _sections(path)
        header = _Records(sections[(1, 451)])
        za = int(header.cont()[0])
        self.target = (za // 1000, za % 1000)
        header.cont()
        c = header.cont()
        self.emax = c[1] / 1e6
        self.beam = NSUB_BEAMS[int(c[4])]
        beam = BEAMS[self.beam]
        self.total = (self.target[0] + beam.Z, self.target[1] + beam.A)

        channels = {}  # MT: (LR, cross section)
        for (mf, mt), lines in sections.items():
            if mf == 3 and mt not in NOT_CHANNELS:
                r = _Records(lines)
                r.cont()
                c, xs = r.tab1()
                channels[mt] = (int(c[3]), xs)
        for mt, parts in SUMS.items():
            if any(part in channels for part in parts):
                channels.pop(mt, None)

        self.elastic_only = not channels and (3, 3) not in sections
        self._nonelastic = [xs for _, xs in channels.values()]
        if (3, 3) in sections:
            r = _Records(sections[(3, 3)])
            r.cont()
            self._nonelastic = [r.tab1()[1]]

        self.unknown = {}
        self._products = []  # (nuclide, cross section, yield or None)
        self._lists = []  # The channels of _listed: (cross section, [((Z, A), yield)])
        isomers = self._isomers(sections)
        for mt, (breakup, xs) in sorted(channels.items()):
            if mt == 5 or breakup:
                if (6, mt) in sections:
                    self._listed(mt, sections[(6, mt)], xs)
                else:
                    self.unknown[mt] = xs
            elif mt in EMITTED:
                Z = self.total[0] - sum(z for z, _ in EMITTED[mt])
                A = self.total[1] - sum(a for _, a in EMITTED[mt])
                if Z < 0 or A < max(Z, 1):
                    self.unknown[mt] = xs
                    continue
                for z, a in EMITTED[mt]:
                    self._products.append(((z, a, 0), xs, None))
                self._products.append(((Z, A, 0), xs, None))
            else:
                self.unknown[mt] = xs
        # Isomers of the residuals: moved from the ground state (see cross_sections)
        self._isomeric = [
            entry
            for (mf, mt), lines in sections.items()
            if mf == 10 and mt != 5 and (mt in channels or mt in SUMS) and mt in EMITTED
            for entry in self._read_isomers(lines, isomers)
        ]

    def _listed(self, mt, lines, xs):
        """Take the products MF=6 lists for a channel."""
        r = _Records(lines)
        products = []
        for _ in range(int(r.cont()[4])):
            c, yield_ = r.tab1()
            Z, A = divmod(int(c[0]), 1000)
            if A > 0:
                self._products.append(((Z, A, int(c[2])), xs, yield_))
                products.append(((Z, A), yield_))
            ParticleProduction._skip_law(r, int(c[3]), mt)
        self._lists.append((xs, products))

    @staticmethod
    def _isomers(sections):
        """{(Z, A): the level numbers (LFS) of its isomers, in order}, from MF=8 and 10."""
        levels = defaultdict(set)
        for (mf, _), lines in sections.items():
            if mf == 10:
                r = _Records(lines)
                for _ in range(int(r.cont()[4])):
                    c, _ = r.tab1()
                    levels[divmod(int(c[2]), 1000)].add(int(c[3]))
            elif mf == 8:
                r = _Records(lines)
                head = r.cont()
                if int(head[5]) != 1:  # NO: whether the decay data are elsewhere
                    continue
                for _ in range(int(head[4])):
                    c = r.cont()
                    levels[divmod(int(c[0]), 1000)].add(int(c[3]))
        return {za: sorted(found - {0}) for za, found in levels.items()}

    @staticmethod
    def _read_isomers(lines, isomers):
        r = _Records(lines)
        for _ in range(int(r.cont()[4])):
            c, xs = r.tab1()
            Z, A = divmod(int(c[2]), 1000)
            if int(c[3]) > 0:
                yield (Z, A, isomers[(Z, A)].index(int(c[3])) + 1), xs

    def cross_sections(self, E):
        """The production cross section [b] of each nuclide at the beam energies E [MeV], as
        {(Z, A, isomer): array}.

        Free neutrons are left out, and so are the beam's own nuclide and the target's ground
        state: most of those are scattered, not made.
        """
        E = np.atleast_1d(np.asarray(E, dtype=float)) * 1e6
        out = defaultdict(lambda: np.zeros(len(E)))
        for nuclide, xs, yield_ in self._products:
            sigma = xs(E) if yield_ is None else xs(E) * yield_(E)
            for part in UNBOUND.get(nuclide[:2], (nuclide,)):
                out[(*part, 0)[:3]] += sigma
        for nuclide, xs in self._isomeric:
            ground = (*nuclide[:2], 0)
            moved = np.minimum(xs(E), out[ground])
            out[ground] = out[ground] - moved
            out[nuclide] += moved
        beam = BEAMS[self.beam]
        for left_out in ((0, 1, 0), (beam.Z, beam.A, 0), (*self.target, 0)):
            out.pop(left_out, None)
        return {nuclide: sigma for nuclide, sigma in out.items() if np.any(sigma > 0)}

    def gives_isomers(self, Z, A):
        """Whether the evaluation tells any isomer of this nuclide from its ground state."""
        return any(
            nuclide[:2] == (Z, A) and nuclide[2] > 0
            for nuclide, *_ in (*self._products, *self._isomeric)
        )

    def nonelastic_cross_section(self, E):
        """Cross section [b] of all the reactions at the beam energies E [MeV]."""
        E = np.atleast_1d(np.asarray(E, dtype=float)) * 1e6
        return sum((xs(E) for xs in self._nonelastic), np.zeros(len(E)))

    def unbalanced_cross_section(self, E, tables=None, totals=()):
        """The part of the non-elastic cross section [b] at E [MeV] whose products are not known:
        channels without them, and the share of the nucleons that lists of products lack, or
        hold too many of (JENDL-5's p + 18O lists several times too much 14N).

        tables: {(Z, A, isomer): cross section [b] at E} of nuclides given separately, in place of
        the evaluation's. The nucleons they add (or take away) count toward what is missing (or too
        many), as far as it goes. totals: those that include isomers (see replace_cross_sections).
        """
        MeV, E = E, np.atleast_1d(np.asarray(E, dtype=float)) * 1e6
        missing = np.zeros(len(E))
        for xs in self.unknown.values():
            missing += xs(E)
        net = missing.copy()  # Below 0 if too many nucleons are listed
        for xs, products in self._lists:
            listed = sum((A * yield_(E) for (_, A), yield_ in products), np.zeros(len(E)))
            lacking = xs(E) * (1 - listed / self.total[1])
            missing += np.abs(lacking)
            net += lacking
        if tables:
            given = self.cross_sections(MeV)
            replaced = dict(given)
            replace_cross_sections(replaced, tables, totals)
            added = sum(
                (n[1] * (replaced.get(n, 0) - given.get(n, 0)) for n in {**given, **replaced}),
                np.zeros(len(E)),
            )
            helps = np.maximum(added / self.total[1] * np.sign(net), 0)
            missing -= np.minimum(helps, np.abs(net))
        return missing

    def unlisted_residuals(self, E):
        """The nuclei left behind by the particles that lists of products (MT=5) give, where the
        evaluation does not give the nuclei: 7Be where it lists only the triton of 9Be(p,t)7Be.

        Returns {(Z, A): cross section [b] of the particle at E [MeV]}. That is at most a rough
        upper limit for the nucleus, since the particle can also come from a breakup into more
        parts. Nuclei that fall apart at once are left out, and so is the target's own.
        """
        given = {nuclide[:2] for nuclide in self.cross_sections(E)}
        beam = BEAMS[self.beam]
        given |= {self.target, (beam.Z, beam.A)}
        E = np.atleast_1d(np.asarray(E, dtype=float)) * 1e6
        out = defaultdict(lambda: np.zeros(len(E)))
        for xs, products in self._lists:
            for particle, yield_ in products:
                if particle not in (N, P, D, T, H, A):
                    continue
                Z, mass = self.total[0] - particle[0], self.total[1] - particle[1]
                if 1 <= Z <= mass and (Z, mass) not in given and (Z, mass) not in UNBOUND:
                    out[(Z, mass)] += xs(E) * yield_(E)
        return {residual: sigma for residual, sigma in out.items() if np.any(sigma > 0)}


@functools.lru_cache(maxsize=32)
def _load(path, mtime):
    return IsotopeProduction(path)


def load_isotopes(path):
    """Read an evaluation's production of nuclides (cached while the file is unchanged)."""
    return _load(str(path), os.path.getmtime(path))
