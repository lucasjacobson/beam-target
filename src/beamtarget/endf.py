"""Particle production from ENDF-6 evaluations of light-ion reactions (TENDL, ENDF/B, FENDL, ...).

An evaluation file holds, for one beam particle (the projectile) on one target nuclide, the
cross section of each reaction channel (MF=3) and, for each channel, the yield and
energy-angle distribution of every particle it emits (MF=6). This module reads the parts
that describe one emitted particle (nuclear.PARTICLES: neutrons, or photons or light ions):
every channel with that product, summed ("merged") into one production, and the non-elastic
cross section (for the loss of beam particles to nuclear reactions). Elastic scattering of the
beam (MT=2) is never included. What is said of neutrons below holds for light ions too.

Supported distributions (ENDF-102 section 6.2):

- LAW=1, continuum energy-angle: LANG=2 (Kalbach-Mann, with the slope from the systematics,
  NA=1, or given, NA=2), LANG=3 with NA=2 (as TENDL uses it: Kalbach-Mann with the slope
  given), LANG=1 (Legendre) or NA=0 (isotropic); outgoing energies as a histogram (LEP=1) or
  linear (LEP=2); center-of-mass (LCT=2, 3, 4) or lab (LCT=1) frame.
- LAW=2, discrete two-body reactions (such as (p,n) to one level of the residual nucleus):
  Legendre (LANG=0) or tabulated (LANG=12) center-of-mass angular distributions; the
  neutron energy follows from the kinematics, with the channel's Q value (QI in MF=3).
- LAW=3, the same with an isotropic center-of-mass angular distribution.
- LAW=4, the recoil of a two-body reaction (such as the 4He of 7Li(p,a)4He): opposite the
  LAW=2 (or 3) product of the same channel in the center of mass.
- LAW=6, N-body phase space (such as the breakup D(p,np)H): isotropic in the center of mass, with
  the energy distribution sqrt(E') (E_max - E')^(3n/2 - 4) of n particles sharing the available
  energy. E_max is the particle's highest energy by relativistic kinematics, with the channel's Q
  value (ENDF-102 gives its nonrelativistic limit, 1.7% higher for 150 MeV p + D).
- LAW=7, lab-frame angle-energy tables: an outgoing-energy distribution at each of a set of
  lab cosines.

Photons (LAW=1, or LAW=2 for a capture to one level) can have discrete lines as well as a
continuum (ND > 0). They come from levels, at fixed energies, so they are mixed between
incident energies as the evaluation says (INT=1, 2 or 22), and lines are never stretched; they
are converted to the lab exactly, and broadened by the motion of the nucleus that emits them
where it is known (see ParticleProduction._bin_photons and _recoil_speeds). Of the older form of
photon data (MF=12 to 15), what the two charged-particle files that have it use is read, and
anything else refused: isotropic photons given by their multiplicities, as discrete lines or
as the photon of a radiative capture (see ParticleProduction._read_multiplicities).

Where TALYS has no photon energies, TENDL-2025 (and a few other files) puts all the photons of a
channel in one bin from 0 to about 1.5 keV and gives its lines no intensity. These placeholders are left out
(see _drop_placeholders), so those photons are missing instead of having wrong energies.

Between tabulated incident energies, distributions are mixed linearly (INT=2) or by unit base
(INT=22: each stretched to the outgoing-energy range at the wanted energy). Continuum (LAW=1)
distributions are always mixed by unit base, even where the evaluation gives INT=2, as MCNP
does: mixed literally, every feature of a tabulated spectrum (a peak, its upper edge) stays at
the same outgoing energy between tabulated incident energies 1-2 MeV apart, which in a thick
target makes a stripe for each one, and the top of the higher energy's spectrum reaches above
what the reaction can give at the lower beam energies. For 18 MeV protons on thick 9Be
(ENDF/B-VII.0), spectra mixed by unit base match MCNP 6.2's (1e10 histories) in their fine
structure, and literally mixed ones do not; the yields are the same either way. Anything else
is refused with a message naming it.

Reference: ENDF-6 Formats Manual, BNL-203218-2023-INRE (ENDF-102).
"""

import functools
import os
import re

import numba
import numpy as np

from .nuclear import BEAMS, PARTICLES, atom_name, bin_two_body, cm_to_lab, nuclear_mass
from .parallel import in_parallel, threads_set

# ENDF sub-library number (NSUB) of each beam particle's incident data
NSUB_BEAMS = {10010: "p", 10020: "d", 10030: "t", 20030: "h", 20040: "a"}

# TENDL's variants of one evaluation, {beam}-{symbol}{A:03d}{suffix}, such as p-Be009.tendl:
# the same calculation with its channels given separately up to 30 MeV and lumped into MT=5
# above (the standard file), up to 20 or 60 MeV (-s20, -s60), everywhere (-mt), or nowhere
# (-s0). They are not equally complete: in TENDL-2025 the separate channels of -mt (above
# about 30 MeV for p, t, 3He and alpha beams) and of -s60 (from 30 to 60 MeV) cover as little
# as 10-60% of the non-elastic cross section, so the neutrons of the rest are missing, while
# the standard file's separate channels miss up to 22% of it for d + 9Be, where -mt is
# complete. find_evaluation therefore takes the most complete of the standard, -mt and -s60
# files present, and among equally complete ones the first in this order. The lumped
# spectra are used only where no such file is present (-s20, then -s0), because they can be
# wrong for light targets: for p + 9Be at 10 MeV, -s0 gives every neutron the (p,n) shape,
# leaving out the low-energy neutrons of the breakup (p,np) that the separate channels give.
# (Being lumped, -s0 is always complete, so completeness alone would always pick it.)
FILE_SUFFIXES = (".tendl", "-mt.tendl", "-s60.tendl", "-s20.tendl", "-s0.tendl")
NUM_SPLIT = 3  # The first NUM_SPLIT of FILE_SUFFIXES are compared by completeness
# Variants whose uncovered share of the non-elastic cross section (integrated over incident
# energy) differs by less than this count as equally complete
VARIANT_TIE = 0.01

M_NEUTRON = nuclear_mass(0, 1)  # MeV
# CM outgoing-energy pieces of a continuum are narrow enough that their neutrons' lab angle
# changes by at most this many angle bins across a piece (see _cm_energy_step)
CONTINUUM_ANGLE_SHIFT = 0.2
# Samples per tabulated interval for placing the narrow pieces (see _energy_points)
STEP_SAMPLES = 256
# Most pieces any one tabulated interval is cut into (a safeguard on the count from step)
MAX_PIECES_PER_INTERVAL = 4096
# Highest Legendre order kept of the direction of a nucleus that emits photon lines, and the
# number of quadrature points it is calculated with
RECOIL_ORDER, RECOIL_NODES = 30, 64

# Kalbach systematics (ENDF-102 section 6.2.3.2): the factor M of the incident particle.
# Kalbach gives 1 for p and d and 0 for alpha, and never specified t or 3He; they are taken
# as 1 here, like the other hydrogen and light ions (the term only matters at high energy).
KALBACH_M = {"p": 1.0, "d": 1.0, "t": 1.0, "h": 1.0, "a": 0.0}
# The factor m of the emitted particle (by name)
KALBACH_M_EMITTED = {
    "neutron": 0.5, "proton": 1.0, "deuteron": 1.0, "triton": 1.0, "helion": 1.0, "alpha": 2.0,
}  # fmt: skip
# Energy to break each particle into nucleons [MeV] (ENDF-102 Appendix H)
BREAKUP_ENERGY = {(0, 1): 0.0, (1, 1): 0.0, (1, 2): 2.224566, (1, 3): 8.481798,
                  (2, 3): 7.718043, (2, 4): 28.29566}  # fmt: skip

# Reaction sums (MT: the range of channels it is the sum of), left out of the non-elastic
# total when their parts are given
SUMS = {4: range(50, 92), 103: range(600, 650), 104: range(650, 700), 105: range(700, 750),
        106: range(750, 800), 107: range(800, 850)}  # fmt: skip
# The one particle emitted by the channels that emit one (MT: name), besides photons
EJECTILES = {
    mt: name
    for name, total, levels in (
        ("neutron", 4, range(50, 92)),
        ("proton", 103, SUMS[103]),
        ("deuteron", 104, SUMS[104]),
        ("triton", 105, SUMS[105]),
        ("helion", 106, SUMS[106]),
        ("alpha", 107, SUMS[107]),
    )
    for mt in (total, *levels)
}
# Photon lines in a lumped channel (MT=5) that only one reaction with one ejectile can make:
# (beam, target, line [MeV]): ejectile. The 0+ level of 6Li at 3.563 MeV, from 9Be(p,a)
LUMPED_LINES = {("p", (4, 9), 3.563): "alpha"}
# Photon lines [MeV] from levels that live much longer than a recoiling nucleus takes to stop in a
# solid (less than 1 ps), by nucleus (Z, A): in a solid they are emitted at rest, at their own energy.
# 16O at 6.130 MeV has a mean life of 26.6 ps (Tilley et al., Nucl. Phys. A 564 (1993) 1, table 16.13)
LONG_LIVED_LINES = {(8, 16): (6.130,)}
# A photon distribution whose whole continuum is one bin up to at most this energy [MeV], and whose
# lines have at most this probability in all, is a placeholder for data the evaluation does not
# have (see _drop_placeholders). In TENDL-2025 the bin is 0 to 1.5 keV and the lines have none
PLACEHOLDER_TOP, PLACEHOLDER_LINES = 2e-3, 1e-3
# Two-body channels to the ground state of the residual nucleus, which emit no photons
GROUND_STATES = (50, 600, 650, 700, 750, 800)
# Total production of neutrons, photons, p, d, t, 3He, and alphas (MT=201-207): sums over the
# channels weighted by their yields, not reactions of their own
PRODUCTION = range(201, 208)

# Points of the LAW=6 (phase-space) energy distribution, and the least top energy it is given
# [MeV] (where the cross section starts slightly below the threshold of the kinematics)
PHASE_SPACE_POINTS = 201
PHASE_SPACE_MIN_TOP = 1e-6


def _number(field):
    """Read one 11-character ENDF number, such as " 1.234567+3", "-2.5-12" or " 6.01200+ 3"
    (Fortran output can leave a blank between the exponent's sign and its digits)."""
    s = field.replace(" ", "")
    if not s:
        return 0.0
    for i in range(1, len(s)):
        if s[i] in "+-" and s[i - 1] not in "eE":
            return float(s[:i] + "e" + s[i:])
    return float(s)


class _Records:
    """Reads the records of one (MF, MT) section in order."""

    def __init__(self, lines):
        self.lines = lines
        self.i = 0

    def cont(self):
        line = self.lines[self.i]
        self.i += 1
        return [_number(line[k : k + 11]) for k in range(0, 66, 11)]

    def values(self, n):
        out = []
        while len(out) < n:
            line = self.lines[self.i]
            self.i += 1
            out += [_number(line[k : k + 11]) for k in range(0, 66, 11)]
        return out[:n]

    def skip(self, n):
        """Step over n values without reading them (much faster)."""
        self.i += -(-n // 6)  # Six to a line
        if self.i > len(self.lines):
            raise IndexError("the section ends within its data")

    def tab1(self):
        """Return (the CONT values, Tabulated)."""
        c = self.cont()
        nr, n = int(c[4]), int(c[5])
        interp = self.values(2 * nr)
        xy = self.values(2 * n)
        breaks = [int(v) for v in interp[0::2]]
        codes = [int(v) for v in interp[1::2]]
        return c, Tabulated(xy[0::2], xy[1::2], breaks, codes)

    def tab2(self):
        """Return (the CONT values, breakpoints, interpolation codes)."""
        c = self.cont()
        interp = self.values(2 * int(c[4]))
        return c, [int(v) for v in interp[0::2]], [int(v) for v in interp[1::2]]

    def mf3(self):
        """Read an MF=3 section: return (QM [MeV], QI [MeV], cross section)."""
        self.cont()
        c, xs = self.tab1()
        return c[0] / 1e6, c[1] / 1e6, xs


class Tabulated:
    """A TAB1 function y(x) with ENDF interpolation codes (1 histogram, 2 linear-linear,
    3 linear-log, 4 log-linear, 5 log-log, 6 charged-particle); zero outside the tabulated range.

    Code 6 follows the penetrability of the Coulomb barrier at low energies: y = (A / x)
    exp(-B / sqrt(x)), with A and B from the two points around x (ENDF-102 section 0.6.2, for
    a reaction without a threshold, as are all that use it in ENDF/B-VIII.1 and FENDL-3.2c). Where a
    point is zero it is linear, as are codes 4 and 5."""

    def __init__(self, x, y, breaks, codes):
        self.x = np.array(x, dtype=float)
        self.y = np.array(y, dtype=float)
        self.breaks = list(breaks)
        self.codes = list(codes)

    def __call__(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.zeros_like(x)
        if len(self.x) < 2:
            return out
        inside = (x >= self.x[0]) & (x <= self.x[-1])
        i = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, len(self.x) - 2)
        x0, x1, y0, y1 = self.x[i], self.x[i + 1], self.y[i], self.y[i + 1]
        # Interval i runs from point i + 1 to i + 2 (1-based); its region is the first whose
        # last point (breakpoint) is at least i + 2
        region = np.searchsorted(self.breaks, i + 2, side="left").clip(0, len(self.codes) - 1)
        code = np.array(self.codes)[region]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(x1 > x0, (x - x0) / (x1 - x0), 0.0)
            lin = y0 + t * (y1 - y0)
            res = np.where(code == 1, y0, lin)
            logx = np.where((x0 > 0) & (x1 > 0) & (x > 0), np.log(x / x0) / np.log(x1 / x0), t)
            res = np.where(code == 3, y0 + logx * (y1 - y0), res)
            res = np.where((code == 4) & (y0 > 0) & (y1 > 0), y0 * (y1 / y0) ** t, res)
            res = np.where((code == 5) & (y0 > 0) & (y1 > 0), y0 * (y1 / y0) ** logx, res)
            if 6 in self.codes:
                s, s0, s1 = 1 / np.sqrt(x), 1 / np.sqrt(x0), 1 / np.sqrt(x1)
                gamow = y0 * x0 / x * (y1 * x1 / (y0 * x0)) ** ((s0 - s) / (s0 - s1))
                fits = (code == 6) & (y0 > 0) & (y1 > 0) & (x0 > 0) & (x1 > x0)
                res = np.where(fits, gamow, res)
        res = np.where(x == self.x[-1], self.y[-1], res)
        out[inside] = res[inside]
        return out


class _Gapped:
    """A Tabulated that is zero within gaps, [(low, high)]: from each low up to, not including, its
    high."""

    def __init__(self, table, gaps):
        self.table = table
        self.gaps = gaps

    def __call__(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        inside = np.zeros(x.shape, dtype=bool)
        for low, high in self.gaps:
            inside |= (x >= low) & (x < high)
        return np.where(inside, 0.0, self.table(x))


def _sections(path):
    """Return {(MF, MT): [lines]} of an ENDF-6 file."""
    sections = {}
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            if len(line) < 75:
                continue
            try:
                mf, mt = int(line[70:72]), int(line[72:75])
            except ValueError:
                continue
            if mf > 0 and mt > 0:
                sections.setdefault((mf, mt), []).append(line)
    return sections


def separation_energy(Z_c, A_c, Z_x, A_x, particle):
    """Return the separation energy [MeV] of a particle (Z, A) from a compound nucleus
    (Z_c, A_c), leaving (Z_x, A_x), by the mass formula of the Kalbach systematics, without
    pairing or shell terms (ENDF-102 section 6.2.3.2)."""
    N_c, N_x = A_c - Z_c, A_x - Z_x
    return (
        15.68 * (A_c - A_x)
        - 28.07 * ((N_c - Z_c) ** 2 / A_c - (N_x - Z_x) ** 2 / A_x)
        - 18.56 * (A_c ** (2 / 3) - A_x ** (2 / 3))
        + 33.22 * ((N_c - Z_c) ** 2 / A_c ** (4 / 3) - (N_x - Z_x) ** 2 / A_x ** (4 / 3))
        - 0.717 * (Z_c**2 / A_c ** (1 / 3) - Z_x**2 / A_x ** (1 / 3))
        + 1.211 * (Z_c**2 / A_c - Z_x**2 / A_x)
        - BREAKUP_ENERGY[particle]
    )


def _energy_points(energies, f0, lep, max_step, step=None, bounds=False):
    """Split an outgoing-energy distribution (energies [MeV], density f0 [1/MeV], histogram
    for lep 1 or linear for lep 2) into pieces at most max_step [MeV] wide. Return (energy
    of each piece [MeV], its probability, index of the tabulated point below), normalized
    to a total of 1.

    step, if given, is a function of the outgoing energy (array) giving the largest piece
    width wanted there [MeV], where it is narrower than max_step. Each tabulated interval is
    then cut into pieces of equal "count" N, where dN/dE = 1 / step(E), so pieces are
    narrow only where step asks for it. Without step (or where step is at least max_step),
    each interval is cut into equal pieces at most max_step wide.

    With bounds, also return the lowest and highest energy of each piece [MeV].
    """
    e, f = energies, f0
    widths = np.diff(e)
    probs = f[:-1] * widths if lep == 1 else 0.5 * (f[:-1] + f[1:]) * widths
    keep = probs > 0
    n_sub = np.maximum(1, np.ceil(widths / max_step).astype(int))
    # Piece edges as fractions of each interval: equal pieces, unless step asks for more
    fractions = {}
    if step is not None:
        samples = np.linspace(0.0, 1.0, STEP_SAMPLES + 1)
        middles = (samples[:-1] + samples[1:]) / 2
        for i in np.flatnonzero(keep):
            # The widths at the middles of the samples: step can fall to (nearly) zero at an
            # end, such as at zero CM energy, where the count it implies is still finite
            density = 1.0 / np.minimum(step(e[i] + middles * widths[i]), max_step)
            count = np.concatenate(([0.0], np.cumsum(density))) * widths[i] / STEP_SAMPLES
            n = min(int(np.ceil(count[-1])), MAX_PIECES_PER_INTERVAL)
            if n > n_sub[i]:
                n_sub[i] = n
                fractions[i] = np.interp(np.linspace(0, count[-1], n + 1), count, samples)
    n_sub[~keep] = 0
    index = np.repeat(np.arange(len(widths)), n_sub)
    k = np.arange(len(index)) - np.repeat(np.cumsum(n_sub) - n_sub, n_sub)
    lo = k / n_sub[index]
    hi = (k + 1) / n_sub[index]
    for i, edges in fractions.items():  # Unequal pieces
        sel = index == i
        lo[sel], hi[sel] = edges[:-1], edges[1:]
    frac = (lo + hi) / 2
    E = e[index] + frac * widths[index]
    if lep == 1:
        p = probs[index] * (hi - lo)
    else:
        dens = f[index] + frac * (f[index + 1] - f[index])
        p = dens * widths[index] * (hi - lo)
    total = probs.sum()
    p = p / total if total > 0 else p
    if bounds:
        return E, p, index, e[index] + lo * widths[index], e[index] + hi * widths[index]
    return E, p, index


def _cm_energy_step(beta, angle_bin, energy_bin):
    """Return a function giving the widest CM outgoing-energy piece [MeV] that keeps the lab
    angle of its neutrons within CONTINUUM_ANGLE_SHIFT angle bins, at CM energies eps [MeV].

    With the CM moving at speed V (kinetic energy E_c = m_n V^2 / 2 for a neutron) and a
    neutron leaving it at speed u (energy eps) at CM angle theta, the lab angle phi has
    tan phi = u sin theta / (V + u cos theta), and d phi / d eps = sqrt(E_c / eps) sin theta /
    (2 E_lab), with E_lab the neutron's lab energy. It is largest for slow lab neutrons, so the
    piece width is 2 a angle_bin E_lab sqrt(eps / E_c), with E_lab the neutrons' lab energy (or
    the lowest the piece can give, (sqrt(eps) - sqrt(E_c))^2), but at least half an energy bin
    (the angles of the slowest neutrons, all in the lowest bin, need not be finer), and a =
    CONTINUUM_ANGLE_SHIFT.
    Nonrelativistic: the CM moves slowly, so this is only used to choose the piece widths.
    """
    E_c = 0.5 * M_NEUTRON * beta**2
    a = CONTINUUM_ANGLE_SHIFT * angle_bin
    floor = (a / 2) ** 2 * E_c  # Where the formula gives zero: the CM energy is 0

    def step(eps, E_lab=None):
        """eps: CM energies; E_lab: the lab energies of the neutrons in question (default:
        the lowest a piece at eps can give)."""
        eps = np.maximum(eps, 0.0)
        if E_c <= 0:
            return np.full(np.broadcast_shapes(np.shape(eps), np.shape(E_lab)), np.inf)
        if E_lab is None:
            E_lab = (np.sqrt(eps) - np.sqrt(E_c)) ** 2
        E_lab = np.maximum(E_lab, energy_bin / 2)
        return np.maximum(2 * a * E_lab * np.sqrt(eps / E_c), floor)

    return step


@numba.njit(cache=True, nogil=True)
def _integrals_over_bins_all(x, y, starts, histogram, scale, edges):
    """Integrals of tabulated densities f(e) [1/MeV] (histogram, or linear between points)
    over the bins between edges [MeV], for many spectra at once (flattened, see
    _LabTable.flat), with their energies multiplied by scale and densities divided by it:
    exact, with the parts outside the edges added to the first and last bins. Returns an
    array (spectra, bins)."""
    n_bins = len(edges) - 1
    out = np.zeros((len(starts) - 1, n_bins))
    F = np.empty(len(edges))
    for s in range(len(starts) - 1):
        a, b = starts[s], starts[s + 1]
        e = x[a:b] * scale
        f = y[a:b] / scale
        n = b - a
        cum = np.zeros(n)
        for i in range(n - 1):
            w = e[i + 1] - e[i]
            cum[i + 1] = cum[i] + (f[i] * w if histogram[s] else 0.5 * (f[i] + f[i + 1]) * w)
        for k in range(len(edges)):
            xk = min(max(edges[k], e[0]), e[-1])
            i = min(max(np.searchsorted(e, xk, "right") - 1, 0), n - 2)
            t = xk - e[i]
            if histogram[s]:
                F[k] = cum[i] + f[i] * t
            else:
                w = e[i + 1] - e[i]
                slope = (f[i + 1] - f[i]) / w if w > 0 else 0.0
                F[k] = cum[i] + f[i] * t + 0.5 * slope * t * t
        for k in range(n_bins):
            out[s, k] = F[k + 1] - F[k]
        out[s, 0] += F[0]  # Below the first edge
        out[s, n_bins - 1] += cum[n - 1] - F[len(edges) - 1]  # Above the last edge
    return out


@numba.njit(cache=True, nogil=True)
def _bin_cm_pieces(
    out, Eb, lo, hi, prob, interval, energies, f0, lep, mu_mid, sin_mid, beta, gamma,
    E_c, two_a, floor, half_bin, max_pieces, angle_edges, angle_step, e0, inv_width, mass,
):  # fmt: skip
    """Add the pieces of a CM continuum (centers Eb, bounds lo and hi [MeV], probability prob
    in each CM angle cell, already times the weight) into out (lab angle, lab energy), as
    _bin_continuum describes: each (piece, cell) is split into as many equal sub-pieces as
    the lab angle of its neutrons needs (see _cm_energy_step; two_a, floor, and half_bin are
    its 2 a, floor, and half an energy bin), each with its share of the piece (by the
    density at its middle: linear in the tabulated interval for lep 2). angle_edges [rad]
    are the lab angle bin edges; angle_step [rad] their width if even (else 0). mass is the
    emitted particle's [MeV].

    Compiled, and without the GIL, so that several beam energies can run at once in threads.
    """
    n_angles, n_energies = out.shape
    for i in range(len(Eb)):
        eps = Eb[i]
        a, b = lo[i], hi[i]
        width = b - a
        p = np.sqrt(eps * (eps + 2 * mass))
        total = eps + mass
        if lep == 2:
            m = interval[i]
            slope = (f0[m + 1] - f0[m]) / (energies[m + 1] - energies[m])
            middle = f0[m] + slope * (0.5 * (a + b) - energies[m])
        for c in range(mu_mid.shape[0]):
            weight = prob[i, c]
            if weight == 0.0:
                continue
            mu, sin = mu_mid[c], sin_mid[c]
            E_lab = gamma * (total + beta * p * mu) - mass
            n = 1
            if E_c > 0:
                step = max(two_a * max(E_lab, half_bin) * np.sqrt(max(eps, 0.0) / E_c), floor)
                n = min(max(int(np.ceil(width / step)), 1), max_pieces)
            for k in range(n):
                if n == 1:
                    e_k, E_k, share = eps, E_lab, 1.0
                else:
                    e_k = a + width * (k + 0.5) / n
                    p_k = np.sqrt(e_k * (e_k + 2 * mass))
                    E_k = gamma * (e_k + mass + beta * p_k * mu) - mass
                    share = 1.0 / n
                    if lep == 2 and middle > 0:
                        share = (f0[m] + slope * (e_k - energies[m])) / middle / n
                p_k = np.sqrt(e_k * (e_k + 2 * mass))
                angle = np.arctan2(p_k * sin, gamma * (p_k * mu + beta * (e_k + mass)))
                if angle_step > 0:
                    j = min(int(angle / angle_step), n_angles - 1)
                else:
                    j = min(max(np.searchsorted(angle_edges, angle, "right") - 1, 0), n_angles - 1)
                kk = int(np.floor((E_k - e0) * inv_width))
                kk = min(max(kk, 0), n_energies - 1)
                out[j, kk] += weight * share


@numba.njit(cache=True, nogil=True)
def _bin_photon_lines(out, energies, prob, low, high, rows, width, slowest, fastest):
    """Add photon lines (energies [MeV], probability prob in each angle cell) into out (lab
    angle, lab energy bins of width [MeV] from 0). In cell c, which lies in lab angle bin
    rows[c], a line is spread evenly between low[c] and high[c] times its energy (the Doppler
    shift is linear in the CM cosine). One broadened by the recoil of its nucleus is spread
    evenly between slowest[i] and fastest[i] times its energy in the CM (both 1: not
    broadened), taking the middle of the cell's range."""
    last = out.shape[1] - 1
    for i in range(len(energies)):
        for c in range(len(rows)):
            # A line on a bin edge (to rounding) goes in the bin above
            lo, hi = low[c], high[c]
            if fastest[i] > slowest[i]:
                middle = (lo + hi) / 2
                lo, hi = middle * slowest[i], middle * fastest[i]
            a = energies[i] * lo / width + 1e-9
            b = energies[i] * hi / width + 1e-9
            k0, k1 = int(a), int(b)
            if k0 == k1:
                out[rows[c], min(k0, last)] += prob[i, c]
                continue
            for k in range(k0, k1 + 1):
                share = (min(b, k + 1.0) - max(a, float(k))) / (b - a)
                out[rows[c], min(k, last)] += prob[i, c] * share


class _Continuum:
    """LAW=1 at one incident energy: outgoing energies [MeV], f0 [1/MeV] and the angular
    parameters (Kalbach r and maybe a, or Legendre coefficients). For photons, lines holds the
    discrete ones, as a _Continuum whose f0 are probabilities (None: no lines)."""

    def __init__(self, energies, f0, lep, kind, params, lines=None):
        self.energies = energies
        self.f0 = f0
        self.lep = lep
        self.kind = kind  # "kalbach", "legendre" or "isotropic"
        self.params = params
        self.lines = lines

    @property
    def top(self):
        """Highest energy of the continuum, which unit base stretches (0 for lines alone)."""
        return self.energies[-1] if len(self.energies) else 0.0

    @property
    def total(self):
        """The integral of the continuum and the lines."""
        f0, step = self.f0, np.diff(self.energies)
        total = np.sum((f0[:-1] if self.lep == 1 else (f0[:-1] + f0[1:]) / 2) * step)
        return total + (0.0 if self.lines is None else np.sum(self.lines.f0))

    def without_lines(self, chosen):
        """Split off some of the lines (a mask): (the rest, those lines alone, their share of the
        total)."""

        def part(keep):
            x = self.lines
            return _Continuum(x.energies[keep], x.f0[keep], x.lep, x.kind, x.params[keep])

        rest = _Continuum(self.energies, self.f0, self.lep, self.kind, self.params, part(~chosen))
        none = np.zeros(0)
        alone = _Continuum(none, none, 1, "isotropic", np.zeros((0, 0)), part(chosen))
        total = self.total
        share = float(np.sum(alone.lines.f0) / total) if total > 0 else 0.0
        return rest, alone, share

    @property
    def is_placeholder(self):
        """Whether these photons are a placeholder near 0 keV (see PLACEHOLDER_TOP)."""
        if len(self.energies) != 2 or self.top > PLACEHOLDER_TOP:
            return False
        return self.lines is None or np.sum(self.lines.f0) <= PLACEHOLDER_LINES


def _drop_placeholders(incident, dists, unit_base):
    """Leave out the placeholders among a photon product's distributions (_Continuum) at incident
    energies [MeV]. Returns the three without them, and the gaps, [(low, high)] [MeV], where
    only placeholders were given, so the photons are not known.

    Next to a real distribution, that one holds up to the placeholder: many evaluations have one
    at the threshold, where there are no photons yet. Between two placeholders, before one
    that starts the data and is followed by another, and after one that ends them, is a gap.
    """
    bad = np.array([d.is_placeholder for d in dists])
    if not bad.any():
        return incident, dists, unit_base, []
    if bad.all():
        return incident, dists, unit_base, [(0.0, np.inf)]
    gaps = []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], bad.astype(int), [0]))))
    for first, end in zip(edges[::2], edges[1::2]):  # Each run of placeholders
        low = 0.0 if first == 0 else incident[first]
        high = np.inf if end == len(bad) else incident[end - 1]
        if high > low and not (first == 0 and end == 1):
            gaps.append((float(low), float(high)))
    kept = np.flatnonzero(~bad)
    if not isinstance(unit_base, bool):  # The code of the interval that starts at each
        unit_base = unit_base[kept[:-1]]
    return incident[kept], [dists[i] for i in kept], unit_base, gaps


class _TwoBody:
    """LAW=2 at one incident energy: the CM angular distribution of the neutron, as Legendre
    coefficients a_1..a_NL (LANG=0) or a table of (cosine, density) (LANG=12)."""

    def __init__(self, lang, values):
        self.lang = lang
        self.values = np.asarray(values, dtype=float)

    def cumulative(self, x):
        """Probability of a CM cosine between -1 and x (any array shape), normalized so that
        the whole of [-1, 1] has probability 1."""
        x = np.asarray(x, dtype=float)
        if self.lang == 0:
            coeffs = np.concatenate(([1.0], self.values))
            series = np.polynomial.legendre.Legendre(coeffs * (2 * np.arange(len(coeffs)) + 1) / 2)
            return series.integ(lbnd=-1)(x)
        # Tabulated, linear-linear: integrate the piecewise-linear density exactly
        mu, p = self.values[0::2], self.values[1::2]
        cum = np.concatenate(([0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(mu))))
        if cum[-1] <= 0:  # No shape given: isotropic
            return (np.clip(x, -1, 1) + 1) / 2
        x = np.clip(x, mu[0], mu[-1])
        i = np.clip(np.searchsorted(mu, x, side="right") - 1, 0, len(mu) - 2)
        t = x - mu[i]
        slope = (p[i + 1] - p[i]) / np.where(mu[i + 1] > mu[i], mu[i + 1] - mu[i], 1)
        return (cum[i] + p[i] * t + 0.5 * slope * t**2) / cum[-1]


class _Recoil:
    """LAW=4 at one incident energy: the other product of a two-body reaction, given by its
    partner's _TwoBody. The two leave back to back in the CM."""

    def __init__(self, partner):
        self.partner = partner

    def cumulative(self, x):
        """Probability of a CM cosine between -1 and x (see _TwoBody.cumulative)."""
        return 1 - self.partner.cumulative(-np.asarray(x, dtype=float))


class _LabTable:
    """LAW=7 at one incident energy: at each lab cosine (increasing), an outgoing-energy
    distribution (Tabulated, density per unit cosine and MeV)."""

    def __init__(self, cosines, spectra):
        self.cosines = np.asarray(cosines, dtype=float)
        self.spectra = spectra

    @property
    def top(self):
        return max(s.x[-1] for s in self.spectra)

    def angle_weights(self, angle_edges, num_angles):
        """Matrix (output angle bins, tabulated cosines): the weight of each tabulated
        spectrum in each lab angle bin, with the density linear in the cosine between
        tabulated cosines (INT=2). A cell between cosines mu_k and mu_k+1 holds (1 - t) of the
        spectrum at mu_k and t of the one at mu_k+1, integrated over the cell; the cells are
        split at the bin edges, so each lies in one bin. It depends only on the cosines and
        the bins, so it is kept for each set of bins."""
        key = np.asarray(angle_edges, float).tobytes()
        cache = self.__dict__.setdefault("_angle_weights", {})
        if key not in cache:
            edge_angles = np.radians(angle_edges)
            weights = np.zeros((num_angles, len(self.cosines)))
            mu = self.cosines
            for i in range(len(mu) - 1):
                a, b = mu[i], mu[i + 1]
                if b <= a:
                    continue
                theta_a, theta_b = np.arccos(a), np.arccos(b)  # theta_a > theta_b
                inside = edge_angles[(edge_angles > theta_b) & (edge_angles < theta_a)]
                thetas = np.concatenate(([theta_a], np.sort(inside)[::-1], [theta_b]))
                cell_mu = np.cos(thetas)  # Increasing
                lo, hi = cell_mu[:-1], cell_mu[1:]
                # Integrals over the cell of (1 - t) and t, with t = (mu - a) / (b - a)
                t_int = ((hi - a) ** 2 - (lo - a) ** 2) / (2 * (b - a))
                mid = np.degrees(np.arccos(0.5 * (lo + hi)))
                j = np.searchsorted(angle_edges, mid, side="right") - 1
                j = np.clip(j, 0, num_angles - 1)
                np.add.at(weights[:, i], j, (hi - lo) - t_int)
                np.add.at(weights[:, i + 1], j, t_int)
            cache[key] = weights
        return cache[key]

    def flat(self):
        """The spectra as flat arrays, for compiled code: (energies [MeV], densities, start of
        each spectrum in them (and the end), whether each is a histogram)."""
        if not hasattr(self, "_flat"):
            starts = np.concatenate(([0], np.cumsum([len(s.x) for s in self.spectra])))
            self._flat = (
                np.concatenate([np.asarray(s.x, float) for s in self.spectra]),
                np.concatenate([np.asarray(s.y, float) for s in self.spectra]),
                starts.astype(np.int64),
                np.array([set(s.codes) == {1} for s in self.spectra]),
            )
        return self._flat


class _Channel:
    """One reaction channel's particle production: cross section [b] and particle yield vs
    incident energy [eV], and the distributions at the tabulated incident energies [MeV].
    unit_base says how they are mixed between those: True or False for all of them, or the
    interpolation code (1, 2 or 22) of each interval."""

    def __init__(self, mt, law, xs, yield_, frame, incident, distributions, unit_base, q=0.0):
        self.mt = mt
        self.law = law
        self.xs = xs
        self.yield_ = yield_
        self.frame = frame  # "cm" or "lab"
        self.incident = incident
        self.distributions = distributions
        self.unit_base = unit_base
        self.q = q  # QI [MeV], for two-body channels
        self.partner = None  # For photons: the channel's LAW=2 (incident, distributions)
        self.gaps = []  # For photons: beam energies [(low, high)] [MeV] with only placeholders

    def production(self, E):
        """Production cross section [b] at incident energy E [MeV]."""
        return float(self.xs(E * 1e6)[0] * self.yield_(E * 1e6)[0])

    def mixture(self, E):
        """Return [(weight, distribution, energy scale)]: the distribution at E [MeV] as a
        mixture of the two tabulated ones around it (INT=2), each with the factor its
        outgoing energies are stretched by (1, or for unit base, INT=22, the ratio of the
        interpolated to its own top outgoing energy)."""
        inc = self.incident
        if E <= inc[0]:
            return [(1.0, self.distributions[0], 1.0)]
        if E >= inc[-1]:
            return [(1.0, self.distributions[-1], 1.0)]
        k = np.searchsorted(inc, E, side="right") - 1
        w = (E - inc[k]) / (inc[k + 1] - inc[k])
        lo, hi = self.distributions[k], self.distributions[k + 1]
        unit_base = self.unit_base
        if not isinstance(unit_base, bool):  # A code for each interval
            if unit_base[k] == 1:  # Histogram: the lower one holds up to the next
                return [(1.0, lo, 1.0)]
            unit_base = unit_base[k] == 22
        if not unit_base or self.law == 2:
            return [(1 - w, lo, 1.0), (w, hi, 1.0)]
        top = (1 - w) * lo.top + w * hi.top
        return [(1 - w, lo, top / lo.top if lo.top > 0 else 1.0),
                (w, hi, top / hi.top if hi.top > 0 else 1.0)]  # fmt: skip


class _PhaseSpaceChannel(_Channel):
    """A LAW=6 channel: the particle and n - 1 other bodies sharing the available energy by phase
    space, isotropic in the center of mass, with its CM energies E' distributed as
    sqrt(E') (E_max - E')^(3n/2 - 4) up to E_max (ENDF-102, LAW=6). The shape is the same
    at every beam energy, so one distribution, tabulated on [0, 1], is stretched to E_max."""

    def __init__(self, mt, xs, yield_, bodies, masses, mass, q):
        # Points even in t with x = sin^2 t: close together at both ends, where the
        # distribution can rise as a square root
        x = np.sin(np.linspace(0, np.pi / 2, PHASE_SPACE_POINTS)) ** 2
        x[-1] = 1.0
        f = np.sqrt(x) * (1 - x) ** (1.5 * bodies - 4)
        shape = _Continuum(x, f, 2, "isotropic", np.empty((len(x), 0)))
        super().__init__(mt, 6, xs, yield_, "cm", np.array([0.0]), [shape], True, q=q)
        self.masses = masses  # Beam and target [MeV]
        self.mass = mass  # The particle [MeV]

    def top(self, E):
        """The particle's highest CM energy [MeV] at beam energy E [MeV]: when the other bodies
        recoil together, with the mass left by the Q value."""
        m1, m2 = self.masses
        rest = m1 + m2 - self.mass - self.q
        s = (m1 + m2) ** 2 + 2 * m2 * E
        top = (s + self.mass**2 - rest**2) / (2 * np.sqrt(s)) - self.mass
        return max(top, PHASE_SPACE_MIN_TOP)

    def mixture(self, E):
        return [(1.0, self.distributions[0], self.top(E))]


class ParticleProduction:
    """The production of one emitted particle (a name of nuclear.PARTICLES) by one beam particle
    on one target nuclide, from an ENDF-6 evaluation, with every channel that gives it merged.

    Attributes: particle (nuclear.Particle), beam (BEAMS key), target (Z, A), awr (target mass / neutron mass), awi
    (projectile mass / neutron mass), emax [MeV] (top of the evaluation), channels (list of
    _Channel), nonelastic (Tabulated [b] vs incident energy [eV]), channel_sum (the same,
    summed over the explicit channels; less than nonelastic if channels are missing),
    elastic_only (whether the file gives elastic scattering and no reactions), path.
    """

    def __init__(self, path, particle="neutron"):
        self.path = str(path)
        self.particle = PARTICLES[particle]
        self.mass = self.particle.mass  # MeV
        sections = _sections(path)
        if (1, 451) not in sections:
            raise ValueError(f"{path}: not an ENDF-6 file (no MF=1, MT=451 header)")
        r = _Records(sections[(1, 451)])
        c1 = r.cont()
        r.cont()
        c3 = r.cont()
        za = int(c1[0])
        self.target = (za // 1000, za % 1000)
        self.awr = c1[1]
        self.awi = c3[0]
        self.emax = c3[1] / 1e6
        nsub = int(c3[4])
        if nsub not in NSUB_BEAMS:
            raise ValueError(f"{path}: incident particle (NSUB {nsub}) is not one of the beams")
        self.beam = NSUB_BEAMS[nsub]

        mf3 = {mt: _Records(lines).mf3() for (mf, mt), lines in sections.items() if mf == 3}
        present = set(mf3)
        redundant = {mt for mt, parts in SUMS.items() if present & set(parts)}
        mf6 = sorted(mt for mf, mt in sections if mf == 6)
        has_levels = any(50 <= mt <= 91 for mt in mf6)

        self.channels = []
        for mt in mf6:
            if mt == 2 or (mt == 4 and has_levels):  # Elastic; or a sum of the level channels
                continue
            self.channels.extend(self._read_channels(mt, sections[(6, mt)], mf3))
        if particle == "photon":
            in_mf6 = {c.mt for c in self.channels}
            for mf, mt in sorted(sections):
                if mf in (12, 13) and mt not in in_mf6:
                    self.channels.extend(self._read_multiplicities(mf, mt, sections, mf3))
        # A sum (such as MT=103) whose parts give the particle too would count it twice
        giving = {c.mt for c in self.channels}
        self.channels = [
            c for c in self.channels if not (c.mt in SUMS and giving & set(SUMS[c.mt]))
        ]

        self.parts = {
            mt: xs
            for mt, (_, _, xs) in mf3.items()
            if mt not in (1, 2, 3) and mt not in redundant and mt not in PRODUCTION
        }
        parts = list(self.parts.values())
        self.elastic_only = not parts and 3 not in mf3
        grid = np.unique(np.concatenate([p.x for p in parts])) if parts else np.array([0.0, 1.0])
        total = sum((p(grid) for p in parts), np.zeros(len(grid)))
        self.channel_sum = Tabulated(grid, total, [len(grid)], [2])
        self.nonelastic = mf3[3][2] if 3 in mf3 else self.channel_sum

    def _read_channels(self, mt, lines, mf3):
        """Return a _Channel for each product of an MF=6 section that is the particle (none,
        one, or several: an evaluation can list the neutrons more than once, each over its own range
        of incident energies, as FENDL-3.2c p + 7Li does below and above 10 MeV)."""
        r = _Records(lines)
        head = r.cont()
        lct, nk = int(head[3]), int(head[4])
        channels = []
        # The section's two-body product, for a LAW=4 recoil and the photons: its law, and where
        # its data start
        partner_law, two_body_at = None, None
        for _ in range(nk):
            c, yield_ = r.tab1()
            zap, law = int(c[0]), int(c[3])
            if law in (2, 3):
                partner_law, two_body_at = law, r.i
            if zap != self.particle.zap:
                self._skip_law(r, law, mt)
                continue
            if mt not in mf3:
                raise ValueError(
                    f"{self.path}: MT={mt} has {self.particle.plural} but no cross section"
                )
            _, qi, xs = mf3[mt]
            frame = "lab" if lct == 1 else "cm"
            if law == 1:
                incident, dists, unit_base = self._read_law1(r, mt)
            elif law == 2:
                incident, dists, unit_base = self._read_law2(r, mt)
                frame = "cm"  # LAW=2 is always in the center-of-mass frame
            elif law == 3:  # Two-body and isotropic (no data): LAW=2 with no Legendre terms
                incident, dists, unit_base = self._isotropic()
                law, frame = 2, "cm"
            elif law == 6:
                bodies = int(r.cont()[5])
                if bodies not in (3, 4, 5):
                    raise NotImplementedError(f"{self.path}: MT={mt} LAW=6 has {bodies} bodies")
                masses = (BEAMS[self.beam].mass, nuclear_mass(*self.target))
                channels.append(_PhaseSpaceChannel(mt, xs, yield_, bodies, masses, self.mass, qi))
                continue
            elif law == 4 and two_body_at is not None:  # No data of its own
                incident, dists, unit_base = self._read_partner(r, mt, partner_law, two_body_at)
                dists = [_Recoil(d) for d in dists]
                law, frame = 2, "cm"  # From here on, a two-body product like any other
            elif law == 7:
                incident, dists, unit_base = self._read_law7(r, mt)
                frame = "lab"
            else:
                raise NotImplementedError(
                    f"{self.path}: MT={mt} {self.particle.plural} use LAW={law}; only LAW=1, 2, "
                    "3, 4 (with its two-body partner), 6 and 7 are supported"
                )
            gaps = []
            if law == 1 and self.particle.name == "photon":
                incident, dists, unit_base, gaps = _drop_placeholders(incident, dists, unit_base)
                if gaps:
                    yield_ = _Gapped(yield_, [(a * 1e6, b * 1e6) for a, b in gaps])
            channels.append(_Channel(mt, law, xs, yield_, frame, incident, dists, unit_base, q=qi))
            channels[-1].gaps = gaps
        if self.particle.name == "photon" and mt in EJECTILES and two_body_at is not None:
            incident, dists, _ = self._read_partner(r, mt, partner_law, two_body_at)
            for channel in channels:
                channel.partner = (incident, dists)
        return channels

    @staticmethod
    def _isotropic():
        """The data of LAW=3, in the form _read_law2 returns: LAW=2 with no Legendre terms."""
        return np.array([0.0]), [_TwoBody(0, [])], False

    def _read_partner(self, r, mt, law, at):
        """The data of a section's two-body product (LAW=2 or 3), which start at record at;
        the reader stays where it is."""
        if law == 3:
            return self._isotropic()
        here, r.i = r.i, at
        data = self._read_law2(r, mt)
        r.i = here
        return data

    def _read_multiplicities(self, mf, mt, sections, mf3):
        """Return a _Channel for each photon of a reaction whose photons are in MF=12, 14 and 15
        (ENDF-102 chapters 12, 14 and 15) instead of MF=6.

        A discrete photon (LF=2) is a line at its energy in the center of mass, like the lines
        of LAW=1. The photon of a radiative capture (MT=102) is given as a continuous spectrum
        (LF=1, in MF=15), which can only hold it as a narrow peak at each tabulated incident
        energy: ENDF/B-VIII.1's p + T has two, at 100 eV and 20 MeV, the second 1.2 MeV above
        what the reaction can give. It is calculated from the kinematics and Q value instead,
        as a two-body reaction to the ground state.
        """

        def refuse(what):
            raise NotImplementedError(f"{self.path}: MT={mt} photons (MF={mf}) {what}")

        if mf != 12:
            refuse("are given by production cross sections, which are not supported")
        if mt not in mf3:
            refuse("have no cross section")
        r = _Records(sections[(12, mt)])
        head = r.cont()
        if int(head[2]) != 1:
            refuse(f"use LO={int(head[2])}; only 1 (multiplicities) is supported")
        if (14, mt) not in sections or int(_Records(sections[(14, mt)]).cont()[2]) != 1:
            refuse("are not isotropic (LI=1 in MF=14), which is all that is supported")
        _, qi, xs = mf3[mt]
        count = int(head[4])
        if count > 1:
            r.tab1()  # The sum of the photons that follow
        channels = []
        partner = None
        if mt in EJECTILES and (6, mt) in sections:
            partner = self._two_body_partner(mt, sections[(6, mt)])
        for _ in range(count):
            c, yield_ = r.tab1()
            energy, primary, kind = c[0] / 1e6, int(c[2]) == 2, int(c[3])
            if kind == 2 and not primary:
                none = np.zeros((1, 0))
                line = _Continuum(np.array([energy]), np.ones(1), 1, "isotropic", none)
                dist = _Continuum(np.zeros(0), np.zeros(0), 1, "isotropic", none[:0], line)
                law, incident = 1, np.array([xs.x[0] / 1e6])
            elif kind == 1 and mt == 102 and count == 1 and self._one_peak(sections, mt):
                law, incident, dist = 2, np.array([xs.x[0] / 1e6]), _TwoBody(0, [])
            else:
                refuse("are neither discrete lines nor the one photon of a radiative capture")
            channels.append(_Channel(mt, law, xs, yield_, "cm", incident, [dist], False, q=qi))
            channels[-1].partner = partner
        return channels

    def _two_body_partner(self, mt, lines):
        """The (incident energies, distributions) of the LAW=2 or 3 product of an MF=6 section,
        or None if it has none."""
        r = _Records(lines)
        for _ in range(int(r.cont()[4])):
            c, _ = r.tab1()
            if int(c[3]) in (2, 3):
                return self._read_partner(r, mt, int(c[3]), r.i)[:2]
            self._skip_law(r, int(c[3]), mt)
        return None

    @staticmethod
    def _one_peak(sections, mt):
        """Whether every spectrum of an MF=15 section is one peak narrower than 1% of its
        energy: a single photon energy, as in the capture to one level."""
        if (15, mt) not in sections:
            return False
        r = _Records(sections[(15, mt)])
        if int(r.cont()[4]) != 1:
            return False
        c, _ = r.tab1()
        if int(c[3]) != 1:  # LF
            return False
        c, _, _ = r.tab2()
        for _ in range(int(c[5])):
            _, g = r.tab1()
            x = g.x[np.flatnonzero(g.y > 0)]
            if len(x) == 0 or g.x[-1] - g.x[0] > 0.01 * x[-1]:
                return False
        return True

    def _incident_interpolation(self, codes, mt):
        if set(codes) <= {2}:
            return False
        if set(codes) <= {2, 22}:
            return 22 in codes
        raise NotImplementedError(
            f"{self.path}: MT={mt} interpolates between incident energies with INT={codes}; "
            "only 2 (linear-linear) and 22 (unit base) are supported"
        )

    def _read_law1(self, r, mt):
        c, breaks, codes = r.tab2()
        lang, lep, ne = int(c[2]), int(c[3]), int(c[5])
        photon = self.particle.name == "photon"
        if photon and set(codes) <= {1, 2, 22}:
            # As the evaluation says: the code of each interval (interval k ends at the
            # 1-based point k + 2)
            region = np.searchsorted(breaks, np.arange(ne - 1) + 2).clip(0, len(codes) - 1)
            unit_base = np.array(codes)[region]
        else:
            # Always by unit base, even where the evaluation says INT=2, as MCNP does (see the
            # module docstring)
            self._incident_interpolation(codes, mt)
            unit_base = True
        if lep not in (1, 2):
            raise NotImplementedError(f"{self.path}: MT={mt} uses LEP={lep}")
        incident, dists = [], []
        for _ in range(ne):
            cc = r.cont()
            E, nd, na, nw, nep = cc[1], int(cc[2]), int(cc[3]), int(cc[4]), int(cc[5])
            values = np.array(r.values(nw)).reshape(nep, na + 2)
            if nd and not photon:
                raise NotImplementedError(
                    f"{self.path}: MT={mt} has discrete outgoing energies (ND={nd})"
                )
            if na and lang not in ((1,) if photon else (1, 2, 3)):
                raise NotImplementedError(f"{self.path}: MT={mt} uses LANG={lang}")
            if lang == 3 and na != 2:
                raise NotImplementedError(f"{self.path}: MT={mt} uses LANG=3 with NA={na}")
            kind = "isotropic" if na == 0 else {1: "legendre", 2: "kalbach", 3: "kalbach"}[lang]
            lines = None
            if nd:  # Discrete photons come first, with probabilities instead of densities
                if np.any(values[:nd, 0] < 0):
                    raise NotImplementedError(
                        f"{self.path}: MT={mt} has primary photons (negative energies)"
                    )
                first, values = values[:nd], values[nd:]
                lines = _Continuum(first[:, 0] / 1e6, first[:, 1], lep, kind, first[:, 2:])
            # Per eV to per MeV: f0, and the Legendre coefficients of photons, which are
            # used as densities too (see _bin_photons)
            params = values[:, 2:] * 1e6 if photon else values[:, 2:]
            dists.append(
                _Continuum(values[:, 0] / 1e6, values[:, 1] * 1e6, lep, kind, params, lines)
            )
            incident.append(E / 1e6)
        return np.array(incident), dists, unit_base

    def _read_law2(self, r, mt):
        c, _, codes = r.tab2()
        self._incident_interpolation(codes, mt)
        incident, dists = [], []
        for _ in range(int(c[5])):
            cc = r.cont()
            lang, nw = int(cc[2]), int(cc[4])
            values = r.values(nw)
            if lang not in (0, 12):
                raise NotImplementedError(
                    f"{self.path}: MT={mt} two-body angular distribution LANG={lang}; only 0 "
                    "(Legendre) and 12 (linear table) are supported"
                )
            dists.append(_TwoBody(lang, values))
            incident.append(cc[1] / 1e6)
        return np.array(incident), dists, False

    def _read_law7(self, r, mt):
        c, _, codes = r.tab2()
        unit_base = self._incident_interpolation(codes, mt)
        incident, dists = [], []
        for _ in range(int(c[5])):
            cm, _, mu_codes = r.tab2()
            if set(mu_codes) - {2}:
                raise NotImplementedError(f"{self.path}: MT={mt} LAW=7 cosine INT={mu_codes}")
            cosines, spectra = [], []
            for _ in range(int(cm[5])):
                cc, f = r.tab1()
                if set(f.codes) not in ({1}, {2}):  # All histogram or all linear-linear
                    raise NotImplementedError(f"{self.path}: MT={mt} LAW=7 energy INT={f.codes}")
                cosines.append(cc[1])
                spectra.append(Tabulated(f.x / 1e6, f.y * 1e6, f.breaks, f.codes))
            dists.append(_LabTable(cosines, spectra))
            incident.append(cm[1] / 1e6)
        return np.array(incident), dists, unit_base

    @staticmethod
    def _skip_law(r, law, mt):
        """Step over the law-dependent data of a product that is not wanted."""
        if law in (0, 3, 4) or law < 0:
            return
        if law in (1, 2, 5):
            c, _, _ = r.tab2()
            for _ in range(int(c[5])):
                cc = r.cont()
                r.skip(int(cc[4]))
        elif law == 6:
            r.cont()
        elif law == 7:
            c, _, _ = r.tab2()
            for _ in range(int(c[5])):
                c2, _, _ = r.tab2()
                for _ in range(int(c2[5])):
                    c3 = r.cont()
                    r.skip(2 * int(c3[4]))
                    r.skip(2 * int(c3[5]))
        else:
            raise NotImplementedError(f"MT={mt}: a product uses LAW={law}")

    # --- Cross sections --------------------------------------------------------------------

    def production_cross_section(self, E):
        """Production cross section [b] (particles per reaction times cross section, summed over
        the channels) at incident energy E [MeV]."""
        return sum(ch.production(E) for ch in self.channels)

    def nonelastic_cross_section(self, E):
        """Cross section [b] for removing a beam particle by a nuclear reaction at E [MeV]."""
        return self.nonelastic(np.asarray(E) * 1e6)

    def missing_fraction(self, E):
        """Fraction of the non-elastic cross section at E [MeV] not covered by the explicit
        channels (0 for a complete file; their neutrons would be missing)."""
        total = self.nonelastic(E * 1e6)[0]
        if total <= 0 or self.nonelastic is self.channel_sum:
            return 0.0
        return max(0.0, 1 - self.channel_sum(E * 1e6)[0] / total)

    def silent_fraction(self, E):
        """Fraction of the non-elastic cross section at E [MeV] in explicit channels that give
        none of the particle, not counting those to the ground state of the residual nucleus
        (GROUND_STATES). For photons, an estimate of how much the evaluation leaves out: a
        channel that leaves an excited nucleus emits some, unless the nucleus breaks up."""
        total = self.nonelastic(E * 1e6)[0]
        if total <= 0:
            return 0.0
        giving = {c.mt for c in self.channels}
        giving |= {mt for s, parts in SUMS.items() if s in giving for mt in parts}
        return sum(
            float(xs(E * 1e6)[0])
            for mt, xs in self.parts.items()
            if mt not in giving and mt not in GROUND_STATES
        ) / float(total)

    def placeholder_fraction(self, E, E_min=None):
        """Fraction of the non-elastic cross section at E [MeV], or integrated from E_min to E, in
        channels whose photons are only placeholders there, and so left out (see
        _drop_placeholders), not counting those to the ground state (GROUND_STATES)."""
        gaps = {c.mt: c for c in self.channels if c.gaps and c.mt not in GROUND_STATES}
        if not gaps:
            return 0.0
        if E_min is None or E_min >= E:
            energies, weights = np.array([float(E)]), np.ones(1)
        else:
            edges = np.linspace(E_min, E, 401)
            energies, weights = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
        total = np.sum(self.nonelastic(energies * 1e6) * weights)
        if total <= 0:
            return 0.0
        dropped = 0.0
        for channel in gaps.values():
            inside = np.zeros(len(energies), dtype=bool)
            for low, high in channel.gaps:
                inside |= (energies >= low) & (energies < high)
            dropped += np.sum(channel.xs(energies * 1e6) * weights * inside)
        # The channels can add up to more than the total where it is interpolated near thresholds
        return min(1.0, float(dropped / total))

    def missing_share(self, E_max=None):
        """Share of the non-elastic cross section not covered by the explicit channels,
        integrated over incident energy up to E_max [MeV] (default: the top of the
        evaluation); 0 for a complete file."""
        if self.nonelastic is self.channel_sum:
            return 0.0
        top = (self.emax if E_max is None else min(E_max, self.emax)) * 1e6
        grid = np.union1d(self.nonelastic.x, self.channel_sum.x)
        grid = np.append(grid[grid < top], top)
        total = self.nonelastic(grid)
        gap = np.maximum(0.0, total - self.channel_sum(grid))
        dx = np.diff(grid)
        whole = np.sum(0.5 * (total[1:] + total[:-1]) * dx)
        return float(np.sum(0.5 * (gap[1:] + gap[:-1]) * dx) / whole) if whole > 0 else 0.0

    def kalbach_slope(self, E_a, E_b):
        """The Kalbach-Mann slope a for particles emitted with CM energy E_b [MeV] (array)
        by the beam at lab energy E_a [MeV] (ENDF-102 section 6.2.3.2)."""
        beam = BEAMS[self.beam]
        Z_a, A_a = beam.Z, beam.A
        Z_t, A_t = self.target
        Z_c, A_c = Z_t + Z_a, A_t + A_a
        eps_a = E_a * self.awr / (self.awr + self.awi)
        b = self.particle
        awr_b = self.mass / M_NEUTRON
        awr_B = self.awr + self.awi - awr_b
        eps_b = np.asarray(E_b) * (awr_B + awr_b) / awr_B
        S_a = separation_energy(Z_c, A_c, Z_t, A_t, (Z_a, A_a))
        S_b = separation_energy(Z_c, A_c, Z_c - b.Z, A_c - b.A, (b.Z, b.A))
        e_a = eps_a + S_a
        e_b = eps_b + S_b
        x1 = min(e_a, 130.0) * e_b / e_a
        x3 = min(e_a, 41.0) * e_b / e_a
        M, m = KALBACH_M[self.beam], KALBACH_M_EMITTED[b.name]
        return 0.04 * x1 + 1.8e-6 * x1**3 + 6.7e-7 * M * m * x3**4

    # --- Lab-frame spectra -----------------------------------------------------------------

    def _boost(self, E):
        """Return (beta, gamma) of the beam + target center of mass at beam energy E [MeV]."""
        m1, m2 = BEAMS[self.beam].mass, nuclear_mass(*self.target)
        p1 = np.sqrt(E * (E + 2 * m1))
        beta = p1 / (E + m1 + m2)
        return beta, 1 / np.sqrt(1 - beta**2)

    def _recoil_speeds(self, channel, lines, E):
        """Speed (v/c, in the center of mass) of the nucleus that emits each photon line of a
        channel at beam energy E [MeV]; 0 where it is not known, or below its threshold.

        It is known for a channel that emits one particle (EJECTILES), by two-body kinematics.
        In a channel for one level (LAW=2), the residual nucleus is in that level; in one that
        sums the levels, it is taken to be in the lowest that can emit the line, at the line's
        own energy (exact for a line to the ground state, a little fast for a cascade).
        """
        speeds = np.zeros(len(lines.energies))
        if channel.frame != "cm":
            return speeds
        m1, m2 = BEAMS[self.beam].mass, nuclear_mass(*self.target)
        s = (m1 + m2) ** 2 + 2 * m2 * E
        for i, line in enumerate(lines.energies):
            name = EJECTILES.get(channel.mt)
            if channel.mt == 5:
                for (beam, target, energy), ejectile in LUMPED_LINES.items():
                    if (beam, target) == (self.beam, self.target) and abs(line - energy) < 0.01:
                        name = ejectile
            if name is None:
                continue
            ejectile = PARTICLES[name]
            m3 = ejectile.mass
            if channel.partner is not None:
                m4 = m1 + m2 - m3 - channel.q
            else:
                Z = BEAMS[self.beam].Z + self.target[0] - ejectile.Z
                A = BEAMS[self.beam].A + self.target[1] - ejectile.A
                m4 = nuclear_mass(Z, A) + line
            if s > (m3 + m4) ** 2:
                p = np.sqrt((s - (m3 + m4) ** 2) * (s - (m3 - m4) ** 2) / (4 * s))
                speeds[i] = p / np.hypot(p, m4)
        return speeds

    def _stopped_lines(self, channel, lines):
        """Which photon lines of a channel come from a nucleus that stops before it emits them, in
        a solid (see LONG_LIVED_LINES). In a lumped channel the nucleus is not known: a line of
        that energy is taken to be its own if the nucleus is among those the reaction can leave."""
        beam = BEAMS[self.beam]
        Z, A = beam.Z + self.target[0], beam.A + self.target[1]
        ejectile = PARTICLES[EJECTILES[channel.mt]] if channel.mt in EJECTILES else None
        stopped = np.zeros(len(lines.energies), dtype=bool)
        for (z, a), energies in LONG_LIVED_LINES.items():
            if ejectile is not None:
                possible = (Z - ejectile.Z, A - ejectile.A) == (z, a)
            else:
                possible = channel.mt == 5 and 0 <= Z - z <= 2 and 0 <= A - a <= 4
            if possible:
                for energy in energies:
                    stopped |= np.abs(lines.energies - energy) < 0.01
        return stopped

    @staticmethod
    def _recoil_moments(partner, E):
        """Legendre moments a_l (a_0 = 1) of the CM direction of the nucleus left by a two-body
        channel at E [MeV], opposite its ejectile, whose LAW=2 data are partner: just a_0 if
        partner is None (isotropic)."""
        if partner is None:
            return np.ones(1)
        incident, dists = partner
        k = int(np.clip(np.searchsorted(incident, E, side="right") - 1, 0, len(incident) - 1))
        k1 = min(k + 1, len(incident) - 1)
        t = np.clip((E - incident[k]) / (incident[k1] - incident[k]), 0, 1) if k1 > k else 0.0
        x, weights = np.polynomial.legendre.leggauss(RECOIL_NODES)
        F = (1 - t) * dists[k].cumulative(x) + t * dists[k1].cumulative(x)
        moments = [1.0]
        for order in range(1, RECOIL_ORDER + 1):  # By parts: P_l(1) minus the integral of P_l' F
            slope = np.polynomial.legendre.Legendre.basis(order).deriv()(x)
            moments.append((-1) ** order * (1 - np.sum(weights * slope * F)))
        moments = np.array(moments)
        used = np.flatnonzero(np.abs(moments) > 1e-6)[-1]
        return moments[: used + 1]

    @property
    def has_two_body(self):
        """Whether any channel is two-body (LAW=2 or 3: discrete levels; law is 2 for both)."""
        return any(c.law == 2 for c in self.channels)

    def lab_spectrum(
        self,
        E,
        angle_edges,
        energy_edges,
        num_cm_angles=720,
        max_step=None,
        two_body=True,
        laws=None,
        cache=None,
        solid=False,
    ):
        """Return the neutron production cross section [b] in each (lab angle, lab energy)
        bin at beam energy E [MeV], and the total [b].

        Args:
            E: Beam (lab) energy [MeV].
            angle_edges: Lab emission-angle bin edges [deg], from 0 to 180.
            energy_edges: Lab neutron-energy bin edges [MeV], evenly spaced.
            num_cm_angles: Number of angle cells (even in angle) over which each continuum
                distribution is integrated exactly and placed at its middle angle.
            max_step: Largest outgoing-energy step [MeV] at which continuum distributions
                are split (default: half an output energy bin).
            two_body: Include the two-body (LAW=2) channels; leave them out to calculate
                them separately with two_body_spectrum.
            laws: Only the other channels with these LAW numbers (default: all of them).
            solid: Whether the target is a solid, in which nuclei that live long enough stop
                before they emit their photons (see LONG_LIVED_LINES).
            cache: A dict kept between calls for the same mesh (such as the beam energies of
                one case), holding lab-frame tables (LAW=7) already binned on the mesh: they
                do not depend on the beam energy, so each is binned once.

        Each piece of each distribution (outgoing energy, angle cell) is converted to the
        lab (boosted from the center of mass of beam + target with relativistic kinematics,
        unless given in the lab) and added to the lab bin it lands in. The total is exact:
        the bins add up to the production cross section; the placement is good to about the
        size of the pieces. The two-body channels are binned exactly (see two_body_spectrum).
        """
        angle_edges = np.asarray(angle_edges, dtype=float)
        energy_edges = np.asarray(energy_edges, dtype=float)
        width = energy_edges[1] - energy_edges[0]
        shape = (len(angle_edges) - 1, len(energy_edges) - 1)
        if max_step is None:
            max_step = width / 2
        out = np.zeros(shape)
        beta, gamma = self._boost(E)
        theta_edges = np.linspace(0, np.pi, num_cm_angles + 1)
        mu_edges = np.cos(theta_edges)  # Decreasing
        mu_mid = np.cos(0.5 * (theta_edges[:-1] + theta_edges[1:]))
        grid = (angle_edges, energy_edges, width, shape)

        total = 0.0
        for channel in self.channels:
            if channel.law == 2 or (laws is not None and channel.law not in laws):
                continue  # Two-body channels: below, with two_body_spectrum
            sigma = channel.production(E)
            if sigma <= 0:
                continue
            for weight, dist, scale in channel.mixture(E):
                if weight <= 0:
                    continue
                w = sigma * weight
                if channel.law == 7:
                    out += self._bin_lab_table(dist, scale, w, grid, cache)
                elif self.particle.name == "photon":
                    recoil, left = None, w
                    if solid and dist.lines is not None:
                        stopped = self._stopped_lines(channel, dist.lines)
                        if stopped.any():
                            dist, still, share = dist.without_lines(stopped)
                            out += self._bin_photons(
                                still, 1.0, w * share, "lab", beta, gamma, num_cm_angles, grid
                            )
                            left = w * (1 - share)
                    if dist.lines is not None:
                        recoil = (
                            self._recoil_speeds(channel, dist.lines, E),
                            self._recoil_moments(channel.partner, E),
                        )
                    out += self._bin_photons(
                        dist, scale, left, channel.frame, beta, gamma, num_cm_angles, grid, recoil
                    )
                else:
                    out += self._bin_continuum(
                        dist,
                        scale,
                        w,
                        E,
                        channel.frame,
                        beta,
                        gamma,
                        mu_edges,
                        mu_mid,
                        max_step,
                        grid,
                    )
                total += w
        if two_body and self.has_two_body:
            lines, sigma = self.two_body_spectrum([E], [1.0], [0], 1, angle_edges, energy_edges)
            out += lines[0]
            total += sigma[0]
        return out, total

    def two_body_spectrum(self, E, weights, rows, num_rows, angle_edges, energy_edges):
        """Bin the neutrons of the two-body (LAW=2) channels (see _two_body_rows), sharing the
        output position rows out between threads (see parallel.set_parallel): each thread
        fills its own block of rows, so the results do not depend on the threads."""
        E = np.atleast_1d(np.asarray(E, dtype=float))
        weights = np.broadcast_to(np.asarray(weights, dtype=float), E.shape)
        rows = np.broadcast_to(np.asarray(rows, dtype=int), E.shape)
        shape = (num_rows, len(angle_edges) - 1, len(energy_edges) - 1)
        # One block per thread, at most 8: numpy holds the GIL for part of the work, so more
        # (smaller) blocks only contend (measured: 0.4 s at 4-8 blocks, 0.9 s at 64)
        blocks = np.array_split(np.arange(num_rows), max(1, min(num_rows, threads_set(), 8)))
        blocks = [b for b in blocks if len(b)]

        def block(rows_in):
            first, last = rows_in[0], rows_in[-1] + 1
            sel = np.flatnonzero((rows >= first) & (rows < last))
            return sel, self._two_body_rows(
                E[sel], weights[sel], rows[sel] - first, last - first, angle_edges, energy_edges
            )

        out = np.zeros(shape)
        sigma = np.zeros(len(E))
        for rows_in, (sel, (part, s)) in zip(blocks, in_parallel(block, blocks)):
            out[rows_in[0] : rows_in[-1] + 1] = part
            sigma[sel] = s
        return out, sigma

    def _two_body_rows(self, E, weights, rows, num_rows, angle_edges, energy_edges):
        """Bin the neutrons of the two-body (LAW=2) channels at many beam energies at once,
        each with its own kinematics: no interpolation between beam energies, so the sharp
        line each level makes at one beam energy is smeared exactly as the beam slows down.
        Each line is split where it crosses the lab bin edges and binned exactly (see
        nuclear.bin_two_body), with the angular distribution interpolated linearly in the
        incident energy (INT=2) as in _Channel.mixture.

        Args:
            E: Beam (lab) energies [MeV], one per internal bin.
            weights: Weight of each, multiplying the cross section [b] (n_target dx times
                the beam fraction, for neutrons per beam particle).
            rows: Output position row of each.
            num_rows: Number of output position rows.
            angle_edges, energy_edges: As for lab_spectrum.

        Returns (out, sigma): out with shape (num_rows, angle bins, energy bins), the
        weighted neutrons, and sigma, the two-body production cross section [b] at each beam
        energy (zero where a level is below its kinematic threshold or the weight is zero).
        """
        E = np.atleast_1d(np.asarray(E, dtype=float))
        weights = np.broadcast_to(np.asarray(weights, dtype=float), E.shape)
        shape = (num_rows, len(angle_edges) - 1, len(energy_edges) - 1)
        out = np.zeros(shape)
        sigma = np.zeros(len(E))
        m1, m2 = BEAMS[self.beam].mass, nuclear_mass(*self.target)
        for channel in self.channels:
            if channel.law != 2:
                continue
            sig = channel.xs(E * 1e6) * channel.yield_(E * 1e6)
            inc = channel.incident
            if len(inc) > 1:
                k = np.clip(np.searchsorted(inc, E, side="right") - 1, 0, len(inc) - 2)
                t = np.clip((E - inc[k]) / (inc[k + 1] - inc[k]), 0, 1)
            else:
                k, t = np.zeros(len(E), dtype=int), np.zeros(len(E))
            k1 = np.minimum(k + 1, len(inc) - 1)

            def cumulative(index, x, sig=sig, k=k, k1=k1, t=t, channel=channel):
                F = np.zeros_like(x)
                lo, hi, w = k[index], k1[index], t[index]
                for d in np.unique(np.concatenate((lo, hi))):
                    mix = np.where(lo == d, 1 - w, 0.0) + np.where(hi == d, w, 0.0)
                    use = mix > 0
                    if np.any(use):
                        F[use] += mix[use, None] * channel.distributions[d].cumulative(x[use])
                return F * sig[index, None]

            m4 = m1 + m2 - self.mass - channel.q  # Residual, in its level
            lines, s = bin_two_body(
                E, np.where(sig > 0, weights, 0.0), rows, num_rows, angle_edges, energy_edges,
                (m1, m2, self.mass, m4), cumulative,
            )  # fmt: skip
            out += lines
            sigma += s
        return out, sigma

    @staticmethod
    def _bin(E_lab, cos_lab, prob, grid):
        """Add pieces (lab energy [MeV], lab cosine, weight [b]) into the lab bins."""
        angle_edges, energy_edges, width, shape = grid
        angle = np.degrees(np.arccos(np.clip(cos_lab, -1, 1)))
        steps = np.diff(angle_edges)
        if np.allclose(steps, steps[0], rtol=1e-12, atol=0):  # Even bins: no search needed
            j = np.clip((angle / steps[0]).astype(int), 0, shape[0] - 1)
        else:
            j = np.clip(np.searchsorted(angle_edges, angle, side="right") - 1, 0, shape[0] - 1)
        k = np.clip(np.floor((E_lab - energy_edges[0]) / width).astype(int), 0, shape[1] - 1)
        flat = np.bincount((j * shape[1] + k).ravel(), prob.ravel(), minlength=shape[0] * shape[1])
        return flat.reshape(shape)

    def _bin_continuum(
        self, dist, scale, w, E, frame, beta, gamma, mu_edges, mu_mid, max_step, grid
    ):
        """Bin a LAW=1 distribution (weight w [b]) into the lab bins.

        Each outgoing-energy piece (at most max_step wide) is placed at its middle energy. In
        the center-of-mass (CM) frame that is too coarse where the neutrons are slow in the
        lab: there the lab angle changes quickly with the CM energy, so pieces max_step wide
        land in separate angle bins (jagged angular distributions at low lab energies). So
        each (piece, CM angle cell) whose lab angle would change too much across the piece
        (see _cm_energy_step, with that cell's lab energy) is split instead into narrower
        pieces within it, binned for those cells only, each with its share of the piece (by
        the outgoing-energy density) and the piece's angular probability. The other cells,
        most of them, are binned from the piece as it is.
        """
        energies, f0 = dist.energies * scale, dist.f0 / scale
        Eb, p, index, lo, hi = _energy_points(energies, f0, dist.lep, max_step, bounds=True)
        if len(Eb) == 0:
            return 0.0
        cells = self._angular_cells(dist, index, Eb, E, mu_edges)  # (pieces, cells)
        prob = (w * p)[:, None] * cells
        if frame == "lab":
            E_lab = np.repeat(Eb[:, None], len(mu_mid), axis=1)
            cos_lab = np.repeat(mu_mid[None, :], len(Eb), axis=0)
            return self._bin(E_lab, cos_lab, prob, grid)

        sin_mid = np.sqrt(np.clip(1 - mu_mid**2, 0, None))
        angle_edges, energy_edges, width, shape = grid
        steps = np.diff(angle_edges)
        even = np.allclose(steps, steps[0], rtol=1e-12, atol=0)
        E_c = 0.5 * self.mass * beta**2  # Kinetic energy of the particle moving with the CM
        a = CONTINUUM_ANGLE_SHIFT * np.radians(np.min(steps))
        out = np.zeros(shape)
        _bin_cm_pieces(
            out, Eb, lo, hi, np.ascontiguousarray(prob), index.astype(np.int64),
            np.asarray(energies, dtype=float), np.asarray(f0, dtype=float), int(dist.lep),
            mu_mid, sin_mid, float(beta), float(gamma), E_c, 2 * a, (a / 2) ** 2 * E_c,
            width / 2, MAX_PIECES_PER_INTERVAL, np.radians(angle_edges),
            float(np.radians(steps[0])) if even else 0.0, float(energy_edges[0]), 1.0 / width,
            self.mass,
        )  # fmt: skip
        return out

    @staticmethod
    def _bin_photons(dist, scale, w, frame, beta, gamma, num_cells, grid, recoil=None):
        """Bin a LAW=1 photon distribution (weight w [b]) into the lab bins, exactly but for the
        width of the angle cells.

        A photon's lab angle depends only on its CM angle, not on its energy, so angle cells
        even in the CM (as for neutrons) would leave the same uneven number of cells in the lab
        angle bins at every energy: a stripe. The cells are therefore cut in the lab, a whole
        number (about num_cells in all) in each output angle bin, and converted to CM cosines.
        In each, the continuum, with its energies multiplied by the Doppler factor
        gamma (1 + beta mu) at the middle of the cell, is integrated exactly over the energy
        bins, and the lines are spread over the range of that factor (see _bin_photon_lines).

        recoil is (speeds, moments): the CM speed of the nucleus that emits each line (see
        _recoil_speeds) and the Legendre moments a_l of its direction (see _recoil_moments).
        The nucleus is taken to emit isotropically in its own frame, before it slows down. A
        line at E0 then reaches the CM direction mu_g with E' = E0 / (g (1 - b c)), b and g
        being the nucleus's speed and Lorentz factor and c the cosine between the two
        directions. The aberration, (E'/E0)^2, and dc/dE' multiply to a constant, and averaging
        the nucleus's direction around the photon's (the addition theorem) leaves

            f(E', mu_g) = 1 / (2 g b E0) sum_l (2l+1)/2 a_l P_l(c(E')) P_l(mu_g)

        from E0 g (1 - b) to E0 g (1 + b): an even spread if the nuclei leave isotropically,
        and otherwise a continuum with Legendre coefficients, binned like any other.
        """
        angle_edges, energy_edges, width, shape = grid
        if frame == "lab":
            beta, gamma = 0.0, 1.0
        per_bin = int(np.ceil(num_cells / shape[0]))
        position = np.arange(shape[0] * per_bin + 1) / per_bin
        lab = np.cos(np.radians(np.interp(position, np.arange(shape[0] + 1), angle_edges)))
        mu = (lab - beta) / (1 - beta * lab)  # CM cosines of the cell edges, decreasing
        mu[0], mu[-1] = 1.0, -1.0
        rows = np.repeat(np.arange(shape[0]), per_bin)

        def in_cells(part):
            """The part of f0 in each angle cell, at each of its energies: the integral over the
            cell of sum_l (2l+1)/2 f_l P_l(mu)."""
            coeffs = np.column_stack((part.f0, part.params))
            cells = np.zeros((len(coeffs), len(rows)))
            for order in range(coeffs.shape[1]):
                c = np.zeros(order + 1)
                c[order] = (2 * order + 1) / 2
                F = np.polynomial.legendre.legval(mu, np.polynomial.legendre.legint(c))
                cells += coeffs[:, order : order + 1] * (F[None, :-1] - F[None, 1:])
            if np.any(cells < 0):  # An imperfect Legendre fit: keep each energy's total
                cells = np.clip(cells, 0, None)
                kept = cells.sum(axis=1)
                cells *= np.where(kept > 0, part.f0 / np.where(kept > 0, kept, 1), 0)[:, None]
            return cells

        out = np.zeros(shape)
        total = 0.0

        def add_continuum(part, scale):
            cells = in_cells(part)
            n = len(part.energies)
            doppler = gamma * (1 + beta * (mu[:-1] + mu[1:]) / 2) * scale
            spectra = _integrals_over_bins_all(
                (doppler[:, None] * part.energies[None, :]).ravel(),
                (cells.T / doppler[:, None]).ravel(),
                np.arange(len(rows) + 1, dtype=np.int64) * n,
                np.full(len(rows), part.lep == 1),
                1.0,
                energy_edges,
            )
            # Differences of running sums leave rounding errors (either sign) in empty bins
            np.add.at(out, rows, np.clip(spectra, 0, None))

        if len(dist.energies) > 1:
            add_continuum(dist, scale)
            f0, step = dist.f0, np.diff(dist.energies)
            total += np.sum((f0[:-1] if dist.lep == 1 else (f0[:-1] + f0[1:]) / 2) * step)
        if dist.lines is not None:
            lines, moments = dist.lines, np.ones(1)
            b = np.zeros(len(lines.energies))
            if recoil is not None:
                b, moments = recoil
            g = 1 / np.sqrt(1 - b**2)
            prob = in_cells(lines)
            if len(moments) > 1:  # The nuclei do not leave isotropically
                for i in np.flatnonzero(b > 0):
                    # At energies E' evenly spaced (c is close to linear in E')
                    even = np.linspace(-1, 1, 1 + 16 * len(moments))
                    energies = lines.energies[i] * g[i] * (1 + b[i] * even)
                    cosine = (1 - lines.energies[i] / (g[i] * energies)) / b[i]
                    legendre = np.polynomial.legendre.legvander(cosine, len(moments) - 1) * moments
                    f = legendre * lines.f0[i] / (2 * g[i] * b[i] * lines.energies[i])
                    add_continuum(_Continuum(energies, f[:, 0], 2, "legendre", f[:, 1:]), 1.0)
                    prob[i] = 0
            shift = gamma * (1 + beta * mu)
            _bin_photon_lines(
                out, lines.energies, prob, shift[1:], shift[:-1], rows, width,
                g * (1 - b), g * (1 + b),
            )  # fmt: skip
            total += np.sum(lines.f0)
        return out * (w / total) if total > 0 else out

    def _bin_lab_table(self, dist, scale, w, grid, cache=None):
        """Bin a LAW=7 distribution (weight w [b]) into the lab bins. Between tabulated
        cosines the density is linear in the cosine (INT=2): a cosine cell between mu_k and
        mu_k+1 holds (1 - t) of the spectrum at mu_k and t of the one at mu_k+1, integrated
        over the cell. The cells are the intervals between tabulated cosines split at the
        output angle-bin edges, so each lies in one output bin and the integral over each bin
        is exact. (Cells of a fixed width, placed by their midpoints, gave some bins one cell
        more than their neighbors: a regular stripe of up to 25% in the angular distribution.)"""
        key = id(dist)
        if cache is not None and scale == 1.0 and key in cache:
            return cache[key][1] * w
        table = self._lab_table_on_mesh(dist, scale, grid)
        if cache is not None and scale == 1.0:
            cache[key] = (dist, table)  # dist kept, so its id is not reused
        return table * w

    @staticmethod
    def _lab_table_on_mesh(dist, scale, grid):
        """A LAW=7 distribution binned on the lab mesh (see _bin_lab_table), normalized to 1."""
        angle_edges, energy_edges, width, shape = grid
        # Each spectrum integrated exactly over the lab energy bins (unnormalized): lab
        # energies need no pieces, so no max_step
        spectra = _integrals_over_bins_all(*dist.flat(), scale, np.asarray(energy_edges, float))
        out = dist.angle_weights(angle_edges, shape[0]) @ spectra
        total = out.sum()
        return out / total if total > 0 else out

    def _angular_cells(self, dist, index, Eb, E, mu_edges):
        """Return the probability of each CM angle cell (between mu_edges, decreasing) for
        each piece of a LAW=1 distribution: exact integrals of the angular distribution."""
        n = len(Eb)
        dmu = mu_edges[:-1] - mu_edges[1:]  # Positive
        if dist.kind == "isotropic":
            return np.repeat((dmu / 2)[None, :], n, axis=0)
        if dist.kind == "legendre":
            # f(mu) = sum_l (2l+1)/2 f_l/f0 P_l(mu); integrate each P_l over the cell
            f0 = dist.f0[index]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(f0[:, None] > 0, dist.params[index] / f0[:, None], 0.0)
            cells = np.repeat((dmu / 2)[None, :], n, axis=0)
            for order in range(1, ratio.shape[1] + 1):
                c = np.zeros(order + 1)
                c[order] = 1.0
                F = np.polynomial.legendre.legval(mu_edges, np.polynomial.legendre.legint(c))
                cells += (
                    (2 * order + 1) / 2 * ratio[:, order - 1 : order] * (F[None, :-1] - F[None, 1:])
                )
            return cells
        # Kalbach-Mann: f = a / (2 sinh a) [cosh(a mu) + r sinh(a mu)]
        r = dist.params[index, 0]
        a = dist.params[index, 1] if dist.params.shape[1] >= 2 else self.kalbach_slope(E, Eb)
        a = np.maximum(a, 1e-8)[:, None]
        r = r[:, None]
        # The integral of f up to each edge, from one exponential per edge (cells share edges):
        # (sinh(a mu) + r cosh(a mu)) / (2 sinh a), with sinh and cosh from exp(+-a mu)
        up = np.exp(a * mu_edges[None, :])
        down = 1.0 / up
        F = ((1 + r) * up - (1 - r) * down) / (4 * np.sinh(a))
        return F[:, :-1] - F[:, 1:]

    def max_lab_energy(self, E):
        """Highest lab energy of the particles [MeV] at beam energy E [MeV]."""
        top = 0.0
        beta, gamma = self._boost(E)
        m1, m2 = BEAMS[self.beam].mass, nuclear_mass(*self.target)
        for channel in self.channels:
            if channel.production(E) <= 0:
                continue
            if channel.law == 2:
                T3, _ = cm_to_lab(E, [1.0], m1, m2, self.mass, m1 + m2 - self.mass - channel.q)
                if not np.isnan(T3[0]):
                    top = max(top, T3[0])
                continue
            for _, dist, scale in channel.mixture(E):
                Eb = dist.top * scale
                if getattr(dist, "lines", None) is not None:
                    b = self._recoil_speeds(channel, dist.lines, E)
                    Eb = max(Eb, np.max(dist.lines.energies * np.sqrt((1 + b) / (1 - b))))
                if channel.frame == "lab":
                    top = max(top, Eb)
                else:
                    pb = np.sqrt(Eb * (Eb + 2 * self.mass))
                    top = max(top, gamma * (Eb + self.mass + beta * pb) - self.mass)
        return top

    @property
    def label(self):
        """Such as "9Be(p,xn)", or "9Be(p,xg)" for photons."""
        name = "H" if self.target == (1, 1) else atom_name(*self.target)
        return f"{name}({self.beam},x{self.particle.symbol})"


# File names of the libraries, parsed into (beam, symbol, A, rank): TENDL
# (p-Be009.tendl; rank by FILE_SUFFIXES, metastable targets such as p-Ac222m are not
# used), ENDF/B (p-004_Be_009.endf) and FENDL (p_0409_4-Be-9.endf)
_TENDL_NAME = re.compile(r"^([pdtha])-([A-Z][a-z]?)(\d{3})(-mt|-s60|-s20|-s0|)\.tendl$")
_ENDFB_NAME = re.compile(r"^([pdtha])-(\d{3})_([A-Z][a-z]?)_(\d{3})\.endf$")
_FENDL_NAME = re.compile(r"^([pdtha])_\d+_(\d+)-([A-Z][a-z]?)-(\d+)\.endf$")


def _parse_name(name):
    """Return (beam, symbol, A, rank) for an evaluation file name, or None."""
    m = _TENDL_NAME.match(name)
    if m:
        rank = FILE_SUFFIXES.index(m.group(4) + ".tendl")
        return m.group(1), m.group(2), int(m.group(3)), rank
    m = _ENDFB_NAME.match(name)
    if m:
        return m.group(1), m.group(3), int(m.group(4)), 0
    m = _FENDL_NAME.match(name)
    if m:
        return m.group(1), m.group(3), int(m.group(4)), 0
    return None


@functools.lru_cache(maxsize=16)
def library_index(directory):
    """Return {(beam, symbol, A): [path, ...]} for the evaluation files in a directory and
    its subdirectories (indexed once per run), recognizing TENDL, ENDF/B, and FENDL names.
    Several paths are TENDL variants of one evaluation, in FILE_SUFFIXES order."""
    found = {}
    for root, _, files in os.walk(directory):
        for name in files:
            parsed = _parse_name(name)
            if parsed is None:
                continue
            beam, symbol, A, rank = parsed
            found.setdefault((beam, symbol, A), []).append((rank, os.path.join(root, name)))
    return {key: [path for _, path in sorted(paths)] for key, paths in found.items()}


def choose_variant(paths, E_max=None):
    """Return the variant to use of several TENDL variants of one evaluation (paths in
    FILE_SUFFIXES order). Of the standard, -mt and -s60 files (or, without any, of the
    others), the most complete up to E_max [MeV] (default: the top of each): the one whose
    explicit channels leave the least of the non-elastic cross section uncovered, integrated
    over incident energy, and the first among those within VARIANT_TIE of it. Variants that
    cannot be read are passed over (the error is raised if none can be)."""
    split = [p for p in paths if _parse_name(os.path.basename(p))[3] < NUM_SPLIT]
    paths = split or paths
    if len(paths) == 1:
        return paths[0]
    shares, error = {}, None
    for path in paths:
        try:
            shares[path] = load_evaluation(path).missing_share(E_max)
        except (ValueError, NotImplementedError) as e:
            error = error or e
    if not shares:
        raise error
    best = min(shares.values())
    return next(p for p in paths if p in shares and shares[p] <= best + VARIANT_TIE)


def find_evaluation(directory, beam, target, E_max=None):
    """Return the path of the evaluation for a beam on a target (Z, A) in a library
    directory, or None. Of several TENDL variants, the most complete up to the beam energy
    E_max [MeV] is used (choose_variant)."""
    if directory is None or not os.path.isdir(directory):
        return None
    Z, A = target
    paths = library_index(os.path.abspath(directory)).get((beam, atom_name(Z), A))
    return choose_variant(paths, E_max) if paths else None


def describe_evaluation(path):
    """Return a one-line description of an evaluation: the file's label (TPID) and its
    origin line (target, laboratory, evaluation date, and authors), from the header."""
    with open(path, encoding="ascii", errors="replace") as f:
        lines = [next(f, "") for _ in range(6)]
    tpid = lines[0][:66].strip()
    text = lines[5][:66].strip() if len(lines) > 5 else ""
    return " | ".join(part for part in (tpid, text) if part)


@functools.lru_cache(maxsize=32)
def _load(path, mtime, particle):
    return ParticleProduction(path, particle)


def load_evaluation(path, particle="neutron"):
    """Read an evaluation's production of a particle (cached while the file is unchanged)."""
    return _load(str(path), os.path.getmtime(path), particle)


class EndfReaction:
    """The production of a particle (by default neutrons; see nuclear.PARTICLES) by a beam on
    one target isotope from an evaluated file, as a reaction of BeamTarget (alongside the DROSG
    two-body reactions of nuclear.REACTIONS).

    Attributes: key (such as "p9Be_xn"), label (such as "9Be(p,xn)"), beam, target (Z, A),
    path, library (the nuclear_data entry it was found in), evaluation (see
    describe_evaluation) and production (ParticleProduction).
    """

    def __init__(self, path, library="", particle="neutron"):
        self.path = str(path)
        self.library = str(library)
        self.production = load_evaluation(self.path, particle)
        self.beam = self.production.beam
        self.target = self.production.target
        name = "H" if self.target == (1, 1) else atom_name(*self.target)
        self.key = f"{self.beam}{name}_x{self.production.particle.symbol}"
        self.label = self.production.label
        self.evaluation = describe_evaluation(self.path)

    def __repr__(self):
        return f"EndfReaction({self.label}, {self.path!r})"
