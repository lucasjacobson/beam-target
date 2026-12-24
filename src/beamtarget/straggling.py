"""Straggling of the beam: the spread of its energy and direction as it slows down.

**Energy.** Beam particles lose energy in many collisions, so at one depth they have a spread of
energies, and they reach one energy at a spread of depths. The second view is the one used here,
because it stays simple to the end of the range, where the spread in energy is as large as the
energy itself: the depth at which a particle that starts with E0 falls to E has the mean
R(E0) - R(E) (R: the range) and the variance (Bohr)

    integral from E to E0 of Omega^2(E') / S(E')^3 dE'

with S the stopping power and Omega^2 the energy variance added per unit length. For a steady
drift with random steps it follows the inverse Gaussian distribution, close to a Gaussian but
never negative. A particle covers the path dE / S(E) while it loses dE whatever its depth, so
what a stopped beam makes in all does not change, only where.

Omega^2 is Bohr's (4 pi z^2 e^4 per electron), with the relativistic factor and with Lindhard and
Scharff's reduction for beams slower than the target's electrons. The rare hard collisions with
nuclei, which make a long tail and not a wider peak, are left out.

**Direction.** The beam's direction diffuses by multiple Coulomb scattering: Moliere's theory, with
Hanson's Gaussian width (its projected angle is chi_c sqrt((B - 1.2) / 2)). What the reactions emit
at an angle to the local beam direction is spread by the same diffusion on the sphere (see
AngularDiffusion).

Energies are in eV here, as in source.py.
"""

import math

import numba
import numpy as np

from .nuclear import BEAMS

E2 = 1.43996454e-7  # e^2 / (4 pi eps0) [eV cm]
ELECTRON_MASS = 510998.95  # [eV]
HBAR_C = 1.97326980e-5  # [eV cm]
BOHR_RADIUS = 5.29177211e-9  # [cm]
FINE_STRUCTURE = 7.2973525693e-3
# Points per factor e of energy of the range tables (see RangeTable)
RANGE_POINTS = 400
# Energies the beam entering a region after the first is divided into
ENTRY_NODES = 48
# Occupancies below this share of a step are dropped
SMALLEST_SHARE = 1e-9


def energy_variance(beam, Z, E):
    """Electronic straggling: the energy variance added per unit length and atom density
    [eV^2 cm^2], for a beam (BEAMS key) of energies E [eV] in an element."""
    particle = BEAMS[beam]
    mass = particle.mass * 1e6
    gamma = 1 + np.asarray(E, dtype=float) / mass
    beta2 = 1 - 1 / gamma**2
    bohr = 4 * np.pi * (particle.Z * E2) ** 2 * Z * gamma**2 * (1 - beta2 / 2)
    # Lindhard and Scharff: chi = (v / v0)^2 / Z, v0 the Bohr velocity
    chi = beta2 / FINE_STRUCTURE**2 / Z
    slow = np.minimum(1.0, 0.5 * (1.36 * np.sqrt(chi) - 0.016 * chi**1.5))
    return bohr * np.where(chi < 3, slow, 1.0)


class RangeTable:
    """The range [cm] and its variance [cm^2] in one region, both as functions of the energy
    [eV], measured from the bottom of the stopping-power table (where the beam stops)."""

    def __init__(self, beam, material, atom_density, E_table, eps_table, E_max):
        self.bottom = E_table[0]
        num = max(2, int(np.ceil(RANGE_POINTS * np.log(E_max / self.bottom))))
        self.E = np.geomspace(self.bottom, E_max, num)
        eps = np.interp(self.E, E_table, eps_table)
        omega = sum(
            fraction * energy_variance(beam, Z, self.E)
            for (Z, _), fraction in material.isotope_fractions.items()
        )
        steps = np.diff(self.E)

        def integral(f):
            return np.concatenate(([0.0], np.cumsum((f[1:] + f[:-1]) / 2 * steps)))

        self.range = integral(1 / (atom_density * eps))
        self.variance = integral(omega / eps**3 / atom_density**2)

    def range_at(self, E):
        return np.interp(E, self.E, self.range)

    def variance_at(self, E):
        return np.interp(E, self.E, self.variance)


@numba.njit(cache=True)
def _reached(x, mean, variance):
    """Probability that the depth at which an energy is reached is less than x: the inverse
    Gaussian distribution of this mean and variance (a step if the variance is 0)."""
    if x <= 0:
        return 0.0
    if mean <= 0:
        return 1.0
    if variance <= 1e-24 * mean * mean:
        return 1.0 if x > mean else 0.0
    shape = mean**3 / variance
    root = math.sqrt(shape / x)
    first = 0.5 * math.erfc(-root * (x / mean - 1) / math.sqrt(2))
    b = root * (x / mean + 1) / math.sqrt(2)
    exponent = 2 * shape / mean - b * b  # exp(2 shape / mean) erfc(b), without overflow
    if exponent < -50:
        return first
    if b > 5:
        scaled = (1 - 0.5 / b**2 + 0.75 / b**4 - 1.875 / b**6) / (b * math.sqrt(math.pi))
    else:
        scaled = math.exp(b * b) * math.erfc(b)
    return min(1.0, first + 0.5 * math.exp(exponent) * scaled)


@numba.njit(cache=True)
def _occupy(
    out, edges, start_E, start_R, start_V, share, top, bottom, R_top, R_bottom, R_mid, V_mid
):
    """Add to out (depth step, energy cell) the mean path [cm] a particle covers in each depth
    step (edges [cm] from the region's start) while its energy is in each cell (between top
    and bottom), for particles that start at the energies start_E, with these shares."""
    steps = len(edges) - 1
    for j in range(len(start_E)):
        for m in range(len(top)):
            if start_E[j] <= bottom[m]:
                continue
            if start_E[j] < top[m]:  # Starts inside the cell
                path = start_R[j] - R_bottom[m]
                mean, variance = path / 2, max(0.0, V_mid[m] - start_V[j])
            else:
                path = R_top[m] - R_bottom[m]
                mean, variance = start_R[j] - R_mid[m], max(0.0, V_mid[m] - start_V[j])
            reach = 9 * math.sqrt(variance)
            k = max(0, np.searchsorted(edges, mean - reach, side="right") - 1)
            below = _reached(edges[k], mean, variance)
            while k < steps and below < 1:
                above = _reached(edges[k + 1], mean, variance)
                out[k, m] += share[j] * path * (above - below)
                below = above
                k += 1


@numba.njit(cache=True)
def _slowed(depth, E, R, V, start_R, start_V, start_E, share):
    """Probability that a particle has an energy below E at a depth [cm]: arrays of the same
    length, or of length 1."""
    num = max(len(E), len(depth))
    out = np.zeros(num)
    for n in range(num):
        i = n if len(E) > 1 else 0
        k = n if len(depth) > 1 else 0
        for j in range(len(start_E)):
            if start_E[j] <= E[i]:
                out[n] += share[j]
            else:
                out[n] += share[j] * _reached(depth[k], start_R[j] - R[i], V[i] - start_V[j])
    return out


def _energies_at(depth, table, starts, share, num):
    """Divide the energies at a depth [cm] of a region into num equal intervals: their middles
    [eV] and shares. Particles that have stopped are left out."""
    start_R, start_V = table.range_at(starts), table.variance_at(starts)

    def slowed(E):
        E = np.atleast_1d(E)
        R, V = table.range_at(E), table.variance_at(E)
        return _slowed(np.array([depth]), E, R, -V, start_R, -start_V, starts, share)

    top = starts.max()
    scan = np.linspace(table.bottom, top, 2001)
    low, high = table.bottom, top
    for _ in range(4):  # Close in on the energies that hold the beam
        below = slowed(scan)
        inside = np.flatnonzero((below > 1e-8) & (below < below[-1] - 1e-8))
        if len(inside) == 0:
            i = min(np.searchsorted(below, below[-1] / 2), len(scan) - 1)
            low, high = scan[max(i - 1, 0)], scan[i]
        else:
            low, high = scan[max(inside[0] - 1, 0)], scan[min(inside[-1] + 1, len(scan) - 1)]
        scan = np.linspace(low, high, 2001)
    edges = np.linspace(low, high, num + 1)
    below = slowed(edges)
    shares = np.diff(below)
    keep = shares > 1e-12
    return ((edges[1:] + edges[:-1]) / 2)[keep], shares[keep]


class Occupancy:
    """Where the beam's path lies in depth and energy: entry i is the mean path self.path[i]
    [cm] a beam particle covers in depth step self.step[i] (an internal position bin) while its
    energy is in cell self.cell[i], in the middle of which it has self.energy[cell] [eV].

    The energy cells are the energies the unstraggled beam loses in each depth step (continued
    below its last energy), so without straggling each step holds just its own cell.

    Args:
        beam: BEAMS key.
        materials, atom_density [1/cm^3], stopping: of each region (stopping as (E [eV],
            eps [eV cm^2]) tables).
        steps: Number of depth steps of each region.
        dx: Length [cm] of each depth step.
        energy_grid: The unstraggled beam energy [eV] at each end of the steps.
    """

    def __init__(self, beam, materials, atom_density, stopping, steps, dx, energy_grid):
        E0 = energy_grid[0]
        tables = [
            RangeTable(beam, m, n, *s, E0) for m, n, s in zip(materials, atom_density, stopping)
        ]
        first = np.concatenate(([0], np.cumsum(steps)))
        bottom = max(t.bottom for t in tables)
        mean = energy_grid[energy_grid > bottom]
        last = min(len(mean) - 1, len(dx) - 1)
        region_of = np.repeat(np.arange(len(steps)), steps)

        # Below the last energy: steps as long as the last one, down to where the beam stops
        table = tables[region_of[last]]
        R_low = np.arange(table.range_at(mean[-1]) - dx[last], 0, -dx[last])[:20000]
        tail = np.interp(R_low, table.range, table.E)
        lowest = np.linspace(tail[-1] if len(tail) else mean[-1], bottom, 9)[1:]
        edges = np.concatenate((mean, tail, lowest))
        edges = edges[np.concatenate(([True], np.diff(edges) < 0))]
        top, low = edges[:-1], edges[1:]
        self.energy = (top + low) / 2
        self.loss = top - low
        # The region whose material the unstraggled beam crosses each cell in
        cell_region = np.append(region_of, region_of[last])[np.minimum(np.arange(len(top)), last)]

        starts, share = np.array([E0]), np.ones(1)
        found = []
        for r, table in enumerate(tables):
            x = np.concatenate(([0.0], np.cumsum(dx[first[r] : first[r + 1]])))
            out = np.zeros((steps[r], len(top)))
            if len(starts):
                _occupy(
                    out, x, starts, table.range_at(starts), -table.variance_at(starts), share,
                    top, low, table.range_at(top), table.range_at(low),
                    table.range_at(self.energy), -table.variance_at(self.energy),
                )  # fmt: skip
                # Exactly the step's length for each particle still moving: just after the
                # start, the cells reached hold more, as the depths of a random walk vary
                moving = 1 - _slowed(
                    x, np.array([table.bottom]), np.zeros(1), np.zeros(1),
                    table.range_at(starts), -table.variance_at(starts), starts, share,
                ) - (1 - share.sum())  # fmt: skip
                path = np.diff(x) * (moving[1:] + moving[:-1]) / 2
                held = out.sum(axis=1)
                out *= np.divide(path, held, out=np.zeros(steps[r]), where=held > 0)[:, None]
                if r + 1 < len(tables):
                    starts, share = _energies_at(x[-1], table, starts, share, ENTRY_NODES)
            k, m = np.nonzero(out > SMALLEST_SHARE * np.diff(x)[:, None])
            found.append((k + first[r], m, out[k, m]))
        self.step, self.cell, self.path = (np.concatenate(a) for a in zip(*found))

        self.angle_variance = self._scattering(
            beam, materials, atom_density, tables, cell_region, top, low
        )

    def per_step(self, values, num_steps):
        """The sum over energy of path x values (one per energy cell) in each depth step."""
        return np.bincount(self.step, self.path * values[self.cell], minlength=num_steps)

    def _scattering(self, beam, materials, atom_density, tables, cell_region, top, low):
        """Variance [rad^2] of the beam's projected direction, from multiple scattering, when its
        energy is in each cell. It follows the unstraggled beam: at one energy, the scattering
        so far hardly depends on the depth it was reached at."""
        particle = BEAMS[beam]
        mass = particle.mass * 1e6
        E = self.energy
        p = np.sqrt(E * (E + 2 * mass))  # [eV]
        beta = p / (E + mass)
        chi_c2 = np.zeros(len(E))  # Added in each cell: chi_c^2, and chi_c^2 ln(chi_a^2)
        weighted = np.zeros(len(E))
        for r in np.unique(cell_region):
            here = cell_region == r
            path = tables[r].range_at(top[here]) - tables[r].range_at(low[here])
            for (Z, _), fraction in materials[r].isotope_fractions.items():
                added = (
                    4 * np.pi * atom_density[r] * fraction * path * Z * (Z + 1)
                    * (particle.Z * E2 / (p[here] * beta[here])) ** 2
                )  # fmt: skip
                screening = HBAR_C / (p[here] * 0.885 * BOHR_RADIUS * Z ** (-1 / 3))
                born = Z * particle.Z * FINE_STRUCTURE / beta[here]
                chi_a2 = screening**2 * (1.13 + 3.76 * born**2)
                chi_c2[here] += added
                weighted[here] += added * np.log(chi_a2)
        # At the middle of each cell
        total = np.cumsum(chi_c2) - chi_c2 / 2
        mean_log = (np.cumsum(weighted) - weighted / 2) / total
        b = np.log(total / 1.167) - mean_log
        B = np.maximum(b, 1.2)  # B - ln B = b
        for _ in range(60):
            B = np.maximum(b + np.log(B), 1.2)
        return total * (B - 1.2) / 2


class AngularDiffusion:
    """Spreads emission angles by the spread of the beam's direction: diffusion on the sphere
    between emission-angle bins (edges in degrees, 0 to 180). It conserves the particles, and
    the spread it gives does not depend on the bins' width."""

    def __init__(self, angle_edges):
        theta = np.radians(angle_edges)
        size = np.cos(theta[:-1]) - np.cos(theta[1:])  # Solid angles / 2 pi
        middle = (theta[:-1] + theta[1:]) / 2
        flow = np.sin(theta[1:-1]) / np.diff(middle) / 2
        L = np.zeros((len(size), len(size)))
        i = np.arange(len(flow))
        L[i, i] -= flow / size[i]
        L[i + 1, i + 1] -= flow / size[i + 1]
        L[i, i + 1] = L[i + 1, i] = flow / np.sqrt(size[i] * size[i + 1])
        self.rates, self.vectors = np.linalg.eigh(L)
        self.scale = np.sqrt(size)

    def matrix(self, variance):
        """The share of the particles in each bin (column) that ends in each bin (row), for a
        variance [rad^2] of the projected direction."""
        spread = (self.vectors * np.exp(self.rates * variance)) @ self.vectors.T
        return np.clip(spread * self.scale[:, None] / self.scale[None, :], 0, None)
