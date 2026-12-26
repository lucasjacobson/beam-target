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

**Direction.** The beam's direction changes by multiple Coulomb scattering, with the exact
distribution of Goudsmit and Saunderson for single scatterings on screened nuclei (Moliere's
screening angle chi_a): the l-th Legendre moment of the direction is exp(-G_l), with

    G_l = l (l + 1) chi_c^2 / 4 (ln(4 / chi_a^2) + 1 - 2 H_l)

where H_l is the harmonic number. It holds the rare wide-angle scatterings as well as the many small
ones. What the reactions emit at an angle to the local beam direction is spread the same way (see
DirectionSpread). Where a width is wanted, it is Hanson's Gaussian one, of the middle of the
distribution (its projected angle is chi_c sqrt((B - 1.2) / 2)).

**Sideways.** The scattered beam also drifts away from its axis: its position in each direction
across the beam gains the variance (Fermi and Eyges)

    2 * integral from 0 to x of (x - x') V(x') dx'

with V the variance of the projected direction. The path gets longer than the depth by a factor of
about 1 + V, which is left out: 0.1% over the range of an 18 MeV proton in beryllium or a 300 keV
deuteron in a D/T gas.

Either part can be left out: the spread in energy (the setting energy_straggling), or the
scattering (the setting scattering: direction and sideways).

**A beam with a distribution of energies** (EnergyDistribution) is followed the same way, from many
starting energies at once, whether or not straggling is on. The scattering so far then depends on
the depth as well as the energy: a particle that has an energy at a depth started with the energy
whose range is longer by that depth.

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
# With a distribution of beam energies: the most of them it is divided into where the beam enters a
# region after the first, and the starting energies the beam's sideways spread is averaged over
DISTRIBUTION_NODES = 1000
SIDEWAYS_NODES = 400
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


class EnergyDistribution:
    """The energies [eV] of the beam as it enters: relative intensities per unit energy at
    increasing energies, linear between them and zero outside. (Uniform: two equal ones.)"""

    def __init__(self, energies, intensities):
        E, f = np.array(energies, dtype=float), np.array(intensities, dtype=float)
        if E.ndim != 1 or E.shape != f.shape or len(E) < 2:
            raise ValueError("needs at least two energies, each with an intensity")
        if not (np.all(np.isfinite(E)) and np.all(np.isfinite(f))):
            raise ValueError("the energies and intensities must be finite numbers")
        if E[0] < 0 or np.any(np.diff(E) <= 0):
            raise ValueError("the energies must increase, from 0 or above")
        if np.any(f < 0) or not np.any(f > 0):
            raise ValueError("the intensities must not be negative, or all zero")
        used = np.flatnonzero(f > 0)  # Without empty ends
        keep = slice(max(used[0] - 1, 0), used[-1] + 2)
        self.energies, self.intensities = E[keep], f[keep]
        self.low, self.top = self.energies[0], self.energies[-1]
        share, mean = self.divide(np.array([self.top, self.low]))
        self.intensities = self.intensities / share[0]  # Of a total of 1
        self.mean = mean[0]

    def divide(self, edges):
        """The share of the beam between neighboring edges (decreasing energies), and its mean
        energy there (the middle, where there is none)."""
        inside = edges[(edges > self.low) & (edges < self.top)]
        E = np.union1d(self.energies, inside)
        f = np.interp(E, self.energies, self.intensities)
        a, b, h = E[:-1], E[1:], np.diff(E)
        number = np.append(0.0, np.cumsum((f[:-1] + f[1:]) / 2 * h))
        energy = np.append(0.0, np.cumsum(h / 6 * (f[:-1] * (2 * a + b) + f[1:] * (a + 2 * b))))
        share = -np.diff(np.interp(edges, E, number))
        total = -np.diff(np.interp(edges, E, energy))
        middle = (edges[:-1] + edges[1:]) / 2
        mean = np.divide(total, share, out=middle.copy(), where=share > 0)
        return share, np.clip(mean, edges[1:], edges[:-1])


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

    def energy_at(self, R):
        """The energy with this range (the bottom or the top one outside the table)."""
        return np.interp(R, self.range, self.E)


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


def _energies_at(depth, table, starts, share, num, extra=0.0):
    """Divide the energies at a depth [cm] of a region into num equal intervals: their middles
    [eV], shares and width. Particles that have stopped are left out. extra [cm^2] is added to the
    variance of the range of each start."""
    start_R, start_V = table.range_at(starts), table.variance_at(starts) + extra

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
    return ((edges[1:] + edges[:-1]) / 2)[keep], shares[keep], edges[1] - edges[0]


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
        energy, scattering: Whether the beam's energy spreads, and whether scattering spreads its
            direction and position.
        entry: The EnergyDistribution of the beam as it enters, if it has one (energy_grid is then
            for its highest energy). The scattering (angle_variance, scattering, screening) is then
            that of each entry, not of each cell: see of_entries.
        cell_width: With entry, the widest energy cell wanted [eV].
    """

    def __init__(
        self, beam, materials, atom_density, stopping, steps, dx, energy_grid,
        energy, scattering, entry=None, cell_width=None,
    ):  # fmt: skip
        self.per_entry = entry is not None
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
        step = dx[last]
        if entry is not None:  # The slower particles are there from the start
            step = max(step, table.range_at(mean[-1]) / DISTRIBUTION_NODES)
        R_low = np.arange(table.range_at(mean[-1]) - step, 0, -step)[:20000]
        tail = np.interp(R_low, table.range, table.E)
        lowest = np.linspace(tail[-1] if len(tail) else mean[-1], bottom, 9)[1:]
        edges = np.concatenate((mean, tail, lowest))
        edges = edges[np.concatenate(([True], np.diff(edges) < 0))]
        if entry is not None:
            edges = self._divide_cells(edges, entry, cell_width)
        top, low = edges[:-1], edges[1:]
        self.energy = (top + low) / 2
        self.loss = top - low
        if entry is not None:
            self._follow_distribution(
                beam, materials, atom_density, tables, steps, dx, first, entry, energy, scattering,
                edges,
            )  # fmt: skip
            return
        # The region whose material the unstraggled beam crosses each cell in
        cell_region = np.append(region_of, region_of[last])[np.minimum(np.arange(len(top)), last)]

        if energy:
            self._spread_energies(tables, steps, dx, first, np.array([E0]), np.ones(1), top, low)
        else:
            # Each step holds its own cell, and the one the beam stops in all the lower ones
            m = np.arange(len(top) if len(mean) <= len(dx) else len(dx))
            self.step, self.cell = np.minimum(m, last), m
            stopping_in = [
                tables[cell_region[i]].range_at(top[i]) - tables[cell_region[i]].range_at(low[i])
                for i in m[last:]
            ]
            whole = last if len(mean) <= len(dx) else len(dx)
            self.path = np.concatenate((dx[:whole], stopping_in[whole - last :]))

        if scattering:
            self.angle_variance, self.scattering, self.screening = self._scattering(
                beam, materials, atom_density, tables, cell_region, top, low
            )
        else:
            self.angle_variance, self.scattering, self.screening = np.zeros((3, len(top)))

        # Of the beam's position across it, at each end of the depth steps [cm^2]
        tilt = np.minimum(self.angle_variance, 1 / 3)  # That of any direction at all
        tilt = tilt[np.minimum(np.arange(len(dx)), last)]
        drift = np.concatenate(([0.0], np.cumsum(tilt * dx)))
        self.sideways_variance = np.concatenate(
            ([0.0], np.cumsum(2 * drift[:-1] * dx + tilt * dx**2))
        )

    @staticmethod
    def _divide_cells(edges, entry, width):
        """Divide the energy cells (decreasing edges) wider than width [eV] into equal ones, and
        those within the distribution to at least 50 across it."""
        low, top = edges[1:], edges[:-1]
        limit = np.where(top > entry.low, min(width, (entry.top - entry.low) / 50), width)
        num = np.maximum(1, np.ceil((top - low) / limit * (1 - 1e-9))).astype(int)
        parts = [np.linspace(a, b, n + 1)[:-1] for a, b, n in zip(top, low, num)]
        return np.concatenate((*parts, edges[-1:]))

    def _follow_distribution(
        self, beam, materials, atom_density, tables, steps, dx, first, entry, energy, scattering,
        edges,
    ):  # fmt: skip
        """Set everything for a beam that enters with a distribution of energies."""
        top, low = edges[:-1], edges[1:]
        share, starts = entry.divide(edges)
        used = share > 0  # What is below the last cell has stopped as it enters
        if not energy:
            for table in tables:
                table.variance[:] = 0
        self._spread_energies(
            tables, steps, dx, first, starts[used], share[used], top, low, (top - low)[used]
        )
        # The energy left to the particles that stop in each step, where the stopping powers end
        self.left_over[0] += entry.mean - np.sum(share * starts)
        num = len(self.step)
        self.sideways_variance = np.zeros(len(dx) + 1)
        self.angle_variance, self.scattering, self.screening = np.zeros((3, num))
        if not scattering:
            return

        # chi_c^2 and chi_c^2 ln(chi_a^2) added from the bottom up to each energy, per region
        added = []
        for material, n, table in zip(materials, atom_density, tables):
            E = (table.E[1:] + table.E[:-1]) / 2
            parts = self._scattering_added(beam, material, n, E, np.diff(table.range))
            added.append([np.concatenate(([0.0], np.cumsum(part))) for part in parts])

        def gained(r, high, E):
            table = tables[r]
            return [np.interp(high, table.E, a) - np.interp(E, table.E, a) for a in added[r]]

        # Back from each entry to where that particle came in
        region = np.repeat(np.arange(len(steps)), steps)[self.step]
        ends = np.concatenate(([0.0], np.cumsum(dx)))
        depth = (ends[self.step] + ends[self.step + 1]) / 2
        E = self.energy[self.cell].copy()
        chi_c2, weighted = np.zeros((2, num))
        for r in range(len(steps) - 1, -1, -1):
            here = region >= r
            table = tables[r]
            before = np.minimum(table.energy_at(table.range_at(E) + depth - ends[first[r]]), top[0])
            if r == 0:  # Straggling can put it outside the energies that came in
                before = np.maximum(before, entry.low)
            before = np.where(here, np.maximum(before, E), E)
            for total, part in zip((chi_c2, weighted), gained(r, before, E)):
                total += part
            E = before
            depth = np.where(here, ends[first[r]], depth)
        # A particle in the cell it started in has scattered over half of what is left of it
        fresh = chi_c2 <= 0
        for r in np.unique(region[fresh]):
            pick = fresh & (region == r)
            m = self.cell[pick]
            chi, log = gained(r, top[m], low[m])
            chi_c2[pick] = chi / 4
            weighted[pick] = log / 4
        self.angle_variance, self.scattering, self.screening = self._middle(chi_c2, weighted)

        # The sideways spread: that of beams of single energies, averaged at each depth over those
        # that get there
        cuts = np.linspace(0, 1, SIDEWAYS_NODES + 1)
        fine = np.linspace(entry.top, entry.low, 20001)
        below = np.concatenate(([0.0], np.cumsum(entry.divide(fine)[0])))
        below /= below[-1]
        nodes = np.interp((cuts[1:] + cuts[:-1]) / 2, below, fine)
        E = nodes.copy()
        chi, log = np.zeros((2, len(nodes)))
        drift, variance = np.zeros((2, len(nodes)))
        for k, r in enumerate(np.repeat(np.arange(len(steps)), steps)):
            table = tables[r]
            moving = E > table.bottom
            if not np.any(moving):
                self.sideways_variance[k + 1 :] = self.sideways_variance[k]
                break
            R = table.range_at(E)
            middle, after = table.energy_at(R - dx[k] / 2), table.energy_at(R - dx[k])
            half = gained(r, E, middle)
            tilt = np.zeros(len(nodes))
            some = moving & (chi + half[0] > 0)
            tilt[some] = self._middle((chi + half[0])[some], (log + half[1])[some])[0]
            tilt = np.minimum(tilt, 1 / 3)  # That of any direction at all
            variance += 2 * drift * dx[k] + tilt * dx[k] ** 2
            drift += tilt * dx[k]
            whole = gained(r, E, after)
            chi, log = chi + whole[0], log + whole[1]
            E = np.where(moving, after, E)
            # The share of each node's particles that get to the end of the step: those that came
            # in with more than the energy that just takes them there
            least = table.bottom
            for i in range(r, -1, -1):
                least = tables[i].energy_at(
                    tables[i].range_at(least) + (ends[k + 1] if i == r else ends[first[i + 1]])
                    - ends[first[i]]
                )  # fmt: skip
            there = np.clip((np.interp(-least, -fine, below) - cuts[:-1]) * len(nodes), 0, 1)
            if not np.any(there > 0):
                there = moving.astype(float)
            self.sideways_variance[k + 1] = np.sum(variance * there) / np.sum(there)

    def of_entries(self, values):
        """The angle_variance, scattering or screening of each entry."""
        return values if self.per_entry else values[self.cell]

    def _spread_energies(self, tables, steps, dx, first, starts, share, top, low, width=None):
        """Set step, cell and path for a beam that enters with these energies [eV] and shares. For
        a distribution, width [eV] is the range of energies that each stands for: it is spread over
        about that, so that they join up."""
        found = []
        self.left_over = np.zeros(len(dx))  # [eV], per beam particle
        num = ENTRY_NODES if width is None else min(DISTRIBUTION_NODES, len(top))
        for r, table in enumerate(tables):
            extra = np.zeros(len(starts))
            if width is not None and len(starts):
                high, below = table.range_at(starts + width / 2), table.range_at(starts - width / 2)
                extra = ((high - below) / 2) ** 2
            x = np.concatenate(([0.0], np.cumsum(dx[first[r] : first[r + 1]])))
            out = np.zeros((steps[r], len(top)))
            if len(starts):
                _occupy(
                    out, x, starts, table.range_at(starts), -table.variance_at(starts) - extra, share,
                    top, low, table.range_at(top), table.range_at(low),
                    table.range_at(self.energy), -table.variance_at(self.energy),
                )  # fmt: skip
                # Exactly the step's length for each particle still moving: just after the
                # start, the cells reached hold more, as the depths of a random walk vary
                moving = 1 - _slowed(
                    x, np.array([table.bottom]), np.zeros(1), np.zeros(1),
                    table.range_at(starts), -table.variance_at(starts) - extra, starts, share,
                ) - (1 - share.sum())  # fmt: skip
                self.left_over[first[r] : first[r + 1]] = -np.diff(moving) * table.bottom
                path = np.diff(x) * (moving[1:] + moving[:-1]) / 2
                held = out.sum(axis=1)
                out *= np.divide(path, held, out=np.zeros(steps[r]), where=held > 0)[:, None]
                if r + 1 < len(tables):
                    starts, share, interval = _energies_at(x[-1], table, starts, share, num, extra)
                    width = None if width is None else interval
            k, m = np.nonzero(out > SMALLEST_SHARE * np.diff(x)[:, None])
            found.append((k + first[r], m, out[k, m]))
        self.step, self.cell, self.path = (np.concatenate(a) for a in zip(*found))

    def per_step(self, values, num_steps):
        """The sum over energy of path x values (one per energy cell) in each depth step."""
        return np.bincount(self.step, self.path * values[self.cell], minlength=num_steps)

    def _scattering(self, beam, materials, atom_density, tables, cell_region, top, low):
        """The multiple scattering of the beam when its energy is in each cell: the variance
        [rad^2] of its projected direction (the middle of the distribution), and chi_c^2 [rad^2]
        and ln(4 / chi_a^2), which give the whole distribution (see DirectionSpread). It follows
        the unstraggled beam: at one energy, the scattering so far hardly depends on the depth it
        was reached at."""
        chi_c2 = np.zeros(len(self.energy))  # Added in each cell
        weighted = np.zeros(len(self.energy))
        for r in np.unique(cell_region):
            here = cell_region == r
            path = tables[r].range_at(top[here]) - tables[r].range_at(low[here])
            chi_c2[here], weighted[here] = self._scattering_added(
                beam, materials[r], atom_density[r], self.energy[here], path
            )
        # At the middle of each cell
        return self._middle(np.cumsum(chi_c2) - chi_c2 / 2, np.cumsum(weighted) - weighted / 2)

    @staticmethod
    def _scattering_added(beam, material, atom_density, E, path):
        """chi_c^2 [rad^2], and chi_c^2 ln(chi_a^2), added over each path [cm] at the energy E."""
        particle = BEAMS[beam]
        mass = particle.mass * 1e6
        p = np.sqrt(E * (E + 2 * mass))  # [eV]
        beta = p / (E + mass)
        chi_c2 = np.zeros(len(E))
        weighted = np.zeros(len(E))
        for (Z, _), fraction in material.isotope_fractions.items():
            added = (
                4 * np.pi * atom_density * fraction * path * Z * (Z + 1)
                * (particle.Z * E2 / (p * beta)) ** 2
            )  # fmt: skip
            screening = HBAR_C / (p * 0.885 * BOHR_RADIUS * Z ** (-1 / 3))
            born = Z * particle.Z * FINE_STRUCTURE / beta
            chi_a2 = screening**2 * (1.13 + 3.76 * born**2)
            chi_c2 += added
            weighted += added * np.log(chi_a2)
        return chi_c2, weighted

    @staticmethod
    def _middle(total, weighted):
        """What _scattering returns, from the total chi_c^2 and chi_c^2 ln(chi_a^2)."""
        mean_log = weighted / total
        b = np.log(total / 1.167) - mean_log
        B = np.maximum(b, 1.2)  # B - ln B = b
        for _ in range(60):
            B = np.maximum(b + np.log(B), 1.2)
        return total * (B - 1.2) / 2, total, np.log(4) - mean_log


def harmonic(x):
    """The harmonic number of x >= 0, a whole number or not."""
    y = np.asarray(x, dtype=float) + 7
    digamma = np.log(y) - 1 / (2 * y) - 1 / (12 * y**2) + 1 / (120 * y**4) - 1 / (252 * y**6)
    return digamma + np.euler_gamma - sum(1 / (x + k) for k in range(1, 7))


class DirectionSpread:
    """Spreads emission angles by the spread of the beam's direction, between emission-angle
    bins (edges in degrees, 0 to 180). It conserves the particles, and the spread it gives does
    not depend on the bins' width.

    The matrix of diffusion on the sphere has the Legendre functions as its eigenvectors, with
    the eigenvalues -l (l + 1) / 2, on bins as good as exactly; the same vectors with the moments
    of another distribution of the direction spread the angles by that one."""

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
        self.order = -2 * np.minimum(self.rates, 0)  # l (l + 1), decreasing
        self.harmonic = harmonic(np.sqrt(self.order + 0.25) - 0.5)

    def matrix(self, scattering=0.0, screening=0.0, variance=0.0):
        """The share of the particles in each bin (column) that ends in each bin (row), for
        multiple scattering with this chi_c^2 [rad^2] and ln(4 / chi_a^2), and a Gaussian spread
        with this variance [rad^2] of the projected direction besides."""
        moment = self.order * (screening + 1 - 2 * self.harmonic)
        # That is for l well below 1 / chi_a; past it G_l levels off instead of falling
        moment = np.maximum.accumulate(moment[::-1])[::-1]
        exponent = -scattering / 4 * moment + self.rates * variance
        spread = (self.vectors * np.exp(exponent)) @ self.vectors.T
        # No share is negative: below the rounding error of these sums (at most about the number
        # of bins times the precision), nothing is left but noise
        spread[spread < len(spread) * np.finfo(float).eps] = 0
        spread = spread * self.scale[:, None] / self.scale[None, :]
        return spread / spread.sum(axis=0)
