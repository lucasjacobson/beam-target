"""The neutrons made along the beam: each reaction's spectrum in lab angle and energy, from two-body
kinematics or evaluated (ENDF) data."""

import logging

import numpy as np

from .nuclear import BEAMS, bin_two_body, legendre_cumulative, nuclear_mass, two_body_energy_range
from .parallel import in_parallel
from .straggling import DirectionSpread
from .units import MEV

logger = logging.getLogger(__name__)

# The spectra of evaluated (ENDF) continua and lab-frame tables are calculated on a grid of
# beam energies and interpolated linearly between them. The grid starts with steps of
# ENDF_ENERGY_STEP [relative, and at least the absolute value in MeV] and is halved until
# halving it changes the neutrons (summed over position) in the (angle, energy) cells holding
# over ENDF_INTERPOLATION_CELLS of the peak by at most ENDF_INTERPOLATION_TOLERANCE (rms
# relative change); the result, on the finer grid, is then within about half that. A grid
# too coarse leaves a jitter of up to 25% between neighboring cells (18 MeV p + Be at 4%
# steps on 1 degree and 0.1 MeV cells). At most ENDF_MAX_HALVINGS halvings; if that is not
# enough, the case gets a warning.
ENDF_ENERGY_STEP = (0.04, 0.01)
ENDF_INTERPOLATION_TOLERANCE = 0.02
ENDF_INTERPOLATION_CELLS = 0.01
ENDF_MAX_HALVINGS = 6
# Angle cells over which evaluated continuum distributions are integrated before conversion to
# the lab: this many per output angle bin, and at least ENDF_MIN_ANGLE_CELLS (two-body lines
# are binned exactly, see nuclear.bin_two_body)
ENDF_ANGLE_CELLS_PER_BIN = 8
ENDF_MIN_ANGLE_CELLS = 180
# The spreads of the beam's direction that emission angles are calculated for (see
# _beam_samples): from ANGLE_SPREAD_START of an angle bin, each ANGLE_SPREAD_RATIO times the last
ANGLE_SPREAD_START, ANGLE_SPREAD_RATIO = 0.1, 1.3


def _interpolation_change(fine, coarse):
    """The rms relative change from coarse to fine over the (angle, energy) cells of fine
    holding over ENDF_INTERPOLATION_CELLS of its peak (0 if it has no neutrons)."""
    top = np.max(fine)
    if top <= 0:
        return 0.0
    cells = fine > ENDF_INTERPOLATION_CELLS * top
    return float(np.sqrt(np.mean(((fine[cells] - coarse[cells]) / fine[cells]) ** 2)))


class Spectra:
    """Calculates the neutrons each reaction makes (part of BeamTarget)."""

    def calculate_reactions(self):
        """Calculate each reaction's neutrons on the output mesh, per beam particle.

        Sets self.spectra[rxn] (see _two_body_spectrum for the DROSG reactions and
        _endf_spectrum for evaluated data).
        """
        self.spectra = {}
        for rxn in self.reactions:
            if self._is_endf(rxn):
                self.spectra[rxn] = self._endf_spectrum(rxn)
            else:
                self.spectra[rxn] = self._two_body_spectrum(rxn)

    def _production_at(self, rxn, E):
        """Return the neutron production cross section [b] of a reaction at lab beam energies
        E [eV] (array), and its two-body lines as [(masses, cross section [b])]."""
        reaction = self.reactions[rxn]
        E = np.asarray(E, dtype=float)
        if self._is_endf(rxn):
            production = reaction.production
            total = np.zeros(len(E))
            lines = []
            m1, m2 = BEAMS[self.beam].mass, nuclear_mass(*reaction.target)
            m_n = self.particle.mass
            for channel in production.channels:
                sigma = channel.xs(E) * channel.yield_(E)  # Tabulated in eV
                total += sigma
                if channel.law == 2:
                    lines.append(((m1, m2, m_n, m1 + m2 - m_n - channel.q), sigma))
            return total, lines
        data = self.xs_data[rxn]
        E_data = reaction.data_energy(E)
        total = np.interp(E_data, data["E"], data["total"], left=0, right=np.nan)
        c0 = np.interp(E_data, data["E"], data["coeffs"][:, 0], left=0, right=np.nan)
        sigma = np.nan_to_num(4 * np.pi * total * c0)
        return sigma, [(reaction.masses(), sigma)]

    def _beam_samples(self, density):
        """The beam energies at which to calculate a reaction with this density of target atoms
        [1/cm^3] in each internal bin.

        Returns (E, coef, rows, num_rows, finish): the beam energies [MeV]; the n_target dx
        (beam fraction) [1/b] of each, multiplying a cross section; the row of the spectra
        each belongs to; the number of rows; and finish(spectra, sigma), which turns spectra
        with those rows, and the cross section at each energy, into the spectra on the
        output position bins and the mean cross section in each internal bin.

        Without energy straggling or scattering there is one energy per internal bin, and the rows are the output
        position bins. With either, there is one per output position bin and energy cell of the
        beam (see straggling.Occupancy). The spread of the beam's direction (scattering, and
        the divergence, see direction_variance_mids) differs between them. Each is shared between two of a set of
        amounts of scattering (linearly), each with its own row, and finish spreads the
        emission angles (see straggling.DirectionSpread).
        """
        num_internal = len(self.dx)
        output_rows = self._output_position_index()
        if self.occupancy is None:
            E = self.beam_energy_mids / MEV
            idx = np.flatnonzero((density > 0) & (E > 0))

            def finish(spectra, sigma):
                sigma_mids = np.zeros(num_internal)
                sigma_mids[idx] = sigma
                return spectra, sigma_mids

            coef = density[idx] * 1e-24 * self.dx[idx] * self.beam_fraction_mids[idx]
            return E[idx], coef, output_rows[idx], self.position_bins_total, finish

        occupancy = self.occupancy
        use = density[occupancy.step] > 0
        k, m, path = occupancy.step[use], occupancy.cell[use], occupancy.path[use]
        weight = density[k] * 1e-24 * path * self.beam_fraction_mids[k]
        cells = len(occupancy.energy)
        key, place = np.unique(output_rows[k] * cells + m, return_inverse=True)
        weight = np.bincount(place, weight, minlength=len(key))
        row, cell = key // cells, key % cells
        direction_variance = self.direction_variance_mids[self.out_grid_inds[:-1]]
        if not (self.energy_straggling or self.scattering):  # Only a distribution of energies
            direction_variance = np.zeros_like(direction_variance)
        if occupancy.per_entry:  # The scattering depends on the depth too
            scattering, entry_screening = (
                np.bincount(place, path * values[use], minlength=len(key))
                / np.bincount(place, path, minlength=len(key))
                for values in (occupancy.scattering, occupancy.screening)
            )
        else:
            scattering = occupancy.scattering[cell]

        # The amounts of scattering (chi_c^2): 0, then growing by the square of
        # ANGLE_SPREAD_RATIO, from one that spreads the direction by a fraction of a bin (its
        # variance is several times chi_c^2)
        smallest = (ANGLE_SPREAD_START * np.radians(self.angle_bin_width)) ** 2 / 5
        if self.num_angle_bins_out == 1 or len(key) == 0:
            spreads = np.zeros(1)
        else:
            top = max(scattering.max(), smallest)
            count = int(np.ceil(np.log(top / smallest) / np.log(ANGLE_SPREAD_RATIO**2))) + 1
            spreads = np.append(0.0, smallest * ANGLE_SPREAD_RATIO ** (2 * np.arange(count)))
        n = len(spreads)
        if occupancy.per_entry:
            order = np.argsort(scattering)
            screening = np.interp(spreads, scattering[order], entry_screening[order])
        else:
            screening = np.interp(spreads, occupancy.scattering, occupancy.screening)
        if n == 1:
            index, coef, node = np.arange(len(key)), weight, np.zeros(len(key), dtype=int)
        else:
            i = np.clip(np.searchsorted(spreads, scattering, side="right") - 1, 0, n - 2)
            t = np.clip((scattering - spreads[i]) / (spreads[i + 1] - spreads[i]), 0, 1)
            index = np.tile(np.arange(len(key)), 2)
            coef = np.concatenate((weight * (1 - t), weight * t))
            node = np.concatenate((i, i + 1))
        used = coef > 0
        index, coef, node = index[used], coef[used], node[used]
        pairs, rows = np.unique(row[index] * n + node, return_inverse=True)
        directions = DirectionSpread(self.angle_grid_out) if n > 1 else None
        tilts, tilt = np.unique(direction_variance[pairs // n], return_inverse=True)

        def finish(spectra, sigma):
            out = np.zeros((self.position_bins_total, *spectra.shape[1:]))
            for j, d in np.unique(np.column_stack((pairs % n, tilt)), axis=0):
                here = np.flatnonzero((pairs % n == j) & (tilt == d))
                part = spectra[here]
                if n > 1 and (spreads[j] > 0 or tilts[d] > 0):
                    matrix = directions.matrix(spreads[j], screening[j], tilts[d])
                    part = np.einsum("ab,rbe->rae", matrix, part)
                np.add.at(out, pairs[here] // n, part)
            sigma_cells = np.zeros(cells)  # One value per cell, whatever its row
            sigma_cells[cell[index]] = sigma
            return out, occupancy.per_step(sigma_cells, num_internal) / self.dx

        return occupancy.energy[cell[index]] / MEV, coef, rows, len(pairs), finish

    def _output_position_index(self):
        """Return the output position bin of each internal position bin."""
        offsets = np.cumsum(np.concatenate(([0], self.position_bins[:-1])))
        return np.concatenate(
            [
                np.floor_divide(np.arange(n), ratio) + offset
                for n, ratio, offset in zip(
                    self.position_bins_internal, self.x_ratio_per_region, offsets
                )
            ]
        ).astype(int)

    def _two_body_spectrum(self, rxn):
        """Calculate the neutrons of a DROSG two-body reaction on the output mesh, per beam
        particle.

        The center-of-mass (CM) differential cross section at the beam energy E in each
        internal bin is

            dsigma/dOmega_cm(E, mu) = total(E) * sum_l coeffs[l](E) * P_l(mu)

        with the DROSG data (see read_cross_sections) interpolated linearly to the energy the
        data are tabulated at (see nuclear.Reaction.data_energy); zero below the data. Each
        internal bin adds n_target dx times the fraction of the beam still present (see
        calculate_attenuation). The line the neutrons make at each beam energy is split where
        it crosses the output bin edges and binned exactly, with relativistic two-body
        kinematics (see nuclear.bin_two_body). For an inverse reaction (data for the target as
        the beam), the CM angle in the data is measured from the other particle, so the odd
        Legendre terms change sign.

        The neutron energy mesh spans the reaction's energies over the beam energies in the
        case, aligned to energy_bin_width (one bin from 0 if the reaction is below its
        threshold everywhere).

        Returns a dict like _endf_spectrum's.
        """
        reaction = self.reactions[rxn]
        masses = reaction.masses()
        density = self.target_density_mids[rxn]
        E, coef, rows, num_rows, finish = self._beam_samples(density)
        width = self.energy_bin_width / MEV
        # Over the whole beam, also where it does not meet this target
        E_all = self.beam_energy_mids / MEV  # The kinematics are in MeV
        low, high = two_body_energy_range(np.append(E_all, E), *masses)
        if np.all(np.isnan(low)):
            lowest = highest = 0.0
        else:
            lowest, highest = np.nanmin(low), np.nanmax(high)
        energy_min = np.floor(lowest / width) * width
        num = max(1, int(round((np.ceil(highest / width) * width - energy_min) / width)))
        grid = np.linspace(energy_min, energy_min + num * width, num + 1)

        # dsigma/dmu = 2 pi total sum_l coeffs[l] P_l(mu) [b], at each active bin
        data = self.xs_data[rxn]
        E_data = reaction.data_energy(E * MEV)
        total = np.interp(E_data, data["E"], data["total"], left=0, right=np.nan)
        coeffs = np.column_stack(
            [
                np.interp(E_data, data["E"], column, left=0, right=np.nan)
                for column in data["coeffs"].T
            ]
        ).reshape(len(E), -1)
        # Only up to the last coefficient that is not zero anywhere (the higher ones are zero
        # at low beam energies)
        used = np.flatnonzero(np.any(coeffs != 0, axis=0))
        coeffs = coeffs[:, : used[-1] + 1] if len(used) else coeffs[:, :1]
        b = 2 * np.pi * total[:, None] * coeffs
        if reaction.inverse:
            b[:, 1::2] *= -1

        def cumulative(index, x):
            return legendre_cumulative(b[index], x)

        per_particle, sigma = bin_two_body(
            E, coef, rows, num_rows, self.angle_grid_out, grid, masses, cumulative
        )
        per_particle, sigma_mids = finish(per_particle, sigma)
        return {"energy_grid": grid * MEV, "per_particle": per_particle, "sigma_mids": sigma_mids}

    def _endf_spectrum(self, rxn):
        """Calculate the neutrons of an evaluated reaction on the output mesh, per beam
        particle.

        Each internal bin adds n_target dx sigma times the fraction of the beam still
        present (see calculate_attenuation). Two-body channels (discrete levels, LAW=2) are
        calculated at the beam energy of every internal bin, with its own kinematics (see
        endf.ParticleProduction.two_body_spectrum): each level makes a sharp line in lab energy
        and angle at one beam energy, so interpolating between beam energies would leave a
        band for each beam energy calculated. The other channels, whose spectra change
        smoothly with the beam energy, are calculated (see lab_spectrum) at beam energies from
        the highest to the lowest in the target and interpolated linearly to the beam energy
        in each internal bin, continua and lab-frame tables (LAW=7) each on their own grid,
        refined until the interpolation has converged (see ENDF_ENERGY_STEP and
        _interpolated_spectra). The neutron energy mesh runs from 0 to the highest lab energy,
        in steps of energy_bin_width.

        Returns {"energy_grid": the energy mesh [eV], "per_particle": neutrons per beam
        particle on the output (position, angle, energy) mesh, "sigma_mids": the neutron
        production cross section [b] at each internal bin (as interpolated)}.
        """
        production = self.reactions[rxn].production
        # The nuclear data are in MeV
        E, coef, rows, num_rows, finish = self._beam_samples(self.target_density_mids[rxn])
        width = self.energy_bin_width / MEV
        if len(E) == 0:
            grid = np.array([0.0, width])
            per_particle = np.zeros((self.position_bins_total, self.num_angle_bins_out, 1))
            return {
                "energy_grid": grid * MEV,
                "per_particle": per_particle,
                "sigma_mids": np.zeros(len(self.dx)),
            }

        num = max(1, int(np.ceil(production.max_lab_energy(E.max()) / width)))
        grid = np.arange(num + 1) * width
        per_particle = np.zeros((num_rows, self.num_angle_bins_out, num))
        sigma_samples = np.zeros(len(E))
        # Angle cells over which each distribution is integrated: several per output angle bin
        num_cm_angles = max(
            ENDF_MIN_ANGLE_CELLS, ENDF_ANGLE_CELLS_PER_BIN * self.num_angle_bins_out
        )

        # Smooth channels, interpolated between beam energies: continua (LAW=1, 6) and lab-frame
        # tables (LAW=7), each on its own grid of beam energies
        laws = {c.law for c in production.channels if c.law != 2}
        for group in ({law for law in laws if law != 7}, {7} & laws):
            if not group:
                continue
            binned = {}  # Lab-frame tables binned on this mesh, shared by the beam energies
            # Only if all of this target is in solids, as its regions share these spectra
            region = np.repeat(np.arange(self.num_regions), self.position_bins_internal)
            solid = bool(np.all(self.solid[region[self.target_density_mids[rxn] > 0]]))

            def spectrum_at(energy, group=group, binned=binned):
                return production.lab_spectrum(
                    energy,
                    self.angle_grid_out,
                    grid,
                    num_cm_angles=num_cm_angles,
                    two_body=False,
                    laws=group,
                    cache=binned,
                    solid=solid,
                )

            spectra, sigma = self._interpolated_spectra(
                rxn, group, E, coef, rows, spectrum_at, per_particle.shape
            )
            per_particle += spectra
            sigma_samples += sigma
        if production.has_two_body:  # Discrete levels: at each bin's own beam energy
            two_body, sigma_two_body = production.two_body_spectrum(
                E,
                coef,
                rows,
                num_rows,
                self.angle_grid_out,
                grid,
            )
            per_particle += two_body
            sigma_samples += sigma_two_body
        per_particle, sigma_mids = finish(per_particle, sigma_samples)
        return {"energy_grid": grid * MEV, "per_particle": per_particle, "sigma_mids": sigma_mids}

    def _interpolated_spectra(self, rxn, group, E, coef, rows, spectrum_at, shape):
        """Return (per_particle, sigma) for the channels of an evaluated reaction with laws
        in group, calculated at a grid of beam energies and interpolated linearly to the beam
        energy of each active internal bin (E [MeV], with coef the n_target dx (beam
        fraction) and rows the output position bin of each): the neutrons per beam particle on
        the output mesh (an array of shape shape) and the production cross section [b] of
        each bin. spectrum_at(energy) returns (spectrum, cross section) at a beam energy.

        The grid starts ENDF_ENERGY_STEP apart and is halved (adding the midpoints) until the
        neutrons, summed over position, change by at most ENDF_INTERPOLATION_TOLERANCE (see
        ENDF_ENERGY_STEP) from the coarser grid to the finer one, whose result is kept. Each
        pass calculates the spectra of the finer grid once and builds both results from them,
        so no spectra are kept between passes. If ENDF_MAX_HALVINGS are not enough, a warning
        is added to self.warnings.
        """
        top, bottom = E.max(), E.min()
        rel, step_min = ENDF_ENERGY_STEP
        coarse = [top]
        while coarse[-1] > bottom:
            coarse.append(max(bottom, coarse[-1] - max(rel * coarse[-1], step_min)))
        coarse = np.array(coarse)
        if len(coarse) == 1:  # One beam energy: nothing to interpolate
            per_particle, sigma, _, _ = self._spectra_on_grid(
                coarse, None, E, coef, rows, spectrum_at, shape
            )
            return per_particle, sigma
        for halving in range(1, ENDF_MAX_HALVINGS + 1):
            fine = np.empty(2 * len(coarse) - 1)
            fine[0::2], fine[1::2] = coarse, (coarse[:-1] + coarse[1:]) / 2
            per_particle, sigma, cells_fine, cells_coarse = self._spectra_on_grid(
                fine, coarse, E, coef, rows, spectrum_at, shape
            )
            change = _interpolation_change(cells_fine, cells_coarse)
            if change <= ENDF_INTERPOLATION_TOLERANCE:
                break
            coarse = fine
        else:
            self.warnings.append(
                f"{self.reactions[rxn].label}: the interpolation of its spectra between beam "
                f"energies had not converged after {ENDF_MAX_HALVINGS} halvings of the beam "
                f"energy step (halving it again changed the neutrons by {change:.1%} rms in "
                "the (angle, energy) cells): expect a jitter of about that size between "
                "neighboring cells"
            )
        logger.debug(
            f"{self.name}: {self.reactions[rxn].label} laws {sorted(group)}: {len(fine)} beam "
            f"energies ({halving} halving(s)), last change {change:.2%} rms"
        )
        return per_particle, sigma

    def _spectra_on_grid(self, fine, coarse, E, coef, rows, spectrum_at, shape):
        """Interpolate spectra between the beam energies fine (descending) to the active bins
        (see _interpolated_spectra), and also, if coarse (every other energy of fine) is
        given, between those alone. Returns (per_particle on fine, sigma on fine, neutrons
        per (angle, energy) cell on fine, the same on coarse or None)."""

        def interpolation(grid):
            # Each bin between grid[k] (above) and grid[k + 1], a fraction t of the way down
            if len(grid) == 1:
                return np.zeros(len(E), dtype=int), np.zeros(len(E))
            k = np.clip(np.searchsorted(-grid, -E, side="right") - 1, 0, len(grid) - 2)
            return k, (grid[k] - E) / (grid[k] - grid[k + 1])

        def weights(k, t, j, last):
            k1 = np.minimum(k + 1, last)
            return np.where(k == j, 1 - t, 0.0) + np.where((k1 == j) & (k1 != k), t, 0.0)

        k, t = interpolation(fine)
        kc, tc = interpolation(coarse) if coarse is not None else (None, None)
        used = [j for j in range(len(fine)) if np.any(weights(k, t, j, len(fine) - 1) > 0)]
        if coarse is not None:
            used = sorted(
                set(used)
                | {
                    2 * j
                    for j in range(len(coarse))
                    if np.any(weights(kc, tc, j, len(coarse) - 1) > 0)
                }
            )
        per_particle = np.zeros(shape)
        cells_fine = np.zeros(shape[1:])
        cells_coarse = np.zeros(shape[1:]) if coarse is not None else None
        totals = np.zeros(len(fine))
        # In order, so the sums do not depend on how the work is shared out
        results = in_parallel(spectrum_at, [fine[j] for j in used])
        for j, (spectrum, totals[j]) in zip(used, results):
            w = coef * weights(k, t, j, len(fine) - 1)
            use = w > 0
            if np.any(use):
                by_row = np.bincount(rows[use], w[use], minlength=shape[0])
                touched = np.flatnonzero(by_row)
                per_particle[touched] += by_row[touched, None, None] * spectrum[None]
                cells_fine += np.sum(w) * spectrum
            if coarse is not None and j % 2 == 0:
                cells_coarse += np.sum(coef * weights(kc, tc, j // 2, len(coarse) - 1)) * spectrum
        k1 = np.minimum(k + 1, len(fine) - 1)
        sigma = (1 - t) * totals[k] + t * totals[k1]
        return per_particle, sigma, cells_fine, cells_coarse
