"""The MCNP SDEF source card of a case (docs/outputs.md describes it)."""

import textwrap

import numpy as np

from .openmc_source import _unit_vector, gaussian_radial_table, standard_direction
from .results import _make_parent_dir
from .units import MEV

# Beam radii that agree to this many significant digits share a distribution in the correlated
# SDEF card: those of a beam that fills the wall can differ in the last digit
SAME_RADIUS_DIGITS = 12

# The highest number a distribution can have in MCNP
MAX_DISTRIBUTION = 999


class TooManyDistributions(ValueError):
    """A correlated SDEF card would need more than MAX_DISTRIBUTION distributions."""


# MCNP source direction -> (AXS vector, VEC vector, reverse the position distributions).
# For "-z" the extent runs along +z and the position-dependent distributions are written
# in reverse order instead of using AXS = 0 0 -1, which ADVANTG does not handle correctly.
# As a result, for "-z" POS is the downstream (backstop) end of the source; for every other
# direction POS is the point where the beam enters the first region. get_mcnp_sdef takes
# the beam entry point for every direction and sets POS accordingly. Any other direction is a
# vector, used for both AXS and VEC.
SDEF_DIRECTIONS = {
    "-x": ("-1 0 0", "-1 0 0", False),
    "+x": ("1 0 0", "1 0 0", False),
    "-y": ("0 -1 0", "0 -1 0", False),
    "+y": ("0 1 0", "0 1 0", False),
    "-z": ("0 0 1", "0 0 -1", True),
    "+z": ("0 0 1", "0 0 1", False),
}


def vector_text(v):
    """Return a vector for a card, to 15 significant digits: three fit in 80 columns."""
    return " ".join(f"{x + 0.0:.15g}" for x in v)  # + 0.0 turns -0.0 into 0


def _direction_label(direction):
    """A direction in its standard form (see standard_direction) as text for a note."""
    if isinstance(direction, str):
        return direction
    return "(" + " ".join(f"{x + 0.0:.6g}" for x in direction) + ")"


def _format_values(values, fmt, per_line, indent="\n       "):
    """Format values as an MCNP data list, wrapping after every per_line entries. fmt is a
    format specification or a function that returns the text for one value."""
    s = ""
    for i, x in enumerate(values):
        if i > 0 and i % per_line == 0:
            s += indent
        s += " " + (fmt(x) if callable(fmt) else format(x, fmt))
    return s


def _clean_float_text(x):
    """Return a float as Python stores it (shortest exact text), without floating-point
    artifacts such as 131.90200000000002 from adding up lengths."""
    return repr(float(f"{x:.12g}"))


def _cosine_text(x):
    """Return a cosine with 15 decimal places in a fixed width of 18 characters, so columns line
    up; values within 1e-12 of zero (such as cos(90 deg), 6.1e-17 in floating point) are 0."""
    return f"{0.0 if abs(x) < 1e-12 else float(x):18.15f}"


class SdefCard:
    """Writes a case as an MCNP SDEF card (part of BeamTarget)."""

    def sdef_positions(self, direction="-z", entry_position=None, backstop_position=None):
        """Return (entry, backstop): the points [cm] where the beam enters the first region
        and where it reaches the backstop, from one of them (the source's total length apart
        along the beam direction). Give entry_position or backstop_position, not both; with
        neither, the beam enters at the origin. backstop_position places the source by its
        backstop end, which stays put even when a length is calculated.
        """
        u = _unit_vector(direction)
        if entry_position is not None and backstop_position is not None:
            raise ValueError("give entry_position or backstop_position, not both")
        given = backstop_position if entry_position is None else entry_position
        name = "entry_position" if backstop_position is None else "backstop_position"
        point = np.array((0.0, 0.0, 0.0) if given is None else given, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(f"{name} must be three numbers (x, y, z), got {given!r}")
        along = self.x_grid_out[-1] * u
        if backstop_position is None:
            return point, point + along
        return point - along, point

    def get_mcnp_sdef(
        self,
        direction="-z",
        run_info=None,
        entry_position=None,
        backstop_position=None,
        correlated=False,
    ):
        """Return an MCNP SDEF source definition as a string.

        The source is a cylinder along the beam axis, from where the beam enters the first region
        to the backstop, headed by the case summary (see get_summary) and notes on using it;
        docs/outputs.md describes the card. Place it by its entry point (entry_position) or its
        backstop end (backstop_position); see sdef_positions. For -z the card runs along +z with
        POS at the backstop end (see SDEF_DIRECTIONS); for every other direction POS is the entry
        point.

        Args:
            direction: Beam direction, one of SDEF_DIRECTIONS ("-x", "+x", ..., "+z") or any
                vector (x, y, z).
            run_info: Optional extra entries for the summary's [run] section.
            entry_position: Point where the beam enters the first region, (x, y, z) [cm].
            backstop_position: Point where the beam reaches the backstop, instead.
            correlated: Whether to keep how the angles and energies change along the beam (see
                _sdef_correlated), in a longer card.
        """
        if self.yield_total == 0:
            raise ValueError(f"{self.name}: no {self.particle.plural} are produced, so no source")
        entry, backstop = self.sdef_positions(direction, entry_position, backstop_position)
        direction = standard_direction(direction)
        if isinstance(direction, str):
            axs, vec, reverse_x = SDEF_DIRECTIONS[direction]
        else:
            axs = vec = vector_text(direction)
            reverse_x = False
        length = self.x_grid_out[-1]
        pos = backstop if reverse_x else entry  # For -z the card runs along +z from the backstop

        def point(p):
            return " ".join(f"{v + 0.0:.12g}" for v in p)  # + 0.0 turns -0.0 into 0

        # The radius varies along the beam if it diverges or a narrower wall scrapes it
        gaussian = self.beam_profile == "gaussian"
        divergent = np.ptp(self.radius_mids_out) > 0 or (
            gaussian and np.ptp(self.sigma_mids_out) > 0  # Spread sideways by scattering
        )
        isotropic = self.angle_bin_width == 180
        dashed_line = "c " + "-" * 78 + "\n"

        run = {
            **(run_info or {}),
            "sdef_direction": direction,
            "sdef_entry_position": entry,
            "sdef_backstop_position": backstop,
        }
        s = self._sdef_header(dashed_line, run)

        # Notes on using the source
        s += "c\n"
        s += "c     Using this source:\n"
        name = self.particle.name
        s += f"c     - Tallies are per source {name}: multiply them by yield_total\n"
        s += f"c       ({self.yield_total:.6e} {self.rate_unit}) for absolute rates.\n"
        s += f"c     - The beam enters at ({point(entry)}) cm, travels along {_direction_label(direction)}"
        s += " and\n"
        s += (
            f"c       reaches the backstop at ({point(backstop)}) cm, {length:.6g} cm further on.\n"
        )
        if reverse_x:
            s += "c       This -z card runs along +z, so POS is the backstop end.\n"
        if correlated:
            cards, notes = self._sdef_correlated(reverse_x, dashed_line)
            s += notes
        elif isotropic:
            s += "c     - Emission is isotropic, with one energy spectrum for all positions.\n"
        else:
            s += f"c     - {name.capitalize()} energy depends on emission angle but not on position"
            s += " along the\n"
            s += f"c       beam: the drop in {name} energy as the beam slows is averaged out.\n"
            s += "c       This is a limitation of MCNP: an SDEF distribution can depend on only\n"
            s += "c       one other variable, so energy depends on direction (ERG = FDIR) and\n"
            s += "c       cannot also depend on position along the beam.\n"
            s += "c     - The angular distribution is also averaged over position along the\n"
            s += "c       beam, again because of MCNP: making direction depend on position\n"
            s += "c       (DIR = FEXT) is not accepted together with ERG = FDIR.\n"
            s += "c     - source_correlated.sdef, a longer card written unless the input file has\n"
            s += "c       mcnp_correlated = false, keeps both.\n"
        s += "c\n"
        s += dashed_line

        # SDEF card
        s += "c\n"
        s += f"  sdef  par = {self.particle.mcnp}\n"
        s += f"        pos = {point(pos)}\n"
        s += f"        axs = {axs}\n"
        s += f"        vec = {vec}\n"
        if correlated:
            return s + cards
        s += "        ext = d1\n"
        if not isotropic:
            s += "        dir = d2\n"
        s += "        rad = fext = d3\n" if divergent else "        rad = d3\n"
        s += "        erg = d4\n" if isotropic else "        erg = fdir = d4\n"
        s += "c\n"
        s += dashed_line

        # Extent distribution: region boundaries, with interpolated points inside each region
        ext = sum(np.sum(self.neutrons[rxn], (1, 2)) for rxn in self.reactions)
        nvals = self.position_bins
        Lvals = self.length
        if reverse_x:
            ext = ext[::-1]
            nvals = nvals[::-1]
            Lvals = Lvals[::-1]
        si1 = "0"
        for n, x in zip(nvals, np.cumsum(Lvals)):  # x: position of each region's far end
            if n == 2:
                si1 += " i"
            elif n > 2:
                si1 += f" {n - 1}i"
            si1 += f" {_clean_float_text(x)}"
        si1 = textwrap.fill(si1, width=72).replace("\n", "\n        ")
        s += "c\n"
        s += "  sc1   Extent distribution\n"
        s += f"  si1   {si1}\n"
        s += "  sp1  " + _format_values(np.append(0, ext), ".5e", 6) + "\n"
        s += "c\n"
        s += dashed_line

        # Angular distribution. MCNP needs increasing cosines, so bins run from 180 to 0 deg.
        if not isotropic:
            dir_vals = sum(np.sum(self.neutrons[rxn], (0, 2)) for rxn in self.reactions)
            s += "c\n"
            s += "  sc2   Angular distribution\n"
            # Three cosines per line keeps the lines within 80 characters
            s += "  si2  " + _format_values(self.cosine_grid_out[::-1], _cosine_text, 3) + "\n"
            s += "  sp2  " + _format_values(np.append(0, dir_vals[::-1]), "11.5e", 6) + "\n"
            s += "c\n"
            s += dashed_line

        # Radial distribution: uniform in area out to the beam edge radius of each bin, or for
        # a Gaussian beam the Gaussian cut off there (a density, interpolated linearly)
        s += "c\n"
        if gaussian:
            wobble = self.beam_wobble_radius or 0.0
            grown = self.sigma_mids_out[-1]
            s += (
                f"  sc3   Radius: Gaussian, sigma = {self.beam_sigma:.5g}"
                + (f" - {grown:.4g} cm" if grown > self.beam_sigma else " cm")
                + (f", wobbled at {wobble:.5g} cm" if wobble else "")
                + ", cut off\n"
            )
        else:
            s += "  sc3   Radial distribution\n"
        if divergent:
            rmids = self.radius_mids_out[::-1] if reverse_x else self.radius_mids_out
            smids = self.scrape_mids_out[::-1] if reverse_x else self.scrape_mids_out
            s += "  ds3 S" + _format_values(101 + np.arange(len(rmids)), "3d", 18) + "\n"
            s += "c\n"
            sigmas = self._radial_sigmas()[:: -1 if reverse_x else 1]
            for i, (r, scraped, sigma) in enumerate(zip(rmids, smids, sigmas)):
                text = self._sdef_radial(101 + i, r, sigma)
                if scraped > 0:  # After the first line, which is short enough for the comment
                    first, _, rest = text.partition("\n")
                    text = f"{first}  $ ({scraped * 100:.2f}% scraped)" + (
                        "\n" + rest if rest else ""
                    )
                s += text + "\n"
        else:
            s += self._sdef_radial(3, self.radius_mids_out[0], self._radial_sigmas()[0]) + "\n"
        s += "c\n"
        s += dashed_line

        # Energy distribution: one segment of bins per group of reactions whose energies
        # overlap (such as DD and DT side by side), each starting with a zero bin
        s += "c\n"
        s += "  sc4   Energy distribution\n"
        if isotropic:
            spectra = {rxn: np.sum(self.neutrons[rxn], (0, 1)) for rxn in self.reactions}
            si, sp = self._sdef_energy_bins(spectra, trim=False)
            s += f"  si4  {si}\n"
            s += "  sp4  " + _format_values(sp, ".5e", 6) + "\n"
            s += "c\n"
        else:
            sids = 501 + np.arange(self.num_angle_bins_out)
            s += "  ds4 S" + _format_values(sids, "3d", 18) + "\n"
            s += "c\n"
            for i, sid in enumerate(sids):
                # Distribution i covers angle bin i counted from 180 degrees, matching si2; k is
                # that bin's index in angle_grid_out, which runs from 0 degrees
                k = self.num_angle_bins_out - 1 - i
                spectra = {rxn: np.sum(self.neutrons[rxn][:, k, :], 0) for rxn in self.reactions}
                note = ""
                if not any(np.any(spectrum > 0) for spectrum in spectra.values()):
                    # No neutrons at these angles (sp2 gives them zero probability), but the
                    # distribution must still be valid: use the spectrum over all angles
                    spectra = {rxn: np.sum(self.neutrons[rxn], (0, 1)) for rxn in self.reactions}
                    note = f"; no {name}s, never sampled"
                si, sp = self._sdef_energy_bins(spectra, trim=True)
                s += (
                    f"  sc{sid:<3d} Energy distribution "
                    f"({self.angle_grid_out[k]:.12g} - {self.angle_grid_out[k + 1]:.12g} degrees"
                    f"{note})\n"
                )
                s += f"  si{sid:<3d}{si}\n"
                s += f"  sp{sid:<3d}" + _format_values(sp, ".5e", 6) + "\n"
                s += "c\n"
        s += dashed_line

        return s

    def _radial_sigmas(self):
        """The standard deviation [cm] of a Gaussian beam over each output position bin; 0 for a
        uniform beam."""
        if self.beam_profile == "gaussian":
            return self.sigma_mids_out
        return np.zeros(self.position_bins_total)

    def _sdef_radial(self, sid, r, sigma):
        """Return distribution sid, of the radius: uniform in area out to the beam edge radius r
        [cm], or for a Gaussian beam the Gaussian of standard deviation sigma [cm] cut off there
        (a density, interpolated linearly)."""
        edge = repr(float(r))  # Exactly as stored, however small
        if self.beam_profile != "gaussian":
            return f"  si{sid:<3d} 0 {edge}"
        radii, density = gaussian_radial_table(sigma, r, self.beam_wobble_radius or 0)
        # The radii are evenly spaced from 0 to the edge: MCNP's "ni" fills them in
        text = f"  si{sid:<3d} A 0 {len(radii) - 2}i {edge}"
        return text + f"\n  sp{sid:<3d}" + _format_values(density / density.max(), ".5e", 6)

    def _energy_zones(self, bins, count):
        """Group the output position bins (increasing indices) into at most count runs over
        which the beam loses about the same energy, none across a region boundary unless there are
        more regions than that. Returns the run of each bin."""
        energy = self.mean_energy_grid[self.out_grid_inds]
        energy = ((energy[:-1] + energy[1:]) / 2)[bins]
        region = np.repeat(np.arange(len(self.position_bins)), self.position_bins)[bins]
        parts = [np.flatnonzero(region == r) for r in np.unique(region)]
        if len(parts) > count:
            parts = [np.arange(len(bins))]
        drops = [energy[part[0]] - energy[part[-1]] for part in parts]
        share = np.ones(len(parts), dtype=int)  # Runs in each part
        for _ in range(count - len(parts)):
            loss = [drop / n if n < len(part) else -1 for drop, n, part in zip(drops, share, parts)]
            if max(loss) <= 0:
                break
            share[np.argmax(loss)] += 1
        runs = np.zeros(len(bins), dtype=int)
        for k, (part, drop, n) in enumerate(zip(parts, drops, share)):
            if n == len(part):
                inside = np.arange(n)
            elif drop > 0:
                inside = np.minimum((energy[part[0]] - energy[part]) / drop * n, n - 1).astype(int)
            else:
                inside = np.zeros(len(part), dtype=int)
            runs[part] = k * len(bins) + inside
        return np.unique(runs, return_inverse=True)[1]

    def _sdef_correlated(self, reverse_x, dashed_line):
        """Return (cards, notes) for a source that keeps the correlation between position, angle,
        and energy: the SDEF card from its TME entry on, its distributions, and comment lines.

        An SDEF distribution can depend on only one other variable, so here they all depend on the
        same one, which numbers the (position bin, angle bin) pairs: TME, the source time,
        always zero. (TR would do in MCNP, but ADVANTG refuses sources with transformations.) Each
        pair has its own probability, so the angular distribution is exact in every position bin.
        MCNP allows MAX_DISTRIBUTION distributions, too few for an energy spectrum of each pair, so
        position bins share theirs in zones (see _energy_zones), as many as fit.
        """
        joint = sum(np.sum(self.neutrons[rxn], 2) for rxn in self.reactions)
        bins = np.flatnonzero(np.any(joint > 0, 1))
        angles = np.flatnonzero(np.any(joint > 0, 0))[::-1]  # From 180 degrees
        isotropic = self.num_angle_bins_out == 1
        edges = np.column_stack((self.radius_mids_out[bins], self._radial_sigmas()[bins]))
        alike = [[float(f"{x:.{SAME_RADIUS_DIGITS}g}") for x in edge] for edge in edges]
        _, first, radius_of = np.unique(alike, axis=0, return_index=True, return_inverse=True)
        radii = edges[first]
        fixed = 5 + len(bins) + (0 if isotropic else len(angles))
        fixed += len(radii) if len(radii) > 1 else 0
        count = min((MAX_DISTRIBUTION - fixed) // len(angles), len(bins))
        if count < 1:
            raise TooManyDistributions(
                f"{self.name}: a correlated SDEF card needs more than MCNP's {MAX_DISTRIBUTION} "
                "distributions: use fewer position_bins or a larger angle_bin_width"
            )
        zones = self._energy_zones(bins, count)
        zone_count = zones.max() + 1

        # The numbers of the distributions: 1 to 5, then each kind in turn
        ext0 = 6
        dir0 = ext0 + len(bins)
        rad0 = dir0 + (0 if isotropic else len(angles))
        erg0 = rad0 + (len(radii) if len(radii) > 1 else 0)
        k, a = np.nonzero(joint[np.ix_(bins, angles)] > 0)
        weight = joint[bins[k], angles[a]]
        name = self.particle.name
        spectra = {  # Of each zone: {rxn: (angle, energy)}
            z: {rxn: np.sum(self.neutrons[rxn][bins[zones == z]], 0) for rxn in self.reactions}
            for z in range(zone_count)
        }

        s = "        tme = d1\n        ext = ftme = d2\n"
        if not isotropic:
            s += "        dir = ftme = d3\n"
        s += "        rad = ftme = d4\n" if len(radii) > 1 else "        rad = d4\n"
        s += "        erg = ftme = d5\n"
        s += "c\n" + dashed_line

        def dependent(number, label, sids):
            return f"  sc{number}   {label}\n  ds{number} S" + _format_values(sids, "3d", 18) + "\n"

        s += "c\n"
        s += "  sc1   Index of the position bin and angle bin (always time zero)\n"
        s += "  si1   L 0"
        s += f" {len(k) - 1}r\n" if len(k) > 1 else "\n"
        s += "  sp1  " + _format_values(weight, ".5e", 6) + "\n"
        s += "c\n" + dependent(2, "Extent: the position bin", ext0 + k)
        if not isotropic:
            s += "c\n" + dependent(3, "Direction: the angle bin", dir0 + a)
        if len(radii) > 1:
            s += "c\n" + dependent(
                4, "Radius: the beam radius in the position bin", rad0 + radius_of[k]
            )
        else:
            s += "c\n  sc4   Radial distribution\n" + self._sdef_radial(4, *radii[0]) + "\n"
        s += "c\n" + dependent(
            5, "Energy: the zone and angle bin", erg0 + zones[k] * len(angles) + a
        )
        s += "c\n" + dashed_line

        s += "c\nc     Position bins\nc\n"
        length = self.x_grid_out[-1]
        for i, b in enumerate(bins):
            lo, hi = self.x_grid_out[b], self.x_grid_out[b + 1]
            if reverse_x:
                lo, hi = length - hi, length - lo
            s += f"  si{ext0 + i:<3d} {_clean_float_text(lo)} {_clean_float_text(hi)}\n"
            s += f"  sp{ext0 + i:<3d} 0 1\n"
        if not isotropic:
            s += "c\nc     Angle bins\nc\n"
            for i, j in enumerate(angles):
                cosines = self.cosine_grid_out[[j + 1, j]]
                s += f"  si{dir0 + i:<3d}" + _format_values(cosines, _cosine_text, 3) + "\n"
                s += f"  sp{dir0 + i:<3d} 0 1\n"
        if len(radii) > 1:
            s += "c\nc     Beam radii\nc\n"
            for i, (r, sigma) in enumerate(radii):
                s += self._sdef_radial(rad0 + i, r, sigma) + "\n"
        s += "c\n" + dashed_line
        s += "c\nc     Energy distributions of each zone along the beam and angle bin\nc\n"
        for z in range(zone_count):
            inside = bins[zones == z]
            lo, hi = self.x_grid_out[inside[0]], self.x_grid_out[inside[-1] + 1]
            for i, j in enumerate(angles):
                sid = erg0 + z * len(angles) + i
                own = {rxn: spectrum[j] for rxn, spectrum in spectra[z].items()}
                if not any(np.any(spectrum > 0) for spectrum in own.values()):
                    continue  # Nothing refers to it
                si, sp = self._sdef_energy_bins(own, trim=True)
                s += (
                    f"  sc{sid:<3d} {lo:.6g} - {hi:.6g} cm from the entry, "
                    f"{self.angle_grid_out[j]:.12g} - {self.angle_grid_out[j + 1]:.12g} degrees\n"
                    f"  si{sid:<3d}{si}\n"
                    f"  sp{sid:<3d}" + _format_values(sp, ".5e", 6) + "\n"
                )
        s += "c\n" + dashed_line

        notes = (
            f"c     - Position, angle, and {name} energy are correlated: they all\n"
            "c       depend on one hidden index, the number of a position bin and angle\n"
            "c       bin. The card uses the source time, TME, for it: every value is 0, so\n"
            "c       all particles start at time 0.\n"
            f"c     - The energy spectra are those of {zone_count} zone(s) along the beam, for\n"
            f"c       {len(bins)} position bin(s) with {name}s: MCNP has {MAX_DISTRIBUTION}"
            " distributions at most.\n"
        )
        return s, notes

    def _sdef_header(self, dashed_line, run_info):
        """Return the comment block at the top of the SDEF card: the case summary (see
        get_summary) with each line as an MCNP comment."""
        s = dashed_line
        s += f"c     Source definition for {self.name}, made by beam-target\n"
        s += "c     Case summary (TOML; the same as summary.toml written by write_text_files):\n"
        s += dashed_line
        s += "c\n"
        for line in self.get_summary(run_info, title=False, isotopes=False).splitlines():
            s += f"c {line}".rstrip() + "\n"
        s += "c\n"
        s += dashed_line
        return s

    def _sdef_energy_bins(self, spectra, trim):
        """Return the SI entries and SP values of an energy distribution.

        spectra holds {rxn: spectrum} on each reaction's own energy mesh; reactions with no
        neutrons are left out. If trim is True, empty bins at either end of each spectrum are
        dropped. Reactions whose energy ranges overlap or touch are added together on one
        segment of bins (MCNP needs increasing energies); each segment starts with a zero bin.
        """
        width = self.energy_bin_width
        ranges = []  # (first bin, end bin, spectrum) in units of energy_bin_width from 0 eV
        for rxn, spectrum in spectra.items():
            if rxn not in self.reactions_present() or not np.any(spectrum > 0):
                continue
            ind_min, ind_max = 0, len(spectrum)
            if trim:
                inds = np.nonzero(spectrum)[0]
                ind_min, ind_max = inds[0], inds[-1] + 1
            first = int(round(self.neutron_energy_grid[rxn][0] / width))
            ranges.append((first + ind_min, first + ind_max, spectrum[ind_min:ind_max]))

        groups = []
        for lo, hi, values in sorted(ranges, key=lambda r: r[0]):
            if groups and lo <= groups[-1][1]:
                groups[-1][1] = max(groups[-1][1], hi)
                groups[-1][2].append((lo, values))
            else:
                groups.append([lo, hi, [(lo, values)]])

        si = ""
        sp = []
        for lo, hi, parts in groups:
            combined = np.zeros(hi - lo)
            for start, values in parts:
                combined[start - lo : start - lo + len(values)] += values
            E_min = round(lo * width / MEV, 12)  # MCNP energies are in MeV
            E_max = round(hi * width / MEV, 12)
            si += f" {E_min} {hi - lo - 1}i {E_max}"
            sp = np.append(sp, np.append(0, combined))
        return si, sp

    def write_mcnp_sdef(
        self,
        path,
        direction="-z",
        run_info=None,
        entry_position=None,
        backstop_position=None,
        correlated=False,
    ):
        """Write the MCNP SDEF card (see get_mcnp_sdef) to a text file at path.

        The file is ASCII with Unix (LF) line endings on every platform.
        """
        text = self.get_mcnp_sdef(
            direction, run_info, entry_position, backstop_position, correlated
        )
        _make_parent_dir(path)
        with open(path, "w", encoding="ascii", newline="\n") as w:
            w.write(text)
