"""The plots of a case, and the energy-angle surface shown by the web page (view.py and webview.py)."""

import functools
import os
import re

import numpy as np

from .units import to_internal

# Most energy cells in a surface plot (see surface_density)
SURFACE_MAX_CELLS = 300
# Heights in a surface plot are fractions of the peak, rounded to this many decimals: what rounds
# to zero is not drawn
SURFACE_HEIGHT_DECIMALS = 5


def _unit_label(unit):
    """A unit's name for plot labels: um as a micro sign."""
    return r"$\mu$m" if unit == "um" else unit


# Matplotlib settings for every plot: serif text, upright mathtext, 200 dpi
PLOT_STYLE = {"font.family": "serif", "mathtext.default": "regular", "savefig.dpi": 200}


@functools.cache
def _pyplot():
    """Return matplotlib.pyplot, imported on first use (with the non-interactive Agg backend),
    so that runs and imports that make no plots do not pay for loading matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    return pyplot


def _plot_label(text):
    """Return a reaction label with its mass numbers as superscripts for matplotlib, such as
    "9Be(p,xn)" as "$^{9}$Be(p,xn)": a number directly followed by an element symbol. Emitted
    photons, "xg", become x and a gamma."""
    text = text.replace(",xg)", ",xγ)")
    return re.sub(r"(?<![\w^])(\d+)(?=[A-Z])", r"$^{\1}$", text)


def _plot_style(method):
    """Decorator: draw the plot with PLOT_STYLE, without changing global matplotlib settings."""

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with _pyplot().rc_context(PLOT_STYLE):
            return method(*args, **kwargs)

    return wrapper


# Key and label of the sum over a case's reactions, in plot file names and titles
ALL_REACTIONS = ("all", "All reactions")


def sum_on_common_grid(grids, values):
    """Sum arrays over the last axis of each, on energy meshes (grids, bin edges) that are
    all multiples of one bin width apart (as each reaction's mesh is, see
    BeamTarget.neutrons_by_angle_and_energy). Returns (grid, total) on the mesh covering
    them all."""
    width = min(float(np.min(np.diff(g))) for g in grids)
    first = [int(round(g[0] / width)) for g in grids]
    lo = min(first)
    hi = max(f + v.shape[-1] for f, v in zip(first, values))
    total = np.zeros(values[0].shape[:-1] + (hi - lo,))
    for f, v in zip(first, values):
        total[..., f - lo : f - lo + v.shape[-1]] += v
    return np.arange(lo, hi + 1) * width, total


def surface_density(angle_grid, energy_grid, neutrons, trim=True):
    """Return (angles, energies, density) for a surface plot of a reaction's neutrons: the
    angle and energy bin middles [deg, and the unit of energy_grid] and the neutrons per unit
    energy and solid angle [n/(s sr) per that unit]. The energies are those the reaction gives, or,
    if trim is True, those where the surface is drawn (see SURFACE_HEIGHT_DECIMALS) and one cell
    more at each end, where it comes down to zero.

    neutrons is the reaction's (position, angle, energy) array [n/s] on the meshes
    angle_grid [deg] and energy_grid (in any unit). At most SURFACE_MAX_CELLS energy cells are kept:
    finer bins are averaged in groups (which keeps the heights the same on average), because
    a surface of more cells renders slowly and its narrow features are lost in the drawing.
    """
    angle_grid, energy_grid = np.asarray(angle_grid), np.asarray(energy_grid)
    by_angle = np.sum(neutrons, 0)  # (angle, energy) [n/s]
    cosines = np.cos(np.radians(angle_grid))
    solid_angles = 2 * np.pi * (cosines[:-1] - cosines[1:])
    density = by_angle / solid_angles[:, None] / np.diff(energy_grid)[None, :]
    filled = np.flatnonzero(np.sum(by_angle, 0))
    lo, hi = (filled[0], filled[-1] + 1) if len(filled) else (0, by_angle.shape[1])
    if trim and len(filled):
        heights = np.round(np.max(density, axis=0) / np.max(density), SURFACE_HEIGHT_DECIMALS)
        drawn = np.flatnonzero(heights)
        lo, hi = max(drawn[0] - 1, 0), min(drawn[-1] + 2, by_angle.shape[1])
    density = density[:, lo:hi]
    energies = ((energy_grid[:-1] + energy_grid[1:]) / 2)[lo:hi]
    group = int(np.ceil(density.shape[1] / SURFACE_MAX_CELLS))
    if group > 1:
        # Pad the last group with empty cells beyond the end, so that no neutrons are dropped
        pad = -density.shape[1] % group
        step = energies[1] - energies[0]
        density = np.pad(density, ((0, 0), (0, pad)))
        energies = np.append(energies, energies[-1] + step * np.arange(1, pad + 1))
        density = density.reshape(len(density), -1, group).mean(axis=2)
        energies = energies.reshape(-1, group).mean(axis=1)
    return (angle_grid[:-1] + angle_grid[1:]) / 2, energies, density


# The line of a total over reactions in the plots: wide and gray, drawn under the reactions
# so that they stay visible
TOTAL_STYLE = {"color": "0.75", "linewidth": 3, "zorder": 1.5}

# Energy-angle maps: a cell at the edge of where neutrons are made (next to an empty cell)
# that holds less than this fraction of its brightest neighbor is left blank, as the edge
# of a sharp band only clips it (see _edge_slivers). 0 shows every cell.
MAP_EDGE_FRACTION = 0.0


def _edge_slivers(density, fraction=None):
    """Return a mask of the cells of density (a 2-D array) at the edge of its nonzero region,
    next to an empty cell (or the array's edge) in either direction, that hold less than
    fraction (default MAP_EDGE_FRACTION) of the largest of their four neighbors: cells the
    edge of a sharp band only clips, which show as speckles on a log color scale."""
    fraction = MAP_EDGE_FRACTION if fraction is None else fraction
    padded = np.pad(density, 1)
    neighbors = np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
    at_edge = np.any(neighbors <= 0, axis=0)
    return (density > 0) & at_edge & (density < fraction * np.max(neighbors, axis=0))


def _save_figure(fig, fname, close=True, dpi=None):
    """Lay out fig, save it to fname (at dpi dots per inch, if given) and (unless close is
    False) close it."""
    fig.tight_layout()
    fig.savefig(fname, **({} if dpi is None else {"dpi": dpi}))
    if close:
        _pyplot().close(fig)


class Plots:
    """Draws a case's plots (part of BeamTarget)."""

    def make_plots(self, directory):
        """Write plots of the beam and the neutron source to directory as PNG files (the
        energy-angle surfaces are a web page instead, see webview.py).

        docs/outputs.md lists them; a case that makes only isotopes has just the beam's. File
        names do not include the case name, so use a separate
        directory per case.
        """
        os.makedirs(directory, exist_ok=True)
        self.plot_beam(directory)
        if self.yield_total == 0:
            return
        self.plot_neutron_position(directory)
        self.plot_neutron_angle(directory)
        self.plot_neutron_energy(directory)

    def _position_units(self):
        """Return (scale, unit) for position plots: the length unit of the results if one was
        chosen (see units), else micrometers if the whole source is shorter than 1 mm (such as
        a solid target) and centimeters otherwise. Positions in cm are multiplied by scale;
        quantities per cm are divided by it."""
        if "length" in self.units_given:
            unit = self.units["length"]
            return 1 / to_internal(1.0, unit), _unit_label(unit)
        if self.x_grid_out[-1] < 0.1:
            return 1e4, r"$\mu$m"
        return 1.0, "cm"

    def _plot_names(self):
        """Return the particle's name, the same capitalized, and what it is counted in, for
        plot labels and file names."""
        return self.particle.name, self.particle.name.capitalize(), self.particle.unit

    def _mark_regions(self, ax):
        """Draw dashed lines at the boundaries between regions."""
        scale, _ = self._position_units()
        for x in np.cumsum(self.length)[:-1]:
            ax.axvline(x * scale, color="gray", linestyle="--", linewidth=0.8)

    def _set_position_axis(self, ax, mark_regions=True):
        """Label the position axis and (unless mark_regions is False) mark the regions."""
        scale, unit = self._position_units()
        if mark_regions:
            self._mark_regions(ax)
        ax.set_xlim(0, self.x_grid_out[-1] * scale)
        if self.num_regions > 1:
            ax.set_xlabel(f"Distance along the beam [{unit}] (dashed lines: region boundaries)")
        else:
            ax.set_xlabel(f"Distance into the target [{unit}]")

    @_plot_style
    def plot_beam(self, directory):
        """Plot the beam energy, radius, current, and deposited power against position, in a
        2 x 2 grid."""
        scale, unit = self._position_units()
        x = self.x_grid_out * scale
        fig, axes = _pyplot().subplots(2, 2, sharex=True, figsize=(13, 9))
        (ax_energy, ax_radius), (ax_current, ax_power) = axes

        E_grid, E_unit = self.in_units(self.beam_energy_grid_out, "beam_energy")
        ax_energy.plot(x, E_grid)
        ax_energy.set_ylabel(f"Beam energy [{E_unit}]")
        ax_energy.set_ylim(bottom=0)

        radius, L_unit = self.in_units(self.radius_grid_out, "radius")
        wall_radius = self.in_units(self.wall_radius, "radius")[0]
        # The beam edge is drawn wider, under the wall, so that both show where they are equal
        if self.beam_profile == "gaussian":  # The edge: where the beam is cut off
            sigma = self.in_units(self.sigma_grid_out, "radius")[0]
            unit = _unit_label(L_unit)
            ax_radius.plot(x, radius, linewidth=4, alpha=0.6, label="Beam edge (cut off)")
            label = f"σ = {sigma[0]:.3g} {unit}"
            if sigma[-1] > sigma[0]:
                label = f"σ = {sigma[0]:.3g} to {sigma[-1]:.3g} {unit}"
            ax_radius.plot(x, sigma, color="C1", linestyle="--", label=label)
            if self.beam_wobble_radius:
                wobble = self.in_units(self.beam_wobble_radius, "radius")[0]
                ax_radius.axhline(
                    wobble,
                    color="C2",
                    linestyle=":",
                    label=f"Wobbling radius = {wobble:.3g} {unit}",
                )
        else:
            ax_radius.plot(x, radius, linewidth=4, alpha=0.6, label="Beam edge")
        region_edges = np.append(0, np.cumsum(self.length)) * scale
        ax_radius.stairs(
            wall_radius, region_edges, baseline=None, color="k", linewidth=1.5, label="Wall",
            zorder=3,
        )  # fmt: skip
        ax_radius.set_ylabel(f"Radius [{_unit_label(L_unit)}]")
        top = np.nanmax(np.append(wall_radius, radius))  # (NaN: no wall, so none drawn)
        # A Gaussian beam's longer legend gets room above the lines, which span the panel
        ax_radius.set_ylim(0, (1.5 if self.beam_profile == "gaussian" else 1.1) * top)
        ax_radius.legend(loc="best")

        current_grid, I_unit = self.in_units(self.current_grid_out, "current")
        ax_current.plot(x, current_grid)
        ax_current.set_ylabel(f"Beam current [{I_unit}]")
        ax_current.set_ylim(0, 1.05 * self.in_units(self.beam_current, "current")[0])

        # Power per unit length [W per cm or um] in each output bin, totals in the legend
        entry, W_unit = self.in_units(self.beam_power_entry, "power")
        deposited = self.in_units(self.deposited_power, "power")[0]
        wall = self.in_units(self.wall_power, "power")[0]
        backstop = self.in_units(self.backstop_power, "power")[0]
        deposited_label = f"Deposited in the target ({deposited:.3g} {W_unit})"
        wall_label = f"Onto the wall ({wall:.3g} {W_unit})"
        per_length = 1 / (self.dx_out * scale)
        ax_power.stairs(self.deposited_power_mids_out * per_length, x, label=deposited_label)
        ax_power.stairs(self.wall_power_mids_out * per_length, x, label=wall_label)
        ax_power.set_ylabel(f"Power deposited [W/{unit}]")
        ax_power.set_ylim(bottom=0)
        ax_power.legend(
            loc="best",  # Where it covers the least: the power can fall or rise along the beam
            title=f"Beam power {entry:.3g} {W_unit}\nTo the backstop: {backstop:.3g} {W_unit}",
            alignment="left",
        )

        for ax in axes.flat:
            self._mark_regions(ax)
            ax.grid()
        for ax in axes[1]:
            self._set_position_axis(ax, mark_regions=False)
        fig.suptitle(f"Beam along the target ({self.name})")
        _save_figure(fig, os.path.join(directory, "beam.png"))

    @_plot_style
    def plot_neutron_position(self, directory):
        """Plot the neutrons per unit length against position, on linear and log scales."""
        name, Name, count = self._plot_names()
        scale, unit = self._position_units()
        x = self.x_grid_out * scale
        lines = [
            (
                _plot_label(self.reactions[rxn].label),
                np.sum(self.neutrons[rxn], (1, 2)) / (self.dx_out * scale),
            )
            for rxn in self.reactions_present()
        ]
        fig, ax = _pyplot().subplots(figsize=(8, 6))
        if len(lines) > 1:
            ax.stairs(sum(values for _, values in lines), x, label="Total", **TOTAL_STYLE)
        for label, per_cm in lines:
            ax.stairs(per_cm, x, label=label, zorder=2)
        self._set_position_axis(ax)
        ax.set_ylabel(rf"{Name}s per unit length [{count}/({unit}$\cdot$s)]")
        ax.set_title(f"{Name} source along the beam ({self.name})")
        ax.set_ylim(bottom=0)
        ax.grid()
        ax.legend()
        _save_figure(fig, os.path.join(directory, f"{name}_position.png"), close=False)

        ax.set_yscale("log")
        ax.autoscale(axis="y")
        _save_figure(fig, os.path.join(directory, f"{name}_position_log.png"))

    @_plot_style
    def plot_neutron_angle(self, directory):
        """Plot the neutrons per steradian against emission angle (from the beam direction).

        The y axis is not forced to start at zero, so that small anisotropies show.
        """
        name, Name, count = self._plot_names()
        lines = [
            (
                _plot_label(self.reactions[rxn].label),
                np.sum(self.neutrons[rxn], (0, 2)) / self.solid_angles_out,
            )
            for rxn in self.reactions_present()
        ]
        fig, ax = _pyplot().subplots(figsize=(8, 6))
        if len(lines) > 1:
            total = sum(values for _, values in lines)
            ax.stairs(total, self.angle_grid_out, label="Total", **TOTAL_STYLE)
        for label, per_sr in lines:
            ax.stairs(per_sr, self.angle_grid_out, label=label, zorder=2)
        ax.set_xlim(0, 180)
        ax.set_xticks(np.arange(0, 181, 30))
        ax.set_xlabel("Emission angle from the beam direction [degrees]")
        ax.set_ylabel(rf"{Name}s per steradian [{count}/(s$\cdot$sr)]")
        ax.set_title(f"{Name} angular distribution ({self.name})")
        ax.grid()
        ax.legend()
        _save_figure(fig, os.path.join(directory, f"{name}_angle.png"))

    @_plot_style
    def plot_neutron_energy(self, directory):
        """Plot neutron energy against emission angle for each reaction, and the spectra.

        The maps show neutrons per unit energy and solid angle, so each column is the
        spectrum at that angle, on a log color scale covering four decades below the peak;
        empty cells are left blank, and so (if MAP_EDGE_FRACTION is above 0) are the cells at
        the edge of a sharp band that it only clips (see _edge_slivers).

        The spectra, integrated over angle (neutron_energy) and in the first angle bin, at 0
        degrees (neutron_energy_0deg, per unit solid angle), are drawn on linear and log
        scales (see _plot_spectra). The axes follow the neutron energies, so the plots suit
        any beam energy.
        """
        from matplotlib.colors import LogNorm

        name, Name, count = self._plot_names()
        present = self.reactions_present()
        width, unit = self.in_units(self.energy_bin_width, "neutron_energy")
        for key, label, grid, by_angle in self._energy_angle_sets():
            density = by_angle / self.solid_angles_out[:, None] / width
            filled = np.flatnonzero(np.sum(by_angle, 0))
            lo, hi = filled[0], filled[-1] + 1
            shown = density[:, lo:hi]
            blank = (shown <= 0) | _edge_slivers(shown)  # Empty cells and edge slivers
            fig, ax = _pyplot().subplots(figsize=(8, 6))
            mesh = ax.pcolormesh(
                self.angle_grid_out,
                self.in_units(grid[lo : hi + 1], "neutron_energy")[0],
                np.ma.masked_where(blank, shown).T,
                cmap="Spectral_r",
                norm=LogNorm(vmin=np.max(density) * 1e-4, vmax=np.max(density)),
            )
            fig.colorbar(mesh, ax=ax, label=rf"{Name}s [{count}/({unit}$\cdot$s$\cdot$sr)]")
            ax.set_xlim(0, 180)
            ax.set_xticks(np.arange(0, 181, 30))
            ax.set_xlabel("Emission angle from the beam direction [degrees]")
            ax.set_ylabel(f"{self.particle.name.capitalize()} energy [{unit}]")
            ax.grid()
            ax.set_title(f"{label} {name} energy against emission angle ({self.name})")
            _save_figure(fig, os.path.join(directory, f"{name}_energy_angle_{key}.png"))

        energy_grid, on_common_grid = self.neutrons_by_angle_and_energy()
        energy_grid = self.in_units(energy_grid, "neutron_energy")[0]
        self._plot_spectra(
            energy_grid,
            {rxn: np.sum(on_common_grid[rxn], 0) / width for rxn in present},
            rf"{Name}s per unit energy [{count}/({unit}$\cdot$s)]",
            f"Angle-integrated {name} energy spectrum ({self.name})",
            os.path.join(directory, f"{name}_energy"),
        )
        first = self.angle_grid_out[1]
        self._plot_spectra(
            energy_grid,
            {rxn: on_common_grid[rxn][0] / self.solid_angles_out[0] / width for rxn in present},
            rf"{Name}s per unit energy and solid angle [{count}/({unit}$\cdot$s$\cdot$sr)]",
            f"{Name} energy spectrum at 0° (0–{first:g}° bin) ({self.name})",
            os.path.join(directory, f"{name}_energy_0deg"),
        )

    def _plot_spectra(self, energy_grid, spectra, ylabel, title, stem):
        """Plot spectra ({rxn: values on energy_grid}) to stem + ".png" (linear scale) and
        stem + "_log.png" (log, five decades below the peak). Each reaction is drawn over its
        own energy range, dropping to zero at both ends; if the ranges of some overlap (such
        as the two 7Li(p,n) lines), their total is drawn too (TOTAL_STYLE). Reactions with no
        neutrons here are left out."""
        unit = self.units["neutron_energy"]
        spectra = {rxn: values for rxn, values in spectra.items() if np.any(values > 0)}
        lines = [
            (_plot_label(self.reactions[rxn].label), values, {"zorder": 2})
            for rxn, values in spectra.items()
        ]
        overlap = np.sum([values > 0 for values in spectra.values()], 0)
        if np.any(overlap > 1):
            lines.insert(0, ("Total", sum(spectra.values()), TOTAL_STYLE))
        fig, ax = _pyplot().subplots(figsize=(8, 6))
        peak = 0.0
        for label, values, style in lines:
            filled = np.flatnonzero(values)
            lo, hi = filled[0], filled[-1] + 1
            ax.stairs(values[lo:hi], energy_grid[lo : hi + 1], baseline=0, label=label, **style)
            peak = max(peak, np.max(values))
        ax.set_xlim(0, energy_grid[-1] + 0.05 * (energy_grid[-1] - energy_grid[0]))
        ax.set_ylim(0, 1.05 * peak if peak > 0 else 1)
        ax.set_xlabel(f"{self.particle.name.capitalize()} energy [{unit}]")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid()
        if lines:
            ax.legend()
        _save_figure(fig, stem + ".png", close=False)

        if peak > 0:
            ax.set_yscale("log")
            ax.set_ylim(peak * 10**-5.25, peak * 10**0.25)
        _save_figure(fig, stem + "_log.png")

    @_plot_style
    def _energy_angle_sets(self):
        """Return [(key, label, energy grid [eV], neutrons by (angle, energy) [n/s])] for
        each reaction present and, if there are several, for all of them together
        (ALL_REACTIONS), for the maps and surfaces."""
        present = self.reactions_present()
        sets = [
            (
                rxn,
                _plot_label(self.reactions[rxn].label),
                self.neutron_energy_grid[rxn],
                np.sum(self.neutrons[rxn], 0),
            )
            for rxn in present
        ]
        if len(present) > 1:
            grid, total = sum_on_common_grid([s[2] for s in sets], [s[3] for s in sets])
            sets.append((*ALL_REACTIONS, grid, total))
        return sets
