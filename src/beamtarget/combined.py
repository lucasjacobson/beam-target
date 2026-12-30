"""Several cases added together into one source spread over a ring or a cylinder, emitting equally
in all directions: such as the neutrons from particles lost all around the inside of a cyclotron,
on parts of different metals.

Only the energy spectra of the cases are used (all positions and emission angles together), with
their absolute rates, from the source.h5 of each.
"""

import datetime
import os

import h5py
import numpy as np

from .nuclear import PARTICLES
from .openmc_source import standard_direction
from .plots import PLOT_STYLE, TOTAL_STYLE, _pyplot, _save_figure, sum_on_common_grid
from .results import HDF5_FORMAT_VERSION, _make_parent_dir, _toml_key, _toml_value
from .sdef import SDEF_DIRECTIONS, _direction_label, _format_values, vector_text
from .units import MEV, from_internal, to_internal
from .version import CODE_URL, get_code_version

# The kind attribute of a combined source's source.h5 (that of a case has none)
KIND = "combined"


class NothingEmitted(ValueError):
    """None of the cases to combine emits the particle."""


def _read_spectrum(path):
    """Return (particle name, energy unit, energy grid [eV], rate in each energy bin [1/s], beam
    current and its unit) of the source.h5 of a case, all its reactions together."""
    with h5py.File(path, "r") as f:
        particle = str(f.attrs["particle"])
        rxns = [k.removeprefix(f"{particle}s_") for k in f if k.startswith(f"{particle}s_")]
        current = f["inputs/beam_current"]
        current = (float(current[()]), str(current.attrs["units"]).split(",")[0])
        if not rxns:
            return particle, None, None, None, current
        grids = [f[f"{particle}_energy_grid_{rxn}"] for rxn in rxns]
        unit = str(grids[0].attrs["units"])
        spectra = [f[f"{particle}s_{rxn}"].astype(float)[()].sum(axis=(0, 1)) for rxn in rxns]
        grid, total = sum_on_common_grid([g[()] for g in grids], spectra)
        return particle, unit, to_internal(grid, unit), total, current


class CombinedSource:
    """The sum of several cases, spread evenly over a ring (or a cylinder, with inner_radius 0)
    around axis, emitting equally in all directions.

    Args:
        name: Name of the source.
        paths: {case name: its source.h5}, all with the same particle and energy bin width.
        outer_radius, height: Of the ring [cm]; height is its length along the axis.
        inner_radius: Of the ring [cm].
        center: The middle of the ring, (x, y, z) [cm].
        axis: Its axis: one of SDEF_DIRECTIONS or any vector (either way along it is the same).

    Attributes: particle, energy_grid [eV], spectra ({case: rate in each energy bin [1/s]}), spectrum
    (their sum), yields ({case: rate [1/s]}), yield_total [1/s], and currents ({case: (beam current,
    unit)}).
    """

    def __init__(
        self, name, paths, outer_radius, height, inner_radius=0.0, center=(0, 0, 0), axis="+z"
    ):
        if not paths:
            raise ValueError(f"{name}: no cases to combine")
        if not (np.isfinite(outer_radius) and 0 <= inner_radius < outer_radius):
            raise ValueError(f"{name}: outer_radius must be larger than inner_radius (0 or more)")
        if not (np.isfinite(height) and height > 0):
            raise ValueError(f"{name}: height must be greater than 0")
        self.name = name
        self.inner_radius, self.outer_radius = float(inner_radius), float(outer_radius)
        self.height = float(height)
        self.center = tuple(float(v) for v in center)
        if len(self.center) != 3 or not np.all(np.isfinite(self.center)):
            raise ValueError(f"{name}: center must be three numbers (x, y, z), got {center!r}")
        axis = standard_direction(axis)
        # The ring is alike both ways along it, and ADVANTG mishandles AXS = 0 0 -1
        self.axis = axis.replace("-", "+") if isinstance(axis, str) else axis
        self.created = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")

        read = {case: _read_spectrum(path) for case, path in paths.items()}
        names = {values[0] for values in read.values()}
        if len(names) > 1:
            raise ValueError(f"{name}: the cases emit different particles ({', '.join(names)})")
        self.particle = PARTICLES[names.pop()]
        self.currents = {case: values[4] for case, values in read.items()}
        filled = {case: v for case, v in read.items() if v[3] is not None and np.any(v[3] > 0)}
        if not filled:
            raise NothingEmitted(f"{name}: the cases produce no {self.particle.plural}")
        self.energy_unit = next(iter(filled.values()))[1]
        widths = [float(v[2][-1] - v[2][0]) / len(v[3]) for v in filled.values()]
        if not np.allclose(widths, widths[0], rtol=1e-6, atol=0):
            raise ValueError(f"{name}: the cases must have the same energy_bin_width")
        # Each case on the bins of them all, without the empty ones at either end
        cases = list(filled)
        rows = []
        for case in cases:
            grid, rows_one = sum_on_common_grid(
                [filled[c][2] for c in cases],
                [filled[c][3] if c == case else np.zeros_like(filled[c][3]) for c in cases],
            )
            rows.append(rows_one)
        total = np.sum(rows, axis=0)
        used = np.flatnonzero(total)
        lo, hi = used[0], used[-1] + 1
        self.energy_grid = grid[lo : hi + 1]
        self.spectrum = total[lo:hi]
        empty = np.zeros(hi - lo)
        self.spectra = {c: rows[cases.index(c)][lo:hi] if c in cases else empty for c in paths}
        self.yields = {case: float(np.sum(s)) for case, s in self.spectra.items()}
        self.yield_total = float(np.sum(self.spectrum))

    @property
    def rate_unit(self):
        """The unit of the yields: "n/s", or such as "photons/s"."""
        return f"{self.particle.unit}/s"

    def mean_energy(self, case=None):
        """The mean energy [eV] of the particles, or of those of one case (None if it has none)."""
        spectrum = self.spectrum if case is None else self.spectra[case]
        mids = (self.energy_grid[1:] + self.energy_grid[:-1]) / 2
        return float(spectrum @ mids / spectrum.sum()) if np.any(spectrum) else None

    def get_summary(self, run_info=None):
        """The inputs and results as TOML text."""
        name, unit = self.particle.name, self.energy_unit
        axis = self.axis if isinstance(self.axis, str) else list(self.axis)
        sections = {
            "run": [
                ("name", self.name, ""),
                ("code_version", get_code_version(), ""),
                ("code_url", CODE_URL, ""),
                ("created", self.created, ""),
                *((key, value, "") for key, value in (run_info or {}).items()),
            ],
            "inputs": [
                ("cases", list(self.spectra), "added together"),
                ("particle", name, ""),
                ("center", list(self.center), "cm, the middle of the ring"),
                ("axis", axis, ""),
                ("inner_radius", self.inner_radius, "cm"),
                ("outer_radius", self.outer_radius, "cm"),
                ("height", self.height, "cm, along the axis"),
            ],
            "results": [
                ("yield_total", self.yield_total, self.rate_unit),
                (f"mean_{name}_energy", from_internal(self.mean_energy(), unit), unit),
            ],
        }
        for case, value in self.yields.items():
            current, current_unit = self.currents[case]
            entries = [
                ("beam_current", current, current_unit),
                ("yield", value, self.rate_unit),
                ("fraction", value / self.yield_total, "of yield_total"),
            ]
            if value > 0:
                mean = from_internal(self.mean_energy(case), unit)
                entries.append((f"mean_{name}_energy", mean, unit))
            sections[f"cases.{_toml_key(case)}"] = entries
        width = max(len(key) for entries in sections.values() for key, _, _ in entries)
        blocks = []
        for section, entries in sections.items():
            lines = [f"[{section}]"]
            for key, value, comment in entries:
                text = f"{key:<{width}} = {_toml_value(value)}"
                lines.append(f"{text:<{width + 19}} # {comment}" if comment else text)
            blocks.append("\n".join(lines) + "\n")
        return "\n".join(blocks)

    def get_mcnp_sdef(self, run_info=None):
        """Return the source as an MCNP SDEF card, headed by the summary: the radius (RAD, even in
        area), the place along the axis (EXT) and the energy, independent of each other. Without DIR,
        MCNP emits equally in all directions."""
        name = self.particle.name
        line = "c " + "-" * 78 + "\n"
        s = line + f"c     Source definition for {self.name}, made by beam-target\n"
        s += "c     Several cases added together (TOML; the same as summary.toml):\n"
        s += line + "c\n"
        s += "".join(f"c {x}".rstrip() + "\n" for x in self.get_summary(run_info).splitlines())
        s += "c\n" + line
        s += "c\nc     Using this source:\n"
        s += f"c     - Tallies are per source {name}: multiply them by yield_total\n"
        s += f"c       ({self.yield_total:.6e} {self.rate_unit}) for absolute rates.\n"
        s += "c     - It fills a ring evenly, around the axis "
        s += f"{_direction_label(self.axis)} through ({vector_text(self.center)}) cm.\n"
        s += "c     - Emission is isotropic, with one energy spectrum everywhere.\n"
        s += "c\n" + line
        axs = SDEF_DIRECTIONS[self.axis][0] if isinstance(self.axis, str) else None
        s += f"c\n  sdef  par = {self.particle.mcnp}\n"
        s += f"        pos = {vector_text(self.center)}\n"
        s += f"        axs = {axs or vector_text(self.axis)}\n"
        s += "        rad = d1\n        ext = d2\n        erg = d3\n"
        s += "c\n" + line + "c\n"
        s += "  sc1   Radius: uniform in area\n"
        s += f"  si1   {self.inner_radius!r} {self.outer_radius!r}\n  sp1   -21 1\n"
        s += "c\n  sc2   Distance along the axis from the center\n"
        s += f"  si2   {-self.height / 2!r} {self.height / 2!r}\n  sp2   0 1\n"
        lo, hi = (f"{e / MEV:.10g}" for e in self.energy_grid[[0, -1]])
        s += "c\n  sc3   Energy distribution\n"
        s += f"  si3   H {lo} {len(self.spectrum) - 1}i {hi}\n"
        s += "  sp3  " + _format_values(np.append(0, self.spectrum), ".5e", 6) + "\n"
        return s + "c\n" + line

    def write_mcnp_sdef(self, path, run_info=None):
        """Write the MCNP SDEF card (see get_mcnp_sdef) to a text file at path."""
        text = self.get_mcnp_sdef(run_info)
        _make_parent_dir(path)
        with open(path, "w", encoding="ascii", newline="\n") as w:
            w.write(text)

    def write_hdf5(self, path, run_info=None):
        """Write the source to an HDF5 file at path (docs/outputs.md describes it), which
        openmc_source.get_openmc_sources reads."""
        name, unit = self.particle.name, self.energy_unit
        _make_parent_dir(path)
        with h5py.File(path, "w") as f:
            f.attrs.update(
                {
                    "format": "beam-target",
                    "format_version": HDF5_FORMAT_VERSION,
                    "kind": KIND,
                    "name": self.name,
                    "particle": name,
                    "code_version": get_code_version(),
                    "code_url": CODE_URL,
                    "created": self.created,
                    "center": self.center,
                    "axis": self.axis,
                    "inner_radius": self.inner_radius,
                    "outer_radius": self.outer_radius,
                    "height": self.height,
                    **(run_info or {}),
                }
            )
            grid = f.create_dataset(
                f"{name}_energy_grid", data=from_internal(self.energy_grid, unit)
            )
            grid.attrs["units"] = unit
            grid.attrs["description"] = f"{name} energy mesh (bin boundaries)"
            table = f.create_dataset(f"{name}s", data=np.array(list(self.spectra.values())))
            table.attrs["units"] = self.rate_unit
            table.attrs["description"] = f"{name} emission rate of each case in each energy bin"
            table.attrs["dimensions"] = ["case", "energy"]
            table.attrs["cases"] = list(self.spectra)
            results = f.create_group("results")
            results["yield_total"] = self.yield_total
            results["yield_total"].attrs["units"] = self.rate_unit
            results[f"mean_{name}_energy"] = from_internal(self.mean_energy(), unit)
            results[f"mean_{name}_energy"].attrs["units"] = unit

    def write_text_files(self, directory, run_info=None):
        """Write summary.toml and energy_spectrum.txt to directory."""
        os.makedirs(directory, exist_ok=True)
        with open(
            os.path.join(directory, "summary.toml"), "w", encoding="ascii", newline="\n"
        ) as w:
            w.write(self.get_summary(run_info))
        name, unit = self.particle.name, self.energy_unit
        columns = [f"start of energy bin [{unit}]", f"end of energy bin [{unit}]"]
        columns += [f"{case} {name}s [{self.rate_unit}]" for case in self.spectra]
        columns.append(f"total {name}s [{self.rate_unit}]")
        header = f" {name.capitalize()} energy spectrum\n Source: {self.name}\n\n Columns:\n"
        header += "".join(f"   {i + 1}  {c}\n" for i, c in enumerate(columns))
        grid = from_internal(self.energy_grid, unit)
        data = np.column_stack([grid[:-1], grid[1:], *self.spectra.values(), self.spectrum])
        path = os.path.join(directory, "energy_spectrum.txt")
        with open(path, "w", encoding="ascii", newline="\n") as w:
            np.savetxt(w, data, fmt="%13.6e", header=header, comments="#")

    def make_plots(self, directory):
        """Plot the energy spectrum of each case and of them all, on linear and log scales."""
        os.makedirs(directory, exist_ok=True)
        name, unit = self.particle.name, self.energy_unit
        grid = from_internal(self.energy_grid, unit)
        width = np.diff(grid)
        count = self.particle.unit
        with _pyplot().rc_context(PLOT_STYLE):
            fig, ax = _pyplot().subplots(figsize=(8, 6))
            if len(self.spectra) > 1:
                ax.stairs(self.spectrum / width, grid, label="Total", **TOTAL_STYLE)
            for case, spectrum in self.spectra.items():
                ax.stairs(spectrum / width, grid, label=case, zorder=2)
            peak = np.max(self.spectrum / width)
            ax.set_xlim(0, 1.05 * grid[-1])
            ax.set_ylim(0, 1.05 * peak)
            ax.set_xlabel(f"{name.capitalize()} energy [{unit}]")
            ax.set_ylabel(rf"{name.capitalize()}s per unit energy [{count}/({unit}$\cdot$s)]")
            ax.set_title(f"{name.capitalize()} energy spectrum ({self.name})")
            ax.grid()
            ax.legend()
            stem = os.path.join(directory, f"{name}_energy")
            _save_figure(fig, stem + ".png", close=False)
            ax.set_yscale("log")
            ax.set_ylim(peak * 10**-5.25, peak * 10**0.25)
            _save_figure(fig, stem + "_log.png")
