"""The results of a case: its summary, source.h5, and text files (docs/outputs.md describes them)."""

import os
import re

import h5py
import numpy as np

from .isotopes import nuclide_name
from .nuclear import BEAMS, atom_name
from .openmc_source import standard_direction
from .units import from_internal
from .version import CODE_URL, get_code_version

# Longest line of summary.toml before a list of strings is written one item per line
SUMMARY_LINE_LENGTH = 100

# Version of the HDF5 output layout; increase it whenever the layout changes
HDF5_FORMAT_VERSION = 20

# Nuclides with less than this fraction of the total activity at every time are left out of
# summary.toml (source.h5 has them all)
SUMMARY_ACTIVITY = 1e-6


def _toml_value(value):
    """Format a string, number, boolean, or sequence of them as a TOML value. Floats are written to 7
    significant figures and always read back as floats."""
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    text = f"{float(value):.7g}"
    return text if any(c in text for c in ".enai") else text + ".0"


def _toml_wrapped(text, width=90, indent="    "):
    """Format a string as a TOML multi-line basic string wrapped at spaces, each line ending in
    a backslash (TOML drops it, the line break, and the indentation after it), so that a long
    text reads back unchanged."""
    words = text.replace("\\", "\\\\").replace('"', '\\"').split(" ")
    lines, line = [], words[0]
    for word in words[1:]:
        # Never break before a space (an empty word): TOML would drop it with the indentation
        if word and len(line) + 1 + len(word) > width:
            lines.append(line + " \\")
            line = word
        else:
            line += " " + word
    lines.append(line)
    return '"""' + ("\n" + indent).join(lines) + '"""'


def _toml_key(key):
    """Return key as a TOML key: bare if it can be, quoted otherwise."""
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else _toml_value(key)


def _make_parent_dir(path):
    """Create the directory that will contain path, if it does not exist."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


class Results:
    """Sums up a case's results and writes source.h5 and the text files (part of BeamTarget)."""

    def in_units(self, value, quantity):
        """Return value (in the code's units) in the units of the results for quantity (see
        units), and those units' name."""
        unit = self.units[quantity]
        return from_internal(value, unit), unit

    @property
    def rate_unit(self):
        """The unit of the yields: "n/s", or such as "photons/s"."""
        return f"{self.particle.unit}/s"

    def get_inputs(self):
        """Return the input parameters as a list of (name, value, units).

        A calculated region pressure, density, or length is given as calculated, and its
        units say so, as does a calculated current. The region values are lists, one entry
        per region in beam order. beam_energy_backstop and yield_total are
        included only if they were given, and density only if some gas is given by density.
        material lists each region's material by name (see unique_materials).
        """
        calculated = {
            name: (
                f", calculated for region {self.calculated_region + 1}"
                if self.calculated == name
                else ""
            )
            for name in ("pressure", "density", "length")
        }
        unused = "; nan where unused" if not np.all(self.by_pressure) else ""
        density = []
        if np.any(~self.solid & ~self.by_pressure):
            values, unit = self.in_units(self.density, "density")
            density = [("density", values, unit + calculated["density"] + unused)]
        material_names = [m.name for m in self.materials]
        requested_yield = []
        if self.requested_yield_total is not None:
            requested_yield = [
                ("yield_total", self.requested_yield_total, f"{self.rate_unit}, requested")
            ]
        requested = []
        if self.beam_energy_backstop is not None:
            E, unit = self.in_units(self.beam_energy_backstop, "beam_energy")
            requested = [("beam_energy_backstop", E, f"{unit}, requested")]
        E_entry, E_unit = self.in_units(self.beam_energy_entry, "beam_energy")
        distribution = []
        if self.beam_energy_distribution is not None:
            energies = self.in_units(self.beam_energy_distribution.energies, "beam_energy")[0]
            given = self.beam_energy_distribution.intensities
            distribution = [
                ("beam_energy_mean", self.in_units(self.beam_energy_mean, "beam_energy")[0],
                 f"{E_unit}, mean of the energies the beam enters with"),
                ("beam_energy_distribution", energies, f"{E_unit}, linear between"),
                ("beam_intensity", given / given.max(), "relative, per unit energy, at each"),
            ]  # fmt: skip
        current, I_unit = self.in_units(self.beam_current, "current")
        pressure, P_unit = self.in_units(self.pressure, "pressure")
        temperature, T_unit = self.in_units(self.temperature, "temperature")
        divergence, div_unit = self.in_units(self.divergence, "divergence")
        width, width_unit = self.in_units(self.energy_bin_width, "neutron_energy")
        length, L_unit = self.in_units(self.length, "length")
        return (
            [
                ("beam", BEAMS[self.beam].description, "beam particle"),
                ("particle", self.particle.name, "emitted particle"),
                ("beam_energy_entry", E_entry, E_unit + (", the highest" if distribution else "")),
                *distribution,
                (
                    "beam_current",
                    current,
                    f"{I_unit}, calculated" if self.beam_current_calculated else I_unit,
                ),
            ]
            + requested_yield
            + [
                ("region", self.region_names, "per region: names (if any)"),
                ("material", material_names, "per region; see [materials]"),
                ("pressure", pressure, P_unit + calculated["pressure"] + unused),
                ("temperature", temperature, T_unit + unused),
            ]
            + density
            + [
                ("length", length, L_unit + calculated["length"]),
            ]
            + requested
            + [
                ("beam_profile", self.beam_profile, "uniform or gaussian"),
                (
                    ("beam_radius_entry", *self.in_units(self.beam_radius_entry, "radius"))
                    if self.beam_profile == "uniform"
                    else (
                        "beam_sigma",
                        *self.in_units(self.beam_sigma, "radius"),
                    )
                ),
            ]
            + (
                [
                    (
                        "beam_wobble_radius",
                        *self.in_units(self.beam_wobble_radius or 0.0, "radius"),
                    ),
                ]
                if self.beam_profile == "gaussian"
                else []
            )
            + (
                [("beam_max_radius", *self.in_units(self.beam_max_radius, "radius"))]
                if self.beam_max_radius is not None
                else []
            )
            + [
                (
                    "wall_radius",
                    self.in_units(self.wall_radius, "radius")[0],
                    self.units["radius"]
                    + ("; nan: no wall" if np.any(np.isnan(self.wall_radius)) else ""),
                ),
                ("divergence", divergence, div_unit),
                ("position_bins", self.position_bins, ""),
                ("position_substeps", self.position_substeps, "per position bin"),
                ("angle_bin_width", self.angle_bin_width, "deg"),
                ("energy_bin_width", width, width_unit),
                ("stopping_power", self.stopping_power, ""),
                ("energy_straggling", self.energy_straggling, "spread of the beam's energy"),
                ("scattering", self.scattering, "spread of the beam's direction and width"),
                ("isotopes", self.isotopes, "whether isotope production is calculated"),
                *(
                    [
                        ("irradiation_time", *self.in_units(self.irradiation_time, "time")),
                        ("cooling_times", *self.in_units(np.array(self.cooling_times), "time")),
                    ]
                    if self.irradiation_time is not None
                    else []
                ),
                ("nuclear_data", self.nuclear_data_given, "libraries, searched in order"),
                ("nuclear_data_dirs", self.nuclear_data, "where they were found"),
            ]
        )

    def write_hdf5(
        self, path, run_info=None, direction="-z", entry_position=None, backstop_position=None,
        single_precision=False,
    ):  # fmt: skip
        """Write the source on the output mesh to an HDF5 file at path.

        The layout is described in docs/outputs.md; the file's format_version
        (HDF5_FORMAT_VERSION) is increased whenever it changes. direction, entry_position, and
        backstop_position record where the source is placed (see sdef_positions; read by
        openmc_source.get_openmc_sources), and run_info adds file attributes, such as the input
        file. With single_precision, the tables of the source (position, angle, energy) are stored
        as 32-bit numbers.
        """
        entry, backstop = self.sdef_positions(direction, entry_position, backstop_position)
        _make_parent_dir(path)
        name = self.particle.name  # In the dataset names
        E_grid, E_unit = self.in_units(self.beam_energy_grid_out, "beam_energy")
        current_grid, I_unit = self.in_units(self.current_grid_out, "current")
        current_mids, _ = self.in_units(self.current_mids_out, "current")
        x_grid, L_unit = self.in_units(self.x_grid_out, "length")
        datasets = [
            ("x_grid", x_grid, L_unit, "position mesh along the beam (bin boundaries)"),
            ("beam_energy_grid", E_grid, E_unit, "beam energy at each position grid point"),
            ("radius_grid", *self.in_units(self.radius_grid_out, "radius"),
             "beam edge radius at each position grid point, capped at the wall radius"),
            ("scrape_grid", self.scrape_grid_out, "fraction",
             "fraction of the beam scraped off at each position grid point"),
            ("current_grid", current_grid, I_unit, "beam current at each position grid point"),
            ("beam_energy_mids", (E_grid[:-1] + E_grid[1:]) / 2, E_unit,
             "beam energy at the center of each position bin"),
            ("radius_mids", *self.in_units(self.radius_mids_out, "radius"),
             "beam edge radius over each position bin (root mean square), as in the SDEF"),
            ("scrape_mids", self.scrape_mids_out, "fraction",
             "fraction of the beam scraped off, averaged over each position bin"),
            ("current_mids", current_mids, I_unit,
             "beam current, averaged over each position bin"),
            ("angle_grid", self.angle_grid_out, "deg", "emission angle mesh, from the beam direction"),
        ]  # fmt: skip
        if self.beam_profile == "gaussian":
            datasets.append(
                ("beam_sigma_mids", *self.in_units(self.sigma_mids_out, "radius"),
                 "standard deviation of the Gaussian beam across it, before any cut, over each "
                 "position bin")
            )  # fmt: skip
        if self.beam_energy_distribution is not None:
            datasets.append(
                ("beam_energy_mean_mids", *self.in_units(self.beam_energy_mean_out, "beam_energy"),
                 "mean energy of the beam particles still moving in each position bin")
            )  # fmt: skip
        if self.energy_straggling or self.scattering or self.beam_energy_distribution is not None:
            sigma, unit = self.in_units(self.beam_energy_sigma_out, "beam_energy")
            datasets += [
                ("beam_energy_sigma_mids", sigma, unit,
                 "standard deviation of the beam's energy over each position bin"),
                ("beam_angle_sigma_mids", np.degrees(self.beam_angle_sigma_out), "deg",
                 "standard deviation of the beam's direction in each plane, over each "
                 "position bin"),
            ]  # fmt: skip
        if self.isotope_rates:
            datasets.append(
                ("isotope_rates", np.array(list(self.isotope_rates.values())), "atoms/s",
                 "rate at which each nuclide is made in each position bin")
            )  # fmt: skip
        if self.activities:
            times, unit = self.in_units(self.activity_times, "time")
            datasets += [
                ("activity_times", times, unit, "time after the end of the irradiation"),
                ("activities", np.array(list(self.activities.values())), "Bq",
                 "activity of each nuclide at each of activity_times in each position bin"),
            ]  # fmt: skip
        for rxn, reaction in self.reactions.items():
            grid, unit = self.in_units(self.neutron_energy_grid[rxn], "neutron_energy")
            datasets.append((f"{name}_energy_grid_{rxn}", grid, unit,
                             f"{name} energy mesh for {reaction.label}"))  # fmt: skip
        table = np.float32 if single_precision else np.float64
        for rxn, reaction in self.reactions.items():
            datasets.append((f"{name}s_{rxn}", self.neutrons[rxn].astype(table), self.rate_unit,
                             f"{reaction.label} {name} emission rate in each (position, angle, "
                             "energy) cell"))  # fmt: skip
        with h5py.File(path, "w") as hf:
            hf.attrs["format"] = "beam-target"
            hf.attrs["format_version"] = HDF5_FORMAT_VERSION
            hf.attrs["name"] = self.name
            hf.attrs["particle"] = name  # One of nuclear.PARTICLES
            hf.attrs["code_version"] = get_code_version()
            hf.attrs["code_url"] = CODE_URL
            hf.attrs["created"] = self.created
            hf.attrs["warnings"] = self.warnings  # See check_channels and check_position_mesh
            hf.attrs["direction"] = standard_direction(direction)  # A name or a unit vector
            hf.attrs["beam_profile"] = self.beam_profile  # "uniform" or "gaussian"
            if self.beam_profile == "gaussian":  # Cut off at the beam edge (radius_mids)
                sigma, unit = self.in_units(self.beam_sigma, "radius")
                hf.attrs["beam_sigma"] = sigma
                hf.attrs["beam_sigma_units"] = unit  # Also of beam_wobble_radius
                wobble = self.in_units(self.beam_wobble_radius or 0.0, "radius")[0]
                hf.attrs["beam_wobble_radius"] = wobble
            hf.attrs["entry_position"] = entry
            hf.attrs["backstop_position"] = backstop
            for key, value in (run_info or {}).items():
                hf.attrs[key] = value
            for group_name, entries in [
                ("inputs", self.get_inputs()),
                ("results", self.get_results()),
            ]:
                group = hf.create_group(group_name)
                for key, value, units in entries:
                    if isinstance(value, list) and value and isinstance(value[0], str):
                        value = np.array(value, dtype=h5py.string_dtype())
                    group.create_dataset(key, data=value)
                    group[key].attrs["units"] = units
            materials = hf.create_group("materials")
            for material in self.unique_materials():
                g = materials.create_group(material.name)
                g.attrs["phase"] = material.phase
                if material.density is not None:
                    density, unit = self.in_units(material.density, "density")
                    g.attrs["density"] = density
                    g.attrs["density_units"] = unit
                g.attrs["composition_kind"] = material.kind
                g.attrs["composition_formulas"] = list(material.composition)
                g.attrs["composition_amounts"] = list(material.composition.values())
                g.attrs["atoms"] = list(material.atom_fractions)
                g.attrs["atom_fractions"] = list(material.atom_fractions.values())
                g.attrs["isotopes"] = [atom_name(Z, A) for Z, A in material.isotope_fractions]
                g.attrs["isotope_fractions"] = list(material.isotope_fractions.values())
            for key, data, units, description in datasets:
                # gzip level 1 with shuffle: readable everywhere, and smaller and faster to
                # write than the default level 4 (measured: 0.8 against 1.4 s for 100 MB)
                hf.create_dataset(
                    key, data=data, compression="gzip", compression_opts=1, shuffle=True
                )
                hf[key].attrs["units"] = units
                hf[key].attrs["description"] = description
            if self.isotope_rates:
                hf["isotope_rates"].attrs["dimensions"] = ["nuclide", "position"]
                hf["isotope_rates"].attrs["nuclides"] = [
                    nuclide_name(*nuclide) for nuclide in self.isotope_rates
                ]
            if self.activities:
                hf["activities"].attrs["dimensions"] = ["nuclide", "time", "position"]
                hf["activities"].attrs["nuclides"] = [nuclide_name(*n) for n in self.activities]
            for rxn, reaction in self.reactions.items():
                hf[f"{name}s_{rxn}"].attrs["dimensions"] = ["position", "angle", "energy"]
                hf[f"{name}s_{rxn}"].attrs["reaction"] = reaction.label
                hf[f"{name}s_{rxn}"].attrs["data"] = self.reaction_data[rxn]

    def reactions_present(self):
        """Return the beam's reactions that produce neutrons in this case: their target
        isotope is in some region, and the beam is above their threshold there."""
        return [rxn for rxn in self.reactions if self.yields[rxn] > 0]

    def mean_neutron_energy(self, rxn=None):
        """Mean energy [eV] of the neutrons from one reaction, or (rxn None) from all of
        them, over all angles and positions; nan if there are none."""
        total = weighted = 0.0
        for r in [rxn] if rxn else self.reactions_present():
            spectrum = np.sum(self.neutrons[r], (0, 1))
            total += np.sum(spectrum)
            weighted += np.sum(spectrum * self.neutron_energy_mids[r])
        return weighted / total if total > 0 else float("nan")

    def neutrons_by_angle_and_energy(self):
        """Return the neutron source integrated over position, on one energy mesh for all the
        beam's reactions.

        Returns (neutron_energy_grid, neutrons): neutron_energy_grid [eV] runs from the lowest to the highest neutron
        energy of the reactions present, in steps of energy_bin_width (the reactions' own meshes are
        aligned with it), and neutrons[rxn] [n/s] has shape (num_angle_bins_out, len(neutron_energy_grid) - 1) for
        each of the beam's reactions (zero for a reaction that produces no neutrons here).
        """
        present = self.reactions_present()
        # Each reaction's mesh starts and ends on a multiple of energy_bin_width: work in those indices
        first = {
            rxn: int(round(self.neutron_energy_grid[rxn][0] / self.energy_bin_width))
            for rxn in present
        }
        i_lo = min(first.values())
        i_hi = max(
            int(round(self.neutron_energy_grid[rxn][-1] / self.energy_bin_width)) for rxn in present
        )
        neutron_energy_grid = np.arange(i_lo, i_hi + 1) * self.energy_bin_width
        neutrons = {}
        for rxn in self.reactions:
            neutrons[rxn] = np.zeros((self.num_angle_bins_out, i_hi - i_lo))
            if rxn in present:
                by_angle = np.sum(self.neutrons[rxn], 0)
                i = first[rxn] - i_lo
                neutrons[rxn][:, i : i + by_angle.shape[1]] = by_angle
        return neutron_energy_grid, neutrons

    def get_results(self):
        """Return the key results as a list of (name, value, units or description)."""
        particle = self.particle.name
        results = [("yield_total", self.yield_total, self.rate_unit)]
        results += [
            (f"yield_{rxn}", self.yields[rxn], f"{self.rate_unit}, {reaction.label}")
            for rxn, reaction in self.reactions.items()
        ]
        results += [
            (f"fraction_{rxn}", self.yields[rxn] / self.yield_total, "share of the total yield")
            for rxn in self.reactions
            if self.yield_total > 0
        ]
        if self.reactions_present():
            mean, unit = self.in_units(self.mean_neutron_energy(), "neutron_energy")
            results.append((f"mean_{particle}_energy", mean, f"{unit}, all reactions and angles"))
        for rxn in self.reactions_present():
            mean, unit = self.in_units(self.mean_neutron_energy(rxn), "neutron_energy")
            results.append((f"mean_{particle}_energy_{rxn}", mean, f"{unit}, over all angles"))
        region_ends = np.cumsum(self.position_bins_internal)
        highest = "" if self.beam_energy_distribution is None else ", the highest"
        E_ends, E_unit = self.in_units(self.beam_energy_grid[region_ends], "beam_energy")
        current, I_unit = self.in_units(self.current_grid[-1], "current")
        power = {
            name: self.in_units(value, "power")[0]
            for name, value in [
                ("entry", self.beam_power_entry),
                ("deposited", self.deposited_power),
                ("wall", self.wall_power),
                ("backstop", self.backstop_power),
                ("nuclear", self.nuclear_power),
            ]
        }
        W_unit = self.units["power"]
        results += [
            ("atom_density", self.atom_density_per_region, "atoms/cm3, in each region"),
            ("beam_energy_region_end", E_ends, f"{E_unit}{highest}, at the end of each region"),
            ("beam_energy_backstop", E_ends[-1], E_unit + highest),
            (
                "beam_radius_backstop",
                self.in_units(self.radius_grid[-1], "radius")[0],
                f"{self.units['radius']}, beam edge; capped at the wall",
            ),
            ("beam_current_backstop", current, f"{I_unit}, after scraping and nuclear losses"),
            ("beam_power_entry", power["entry"], W_unit),
            (
                "beam_power_deposited",
                power["deposited"],
                f"{W_unit}, deposited in the target material (gas or solid)",
            ),
            ("beam_power_wall", power["wall"], f"{W_unit}, carried onto the wall by scraping"),
            ("beam_power_backstop", power["backstop"], W_unit),
            (
                "beam_power_nuclear",
                power["nuclear"],
                f"{W_unit}, of the deposited power: beam lost to nuclear reactions",
            ),
            (
                "beam_nuclear_loss",
                1 - self.survival_grid[-1],
                "fraction of the beam removed by nuclear reactions",
            ),
            (
                f"{particle}_scrape_fraction",
                self.neutron_scrape_fraction,
                f"{particle}s lost to scraping",
            ),
        ]
        return results

    def get_summary(self, run_info=None, title=True, isotopes=True):
        """Return the key inputs and results as TOML text (readable with tomllib).

        Sections: [run] (case name, code version, creation time, any run_info entries, such
        as the input file and SDEF direction, and any warnings, see check_channels), [inputs]
        (the BeamTarget arguments, see get_inputs; lists have one value per region in beam
        order) and [results] (see get_results), followed by a [materials.<name>] table for
        each material used (phase, density for a solid, and its atoms or molecules). Units are
        given in comments. With isotope production, an [isotopes] section gives each nuclide's
        rate (unless isotopes is False) and [isotope_data] where its cross sections come from,
        and with irradiation_time, [activity] the activity of the target.
        title adds a first comment line saying what the file is. The "="
        signs are aligned across all sections, and so are the comments (except after values
        too long for the comment column).
        """
        sections = {
            "run": [
                ("name", self.name, ""),
                ("code_version", get_code_version(), ""),
                ("code_url", CODE_URL, ""),
                ("created", self.created, ""),  # ISO 8601 with "+00:00": UTC
            ]
            + [(name, value, "") for name, value in (run_info or {}).items()]
            + ([("warnings", self.warnings, "")] if self.warnings else []),
            "inputs": self.get_inputs(),
            "results": self.get_results(),
        }
        if self.isotope_rates and isotopes:
            sections["isotopes"] = [
                (nuclide_name(*nuclide), np.sum(rate), "atoms/s")
                for nuclide, rate in self.isotope_rates.items()
            ]
            sections["isotope_data"] = [
                (atom_name(*za), text, "") for za, text in self.isotope_data.items()
            ]
        if self.activities and isotopes:
            times, unit = self.in_units(self.activity_times, "time")
            totals = {n: a.sum(axis=1) for n, a in self.activities.items()}
            total = sum(totals.values())
            floor = SUMMARY_ACTIVITY * total
            sections["activity"] = [
                ("time", times, f"{unit} after the end of the irradiation"),
                ("total", total, "Bq at each time"),
                *(
                    (nuclide_name(*n), activity, "Bq")
                    for n, activity in totals.items()
                    if np.any(activity > floor)
                ),
            ]
        key_width = max(len(name) for entries in sections.values() for name, _, _ in entries)
        comment_column = key_width + 19  # Room for " = " and a 16-character value

        s = ""
        if title:
            s = f"# {self.particle.name.capitalize()} source summary "
            s += "(TOML; read it in Python with tomllib)\n\n"
        for i, (section, entries) in enumerate(sections.items()):
            s += ("\n" if i else "") + f"[{section}]\n"
            for name, value, comment in entries:
                if name == "warnings":  # Long texts: one per line, wrapped
                    s += f"{name:<{key_width}} = [\n"
                    s += "".join(f"    {_toml_wrapped(w, indent='    ')},\n" for w in value)
                    s += "]\n"
                    continue
                text = f"{name:<{key_width}} = {_toml_value(value)}"
                if (
                    len(text) > SUMMARY_LINE_LENGTH
                    and isinstance(value, (list, tuple))
                    and all(isinstance(v, str) for v in value)
                ):  # A long list of strings (such as paths): one per line
                    head = f"{name:<{key_width}} = ["
                    s += f"{head:<{comment_column}} # {comment}\n" if comment else head + "\n"
                    s += "".join(f"    {_toml_value(v)},\n" for v in value) + "]\n"
                    continue
                if len(text) > SUMMARY_LINE_LENGTH and isinstance(value, str):  # Wrapped
                    text = f"{name:<{key_width}} = " + _toml_wrapped(
                        value, SUMMARY_LINE_LENGTH - key_width - 8, " " * (key_width + 6)
                    )
                s += f"{text:<{comment_column}} # {comment}\n" if comment else text + "\n"
        for material in self.unique_materials():
            s += f"\n[materials.{_toml_key(material.name)}]\n"
            s += f"{'phase':<{key_width}} = {_toml_value(material.phase)}\n"
            if material.density is not None:
                density, unit = self.in_units(material.density, "density")
                text = f"{'density':<{key_width}} = {_toml_value(density)}"
                s += f"{text:<{comment_column}} # {unit}\n"
            composition = ", ".join(
                f"{_toml_key(k)} = {_toml_value(v)}" for k, v in material.composition.items()
            )
            s += f"{material.kind:<{key_width}} = {{ {composition} }}\n"
        for rxn in self.reactions_present():
            s += f"\n[reactions.{_toml_key(rxn)}]\n"
            s += f"{'reaction':<{key_width}} = {_toml_value(self.reactions[rxn].label)}\n"
            text = f"{'data':<{key_width}} = {_toml_value(self.reaction_data[rxn])}"
            if len(text) > SUMMARY_LINE_LENGTH:
                text = f"{'data':<{key_width}} = " + _toml_wrapped(
                    self.reaction_data[rxn],
                    SUMMARY_LINE_LENGTH - key_width - 8,
                    " " * (key_width + 6),
                )
            s += text + "\n"
        return s

    def write_text_files(self, directory, run_info=None):
        """Write summary.toml and the integrated profiles to directory.

        summary.toml holds the key inputs and results (see get_summary; run_info adds entries to
        its [run] section), and axial_profile.txt, energy_spectrum.txt, and
        angular_distribution.txt the source integrated over all but one variable; each profile
        sums to the neutron yields. A case that makes only isotopes has no profiles.
        docs/outputs.md describes the files.
        """
        os.makedirs(directory, exist_ok=True)
        summary_path = os.path.join(directory, "summary.toml")
        with open(summary_path, "w", encoding="ascii", newline="\n") as w:
            w.write(self.get_summary(run_info))
        if self.yield_total == 0:
            return

        def write_table(fname, title, columns, data):
            # savetxt puts the comment character before each line; blank lines stay a bare "#"
            header = f" {title}\n Case: {self.name}\n\n Columns:\n"
            header += "".join(f"   {i + 1}  {c}\n" for i, c in enumerate(columns))
            with open(os.path.join(directory, fname), "w", encoding="ascii", newline="\n") as w:
                np.savetxt(w, np.column_stack(data), fmt="%13.6e", header=header, comments="#")

        highest = "" if self.beam_energy_distribution is None else "highest "
        rxns = list(self.reactions)
        name, rate = self.particle.name, self.rate_unit
        Name = name.capitalize()
        x_grid, L_unit = self.in_units(self.x_grid_out, "length")
        E_grid, E_unit = self.in_units(self.beam_energy_grid_out, "beam_energy")
        deposited, W_unit = self.in_units(self.deposited_power_mids_out, "power")
        wall, _ = self.in_units(self.wall_power_mids_out, "power")
        columns = [f"{rxn} {name}s [{rate}] ({self.reactions[rxn].label})" for rxn in rxns]
        axial = {rxn: np.sum(self.neutrons[rxn], (1, 2)) for rxn in rxns}
        write_table(
            "axial_profile.txt",
            f"{Name} source along the beam, integrated over emission angle and {name} energy",
            [
                f"start of position bin [{L_unit}]",
                f"end of position bin [{L_unit}]",
                f"{highest}beam energy at the bin center [{E_unit}]",
                f"beam edge radius over the bin [{self.units['radius']}] (root mean square; "
                "capped at the wall)",
                "fraction of the beam scraped off, averaged over the bin",
                *columns,
                f"total {name}s [{rate}]",
                f"beam power deposited in the target material over the bin [{W_unit}]",
                f"beam power carried onto the wall by scraping over the bin [{W_unit}]",
            ],
            [
                x_grid[:-1],
                x_grid[1:],
                (E_grid[:-1] + E_grid[1:]) / 2,
                self.in_units(self.radius_mids_out, "radius")[0],
                self.scrape_mids_out,
                *(axial[rxn] for rxn in rxns),
                sum(axial.values()),
                deposited,
                wall,
            ],
        )

        neutron_energy_grid, by_angle_energy = self.neutrons_by_angle_and_energy()
        neutron_energy_grid, n_unit = self.in_units(neutron_energy_grid, "neutron_energy")
        energy = {rxn: np.sum(by_angle_energy[rxn], 0) for rxn in rxns}
        write_table(
            "energy_spectrum.txt",
            f"{Name} energy spectrum, integrated over position and emission angle",
            [
                f"start of energy bin [{n_unit}]",
                f"end of energy bin [{n_unit}]",
                *columns,
                f"total {name}s [{rate}]",
            ],
            [
                neutron_energy_grid[:-1],
                neutron_energy_grid[1:],
                *(energy[rxn] for rxn in rxns),
                sum(energy.values()),
            ],
        )

        angular = {rxn: np.sum(self.neutrons[rxn], (0, 2)) for rxn in rxns}
        total = sum(angular.values())
        write_table(
            "angular_distribution.txt",
            f"{Name} angular distribution (angle from the beam direction), integrated over "
            f"position and {name} energy",
            [
                "start of angle bin [deg]",
                "end of angle bin [deg]",
                "solid angle of the bin [sr]",
                *columns,
                f"total {name}s [{rate}]",
                f"total {name}s per steradian [{rate}/sr]",
            ],
            [
                self.angle_grid_out[:-1],
                self.angle_grid_out[1:],
                self.solid_angles_out,
                *(angular[rxn] for rxn in rxns),
                total,
                total / self.solid_angles_out,
            ],
        )
