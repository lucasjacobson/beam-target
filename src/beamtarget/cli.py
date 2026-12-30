"""Input files and the command-line interface.

Run the cases in a TOML input file with either of:

    beam-target examples/generic.toml [-c CASE] [-o OUTPUT_DIR] [-j JOBS] [-v]
    python -m beamtarget examples/generic.toml ...

See load_input for the file format and examples/generic.toml for an example.
"""

import argparse
import logging
import multiprocessing as mp
import os
import re
import shutil
import textwrap
import time
import tomllib
import traceback
from pathlib import Path

import numpy as np

from .combined import CombinedSource, NothingEmitted
from .config import DROSG, ConfigError, load_config, resolve_nuclear_data
from .isotopes import read_table
from .material import PHASES, POSITION_SUBSTEPS, Material, Region
from .nuclear import BEAM_NAMES, BEAMS, PARTICLES, beam_key
from .openmc_source import standard_direction
from .parallel import set_parallel
from .sdef import SDEF_DIRECTIONS, TooManyDistributions
from .slowing import STOPPING_POWERS
from .source import BeamTarget
from .straggling import EnergyDistribution
from .units import DEFAULT_UNITS, MEV, from_internal, parse, to_internal, units_of
from .units import example as example_of
from .version import CODE_URL, get_code_version
from .webview import write_surface_page

logger = logging.getLogger(__name__)


class Measure:
    """The type of a setting with a unit: a string such as "280 keV" (any unit of quantity in
    units.UNITS), or, if plain is a unit, also a plain number in that unit. The first unit a
    case uses for each kind of result (output, a quantity of units.DEFAULT_UNITS; None for a
    setting whose results have fixed units) is the unit its results are reported in. example
    is a value for messages (default: units.example of the quantity)."""

    def __init__(self, quantity, output, plain=None, example=None):
        self.quantity, self.output, self.plain = quantity, output, plain
        self.example = example or example_of(quantity)


BEAM_ENERGY = Measure("energy", "beam_energy")
NEUTRON_ENERGY = Measure("energy", "neutron_energy")
CURRENT = Measure("current", "current")
PRESSURE = Measure("pressure", "pressure")
TEMPERATURE = Measure("temperature", "temperature")
DIVERGENCE = Measure("angle", "divergence")
LENGTH = Measure("length", "length")
RADIUS = Measure("length", "radius")
DENSITY = Measure("density", "density")
TIME = Measure("time", "time")
# The emission-angle bins (always in degrees in the results) and the SDEF placement (in cm,
# MCNP's unit), whose units do not set those of the results
ANGLE_BIN = Measure("angle", None, example="3 deg")
POSITION = Measure("length", None, example="0 cm")

# Case settings: name -> required type. Every case needs all of them, either directly or
# from [defaults].
CASE_SETTINGS = {
    "regions": list,  # The regions the beam passes through, in order (see REGION_SETTINGS)
    # Beam energy where it enters the first region, or a table for a distribution of energies
    # (see _read_beam_energies)
    "beam_energy_entry": BEAM_ENERGY,
    "angle_bin_width": ANGLE_BIN,  # Width of the emission-angle bins (output mesh)
    # Width of the neutron energy bins (output mesh), or a table with one for each particle
    "energy_bin_width": NEUTRON_ENERGY,
}

# Settings that were renamed: old name -> what to do. An error, not a warning: the old
# angle_bin_width was a fine internal mesh (such as 0.01 deg), which must not be taken for the
# output bin width.
RENAMED_SETTINGS = {
    "angle_bin_width_out": "it is now angle_bin_width; the old angle_bin_width (the internal "
    "angle mesh) is no longer used, as two-body lines are binned exactly onto the output mesh: "
    "remove it, then rename angle_bin_width_out to angle_bin_width",
    "position_bins_out": "it is now position_bins (the output bins), and the internal mesh is "
    "set by position_substeps (steps per output bin, default 10): remove the old "
    "position_bins (the internal count), then rename position_bins_out to position_bins and, "
    "if the old ratio was not 10, set position_substeps to it",
}

# Beam settings: every case needs exactly one of these (directly or from [defaults]), and
# the other is calculated
BEAM_SETTINGS = {
    "beam_current": CURRENT,  # Beam current
    "yield_total": float,  # Total neutron yield [n/s]
}

# Beam profile settings: every case needs exactly one of these (directly or from [defaults])
PROFILE_SETTINGS = {
    "beam_radius_entry": RADIUS,  # A uniform beam: its radius where it enters the first region
    "beam_sigma": RADIUS,  # A Gaussian beam: its standard deviation across the beam
}

# Optional case settings and their defaults
OPTIONAL_CASE_SETTINGS = {
    # Beam particle, see nuclear.BEAM_NAMES: "proton" or "1H", "deuteron" or "2H", "triton" or
    # "3H", "helion" or "3He", "alpha" or "4He"
    "beam": "deuteron",
    # Emitted particle the source is made of, see nuclear.PARTICLES: "neutron", "photon",
    # "proton", "deuteron", "triton", "helion", or "alpha" (all but neutrons need evaluated data);
    # or a list of them, for a source of each from the same beam (see run_case)
    "particle": "neutron",
    # Beam energy at the backstop (BEAM_ENERGY); give it to calculate the one region value
    # left out
    "beam_energy_backstop": None,
    "beam_direction": "-z",  # In MCNP and OpenMC: one of SDEF_DIRECTIONS, or a vector [x, y, z]
    # Whether to write source_correlated.sdef too, an SDEF card that keeps how the angles and
    # energies change along the beam, by using the source time (see SdefCard._sdef_correlated)
    "mcnp_correlated": True,
    # Whether to store the tables of the source in source.h5 in single precision (about 7 digits),
    # which makes the file smaller. The calculation is in double precision
    "single_precision": False,
    # For a Gaussian beam (beam_sigma), RADIUS values: the radius of the circle its center is
    # wobbled around, and its own outer radius (all of the current within it)
    "beam_wobble_radius": None,
    "beam_max_radius": None,
    "stopping_power": "icru49",  # Stopping-power set, see STOPPING_POWERS
    # Whether the beam's energy spreads as it slows down, and whether multiple scattering spreads
    # its direction and widens it, see straggling.py
    "energy_straggling": True,
    "scattering": True,
    # Whether to calculate the rates at which nuclides are made in the target (isotopes.py)
    "isotopes": False,
    # With isotopes, TIME values: how long the beam is on, to calculate the activity at its end
    # and at a list of times after it (see decay.py)
    "irradiation_time": None,
    "cooling_times": None,
    # With isotopes, files of cross sections (energy [MeV], cross section [mb]) to use in place of
    # the evaluation's: {target isotope: {nuclide made: file}}, the files relative to the input
    # file's directory. { file = file, includes_isomers = true } for a ground state whose cross
    # sections include the isomers that decay to it: it replaces them too
    "isotope_cross_sections": None,
    # Nuclear-data libraries, searched in order for each target isotope: "drosg" (the built-in
    # two-body reactions), names of libraries defined in the user's configuration file (see
    # config.py), or directories of evaluated files (relative to the input file's directory).
    # None: the configuration's [defaults] nuclear_data, or ["drosg"].
    "nuclear_data": None,
    # Steps the beam is followed in across each position bin, for every region that does not
    # set its own position_substeps
    "position_substeps": POSITION_SUBSTEPS,
}

# MCNP SDEF placement: give at most one (with neither, the beam enters at the origin). If a
# case and [defaults] give both, the one the case sets itself is used.
PLACEMENT_SETTINGS = {
    "entry_position": list,  # [x, y, z] cm, where the beam enters the first region
    "backstop_position": list,  # [x, y, z] cm, where it reaches the backstop, instead
}

# Region settings: name -> (type, default); None means required. A region is a
# [regions.<name>] table, or an inline table in a case's regions list, which may start from
# a named region with use = "<name>" and change some of its settings (setting = false leaves
# one of the named region's settings out, for example to calculate it). A gas gives pressure
# with temperature, or density; a solid none of them. Leave out one region's length,
# pressure (keeping its temperature) or density, and give beam_energy_backstop, to have it
# calculated.
REGION_SETTINGS = {
    "material": (str, None),  # Name of the [materials.<name>] table filling the region
    "wall_radius": (RADIUS, ""),  # Radius of the wall around the region (none: no wall)
    "position_bins": (int, None),  # Position bins (output mesh)
    "length": (LENGTH, ""),  # Length along the beam
    "pressure": (PRESSURE, ""),  # Gas pressure, with temperature
    "temperature": (TEMPERATURE, ""),  # Gas temperature, with pressure
    "density": (DENSITY, ""),  # Gas density, instead of pressure and temperature
    "divergence": (DIVERGENCE, 0.0),  # Growth in beam radius (or beam_sigma) per length
    # Steps the beam is followed in across each position bin (the internal mesh)
    "position_substeps": (int, POSITION_SUBSTEPS),
}

# Material settings: name -> type. A solid needs atoms and density, a gas molecules (see
# Material). A gas's state (pressure and temperature, or density) belongs to the region it
# fills.
MATERIAL_SETTINGS = {
    "phase": str,  # "gas" or "solid"
    "atoms": dict,  # Solid: {atom: amount}, atom ratios
    "molecules": dict,  # Gas: {formula: amount}, mole fractions of its molecules
    "density": DENSITY,  # Mass density of a solid
}

# Settings of a [combined.<name>] table, several cases added together and spread over a ring (see
# CombinedSource): name -> default; None means required
COMBINED_SETTINGS = {
    "cases": None,  # Names of the cases
    "center": ["0 cm", "0 cm", "0 cm"],  # The middle of the ring
    "axis": "+z",  # As for beam_direction
    "inner_radius": "0 cm",
    "outer_radius": None,
    "height": None,  # Along the axis
}

CASE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


class InputError(ValueError):
    """An input file is missing a setting or has an invalid one."""


def _check_type(where, key, value, expected):
    """Raise InputError unless value has the expected type (int is accepted for float; see
    _read_measure for a Measure)."""
    if isinstance(expected, Measure):
        _read_measure(where, key, value, expected)
        return
    if isinstance(value, bool):
        ok = expected is bool
    elif expected is float:
        ok = isinstance(value, (int, float))
    else:
        ok = isinstance(value, expected)
    if not ok:
        raise InputError(f"{where}: {key} must be {expected.__name__}, got {value!r}")


def _read_measure(where, key, value, measure, units=None):
    """Return a setting with a unit (see Measure) in the code's units. If units (a dict) is
    given, the unit is recorded there as units[measure.output] unless one is there already
    (the first unit a case uses is that of its results)."""
    accepted = ", ".join(units_of(measure.quantity))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if measure.plain is None:
            raise InputError(
                f'{where}: {key} needs a unit, such as "{measure.example}" (units: {accepted})'
            )
        return to_internal(float(value), measure.plain)
    if not isinstance(value, str):
        plain = f" or a number in {measure.plain}" if measure.plain else ""
        raise InputError(
            f'{where}: {key} must be a number and a unit, such as "{measure.example}"'
            f" (units: {accepted}){plain}, got {value!r}"
        )
    try:
        internal, unit = parse(value, measure.quantity)
    except ValueError as e:
        raise InputError(f"{where}: {key} = {value!r}: {e}") from None
    if units is not None and measure.output is not None:
        units.setdefault(measure.output, unit)
    return internal


def _read_direction(where, key, value):
    """Return a direction setting, one of SDEF_DIRECTIONS or a vector [x, y, z] of any length, in
    its standard form (see openmc_source.standard_direction)."""
    numbers = isinstance(value, list) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
    )
    try:
        if not (numbers or value in SDEF_DIRECTIONS):
            raise ValueError
        return standard_direction(value)
    except (TypeError, ValueError):
        raise InputError(
            f"{where}: {key} must be one of {', '.join(SDEF_DIRECTIONS)}, or a vector of three "
            f"numbers, not all 0, such as [0.8, 0.6, 0], got {value!r}"
        ) from None


def _check_keys(where, table, allowed, what="setting"):
    for key in sorted(set(table) & set(RENAMED_SETTINGS)):
        raise InputError(f"{where}: {key}: {RENAMED_SETTINGS[key]}")
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise InputError(f"{where}: unknown {what}(s) {', '.join(unknown)}")


def _read_material(where, name, table, units=None):
    """Validate a [materials.<name>] table and return its Material; the unit of its density,
    if given with one, goes in units (see _read_measure)."""
    _check_keys(where, table, MATERIAL_SETTINGS)
    if "phase" not in table:
        raise InputError(f"{where}: missing phase")
    for key, expected in MATERIAL_SETTINGS.items():
        if key in table:
            _check_type(where, key, table[key], expected)
    if table["phase"] not in PHASES:
        raise InputError(f"{where}: phase must be one of {', '.join(PHASES)}")
    for key in ("atoms", "molecules"):
        for formula, amount in table.get(key, {}).items():
            _check_type(where, f"{key} {formula}", amount, float)
    try:
        return Material(
            name,
            table["phase"],
            atoms=table.get("atoms"),
            molecules=table.get("molecules"),
            density=(
                _read_measure(where, "density", table["density"], DENSITY, units)
                if "density" in table
                else None
            ),
        )
    except ValueError as e:
        raise InputError(f"{where}: {str(e).split(': ', 1)[-1]}") from None


def _make_region(where, settings, materials, name="", substeps=POSITION_SUBSTEPS, units=None):
    """Validate region settings (a dict) and return the Region, in the code's units;
    substeps is its position_substeps unless it sets its own. The units the settings are
    given in go in units (see _read_measure)."""
    _check_keys(where, settings, REGION_SETTINGS)
    values = {}
    for key, (expected, default) in REGION_SETTINGS.items():
        if key == "position_substeps":
            default = substeps
        if key not in settings:
            if default is None:
                raise InputError(f"{where}: missing {key}")
            values[key] = None if default == "" else default
            continue
        if isinstance(expected, Measure):
            values[key] = _read_measure(where, key, settings[key], expected, units)
        else:
            _check_type(where, key, settings[key], expected)
            values[key] = settings[key]
    if values["material"] not in materials:
        raise InputError(f"{where}: no [materials.{values['material']}] table")
    values["material"] = materials[values["material"]]
    return Region(**values, name=name)


def _read_regions(where, items, named, materials, substeps=POSITION_SUBSTEPS, units=None):
    """Return the Regions of a case's regions list: names of [regions.<name>] tables, or inline
    tables (optionally starting from one with use = "<name>"). substeps is the case's
    position_substeps, for the regions that do not set their own; units collects the units
    of their settings (see _read_measure)."""
    if not items:
        raise InputError(f"{where}: regions must list at least one region")
    regions = []
    for i, item in enumerate(items):
        here = f"{where} regions[{i}]"
        if isinstance(item, str):
            if item not in named:
                raise InputError(f"{here}: no [regions.{item}] table")
            regions.append(
                _make_region(f"{here} ({item})", named[item], materials, item, substeps, units)
            )
        elif isinstance(item, dict):
            settings = dict(item)
            base, name = {}, ""
            if "use" in settings:
                name = settings.pop("use")
                if not isinstance(name, str) or name not in named:
                    raise InputError(
                        f"{here}: use = {name!r}: no [regions.<name>] table of that name"
                    )
                base = named[name]
            # false leaves out a setting of the named region (to calculate it, for example)
            merged = {**base, **settings}
            merged = {k: v for k, v in merged.items() if not (v is False and k in base)}
            regions.append(_make_region(here, merged, materials, name, substeps, units))
        else:
            raise InputError(
                f"{here}: each region is the name of a [regions.<name>] table or an inline "
                f"table, got {item!r}"
            )
    return regions


def _read_particles(where, given):
    """Return the names of the particles a case emits, from its particle setting: one name or a
    list of them."""
    names = given if isinstance(given, list) else [given]
    for name in names:
        if not isinstance(name, str) or name not in PARTICLES:
            known = ", ".join(f'"{n}"' for n in PARTICLES)
            raise InputError(f"{where}: particle must be one of {known}, got {name!r}")
    if not names or len(set(names)) < len(names):
        raise InputError(
            f"{where}: particle must list at least one particle, each once, got {given!r}"
        )
    return names


def _particle_bin_width(where, widths, particle):
    """Return the energy_bin_width of a particle, as given: widths is one for every particle, or
    a table with one for each."""
    if not isinstance(widths, dict):
        return widths
    _check_keys(f"{where} energy_bin_width", widths, PARTICLES, what="particle")
    if particle not in widths:
        raise InputError(f"{where}: energy_bin_width has no value for {particle}")
    return widths[particle]


def _read_beam_energies(where, table, input_path, units):
    """Read a beam_energy_entry given as a table, for a beam with a distribution of energies:
    { min = "0 MeV", max = "18 MeV" }, a uniform one, or { file = "energies.txt" }, a file of
    energies [MeV] and relative intensities per unit energy, linear between them (relative to the
    input file's directory). Returns its (energies, intensities), in eV; the unit goes in units
    (see _read_measure)."""
    here = f"{where} beam_energy_entry"
    _check_keys(here, table, ["min", "max", "file"])
    if set(table) == {"file"}:
        _check_type(here, "file", table["file"], str)
        path = os.path.join(os.path.dirname(os.path.abspath(input_path)), table["file"])
        try:
            E, intensity = read_table(path, "relative intensity")
            distribution = EnergyDistribution(E * MEV, intensity)
        except (OSError, ValueError) as e:
            raise InputError(f"{here}: {e}") from None
        units.setdefault("beam_energy", "MeV")
    elif set(table) == {"min", "max"}:
        # The unit of the results is that of max (min may be 0 in any)
        high = _read_measure(here, "max", table["max"], BEAM_ENERGY, units)
        low = _read_measure(here, "min", table["min"], BEAM_ENERGY)
        if not 0 <= low < high:
            raise InputError(f"{here}: min must be 0 or more, and below max")
        distribution = EnergyDistribution([low, high], [1, 1])
    else:
        raise InputError(
            f'{here} must be an energy, such as "280 keV", or for a distribution of energies '
            f'{{ min = "0 MeV", max = "18 MeV" }} (uniform) or {{ file = "energies.txt" }}, '
            f"got {table!r}"
        )
    return distribution.energies, distribution.intensities


def _read_nuclear_data(where, entries, input_path, config):
    """Check a nuclear_data list (None: the configuration's default) and return the entries
    to give BeamTarget: "drosg" and library names (from the configuration) as they are,
    directories made absolute (relative ones are taken from the input file's directory)."""
    if entries is None:
        return None
    if isinstance(entries, str):
        entries = [entries]
    if not isinstance(entries, list) or not entries or not all(isinstance(e, str) for e in entries):
        raise InputError(
            f'{where}: nuclear_data must be a list of "drosg", library names and directories, '
            f"got {entries!r}"
        )
    base = os.path.dirname(os.path.abspath(input_path))
    try:
        _, directories = resolve_nuclear_data(entries, base_dir=base, config=config)
    except ConfigError as e:
        raise InputError(f"{where}: {e}") from None
    return [
        entry if entry == DROSG or entry in config["libraries"] else directory
        for entry, directory in zip(entries, directories)
    ]


def _read_isotope_files(where, tables, input_path):
    """Check an isotope_cross_sections table and return it with the files' paths made absolute
    (relative ones are taken from the input file's directory)."""
    base = os.path.dirname(os.path.abspath(input_path))
    if tables is None:
        return None

    def valid(file):
        if isinstance(file, dict):
            return (
                isinstance(file.get("file"), str)
                and file.keys() <= {"file", "includes_isomers"}
                and isinstance(file.get("includes_isomers", False), bool)
            )
        return isinstance(file, str)

    def absolute(file):
        if isinstance(file, dict):
            return file | {"file": os.path.join(base, file["file"])}
        return os.path.join(base, file)

    if not isinstance(tables, dict) or not all(
        isinstance(files, dict) and all(map(valid, files.values())) for files in tables.values()
    ):
        raise InputError(
            f"{where}: isotope_cross_sections must give a file for each target isotope and nuclide "
            f'made, such as {{ 100Mo = {{ 99mTc = "mo100.txt" }} }}, or {{ file = "y89.txt", '
            f"includes_isomers = true }} in place of the file, got {tables!r}"
        )
    return {
        target: {product: absolute(file) for product, file in files.items()}
        for target, files in tables.items()
    }


def _read_point(where, key, point):
    """Return a setting that is a list of three lengths with units, in cm."""
    if not (isinstance(point, list) and len(point) == 3):
        raise InputError(
            f"{where}: {key} must be a list of three lengths [x, y, z] with units, such "
            f'as ["0 cm", "0 cm", "-10 cm"], got {point!r}'
        )
    return [_read_measure(where, f"{key}[{i}]", v, POSITION) for i, v in enumerate(point)]


def _read_combined(path, tables, cases):
    """Return {name: settings} of the [combined.<name>] tables, from the settings of the cases
    (see load_input). Each has the arguments of CombinedSource under "source" (without name and
    paths), "cases", their names, and "particles", those that the cases emit if they have a list
    of them, or None."""
    combined = {}
    for name, table in tables.items():
        where = f"{path} [combined.{name}]"
        if not CASE_NAME_PATTERN.match(name):
            raise InputError(f"{where}: names may only use letters, digits, _ . and -")
        if name in cases:
            raise InputError(f"{where}: there is a case with this name too")
        _check_keys(where, table, COMBINED_SETTINGS)
        s = {**COMBINED_SETTINGS, **table}
        missing = [key for key, value in s.items() if value is None]
        if missing:
            raise InputError(f"{where}: missing {', '.join(missing)}")
        names = s["cases"]
        if not (isinstance(names, list) and names and all(isinstance(n, str) for n in names)):
            raise InputError(f"{where}: cases must be a list of names of cases, got {names!r}")
        unknown = [n for n in names if n not in cases]
        if unknown:
            raise InputError(f"{where}: no case(s) named {', '.join(unknown)}")
        if len(set(names)) < len(names):
            raise InputError(f"{where}: cases names a case twice")

        def emitted(case):  # {particle: energy bin width}, and whether they are a list
            settings = cases[case]
            many = settings["particles"]
            each = [settings["source"]] if many is None else many.values()
            return {x["particle"]: x["energy_bin_width"] for x in each}, many is not None

        first = emitted(names[0])
        for other in names[1:]:
            if emitted(other) != first:
                raise InputError(
                    f"{where}: the cases must have the same particle and energy_bin_width, unlike "
                    f"{names[0]} and {other}"
                )
        radii = {
            key: _read_measure(where, key, s[key], POSITION)
            for key in ("inner_radius", "outer_radius", "height")
        }
        if not 0 <= radii["inner_radius"] < radii["outer_radius"]:
            raise InputError(f"{where}: outer_radius must be larger than inner_radius (0 or more)")
        if radii["height"] <= 0:
            raise InputError(f"{where}: height must be greater than 0")
        combined[name] = {
            "source": {
                "center": _read_point(where, "center", s["center"]),
                "axis": _read_direction(where, "axis", s["axis"]),
                **radii,
            },
            "cases": names,
            "particles": list(first[0]) if first[1] else None,
        }
    return combined


def load_combined(path, cases=None):
    """Read a TOML input file and return {name: settings} of its [combined.<name>] tables, each
    several cases added together and spread over a ring (see COMBINED_SETTINGS), for run_combined.
    cases: what load_input(path) returns, if it has been read already."""
    if cases is None:
        cases = load_input(path)
    with open(path, "rb") as f:
        return _read_combined(path, tomllib.load(f).get("combined", {}), cases)


def load_input(path):
    """Read a TOML input file and return {case name: settings}.

    The file has a [cases.<name>] table for each case, an optional [defaults] table whose
    settings apply to every case unless the case sets them itself, [materials.<name>] tables
    describing materials (see MATERIAL_SETTINGS) and optional [regions.<name>] tables
    describing regions that cases can use by name (see REGION_SETTINGS). Each case lists the
    regions the beam passes through, in order, in its regions setting: names of
    [regions.<name>] tables, or inline tables (which may start from a named one with
    use = "<name>"). See CASE_SETTINGS, BEAM_SETTINGS, and OPTIONAL_CASE_SETTINGS for the case
    settings, and examples/generic.toml for an example. Settings with units (see Measure) are
    strings such as "280 keV"; the results of each case are in the units it uses (see
    Measure).

    Leave exactly one value to be calculated: beam_energy_backstop, or one region's length,
    pressure (keeping its temperature) or density, with beam_energy_backstop given. Each case
    also needs one of beam_current and yield_total; if the case and [defaults] give both, the one
    the case sets itself is used.

    Each returned settings dict has "source", the keyword arguments for BeamTarget
    (without name; values in the code's units, and the units of the results in units),
    "particles", None or, if the case gives a list of particles, {particle: the keyword
    arguments that replace those in source} ("source" is that of the first),
    "beam_direction", the beam direction in MCNP and OpenMC, "mcnp_correlated",
    "single_precision", and
    "entry_position" and "backstop_position" (one of them None, or both for the default
    placement).
    """
    with open(path, "rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise InputError(f"{path}: {e}") from None
    _check_keys(path, data, ["defaults", "materials", "regions", "cases", "combined"], what="table")
    allowed = (
        list(CASE_SETTINGS)
        + list(BEAM_SETTINGS)
        + list(PROFILE_SETTINGS)
        + list(OPTIONAL_CASE_SETTINGS)
        + list(PLACEMENT_SETTINGS)
    )

    defaults = data.get("defaults", {})
    _check_keys(f"{path} [defaults]", defaults, allowed)

    material_units = {}  # The density unit of each material, if given with one
    materials = {}
    for name, table in data.get("materials", {}).items():
        material_units[name] = {}
        materials[name] = _read_material(
            f"{path} [materials.{name}]", name, table, material_units[name]
        )
    named_regions = data.get("regions", {})
    for name, table in named_regions.items():  # Check each once, even if no case uses it
        _make_region(f"{path} [regions.{name}]", table, materials, name)

    cases = data.get("cases", {})
    if not cases:
        raise InputError(f"{path}: no [cases.<name>] tables")

    try:
        config = load_config()
    except ConfigError as e:
        raise InputError(str(e)) from None
    resolved = {}
    for name, case in cases.items():
        where = f"{path} [cases.{name}]"
        if not CASE_NAME_PATTERN.match(name):
            raise InputError(f"{where}: case names may only use letters, digits, _ . and -")
        _check_keys(where, case, allowed)
        s = {**OPTIONAL_CASE_SETTINGS, **defaults, **case}
        missing = [key for key in CASE_SETTINGS if key not in s]
        if missing:
            raise InputError(f"{where}: missing {', '.join(missing)}")
        particles = _read_particles(where, s["particle"])
        widths = [_particle_bin_width(where, s["energy_bin_width"], p) for p in particles]
        s["energy_bin_width"] = widths[0]
        units = {}  # Of the results: the first the case uses for each kind of value
        energies = None
        if isinstance(s["beam_energy_entry"], dict):
            energies = _read_beam_energies(where, s["beam_energy_entry"], path, units)
        single = {
            k: v for k, v in CASE_SETTINGS.items() if not (energies and k == "beam_energy_entry")
        }
        for key, expected in single.items():
            _check_type(where, key, s[key], expected)
        _check_type(where, "position_substeps", s["position_substeps"], int)
        measured = {
            key: _read_measure(where, key, s[key], measure, units)
            for key, measure in single.items()
            if isinstance(measure, Measure)
        }
        if energies:
            measured["beam_energy_entry"] = float(energies[0][-1])

        given = [key for key in BEAM_SETTINGS if key in s]
        if len(given) > 1:  # The case's own setting overrides the other from [defaults]
            given = [key for key in BEAM_SETTINGS if key in case]
            if len(given) != 1:
                raise InputError(f"{where}: beam_current and yield_total are both set; give one")
        if len(given) != 1:
            raise InputError(
                f"{where}: give one of beam_current and yield_total (the other is calculated)"
            )
        profile = [key for key in PROFILE_SETTINGS if key in s]
        if len(profile) > 1:  # The case's own setting overrides the other from [defaults]
            profile = [key for key in PROFILE_SETTINGS if key in case]
            if len(profile) != 1:
                raise InputError(
                    f"{where}: beam_radius_entry and beam_sigma are both set; give one"
                )
        if len(profile) != 1:
            raise InputError(
                f"{where}: give one of beam_radius_entry (a uniform beam) and beam_sigma (a "
                "Gaussian beam)"
            )
        beam_shape = {key: None for key in PROFILE_SETTINGS}
        beam_shape[profile[0]] = _read_measure(
            where, profile[0], s[profile[0]], PROFILE_SETTINGS[profile[0]], units
        )
        angle_bin_width = measured["angle_bin_width"]  # [rad]
        rate = {key: None for key in BEAM_SETTINGS}
        if given[0] == "beam_current":
            rate["beam_current"] = _read_measure(where, "beam_current", s[given[0]], CURRENT, units)
        else:
            _check_type(where, "yield_total", s["yield_total"], float)
            rate["yield_total"] = float(s["yield_total"])

        if s["beam"] not in BEAM_NAMES:
            names = ", ".join(f'"{n}"' for n in BEAM_NAMES)
            raise InputError(f"{where}: beam must be one of {names}, got {s['beam']!r}")
        backstop = None
        if s["beam_energy_backstop"] is not None:
            backstop = _read_measure(
                where, "beam_energy_backstop", s["beam_energy_backstop"], BEAM_ENERGY, units
            )
        regions = _read_regions(
            where, s["regions"], named_regions, materials, s["position_substeps"], units
        )
        for region in regions:  # A density unit from the materials, if the regions give none
            for quantity, unit in material_units[region.material.name].items():
                units.setdefault(quantity, unit)
        direction = _read_direction(where, "beam_direction", s["beam_direction"])
        placement = [key for key in PLACEMENT_SETTINGS if key in s]
        if len(placement) > 1:  # The case's own setting overrides the other from [defaults]
            placement = [key for key in PLACEMENT_SETTINGS if key in case]
            if len(placement) != 1:
                raise InputError(f"{where}: give entry_position or backstop_position, not both")
        positions = {key: None for key in PLACEMENT_SETTINGS}
        for key in placement:
            positions[key] = _read_point(where, key, s[key])  # [cm]
        if s["stopping_power"] not in STOPPING_POWERS:
            raise InputError(
                f"{where}: stopping_power must be one of {', '.join(STOPPING_POWERS)}, "
                f"got {s['stopping_power']!r}"
            )
        for key in ("energy_straggling", "scattering", "isotopes", "mcnp_correlated",
                    "single_precision"):  # fmt: skip
            _check_type(where, key, s[key], bool)
        irradiation = None
        if s["irradiation_time"] is not None:
            irradiation = _read_measure(
                where, "irradiation_time", s["irradiation_time"], TIME, units
            )
        cooling = [] if s["cooling_times"] is None else s["cooling_times"]
        if not isinstance(cooling, list):
            raise InputError(
                f'{where}: cooling_times must be a list of times with units, such as ["1 h", '
                f'"7 d"], got {cooling!r}'
            )
        cooling = [
            _read_measure(where, f"cooling_times[{i}]", v, TIME, units)
            for i, v in enumerate(cooling)
        ]
        nuclear_data = _read_nuclear_data(where, s["nuclear_data"], path, config)
        by_particle = {}  # With a list of particles, the settings that differ between them
        for particle, width in zip(particles, widths):
            own = {}  # The unit of this particle's results
            value = _read_measure(where, "energy_bin_width", width, NEUTRON_ENERGY, own)
            by_particle[particle] = {
                "particle": particle,
                "energy_bin_width": value,
                "units": {**units, **own},
            }
        resolved[name] = {
            "source": {
                "regions": regions,
                "beam": s["beam"],
                "particle": particles[0],
                "beam_energy_entry": measured["beam_energy_entry"],
                "beam_energy_distribution": energies,
                "beam_current": rate["beam_current"],
                "yield_total": rate["yield_total"],
                "beam_radius_entry": beam_shape["beam_radius_entry"],
                "beam_sigma": beam_shape["beam_sigma"],
                **{
                    key: None
                    if s[key] is None
                    else _read_measure(where, key, s[key], RADIUS, units)
                    for key in ("beam_wobble_radius", "beam_max_radius")
                },
                # [deg], rounded so that "3 deg" stays exactly 3 through the radians
                "angle_bin_width": float(f"{np.degrees(angle_bin_width):.12g}"),
                "energy_bin_width": measured["energy_bin_width"],
                "stopping_power": s["stopping_power"],
                "energy_straggling": s["energy_straggling"],
                "scattering": s["scattering"],
                "isotopes": s["isotopes"],
                "irradiation_time": irradiation,
                "cooling_times": cooling,
                "isotope_cross_sections": _read_isotope_files(
                    where, s["isotope_cross_sections"], path
                ),
                "beam_energy_backstop": backstop,
                "nuclear_data": nuclear_data,
                "units": units,
            },
            "beam_direction": direction,
            "mcnp_correlated": s["mcnp_correlated"],
            "single_precision": s["single_precision"],
            **positions,
            "particles": by_particle if isinstance(s["particle"], list) else None,
        }
    return resolved


class _CLIHandler(logging.StreamHandler):
    """Shows messages on stderr. While held is a list, warnings are added to it instead, for
    main to list once at the end of the run."""

    held = None

    def emit(self, record):
        if self.held is not None and record.levelno >= logging.WARNING:
            self.held.append(record.getMessage())
        else:
            super().emit(record)


def _cli_handler():
    """The _CLIHandler that setup_logging added."""
    handlers = logging.getLogger("beamtarget").handlers
    return next(h for h in handlers if isinstance(h, _CLIHandler))


def setup_logging(verbose=False):
    """Show this package's log messages on stderr: progress and one line per case, plus each
    case's settings and detailed results if verbose. Safe to call more than once."""
    package_logger = logging.getLogger("beamtarget")
    package_logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    if not any(isinstance(h, _CLIHandler) for h in package_logger.handlers):
        handler = _CLIHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        package_logger.addHandler(handler)


# The OpenMC reader, copied into each case's directory (see write_openmc_module)
OPENMC_MODULE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openmc_source.py")


# The files of a particle source, which a case that makes only isotopes does not have
PARTICLE_FILES = (
    "openmc_source.py", "source.sdef", "source_correlated.sdef", "surface.html",
    "axial_profile.txt", "energy_spectrum.txt", "angular_distribution.txt",
)  # fmt: skip


def _remove_outputs(directory, everything=False):
    """Remove the files of a particle source that an earlier run left in a case's directory
    (PARTICLE_FILES and its plots), which would pass for this run's; if everything, its other
    outputs too, and the directory if that empties it. Other files are left alone."""
    directory = Path(directory)
    plots = directory / "plots"
    old = [directory / file for file in PARTICLE_FILES]
    for particle in PARTICLES:
        old += plots.glob(f"{particle}_*.png")
    if everything:
        old += [directory / "source.h5", directory / "summary.toml", plots / "beam.png"]
    for path in old:
        path.unlink(missing_ok=True)
    if everything:
        for folder in (plots, directory):
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()


def write_openmc_module(directory):
    """Write a copy of openmc_source.py to directory, next to the source.h5 it reads, headed by
    the code version that wrote them. It imports nothing from beamtarget, so OpenMC models can
    use it without beam-target installed."""
    with open(OPENMC_MODULE, encoding="utf-8") as f:
        text = f.read()
    header = (
        f"# Written by beam-target {get_code_version()} ({CODE_URL}) with the source.h5 in\n"
        "# this directory: a copy of beamtarget/openmc_source.py, which turns it into OpenMC\n"
        "# sources. It needs only numpy, h5py, and openmc (see docs/outputs.md).\n\n"
    )
    path = os.path.join(directory, "openmc_source.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header + text)


def run_case(name, settings, output_dir="output", input_file=None, name_width=0, plots=True):
    """Calculate one case from load_input() and write its outputs to <output_dir>/<name>/.

    Writes source.h5, openmc_source.py (its OpenMC reader, see write_openmc_module),
    source.sdef (and source_correlated.sdef), summary.toml, the profiles, and (unless plots is False)
    plots/*.png and surface.html (see docs/outputs.md), and returns the BeamTarget. A case that
    makes only isotopes gets source.h5, summary.toml and the plot of the beam, and any files of a
    particle source left there by an earlier run are removed.

    A case with a list of particles gets all of these for each one, in
    <output_dir>/<name>/<particle>/, and a list of BeamTargets is returned. They have the same
    beam: with yield_total, that is the yield of the first particle, which sets the beam current
    of the others. The outputs of an earlier run for particles no longer listed are removed.

    input_file, if given, is recorded in the summary and the SDEF header. The case's result
    line pads its name to name_width characters (the longest name of the run), so the lines
    line up.
    """
    case_dir = Path(output_dir, name)
    particles = settings.get("particles")
    for particle in PARTICLES:
        if particle not in (particles or ()):
            _remove_outputs(case_dir / particle, everything=True)
    if particles is None:
        return _run_particle(name, settings, output_dir, input_file, name_width, plots)
    _remove_outputs(case_dir, everything=True)  # Of a run with a single particle
    sources = []
    for particle, own in particles.items():
        source = {**settings["source"], **own}
        if sources:
            source.update(beam_current=sources[0].beam_current, yield_total=None)
        sources.append(
            _run_particle(
                f"{name}/{particle}",
                {**settings, "source": source},
                output_dir,
                input_file,
                name_width,
                plots,
            )
        )
    return sources


def _case_labels(name, settings):
    """The names a case's result lines have (see run_case)."""
    particles = settings["particles"]
    return [name] if particles is None else [f"{name}/{particle}" for particle in particles]


def _run_particle(name, settings, output_dir, input_file, name_width, plots):
    """Calculate a case for one particle and write its outputs to <output_dir>/<name>/ (see
    run_case)."""
    t0 = time.time()
    s = settings["source"]
    if s["beam_current"] is None:
        beam = f"yield {s['yield_total']:.4e} {PARTICLES[s['particle']].unit}/s"
    else:
        unit = s["units"].get("current", DEFAULT_UNITS["current"])
        beam = f"{from_internal(s['beam_current'], unit):g} {unit}"
    unit = s["units"].get("beam_energy", DEFAULT_UNITS["beam_energy"])
    logger.debug(
        f"{name}: starting: {BEAMS[beam_key(s['beam'])].description} beam, "
        f"{'' if s['beam_energy_distribution'] is None else 'up to '}"
        f"{from_internal(s['beam_energy_entry'], unit):g} {unit}, {beam}, "
        f"{len(s['regions'])} region(s), "
        f"last {s['regions'][-1].material.name}, stopping power {s['stopping_power']}"
    )
    source = BeamTarget(name=name, **s)
    case_dir = os.path.join(output_dir, name)
    run_info = {} if input_file is None else {"input_file": str(input_file)}
    direction = settings["beam_direction"]
    entry, backstop = source.sdef_positions(
        direction, settings["entry_position"], settings["backstop_position"]
    )
    source.write_hdf5(
        os.path.join(case_dir, "source.h5"), run_info, direction, entry,
        single_precision=settings["single_precision"],
    )  # fmt: skip
    emits = source.yield_total > 0
    if emits:
        write_openmc_module(case_dir)
        source.write_mcnp_sdef(os.path.join(case_dir, "source.sdef"), direction, run_info, entry)
        correlated = os.path.join(case_dir, "source_correlated.sdef")
        if os.path.exists(correlated):  # Of an earlier run
            os.remove(correlated)
        if settings["mcnp_correlated"]:
            try:
                source.write_mcnp_sdef(correlated, direction, run_info, entry, correlated=True)
            except TooManyDistributions as e:  # The other outputs are still good
                reason = str(e).removeprefix(f"{name}: ")
                logger.warning(f"{name}: warning: {reason}. source_correlated.sdef is not written")
    else:
        _remove_outputs(case_dir)
    if plots:
        source.make_plots(os.path.join(case_dir, "plots"))
        if emits:  # The energy-angle surfaces, to turn around in a web browser (see webview.py)
            write_surface_page(os.path.join(case_dir, "source.h5"))
    sdef_info = {
        "sdef_direction": direction,
        "sdef_entry_position": entry,
        "sdef_backstop_position": backstop,
    }
    source.write_text_files(case_dir, {**run_info, **sdef_info})
    if emits:
        result = _result_text(
            source, *source.in_units(source.mean_neutron_energy(), "neutron_energy")
        )
    else:
        result = f"no {source.particle.plural}, {len(source.isotope_rates)} nuclides made"
    _log_result(name, name_width, result, t0)
    return source


def run_combined(name, settings, output_dir="output", input_file=None, name_width=0, plots=True):
    """Add up cases that run_case has written to output_dir, spread them over a ring, and write
    <output_dir>/<name>/ (settings: one of load_combined()): source.h5, openmc_source.py,
    source.sdef, summary.toml, energy_spectrum.txt, and (unless plots is False) plots of the
    spectrum. If the cases have a list of particles, there is a folder of these for each, and a list
    of CombinedSources is returned; otherwise the CombinedSource. If none of the cases emits the
    particle there is no source: a warning, and None in its place.
    """
    for particle in PARTICLES:  # Of an earlier run
        _remove_outputs(Path(output_dir, name, particle), everything=True)
    _remove_outputs(Path(output_dir, name), everything=True)
    run_info = {} if input_file is None else {"input_file": str(input_file)}
    sources = []
    for particle in settings["particles"] or [""]:
        t0 = time.time()
        label = f"{name}/{particle}" if particle else name
        directory = os.path.join(output_dir, name, particle)
        paths = {
            case: os.path.join(output_dir, case, particle, "source.h5")
            for case in settings["cases"]
        }
        try:
            source = CombinedSource(label, paths, **settings["source"])
        except NothingEmitted as e:
            logger.warning(f"{label}: warning: {str(e).removeprefix(f'{label}: ')}, so no source")
            sources.append(None)
            continue
        source.write_hdf5(os.path.join(directory, "source.h5"), run_info)
        write_openmc_module(directory)
        source.write_mcnp_sdef(os.path.join(directory, "source.sdef"), run_info)
        source.write_text_files(directory, run_info)
        if plots:
            source.make_plots(os.path.join(directory, "plots"))
        mean, unit = from_internal(source.mean_energy(), source.energy_unit), source.energy_unit
        _log_result(label, name_width, _result_text(source, mean, unit), t0)
        sources.append(source)
    return sources if settings["particles"] else sources[0]


def _result_text(source, mean, unit):
    return f"{source.yield_total:.3e} {source.rate_unit:<9}  mean energy {mean:5.2f} {unit:<3}"


def _log_result(name, name_width, result, t0):
    """The result line of a case: fixed widths, so the lines of a run line up."""
    logger.info(f"{name:<{name_width}}  {result:<42}  {time.time() - t0:6.1f} s")


def _start_worker(verbose, cores, tokens):
    """Set up a worker process: logging, and up to cores threads within each case, sharing
    the cores with the other workers through tokens (see parallel.set_parallel)."""
    setup_logging(verbose)
    _cli_handler().held = []
    set_parallel(cores, tokens)


def _expected_cost(settings):
    """Rough relative cost of a case, to start the slowest first: the beam energy (evaluated
    continua, the slow part, cost more at higher energies; the built-in reactions are
    cheap and run at keV energies)."""
    return settings["source"]["beam_energy_entry"]


def _run_case_in_worker(args):
    """Run a case in a worker process. Returns only its warnings and the error that stopped it, if
    any, so the large source object is not copied back to the parent process."""
    handler = _cli_handler()
    handler.held = []
    try:
        run_case(*args)
    except Exception as e:
        # The traceback does not survive the copy to the parent process
        e.add_note("".join(traceback.format_exception(e)))
        return handler.held, e
    return handler.held, None


def _plural(count, noun):
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _warning_summary(messages, cases, width):
    """The text that lists the warnings of a run, each once, under the cases it applies to.

    messages: "<label>: warning: <text>" for each warning (see _case_labels for the labels).
    cases: {name: its labels}, for all the cases of the run. A case is named without its
    particles if a warning applies to all of them. width: of the lines, in characters.
    """
    found = {}  # Text: the labels it applies to
    for message in messages:
        label, _, text = message.partition(": warning: ")
        found.setdefault(text, set()).add(label)
    groups = {}  # The cases, as text: the warnings
    for text, labels in found.items():
        names = []
        for name, own in cases.items():
            hit = [label for label in own if label in labels]
            names += [name] if len(hit) == len(own) else hit
        every = all(label in labels for own in cases.values() for label in own)
        where = "All cases" if every and len(cases) > 1 else ", ".join(names)
        groups.setdefault(where, []).append(text)
    lines = [f"{_plural(len(found), 'warning')}:"]
    for where, texts in groups.items():
        lines += textwrap.wrap(f"{where}:", width, initial_indent="  ", subsequent_indent="  ")
        for text in texts:
            lines += textwrap.wrap(
                text, width, initial_indent="  - ", subsequent_indent="    ",
                break_long_words=False, break_on_hyphens=False,
            )  # fmt: skip
    return "\n".join(lines)


def main(argv=None):
    """Command-line interface: run the cases in an input file."""
    parser = argparse.ArgumentParser(
        prog="beam-target",
        description="Calculate neutron source terms for the cases in a TOML input file. "
        "Each case is written to <output-dir>/<case>/: source.h5, openmc_source.py, "
        "source.sdef, plots/, surface.html, summary.toml, axial_profile.txt, "
        "energy_spectrum.txt, and angular_distribution.txt. A case with a list of particles has "
        "a directory of these for each, <output-dir>/<case>/<particle>/. A [combined.<name>] table "
        "adds cases together into one source spread over a ring, in <output-dir>/<name>/.",
    )
    parser.add_argument("input", help="TOML input file (see examples/generic.toml)")
    parser.add_argument(
        "-c",
        "--case",
        action="append",
        dest="cases",
        metavar="NAME",
        help="run only this case, or this combined source and its cases (repeat for several; "
        "default: all)",
    )
    parser.add_argument(
        "-o", "--output-dir", default="output", help="directory for results (default: output)"
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=mp.cpu_count(),
        help="number of CPU cores to use (default: all of them). Cases run in parallel, up "
        "to this many at once, and share the cores: each uses several for its evaluated "
        "continua, and a case still running when others finish takes over their cores",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="also show each case's settings and detailed results",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="skip the plots and surface.html (about 2 s per case)",
    )
    parser.add_argument("--list", action="store_true", help="list the cases and exit")
    args = parser.parse_args(argv)

    try:
        cases = load_input(args.input)
        combined = load_combined(args.input, cases)
    except (InputError, OSError) as e:
        parser.exit(2, f"error: {e}\n")
    if args.list:
        print("\n".join([*cases, *combined]))
        return
    if args.cases:
        unknown = [name for name in args.cases if name not in {**cases, **combined}]
        if unknown:
            parser.exit(2, f"error: no case(s) named {', '.join(unknown)} in {args.input}\n")
        combined = {name: combined[name] for name in args.cases if name in combined}
        needed = [[name] if name in cases else combined[name]["cases"] for name in args.cases]
        cases = {name: cases[name] for names in needed for name in names}

    setup_logging(args.verbose)
    t0 = time.time()
    cores = max(1, args.jobs)
    processes = min(cores, len(cases))
    logger.info(
        f"Running {_plural(len(cases), 'case')} on {_plural(cores, 'core')}; "
        f"results in {os.path.join(args.output_dir, '')}"  # Trailing separator: a directory
    )
    labels = {name: _case_labels(name, settings) for name, settings in cases.items()}
    rings = {name: _case_labels(name, settings) for name, settings in combined.items()}
    width = max(len(label) for own in [*labels.values(), *rings.values()] for label in own)
    # The likely slowest first, so that none starts last and holds up the end
    order = sorted(cases, key=lambda name: -_expected_cost(cases[name]))
    # Warnings are held back and listed at the end, each once: the cases often share them
    handler = _cli_handler()
    messages, error = [], None
    try:
        if processes > 1:
            work = [
                (name, cases[name], args.output_dir, args.input, width, not args.no_plots)
                for name in order
            ]
            # One token per core, shared by the workers (see parallel.set_parallel). Each worker
            # sets up logging; close() and join() let workers exit normally (the context manager
            # alone would terminate them, which can lose their last output)
            tokens = mp.Semaphore(cores)
            with mp.Pool(
                processes, initializer=_start_worker, initargs=(args.verbose, cores, tokens)
            ) as pool:
                for held, failure in pool.imap_unordered(_run_case_in_worker, work):
                    messages += held
                    error = error or failure  # The other cases still run
                pool.close()
                pool.join()
            if error:
                raise error
        else:
            set_parallel(cores)
            handler.held = messages
            for name in order:
                run_case(name, cases[name], args.output_dir, args.input, width, not args.no_plots)
        for name, settings in combined.items():  # From the files the cases have written
            before = len(messages)
            handler.held = messages
            run_combined(name, settings, args.output_dir, args.input, width, not args.no_plots)
            if len(messages) > before:
                labels[name] = rings[name]
        logger.info(f"Done in {time.time() - t0:.1f} s")
    finally:
        handler.held = None
        if messages:
            columns = min(shutil.get_terminal_size((100, 24)).columns - 1, 100)
            logger.warning("\n" + _warning_summary(messages, labels, columns))
