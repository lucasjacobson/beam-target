"""Beam-target source terms, of neutrons or another particle, for Monte Carlo transport codes.

A beam of protons, deuterons, tritons, 3He, or alphas passes through one or more regions,
each filled with a gas or solid material, and makes neutrons in reactions with the target
isotopes: the built-in two-body reactions D(d,n)3He, T(d,n)4He, T(p,n)3He and 7Li(p,n)7Be
(DROSG-2000 data, see nuclear.REACTIONS), or any reaction in an evaluated nuclear data
library (ENDF/B, FENDL, TENDL; see endf.py). For each region the user gives the material and
its state, a length, a wall radius, and the beam divergence. The calculation:

1. Slows the beam down along its path using ICRU 49 or SRIM stopping powers.
2. Grows the beam radius with its divergence and removes the fraction of the beam that
   strikes the target wall (beam scraping), and the fraction lost to nuclear reactions.
3. Evaluates the cross sections at each position: for the two-body reactions, the
   center-of-mass differential cross section from tabulated Legendre data and the lab
   energy and angle of the neutron from each center-of-mass angle (relativistic two-body
   kinematics); for evaluated data, each channel's neutron spectrum, converted to the lab.
4. Tallies neutrons onto the output (position, lab angle, energy) mesh.

A case makes the source of one emitted particle: neutrons by default, or photons or light ions
(nuclear.PARTICLES), which come from evaluated data only. Attributes and methods named for
neutrons (such as BeamTarget.neutrons) hold the case's particle, whichever it is; the outputs
name it.

The result can be written as an HDF5 file, as an MCNP SDEF source card, as text files, and
as plots. The caller chooses every output path.

Cases are normally described in a TOML input file and run from the command line (see
cli.py); the BeamTarget class can also be used directly from Python.

Naming conventions used throughout:

- A mesh is divided into bins. ``*_grid`` arrays hold values on bin boundaries (length
  n + 1); ``*_mids`` arrays hold one value per bin, at or averaged over the bin (length n).
- An ``_out`` suffix marks the coarser output mesh; no suffix is the fine internal mesh the
  calculation runs on. Each output bin is a whole number of internal bins (a "ratio").
- ``*_per_region`` arrays have one entry per gas region. The region inputs (pressure,
  temperature, length, divergence, position_bins, position_substeps) are also per region.
- Units (see units.py): energies (beam and neutron) in eV, current in A, pressure in Pa,
  temperature in K, divergence in rad, power in W, lengths in cm. The nuclear-data and
  kinematics modules (endf.py, nuclear.py) work in MeV, converted at the calls.
- ``rxn`` is a reaction key (see nuclear.REACTIONS), such as "DD" for D(d,n)3He.

This module holds BeamTarget with its inputs, meshes, and the beam (slowing, scraping, current,
and power). BeamTarget's other methods come from its parent classes, one per module:

- reaction_data.ReactionData: which reactions and data to use, and what the data leave out
- spectra.Spectra: the particles made by each reaction, by position, angle, and energy
- results.Results: the summary, source.h5, and the text files
- sdef.SdefCard: the MCNP SDEF card
- plots.Plots: the plots

The materials and regions are in material.py, the stopping-power tables in slowing.py and
stopping.py, and the code version in version.py.
"""

import datetime
import logging
import os
import time

import numpy as np

from . import stopping
from .config import resolve_nuclear_data
from .isotopes import nuclide_name
from .material import Material, Region, get_molecule_density
from .nuclear import (
    BEAMS,
    PARTICLES,
    atom_name,
    atomic_mass,
    beam_key,
    two_body_energy_range,
)
from .openmc_source import gaussian_radial_density
from .plots import Plots
from .reaction_data import ReactionData
from .results import Results
from .sdef import SdefCard
from .slowing import SRIM_STOPPING_FILE, STOPPING_POWERS, read_srim_h5, slow_down
from .spectra import Spectra
from .straggling import EnergyDistribution, Occupancy
from .units import DEFAULT_UNITS, KEV, KILOWATT, MEV, MILLIAMPERE, quantity_of, unit_name
from .version import CODE_DIR

logger = logging.getLogger(__name__)
DEFAULT_DATA_DIR = os.path.join(CODE_DIR, "data")
# A Gaussian beam with no wall or maximum radius to cut it off is cut off this many standard
# deviations beyond its wobbling radius, where 1.5e-8 of it (with no wobble) is left out
GAUSSIAN_EDGE_SIGMAS = 6.0
# Standard deviations at which the part of a wobbled beam within a wall is calculated, when
# scattering widens the beam
SIGMA_NODES = 33
# Position-mesh check (see check_position_mesh): warn if two-body lines move more than
# MESH_LINE_SHIFT energy bins per internal step (median over their neutrons), or if the
# yield's midpoint-rule error is more than MESH_YIELD_ERROR
MESH_LINE_SHIFT = 0.5
MESH_YIELD_ERROR = 1e-3
MESH_MARGIN = 1.2  # The position_substeps suggested: this much more than the estimate

# Error message when a case produces no neutrons
NO_NEUTRONS = (
    "no neutrons are produced. Check that the target holds an isotope the beam makes neutrons "
    "with (see nuclear.REACTIONS), that the beam energy is above the reaction's threshold or the "
    "start of its cross-section data, and that the beam is not scraped away entirely."
)
# The same for another particle
NO_PARTICLES = (
    "no {plural} are produced. They come only from evaluated libraries (nuclear_data; the "
    "built-in DROSG data give neutrons only): check that one has an evaluation of this beam on "
    "an isotope of the target that gives {plural}, that the beam energy is above the reaction's "
    "threshold, and that the beam is not scraped away entirely."
)

# Physical constants (exact SI values)
NA = 6.02214076e23  # Avogadro constant [1/mol]
ee = 1.602176634e-19  # Elementary charge [C]


def _is_multiple(a, b, rtol=1e-9):
    """Return True if a / b is an integer, allowing for floating-point round-off."""
    ratio = a / b
    return abs(ratio - round(ratio)) <= rtol * max(1.0, abs(ratio))


# Warning when a case with isotope production makes nuclides but none of its particle
ISOTOPES_ONLY = (
    "isotopes only: no {plural} are produced, so there is no {particle} source: no source.sdef, "
    "OpenMC reader, profiles, or spectra are written. If {plural} are expected, check the target, "
    "the beam energy, and nuclear_data."
)


class BeamTarget(ReactionData, Spectra, Results, SdefCard, Plots):
    """Neutron source term for a light-ion beam in gas or solid target regions.

    The whole calculation runs when the object is created; afterwards use write_hdf5(),
    write_mcnp_sdef(), write_text_files() and make_plots() to write the results. Summary
    values are logged at DEBUG level to the "beamtarget" logger (silent unless
    logging is configured).

    The beam passes through a list of regions (see Region), in order; the last one ends at
    the backstop. Each region holds a Material: a gas, given by pressure and temperature or
    by density, or a solid, whose density is part of the material. Neutrons come from the
    beam's reactions with the target isotopes, taken from the nuclear_data libraries in
    order: for each isotope, the first library with data for this beam on it is used (see
    select_reactions). The built-in DROSG-2000 two-body reactions (nuclear.REACTIONS, such
    as D(d,n)3He and T(d,n)4He for a deuteron beam) are one library; directories of
    evaluated files (ENDF/B, FENDL, TENDL; see endf.py) are the others. Isotopes with no data
    only slow the beam. dt_gas makes a D/T gas.

    Give either the beam current or the total neutron yield (yield_total), and the other is
    calculated: the yield is proportional to the current. Give None for the current to
    calculate it.

    Leave exactly one value to be calculated: the beam energy at the backstop
    (beam_energy_backstop None), or one region's length, gas pressure, or gas density (None
    there), which is then solved to give beam_energy_backstop (see solve_region).

    Args:
        name: Case name, used in output file names and titles.
        regions: The Regions the beam passes through, in order (one Region for a single one).
        beam_energy_entry: Beam energy where the beam enters the first region [eV] (its
            kinetic energy, not per nucleon or per charge), which must be within the data of
            each reaction used (DROSG Legendre tables, or the top energy of an evaluation).
        beam_energy_distribution: For a beam that enters with a distribution of energies, its
            (energies [eV], relative intensities per unit energy): linear between the energies
            and zero outside, so a uniform one is ([low, high], [1, 1]). beam_energy_entry is then
            its highest energy, or None.
        beam_current: Beam current [A]; None to calculate it from yield_total.
        beam_radius_entry: Radius of a uniform beam where it enters the first region [cm];
            None for a Gaussian beam (beam_sigma).
        angle_bin_width: Width of the emission-angle bins of the output mesh [deg]. Must
            divide 180; 180 gives an isotropic source. (There is no internal angle mesh: each
            reaction is binned straight onto the output mesh.)
        energy_bin_width: Width of the neutron energy bins of the output mesh [eV].
        data_dir: Directory holding the data files (see data/README.md). Defaults to the
            data directory next to this file.
        stopping_power: Stopping-power set, one of STOPPING_POWERS: "icru49" (default) or
            "srim". See read_stopping_power.
        beam_energy_backstop: Beam energy wanted at the backstop, the end of the last region
            [eV]; give it to calculate a region's pressure, density, or length. None (default)
            calculates the beam energy.
        yield_total: Total neutron yield wanted [n/s]; give it, with beam_current None, to
            calculate the current. None (default) calculates the yield from the current.
        beam: Beam particle, named as in nuclear.BEAM_NAMES: "proton" or "1H", "deuteron" or
            "2H" (default), "triton" or "3H", "helion" or "3He", "alpha" or "4He".
        nuclear_data: Nuclear-data libraries, searched in order: "drosg" (DROSG) for the
            built-in two-body reactions, names of libraries defined in the user's
            configuration file, or directories of evaluated files (see config.py). None
            (default) uses the configuration's [defaults] nuclear_data, or ["drosg"].
        units: The units of the results (summary, files, and plots), as {quantity: unit} for
            any of the quantities of units.DEFAULT_UNITS (beam_energy, neutron_energy,
            current, power, pressure, temperature, divergence, length (along the beam), radius,
            density) and units of
            units.UNITS; the others are DEFAULT_UNITS. The inputs are always in the code's
            units (eV, A, Pa, K, rad, cm, g/cm3). The MCNP SDEF is in MCNP's units (cm, MeV)
            whatever these are.
        beam_sigma: Standard deviation [cm] of a round Gaussian beam, in each direction across
            it, instead of a uniform one (beam_radius_entry None). It grows by the divergence, and the
            walls cut it off: the part beyond the narrowest wall met so far is scraped (see
            calculate_scraping).
        beam_wobble_radius: For a Gaussian beam: the radius [cm] of the circle its center is
            wobbled around (the time average is used); None or 0 for none.
        beam_max_radius: For a Gaussian beam: its own outer radius [cm], within which all of
            the current lies (the profile is renormalized there, not scraped); None for none.
        particle: The emitted particle the source is made of, one of nuclear.PARTICLES:
            "neutron" (default), "photon", "proton", "deuteron", "triton", "helion", or
            "alpha". All but neutrons need evaluated data (nuclear_data). yield_total and
            energy_bin_width are then this particle's.
        energy_straggling: Whether the beam's energy spreads as it slows down (see
            straggling.py). True by default. False gives every beam particle at a depth the same
            energy.
        scattering: Whether multiple scattering spreads the beam's direction and widens it (see
            straggling.py). True by default. With either of the two, the beam's directions also
            spread by its divergence; with neither, every beam particle moves along the axis.
        isotopes: Whether to calculate the rate at which each nuclide is made in the target
            (see calculate_isotopes). False by default.
        irradiation_time: With isotopes, how long the beam is on [s], at a constant current, to
            calculate the activity of the target when it ends (see calculate_activity).
            Default: None, no activity.
        cooling_times: Times after the irradiation [s] to calculate the activity at too.
        isotope_cross_sections: With isotopes, cross sections to use in place of the evaluation's,
            such as measured ones: {target isotope: {nuclide made: file}}, for example
            {"100Mo": {"99mTc": "mo100.txt"}} (see isotopes.read_cross_section). For a ground
            state, {"file": "y89.txt", "includes_isomers": True} in place of the file says that its
            cross sections include the isomers that decay to it, so that it replaces them too.
    """

    def __init__(
        self,
        name,
        regions,
        beam_energy_entry,
        beam_current,
        beam_radius_entry,
        angle_bin_width,
        energy_bin_width,
        data_dir=None,
        stopping_power="icru49",
        beam_energy_backstop=None,
        yield_total=None,
        beam="deuteron",
        nuclear_data=None,
        units=None,
        beam_sigma=None,
        beam_wobble_radius=None,
        beam_max_radius=None,
        particle="neutron",
        energy_straggling=True,
        scattering=True,
        isotopes=False,
        irradiation_time=None,
        cooling_times=(),
        isotope_cross_sections=None,
        beam_energy_distribution=None,
    ):
        t0 = time.time()

        # Input parameters
        self.name = str(name)
        self.units = dict(DEFAULT_UNITS)
        self.units_given = set()  # The quantities whose units were chosen
        for quantity, unit in (units or {}).items():
            kind = {
                "beam_energy": "energy",
                "neutron_energy": "energy",
                "radius": "length",
                "divergence": "angle",
            }.get(quantity, quantity)
            try:
                ok = quantity in DEFAULT_UNITS and quantity_of(unit) == kind
            except KeyError:
                ok = False
            if not ok:
                raise ValueError(f"{self.name}: unknown units {quantity} = {unit!r}")
            self.units[quantity] = unit_name(unit)
            self.units_given.add(quantity)
        # The energies the beam enters with: None if there is only one, beam_energy_entry
        self.beam_energy_distribution = None
        if beam_energy_distribution is not None:
            try:
                self.beam_energy_distribution = EnergyDistribution(*beam_energy_distribution)
            except ValueError as e:
                raise ValueError(f"{self.name}: beam_energy_distribution: {e}") from None
            top = self.beam_energy_distribution.top
            if beam_energy_entry is not None and not np.isclose(beam_energy_entry, top, rtol=1e-9):
                raise ValueError(
                    f"{self.name}: beam_energy_entry must be the highest energy of "
                    f"beam_energy_distribution ({top / KEV:g} keV)"
                )
            beam_energy_entry = top
        self.beam_energy_entry = float(beam_energy_entry)  # The highest
        self.beam_energy_mean = self.beam_energy_entry
        if self.beam_energy_distribution is not None:
            self.beam_energy_mean = float(self.beam_energy_distribution.mean)
        self.beam_current = None if beam_current is None else float(beam_current)
        self.requested_yield_total = None if yield_total is None else float(yield_total)
        self.beam_current_calculated = self.beam_current is None
        self.beam_radius_entry = None if beam_radius_entry is None else float(beam_radius_entry)
        self.beam_sigma = None if beam_sigma is None else float(beam_sigma)
        self.beam_profile = "uniform" if self.beam_sigma is None else "gaussian"
        self.beam_wobble_radius = None if beam_wobble_radius is None else float(beam_wobble_radius)
        self.beam_max_radius = None if beam_max_radius is None else float(beam_max_radius)
        self.angle_bin_width = float(angle_bin_width)
        self.energy_bin_width = float(energy_bin_width)
        self.data_dir = DEFAULT_DATA_DIR if data_dir is None else str(data_dir)
        self.stopping_power = str(stopping_power)
        try:
            self.beam = beam_key(beam)  # The BEAMS key, such as "d"
        except ValueError as e:
            raise ValueError(f"{self.name}: {e}") from None
        if particle not in PARTICLES:
            names = ", ".join(f'"{n}"' for n in PARTICLES)
            raise ValueError(f"{self.name}: particle must be one of {names}, got {particle!r}")
        self.particle = PARTICLES[particle]
        for key, value in (("energy_straggling", energy_straggling), ("scattering", scattering)):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{self.name}: {key} must be true or false, got {value!r}")
        self.energy_straggling = bool(energy_straggling)
        self.scattering = bool(scattering)
        if not isinstance(isotopes, (bool, np.bool_)):
            raise ValueError(f"{self.name}: isotopes must be true or false, got {isotopes!r}")
        self.isotopes = bool(isotopes)
        self.irradiation_time = None if irradiation_time is None else float(irradiation_time)
        self.cooling_times = sorted({float(t) for t in cooling_times})
        self.isotope_cross_sections = self._read_isotope_cross_sections(isotope_cross_sections)
        # The entries as given (names or directories) and what each resolves to
        try:
            self.nuclear_data_given, self.nuclear_data = resolve_nuclear_data(nuclear_data)
        except ValueError as e:
            raise ValueError(f"{self.name}: {e}") from None
        self.beam_energy_backstop = (
            None if beam_energy_backstop is None else float(beam_energy_backstop)
        )

        # Regions, as one array (or list) per property, in beam order (None is NaN)
        self.regions = [regions] if isinstance(regions, Region) else list(regions)
        if not self.regions or not all(isinstance(r, Region) for r in self.regions):
            raise ValueError(f"{self.name}: regions must be a list of Region")
        self.num_regions = len(self.regions)

        def column(key):
            return np.array(
                [np.nan if getattr(r, key) is None else getattr(r, key) for r in self.regions],
                dtype=float,
            )

        self.region_names = [r.name for r in self.regions]
        self.materials = [r.material for r in self.regions]
        self.length = column("length")
        self.pressure = column("pressure")
        self.temperature = column("temperature")
        self.density = column("density")
        self.wall_radius = column("wall_radius")
        self.divergence = column("divergence")
        # Bin counts are converted to int after check_input confirms they are whole numbers
        self.position_bins = column("position_bins")
        self.position_substeps = column("position_substeps")
        self.solid = np.array([getattr(m, "phase", None) == "solid" for m in self.materials])
        # A gas region with a temperature is given by pressure; without one, by density
        self.by_pressure = ~self.solid & ~np.isnan(self.temperature)

        # The value to calculate: (quantity, region index), or ("beam_energy_backstop", None)
        self.unknowns = []
        for r in range(self.num_regions):
            if not self.solid[r]:
                if self.by_pressure[r] and np.isnan(self.pressure[r]):
                    self.unknowns.append(("pressure", r))
                elif np.all(np.isnan([self.temperature[r], self.pressure[r], self.density[r]])):
                    self.unknowns.append(("density", r))
            if np.isnan(self.length[r]):
                self.unknowns.append(("length", r))
        if self.beam_energy_backstop is None:
            self.unknowns.append(("beam_energy_backstop", None))
        self.calculated, self.calculated_region = (
            self.unknowns[0] if len(self.unknowns) == 1 else (None, None)
        )

        self.check_input()
        self.position_bins = self.position_bins.astype(int)
        self.position_substeps = self.position_substeps.astype(int)
        self.position_bins_internal = self.position_bins * self.position_substeps
        self.select_reactions()

        self.read_stopping_power()
        self.read_cross_sections()
        self.check_channels()
        if self.calculated != "beam_energy_backstop":
            self.solve_region()

        self.setup_meshes()
        self.setup_regions()

        self.calculate_beam_energy()
        self.check_placeholders()
        self.calculate_straggling()
        self.calculate_scraping()
        self.calculate_attenuation()
        self.calculate_reactions()
        if self.beam_current_calculated:
            self.solve_current()
        self.calculate_beam_current()
        self.calculate_beam_power()
        self.bin_neutrons()
        self.calculate_isotopes()
        self.calculate_activity()
        self.check_yield()
        self.check_position_mesh()

        # Recorded once, so every output of this case has the same creation time
        self.created = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        logger.debug(f"{self.name}: calculation took {time.time() - t0:.1f} s")

    def check_input(self):
        """Raise ValueError if any input parameter is inconsistent or out of range."""

        def require(condition, message):
            if not condition:
                raise ValueError(f"{self.name}: {message}")

        require(
            all(isinstance(m, Material) for m in self.materials),
            "every region needs a Material",
        )
        require(self.beam_energy_entry > 0, "beam_energy_entry must be positive")
        require(len(self.nuclear_data) > 0, "nuclear_data must list at least one library")
        for r, material in enumerate(self.materials):
            where = self.region_label(r)
            given = {
                key: not np.isnan(getattr(self, key)[r])
                for key in ("pressure", "temperature", "density")
            }
            if self.solid[r]:
                require(
                    not any(given.values()),
                    f"{where} is a solid, so it takes no pressure, temperature, or density "
                    "(give None)",
                )
            elif given["temperature"]:
                require(
                    not given["density"],
                    f"{where}: give pressure and temperature, or density, not both",
                )
            else:
                require(
                    not given["pressure"],
                    f"{where}: a pressure needs a temperature (or give density instead)",
                )

        def describe(unknown):
            quantity, r = unknown
            return quantity if r is None else f"the {quantity} of {self.region_label(r)}"

        require(
            len(self.unknowns) > 0,
            "nothing is left to calculate: leave out beam_energy_backstop, or one region's "
            "length, pressure (keeping its temperature) or density",
        )
        require(
            len(self.unknowns) == 1,
            "only one value can be calculated, but these are missing: "
            + "; ".join(describe(u) for u in self.unknowns),
        )
        if self.beam_energy_backstop is not None:
            require(
                0 < self.beam_energy_backstop < self.beam_energy_entry,
                f"beam_energy_backstop must be above 0 and below the beam energy at entry "
                f"({self.beam_energy_entry / KEV:g} keV)",
            )
        require(
            (self.beam_current is None) != (self.requested_yield_total is None),
            "give exactly one of beam_current and yield_total; the other is calculated",
        )
        if self.irradiation_time is None:
            require(not self.cooling_times, "cooling_times needs irradiation_time")
        else:
            require(self.isotopes, "irradiation_time needs isotopes = true")
            require(0 < self.irradiation_time < np.inf, "irradiation_time must be positive")
            require(
                all(0 <= t < np.inf for t in self.cooling_times),
                "cooling_times must not be negative",
            )
        require(
            self.isotopes or not self.isotope_cross_sections,
            "isotope_cross_sections needs isotopes = true",
        )
        present = {za for m in self.materials for za, f in m.isotope_fractions.items() if f > 0}
        beam = BEAMS[self.beam]
        for za, products in self.isotope_cross_sections.items():
            target = atom_name(*za)
            require(za in present, f"isotope_cross_sections: there is no {target} in the target")
            for nuclide, (path, E, *_) in products.items():
                require(
                    nuclide[0] <= za[0] + beam.Z and nuclide[1] <= za[1] + beam.A,
                    f"isotope_cross_sections: {beam.description}s cannot make "
                    f"{nuclide_name(*nuclide)} from {target}",
                )
                require(
                    E[-1] >= self.beam_energy_entry / MEV * (1 - 1e-9),
                    f"isotope_cross_sections: {path} ends at {E[-1]:g} MeV, below the beam energy "
                    f"at entry ({self.beam_energy_entry / MEV:g} MeV)",
                )
        if self.beam_current is not None:
            require(self.beam_current > 0, "beam_current must be positive")
        if self.requested_yield_total is not None:
            require(self.requested_yield_total > 0, "yield_total must be positive")
        for key, values in [
            ("pressures", self.pressure),
            ("densities", self.density),
            ("lengths", self.length),
        ]:
            known = values[~np.isnan(values)]
            require(np.all(known > 0), f"{key} must be positive")
        temperatures = self.temperature[~np.isnan(self.temperature)]
        require(np.all(temperatures > 0), "temperatures must be above 0 K")
        require(
            (self.beam_radius_entry is None) != (self.beam_sigma is None),
            "give one of beam_radius_entry (a uniform beam) and beam_sigma (a Gaussian beam)",
        )
        walls = self.wall_radius[~np.isnan(self.wall_radius)]
        require(np.all(walls > 0), "wall radii must be positive")
        require(np.all(self.divergence >= 0), "divergences must not be negative")
        if self.beam_profile == "uniform":
            require(
                self.beam_wobble_radius is None and self.beam_max_radius is None,
                "beam_wobble_radius and beam_max_radius are for a Gaussian beam (beam_sigma)",
            )
            require(self.beam_radius_entry > 0, "beam_radius_entry must be positive")
            require(
                np.isnan(self.wall_radius[0]) or self.wall_radius[0] >= self.beam_radius_entry,
                "the first region's wall_radius must not be smaller than beam_radius_entry (the "
                "beam radius at entry)",
            )
        else:
            require(self.beam_sigma > 0, "beam_sigma must be positive")
            require(
                self.beam_wobble_radius is None or self.beam_wobble_radius >= 0,
                "beam_wobble_radius must not be negative",
            )
            require(
                self.beam_max_radius is None or self.beam_max_radius > 0,
                "beam_max_radius must be positive",
            )
        for attr in ["position_bins", "position_substeps"]:
            counts = getattr(self, attr)
            require(np.all(counts == np.round(counts)), f"{attr} must be whole numbers")
            require(np.all(counts > 0), f"{attr} must be positive")
        require(self.angle_bin_width > 0, "angle_bin_width must be positive")
        require(self.energy_bin_width > 0, "energy_bin_width must be positive")
        require(
            self.stopping_power in STOPPING_POWERS,
            f"stopping_power must be one of {', '.join(STOPPING_POWERS)}, "
            f"got {self.stopping_power!r}",
        )
        require(_is_multiple(180, self.angle_bin_width), "angle_bin_width must divide 180")

    @property
    def beam_power_entry(self):
        """Beam power entering the first region [W]: (mean) beam energy / charge times current
        (eV x A = W)."""
        return self.beam_energy_mean / BEAMS[self.beam].charge * self.beam_current

    def region_label(self, r):
        """Return "region <n>" for region index r, with its name or material in brackets."""
        name = self.region_names[r] or getattr(self.materials[r], "name", "")
        return f"region {r + 1}" + (f" ({name})" if name else "")

    def solve_region(self):
        """Calculate the one missing region value (self.calculated in region
        self.calculated_region: its pressure, density, or length) that gives
        beam_energy_backstop at the backstop.

        The beam is slowed down through the regions before that one once, then through the
        rest on their internal meshes, exactly as the full calculation does, for trial values.
        The backstop energy falls steadily as the value grows, so it is bracketed by doubling
        and then found by bisection, to a relative precision of 1e-12. The result replaces the
        NaN in self.pressure, self.density or self.length.

        Raises ValueError if the backstop energy cannot be reached: if the beam is already at
        or below it without the region at all, or if it is below the bottom of the
        stopping-power table (where the beam is treated as stopped).
        """
        target = self.beam_energy_backstop
        k = self.calculated_region
        rest = range(k, self.num_regions)
        atom_density = self._atom_densities(self.pressure, self.density)  # NaN at k
        entry = self.beam_energy_entry
        E_in = self._slow_down_regions(entry, range(k), atom_density, self.length)[-1]

        def backstop_energy(value):
            trial = {
                "pressure": self.pressure.copy(),
                "density": self.density.copy(),
                "length": self.length.copy(),
            }
            trial[self.calculated][k] = value
            atoms = self._atom_densities(trial["pressure"], trial["density"])
            return self._slow_down_regions(E_in, rest, atoms, trial["length"])[-1]

        E_without = backstop_energy(0.0)
        if not E_without > target:
            raise ValueError(
                f"{self.name}: even without {self.region_label(k)}, the beam reaches the "
                f"backstop with {E_without / KEV:g} keV, not above beam_energy_backstop "
                f"({target / KEV:g} keV)"
            )

        # Bracket the value (Pa, g/cm3, or cm), then bisect
        lo, hi = 0.0, 1.0
        while backstop_energy(hi) > target:
            lo, hi = hi, 2 * hi
        while hi - lo > 1e-12 * hi:
            mid = (lo + hi) / 2
            if backstop_energy(mid) > target:
                lo = mid
            else:
                hi = mid
        value = (lo + hi) / 2
        if abs(backstop_energy(value) - target) > 1e-6 * target:
            raise ValueError(
                f"{self.name}: cannot reach beam_energy_backstop = {target / KEV:g} keV: below "
                f"about {self.stopping_per_region[k][0][0] / KEV:g} keV the beam is treated as "
                "stopped"
            )

        getattr(self, self.calculated)[k] = value
        units = {"pressure": "Pa", "density": "g/cm3", "length": "cm"}[self.calculated]
        logger.debug(
            f"{self.name}: {self.region_label(k)} {self.calculated} = {value:.6g} {units} for "
            f"a beam energy of {target / KEV:g} keV at the backstop"
        )

    def setup_regions(self):
        """Set the target properties of each region and spread them over the position mesh.

        Every region is filled with a Material (self.materials) and described by its total
        atom density [1/cm^3], the fractions of its atoms that are each reaction's target
        isotope, and the stopping power per atom averaged over its composition (see
        read_stopping_power), so the energy loss per unit length is the atom density times
        that stopping.

        Sets self.atom_density_per_region, self.target_density_per_region and
        self.target_density_mids (reaction -> density of its target atoms [1/cm^3], per region
        and per internal bin) and self.divergence_mids.
        """
        self.atom_density_per_region = self._atom_densities(self.pressure, self.density)
        self.target_density_per_region = {
            rxn: self.atom_density_per_region * self._target_fractions(reaction)
            for rxn, reaction in self.reactions.items()
        }
        self.target_density_mids = {
            rxn: np.repeat(density, self.position_bins_internal)
            for rxn, density in self.target_density_per_region.items()
        }
        self.divergence_mids = np.repeat(self.divergence, self.position_bins_internal)
        # The variance of the beam's direction [rad^2], in each plane, from its divergence: that
        # of the edge of a uniform beam (a disc of directions), or 1 sigma of a Gaussian one
        self.direction_variance_mids = self.divergence_mids**2
        if self.beam_profile == "uniform":
            self.direction_variance_mids /= 4

    def _target_fractions(self, reaction):
        """Return the fraction of each region's atoms that are the reaction's target isotope."""
        return np.array([m.isotope_fractions.get(reaction.target, 0.0) for m in self.materials])

    def _atom_densities(self, pressure, density):
        """Return the atom density [1/cm^3] of each region for the given gas pressures [Pa]
        and densities [g/cm^3]: from the ideal gas law (with self.temperature) for a gas given
        by pressure, and from the mass density for a gas given by density or a solid."""
        densities = np.zeros(self.num_regions)
        for r, material in enumerate(self.materials):
            if self.by_pressure[r]:
                molecules = get_molecule_density(pressure[r], self.temperature[r])
                densities[r] = molecules * material.atoms_per_unit
            else:
                rho = material.density if self.solid[r] else density[r]
                densities[r] = rho * NA / material.mean_mass
        return densities

    def _slow_down_regions(self, E0, regions, atom_density, length):
        """Return the beam energy [eV] at each internal grid point through the given regions
        (indices into the region arrays), starting at E0 [eV], for the given atom density
        [1/cm^3] and length [cm] of each of them. See slow_down."""
        grid = [np.array([E0])]
        for r in regions:
            n = self.position_bins_internal[r]
            E_table, eps_table = self.stopping_per_region[r]
            region_grid = slow_down(
                grid[-1][-1],
                E_table,
                eps_table,
                np.full(n, atom_density[r]),
                np.full(n, length[r] / n),
            )
            grid.append(region_grid[1:])
        return np.concatenate(grid)

    def setup_meshes(self):
        """Build the internal and output position meshes and the output angle mesh."""

        # Angle mesh [deg], cosines, and the solid angle of each bin [sr]
        self.num_angle_bins_out = int(round(180 / self.angle_bin_width))
        self.angle_grid_out = np.linspace(0, 180, self.num_angle_bins_out + 1)
        self.angle_mids_out = (self.angle_grid_out[:-1] + self.angle_grid_out[1:]) / 2
        self.cosine_grid_out = np.cos(self.angle_grid_out * np.pi / 180)
        self.cosine_mids_out = np.cos(self.angle_mids_out * np.pi / 180)
        self.solid_angles_out = (self.cosine_grid_out[:-1] - self.cosine_grid_out[1:]) * 2 * np.pi

        # Position mesh [cm]. Each region is divided into equal bins.
        self.position_bins_internal_total = np.sum(self.position_bins_internal)
        self.position_bins_total = np.sum(self.position_bins)
        self.x_ratio_per_region = np.array(
            np.round(self.position_bins_internal / self.position_bins), dtype=int
        )
        self.dx_per_region = self.length / self.position_bins_internal
        self.dx_per_region_out = self.length / self.position_bins
        self.dx = np.repeat(self.dx_per_region, self.position_bins_internal)
        self.dx_out = np.repeat(self.dx_per_region_out, self.position_bins)
        self.x_grid = np.append(0, np.cumsum(self.dx))
        self.x_grid_out = np.append(0, np.cumsum(self.dx_out))
        self.x_mids = (self.x_grid[:-1] + self.x_grid[1:]) / 2
        self.x_mids_out = (self.x_grid_out[:-1] + self.x_grid_out[1:]) / 2

        # Number of internal bins in each output bin, and the internal grid index of each
        # output grid point
        self.x_ratio_out = np.repeat(self.x_ratio_per_region, self.position_bins)
        self.out_grid_inds = np.append(0, np.cumsum(self.x_ratio_out))

    def read_stopping_power(self):
        """Read the stopping power of the beam particle in each region's material, per atom.

        Stores self.stopping_per_region, an (E, eps) pair for each region: beam energy [eV]
        and electronic + nuclear stopping per atom [eV cm^2], averaged over the material's
        atoms (Bragg additivity), so the energy loss per unit length is eps times the atom
        density. Each isotope uses its element's table, except D, T, and 3He, which have
        their own (see Material.stopping_fractions).

        - "icru49" (default): ICRU Report 49, for every element and beam particle (see
          stopping.py): NIST PSTAR and ASTAR electronic stopping for the 25 elements they
          cover, ICRU 49's parameterizations and Bethe's formula for the others, and the ZBL
          universal nuclear stopping with each isotope's mass. The same for gas and solid
          targets. The tables start at 1 keV for a proton or an alpha (at the same velocity
          for the others: 2 keV for a deuteron); below that the beam is treated as stopped.
        - "srim": SRIM-2012.01 stopping for the beam particle in each element
          (SRIM_STOPPING_FILE), in the material's phase (gas or solid). SRIM's results may
          not be used commercially without a license from SRIM.org (data/SRIM_LEGAL.txt).

        Raises ValueError if a material contains an atom with no stopping data.
        """
        cache = {}
        self.stopping_per_region = []
        if self.stopping_power == "icru49":
            data = stopping.load(self.data_dir)
            E = stopping.energy_grid(data, self.beam)  # [keV]
            electronic = {}  # By element
            for material in self.materials:
                if id(material) not in cache:
                    eps = np.zeros(len(E))
                    for (Z, A), fraction in material.isotope_fractions.items():
                        if Z not in electronic:
                            electronic[Z] = stopping.electronic(data, Z, self.beam, E)
                        nuclear = stopping.nuclear(self.beam, Z, atomic_mass(Z, A), E)
                        eps += fraction * (electronic[Z] + nuclear)
                    cache[id(material)] = (E * KEV, eps * KEV)  # Tables in keV
                self.stopping_per_region.append(cache[id(material)])
            return

        path = os.path.join(self.data_dir, SRIM_STOPPING_FILE)
        E, _, srim = read_srim_h5(path, particle=self.beam)
        for material in self.materials:
            if id(material) not in cache:
                eps = np.zeros(len(E))
                for atom, fraction in material.stopping_fractions().items():
                    if atom not in srim[material.phase]:
                        raise ValueError(
                            f"{self.name}: material {material.name}: no stopping data for "
                            f"{atom!r} (elements H-U, and the isotopes D, T and 3He)"
                        )
                    elec, nuc = srim[material.phase][atom]
                    eps += fraction * (elec + nuc)
                cache[id(material)] = (E * KEV, eps * KEV)  # Tables in keV
            self.stopping_per_region.append(cache[id(material)])

    def calculate_beam_energy(self):
        """Slow the beam down through the regions.

        Sets self.beam_energy_grid, the beam energy at each internal grid point [eV], and its
        midpoint and output-mesh versions (see slow_down). With a distribution of energies, that
        is of the particles with the highest.
        """
        self.beam_energy_grid = self._slow_down_regions(
            self.beam_energy_entry,
            range(self.num_regions),
            self.atom_density_per_region,
            self.length,
        )
        self.beam_energy_mids = (self.beam_energy_grid[:-1] + self.beam_energy_grid[1:]) / 2
        self.beam_energy_grid_out = np.array(self.beam_energy_grid[self.out_grid_inds])

        logger.debug(
            f"{self.name}: beam energy at the end of the target = "
            f"{self.beam_energy_grid[-1] / KEV:.3f} keV"
        )

    def calculate_straggling(self):
        """Spread the beam's energy and direction (see straggling.py), if either is on, and
        follow a beam with a distribution of energies.

        Sets self.occupancy (a straggling.Occupancy, or None), self.mean_energy_grid (the mean
        energy of the beam particles at each internal grid point [eV], those that have stopped
        included; beam_energy_grid for one energy without energy straggling) and, with either, the standard
        deviations of the energy [eV] and projected direction [rad] of the particles still
        moving in each output position bin (NaN where there are none), and their mean energy.
        """
        self.occupancy = None
        self.mean_energy_grid = self.beam_energy_grid
        entry = self.beam_energy_distribution
        if entry is None and not (self.energy_straggling or self.scattering):
            return
        if self.beam_energy_entry <= max(E[0] for E, _ in self.stopping_per_region):
            # Stopped as it enters, below the stopping-power table: nothing to spread
            self.mean_energy_grid = self.beam_energy_grid * (
                self.beam_energy_mean / self.beam_energy_entry
            )
            self.beam_energy_sigma_out, self.beam_angle_sigma_out, self.beam_energy_mean_out = (
                np.full((3, self.position_bins_total), np.nan)
            )
            return
        occupancy = self.occupancy = Occupancy(
            self.beam,
            self.materials,
            self.atom_density_per_region,
            self.stopping_per_region,
            self.position_bins_internal,
            self.dx,
            self.beam_energy_grid,
            self.energy_straggling,
            self.scattering,
            entry,
            # Fine enough for the lines of two-body reactions to join up, and for cross sections
            min(
                max(self.energy_bin_width, self.beam_energy_entry / 1000),
                self.beam_energy_entry / 200,
            ),
        )
        # Energy lost in each step: the path in each energy cell times the stopping power
        k, m, path = occupancy.step, occupancy.cell, occupancy.path
        region = np.repeat(np.arange(self.num_regions), self.position_bins_internal)
        stopping_power = np.array(
            [
                np.interp(occupancy.energy, *self.stopping_per_region[r])
                * self.atom_density_per_region[r]
                for r in range(self.num_regions)
            ]
        )
        lost = np.bincount(k, path * stopping_power[region[k], m], minlength=len(self.dx))
        if entry is not None:
            lost += occupancy.left_over
        total = np.sum(lost)
        entered = self.beam_energy_mean
        if self.beam_energy_grid[-1] == 0 or total > entered:
            lost *= entered / total  # All of it, with what the table leaves out
        self.mean_energy_grid = np.maximum(entered - np.concatenate(([0.0], np.cumsum(lost))), 0.0)
        # All stopped: what is left is rounding
        self.mean_energy_grid[self.mean_energy_grid < 1e-9 * self.beam_energy_entry] = 0.0
        if entry is None and not self.energy_straggling:
            self.mean_energy_grid = self.beam_energy_grid  # Exactly

        rows = self._output_position_index()[k]
        energy = occupancy.energy[m]
        angle = occupancy.of_entries(occupancy.angle_variance)
        if self.energy_straggling or self.scattering:
            angle = angle + self.direction_variance_mids[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            moving, mean, square, tilt = (
                np.bincount(rows, path * f, minlength=self.position_bins_total)
                for f in (np.ones(len(k)), energy, energy**2, angle)
            )
            self.beam_energy_sigma_out = np.sqrt(
                np.maximum(square / moving - (mean / moving) ** 2, 0)
            )
            self.beam_angle_sigma_out = np.sqrt(tilt / moving)
            self.beam_energy_mean_out = mean / moving

    def calculate_scraping(self, use_atan=False):
        """Grow the beam radius with divergence and work out how much is scraped.

        The walls cut a Gaussian beam (beam_sigma) off, as described in _gaussian_scraping. For
        a uniform beam:

        The beam profile is assumed flat and to expand self-similarly: a particle at a
        fraction f of the beam radius r stays at f r. It is scraped off where f r exceeds the
        wall radius, so the fraction of the beam still left at a point is m^2, where m is the
        smallest wall radius / r met so far along the path (at most 1). With one wall radius
        and a growing beam this is (wall radius / r)^2, the usual flat-beam result; walls
        that narrow and widen again (each region has its own) are handled the same way. A flat
        profile scrapes more than one peaked on the axis (such as a Gaussian), but less than a
        hollow one, with more of its current near the edge. Divergence is used as
        dr/dx = divergence [rad] (small-angle approximation) unless use_atan is True.

        Scattering spreads the beam sideways too, with a variance v in each
        direction (see straggling.py). A uniform beam is taken to stay uniform, with the radius
        that gives the mean square distance from the axis: r^2 grows by 4 v. A Gaussian beam stays
        Gaussian, and its sigma^2 grows by v.

        Sets the beam edge radius (m r: the edge of the part left) [cm] and scrape fraction
        on the internal and output meshes.
        """
        # Wall radius at each grid point: that of the bin ending there, so that the beam
        # scraped off by a narrower wall is scraped (and its power deposited) inside the
        # region with that wall, starting one bin in. A region without a wall (NaN) has an
        # infinite one: nothing is scraped there.
        walls = np.where(np.isnan(self.wall_radius), np.inf, self.wall_radius)
        wall_mids = np.repeat(walls, self.position_bins_internal)
        self.wall_grid = np.append(wall_mids[0], wall_mids)
        divergence_mids = np.arctan(self.divergence_mids) if use_atan else self.divergence_mids
        growth = np.append(0, np.cumsum(divergence_mids * self.dx))  # By the divergence [cm]
        if self.beam_profile == "gaussian":
            self._gaussian_scraping(wall_mids, growth)
        else:
            free_radius = self.beam_radius_entry + growth  # Without the walls [cm]
            if self.occupancy is not None:
                free_radius = np.sqrt(free_radius**2 + 4 * self.occupancy.sideways_variance)
            kept = np.minimum.accumulate(np.minimum(1.0, self.wall_grid / free_radius))
            self.scrape_grid = 1 - kept**2
            self.radius_grid = free_radius * kept
            # The fraction left at the middle of each step (for check_position_mesh)
            free_mid = (free_radius[:-1] + free_radius[1:]) / 2
            m_mid = np.minimum(kept[:-1], np.minimum(1.0, self.wall_grid[1:] / free_mid))
            self.kept_step_mids = m_mid**2
        self.scrape_mids = (self.scrape_grid[:-1] + self.scrape_grid[1:]) / 2

        if self.beam_profile == "gaussian":  # Each step's edge: its cut-off, at its end
            rsq_mids = self.radius_grid[1:] ** 2
        else:
            rsq_mids = (self.radius_grid[:-1] ** 2 + self.radius_grid[1:] ** 2) / 2
        self.radius_mids = np.sqrt(rsq_mids)  # RMS radius in each bin

        # Output mesh: grid values are sampled, midpoint values are averaged
        def condense(vals):
            return np.add.reduceat(vals, self.out_grid_inds[:-1]) / self.x_ratio_out

        self.radius_grid_out = np.array(self.radius_grid[self.out_grid_inds])
        self.scrape_grid_out = np.array(self.scrape_grid[self.out_grid_inds])
        self.radius_mids_out = np.sqrt(condense(rsq_mids))
        self.scrape_mids_out = condense(self.scrape_mids)
        if self.beam_profile == "gaussian":  # The standard deviation over each output bin
            square = self.sigma_grid**2
            self.sigma_grid_out = self.sigma_grid[self.out_grid_inds]
            self.sigma_mids_out = np.sqrt(condense((square[:-1] + square[1:]) / 2))
            if np.ptp(self.sigma_grid) == 0:
                self.sigma_mids_out[:] = self.beam_sigma  # Exactly

    def beam_radial_cdf(self, r, sigma=None):
        """The fraction of a Gaussian beam (standard deviation sigma, by default beam_sigma,
        wobbled around beam_wobble_radius) within radius r of the axis, before any cut:
        1 - exp(-r^2 / (2 sigma^2)) with no wobble, otherwise its radial density
        (gaussian_radial_density) integrated numerically. Accepts np.inf."""
        wobble = self.beam_wobble_radius or 0.0
        sigma = self.beam_sigma if sigma is None else sigma
        r = np.asarray(r, dtype=float)
        if wobble == 0:
            return -np.expm1(-(r**2) / (2 * sigma**2))
        grid = np.linspace(0.0, wobble + 12 * sigma, 100001)  # 100000 steps: within 1e-8
        f = gaussian_radial_density(grid, sigma, wobble)
        cdf = np.concatenate(([0.0], np.cumsum((f[:-1] + f[1:]) / 2 * np.diff(grid))))
        return np.interp(r, grid, cdf / cdf[-1], right=1.0)

    def _beam_within(self, cut, sigma):
        """beam_radial_cdf at each radius of cut, for a beam with each standard deviation of
        sigma (arrays of one length; few different radii). With a wobble, it is interpolated
        between SIGMA_NODES standard deviations."""
        out = np.empty(len(cut))
        for radius in np.unique(cut):
            here = cut == radius
            own = sigma[here]
            if not self.beam_wobble_radius:
                out[here] = -np.expm1(-(radius**2) / (2 * own**2))
                continue
            nodes = np.unique(np.linspace(own.min(), own.max(), SIGMA_NODES))
            out[here] = np.interp(own, nodes, [self.beam_radial_cdf(radius, s) for s in nodes])
        return out

    def _gaussian_scraping(self, wall_mids, growth):
        """Scraping of a Gaussian beam (beam_sigma, wobbled around beam_wobble_radius): the
        walls cut it off. All of the beam current lies within its own maximum radius c
        (beam_max_radius, if given: the profile is renormalized there). The fraction left within
        a wall of radius a is F(min(a, c)) / F(c) (F: beam_radial_cdf), and the beam keeps the
        smallest so far. The part left is the profile cut off at min(a, c). The beam enters
        whole (the entry point has no wall), so the part beyond the first wall is scraped in the
        first step, with its power deposited on that wall. The beam edge radius (radius_grid),
        where the neutrons are made, is that cut-off radius from the entry point on (with the
        first wall there, not as the beam enters), or GAUSSIAN_EDGE_SIGMAS standard deviations
        beyond the wobbling radius where nothing cuts the beam. The divergence (growth [cm], at
        each grid point) adds to the standard deviation (sigma_grid) and scattering adds to its
        square; the circle of the wobble stays as it is. The beam's own maximum radius, and the
        edge a wall has cut, grow with it: past an aperture, in a wider wall, the beam spreads
        again."""
        wobble = self.beam_wobble_radius or 0.0
        sigma = self.beam_sigma + growth
        if self.occupancy is not None:
            sigma = np.sqrt(sigma**2 + self.occupancy.sideways_variance)
        self.sigma_grid = sigma
        top = np.inf if self.beam_max_radius is None else self.beam_max_radius
        whole = self.beam_radial_cdf(top)
        center = wobble if top > wobble else 0.0
        top = center + (top - center) * sigma / self.beam_sigma
        wall = np.append(np.inf, wall_mids)  # The beam enters whole

        def left(wall, sigma, top):
            """The fraction of the beam within the wall: all of it if that is beyond its own
            maximum radius."""
            return np.where(wall >= top, 1.0, np.minimum(self._beam_within(wall, sigma) / whole, 1))

        kept = np.minimum.accumulate(left(wall, sigma, top))
        self.scrape_grid = 1 - kept
        cut = wall.copy()  # The edge the walls have cut so far
        for i in np.flatnonzero(np.isfinite(cut[:-1])):
            cut[i + 1] = min(wall[i + 1], cut[i] * sigma[i + 1] / sigma[i])
        edge = np.minimum(np.minimum(cut, top), wobble + GAUSSIAN_EDGE_SIGMAS * sigma)[1:]
        self.radius_grid = np.append(edge[0], edge)
        # At the middle of each step
        self.kept_step_mids = np.minimum(
            kept[:-1], left(wall_mids, (sigma[:-1] + sigma[1:]) / 2, (top[:-1] + top[1:]) / 2)
        )

    def calculate_attenuation(self):
        """Work out how much of the beam is lost to nuclear reactions on the way.

        Each beam particle that has a nuclear reaction is removed from the beam. The removal
        rate per unit length is the sum over the target isotopes with evaluated data (an
        EndfReaction) of their atom density times their non-elastic cross section at the
        beam energy (the DROSG data have no non-elastic cross sections; for a D/T gas the
        loss is negligible). Sets self.survival_grid (fraction of the beam not removed, at
        each internal grid point; 1 without evaluated data) and its midpoint and output-mesh
        versions, and self.beam_fraction_mids: the fraction of the beam still present
        (neither scraped nor removed), averaged over each internal bin.
        """
        removal = np.zeros(self.position_bins_internal_total)  # [1/cm]
        E = (self.beam_energy_mids if self.occupancy is None else self.occupancy.energy) / MEV
        for rxn, reaction in self.reactions.items():
            if self._is_endf(rxn):
                sigma = reaction.production.nonelastic_cross_section(E) * 1e-24
                if self.occupancy is not None:
                    sigma = self.occupancy.per_step(sigma, len(self.dx))
                    if self.beam_energy_distribution is None:
                        sigma = sigma / self.dx
                    else:  # Of the particles still moving: many may have stopped
                        moving = self.occupancy.per_step(np.ones(len(E)), len(self.dx))
                        sigma = np.divide(
                            sigma, moving, out=np.zeros(len(moving)), where=moving > 0
                        )
                removal += self.target_density_mids[rxn] * sigma
        self.survival_grid = np.exp(-np.concatenate(([0.0], np.cumsum(removal * self.dx))))
        self.survival_mids = (self.survival_grid[:-1] + self.survival_grid[1:]) / 2
        self.survival_grid_out = np.array(self.survival_grid[self.out_grid_inds])
        kept = (1 - self.scrape_grid) * self.survival_grid
        self.beam_fraction_mids = (kept[:-1] + kept[1:]) / 2

    def solve_current(self):
        """Calculate the beam current [A] that gives the requested total neutron yield.

        The yield is proportional to the current, so the current is the requested yield
        divided by the yield per A. The yield per A is summed from the cross sections the
        same way bin_neutrons sums the yield, so the final yield matches the request to
        rounding error. Raises ValueError if the case produces no neutrons.
        """
        particles_per_A = 1 / (ee * BEAMS[self.beam].charge)  # [1/s]
        yield_per_A = 0.0
        for rxn in self.reactions:
            yield_per_A += np.sum(
                self.spectra[rxn]["sigma_mids"]
                * self.target_density_mids[rxn]
                * 1e-24
                * self.dx
                * particles_per_A
                * self.beam_fraction_mids
            )
        if yield_per_A == 0:
            raise ValueError(f"{self.name}: {self._no_particles()}")
        self.beam_current = self.requested_yield_total / yield_per_A
        logger.debug(
            f"{self.name}: beam current = {self.beam_current / MILLIAMPERE:.6g} mA for a total "
            f"{self.particle.name} yield of "
            f"{self.requested_yield_total:.4e} {self.rate_unit}"
        )

    def calculate_beam_current(self):
        """Set the beam particle rate [1/s] and the beam current [A] after scraping and the
        loss to nuclear reactions, on the internal and output meshes."""
        self.particle_rate = self.beam_current / (ee * BEAMS[self.beam].charge)
        self.current_grid = self.beam_current * (1 - self.scrape_grid) * self.survival_grid
        self.current_mids = (self.current_grid[:-1] + self.current_grid[1:]) / 2
        self.current_grid_out = np.array(self.current_grid[self.out_grid_inds])
        self.current_mids_out = (
            np.add.reduceat(self.current_mids, self.out_grid_inds[:-1]) / self.x_ratio_out
        )

    def calculate_beam_power(self):
        """Work out where the beam power goes: into the target material, onto the wall, or to the backstop.

        Beam power is beam energy times particle rate: beam energy / charge times current
        (eV x A = W), as beam_power_entry. Along each bin, the beam
        still in it deposits the energy it loses in the target material (current x energy loss), and the
        beam scraped off hits the wall carrying its energy there (energy x current lost). Both
        use the bin averages of the other quantity, which makes the three parts add up to the
        entry power exactly. The power reaching the backstop is the remaining current times
        the final beam energy.

        Beam particles removed by nuclear reactions (see calculate_attenuation) deposit their
        energy in the target material too (self.nuclear_power, part of the deposited power).
        The current lost over a bin, w_i s_i - w_i+1 s_i+1 (w the unscraped and s the surviving
        fraction), is split exactly into the part scraped, (w_i - w_i+1) s_i, and the part
        removed, w_i+1 (s_i - s_i+1).

        Sets self.deposited_power_mids and self.wall_power_mids [W] per bin on the internal and
        output meshes (output bins are sums), and the totals self.deposited_power,
        self.wall_power, self.nuclear_power and self.backstop_power [W].
        """
        charge = BEAMS[self.beam].charge
        energy = self.mean_energy_grid
        beam_energy_mids = (energy[:-1] + energy[1:]) / 2
        w, s = 1 - self.scrape_grid, self.survival_grid
        scraped = self.beam_current * (w[:-1] - w[1:]) * s[:-1]
        removed = self.beam_current * w[1:] * (s[:-1] - s[1:])
        nuclear_power_mids = beam_energy_mids * removed / charge
        self.nuclear_power = np.sum(nuclear_power_mids)
        self.deposited_power_mids = (
            self.current_mids * -np.diff(energy) / charge + nuclear_power_mids
        )
        self.wall_power_mids = beam_energy_mids * scraped / charge
        self.deposited_power_mids_out = np.add.reduceat(
            self.deposited_power_mids, self.out_grid_inds[:-1]
        )
        self.wall_power_mids_out = np.add.reduceat(self.wall_power_mids, self.out_grid_inds[:-1])
        self.deposited_power = np.sum(self.deposited_power_mids)
        self.wall_power = np.sum(self.wall_power_mids)
        self.backstop_power = energy[-1] * self.current_grid[-1] / charge
        kW = KILOWATT
        logger.debug(
            f"{self.name}: beam power {self.beam_power_entry / kW:.4g} kW: "
            f"{self.deposited_power / kW:.4g} kW deposited, {self.wall_power / kW:.4g} kW onto "
            f"the wall, {self.backstop_power / kW:.4g} kW to the backstop"
        )

    def check_position_mesh(self):
        """Warn if the internal position mesh (position_substeps steps per position bin) is
        too coarse.

        The beam energy is taken at the middle of each internal step, which can cause two
        errors:

        - Stripes in energy: at one beam energy a two-body reaction gives a line (each
          emission angle has one neutron energy), so each step adds a sharp line. If the
          lines of neighboring steps are more than MESH_LINE_SHIFT energy bins apart, the
          spectrum shows them separately instead of a smooth band, most clearly in the first
          and last angle bins. For each region and two-body line, the shift per step is the
          larger change in the line's lowest or highest neutron energy across the step, and
          a warning is given if its median over the line's neutrons is more than
          MESH_LINE_SHIFT energy bins. (Measured against much finer meshes, a median of half a
          bin leaves stripes of a few percent in the first and last angle bins; 3 bins,
          about 15%; 7 bins, about 40%.)
        - Yield: each step's neutrons are its length times the cross section at its middle
          times the average beam left over it, which is inexact if either changes much across
          the step (such as where the beam edge reaches the wall and scraping starts). The
          error is estimated against Simpson's rule on each step, with the cross section and
          the beam left at the step's ends and middle (where the beam left is worked out from
          the beam radius there); a warning is given if the region's error is more than
          MESH_YIELD_ERROR of the reaction's yield in the whole case. (Checked against much
          finer meshes, the estimate is within about a factor of 1.5 of the actual error.)

        Each warning names the position_substeps that would avoid it, from how the errors
        scale (shifts with the step length, yield errors with its square), with a margin of
        MESH_MARGIN. Appends to self.warnings.
        """
        E_grid = self.beam_energy_grid
        width = self.energy_bin_width / MEV
        start = np.concatenate(([0], np.cumsum(self.position_bins_internal)))
        # The beam left at each grid point and at each step's middle (see calculate_scraping)
        left_grid = (1 - self.scrape_grid) * self.survival_grid
        left_mid = self.kept_step_mids * self.survival_mids
        # Each reaction's yield over the whole case (per beam particle), which the yield errors
        # are compared with
        case_total = {
            rxn: np.sum(
                self.target_density_mids[rxn]
                * self.dx
                * self.beam_fraction_mids
                * self._production_at(rxn, self.beam_energy_mids)[0]
            )
            for rxn in self.reactions
        }
        for r in range(self.num_regions):
            steps = slice(start[r], start[r + 1])
            grid = slice(start[r], start[r + 1] + 1)
            substeps = self.position_substeps[r]
            needed = substeps
            details = []
            for rxn, reaction in self.reactions.items():
                weight = (
                    self.target_density_mids[rxn][steps]
                    * self.dx[steps]
                    * self.beam_fraction_mids[steps]
                )
                if not np.any(weight > 0):
                    continue
                at_mids, lines = self._production_at(rxn, self.beam_energy_mids[steps])
                at_grid, _ = self._production_at(rxn, E_grid[grid])
                total = np.sum(weight * at_mids)
                if total <= 0:
                    continue
                problems = []

                # Yield: the sum used against Simpson's rule
                n_dx = self.target_density_mids[rxn][steps] * self.dx[steps]
                f_grid = at_grid * left_grid[grid]
                simpson = np.sum(
                    n_dx * (f_grid[:-1] + 4 * at_mids * left_mid[steps] + f_grid[1:]) / 6
                )
                error = abs(total - simpson) / case_total[rxn]
                if error > MESH_YIELD_ERROR:
                    factor = np.sqrt(error / MESH_YIELD_ERROR)
                    needed = max(needed, int(np.ceil(MESH_MARGIN * substeps * factor)))
                    problems.append(f"the case's yield off by about {error:.1%}")

                # Stripes: how far each line moves across a step (median over its neutrons)
                worst = 0.0
                if self.beam_energy_distribution is not None:
                    lines = []  # The energies are divided finely enough: see calculate_straggling
                for masses, sigma in lines:
                    produced = weight * sigma
                    if np.sum(produced) <= 0:
                        continue
                    low, high = two_body_energy_range(E_grid[grid] / MEV, *masses)
                    with np.errstate(invalid="ignore"):
                        shift = np.fmax(np.abs(np.diff(low)), np.abs(np.diff(high)))
                    shift = np.where(np.isfinite(shift), shift, 0.0)
                    order = np.argsort(shift)
                    share = np.cumsum(produced[order]) / np.sum(produced)
                    worst = max(
                        worst, shift[order[min(np.searchsorted(share, 0.5), len(order) - 1)]]
                    )
                if worst > MESH_LINE_SHIFT * width:
                    factor = worst / (MESH_LINE_SHIFT * width)
                    needed = max(needed, int(np.ceil(MESH_MARGIN * substeps * factor)))
                    problems.append(
                        f"{self.particle.name} lines move {worst / width:.2g} energy bins per step, so the "
                        "energy spectrum can show stripes"
                    )
                if problems:
                    details.append(f"{reaction.label}: " + ", ".join(problems))
            if details:
                message = (
                    f"{self.region_label(r)}: the position mesh is too coarse "
                    f"(position_substeps = {substeps}); use {needed} or more. " + "; ".join(details)
                )
                self.warnings.append(message)
                logger.warning(f"{self.name}: warning: {message}")

    def bin_neutrons(self):
        """Scale each reaction's neutrons per beam particle (see calculate_reactions) by the
        beam particle rate.

        Sets, for each reaction, self.neutrons[rxn] [n/s] with shape
        (position_bins_total, num_angle_bins_out, num_energy_bins[rxn]), its energy mesh
        self.neutron_energy_grid[rxn] [eV], the yield self.yields[rxn] [n/s] and the fraction
        of neutrons lost to scraping self.neutron_scrape_fractions[rxn]. The totals over the
        reactions are self.yield_total and self.neutron_scrape_fraction.
        """
        self.num_energy_bins = {}
        self.neutron_energy_grid = {}
        self.neutron_energy_mids = {}
        self.neutrons = {}
        self.yields = {}
        self.neutron_scrape_fractions = {}

        for rxn in self.reactions:
            spectra = self.spectra[rxn]
            grid = spectra["energy_grid"]
            self.neutron_energy_grid[rxn] = grid
            self.neutron_energy_mids[rxn] = (grid[:-1] + grid[1:]) / 2
            self.num_energy_bins[rxn] = len(grid) - 1
            self.neutrons[rxn] = spectra["per_particle"] * self.particle_rate
            self.yields[rxn] = np.sum(self.neutrons[rxn])
            # Fraction lost to scraping: the yields with and without it
            unscraped = np.sum(
                spectra["sigma_mids"] * self.target_density_mids[rxn] * 1e-24 * self.dx
                * self.survival_mids
            ) * self.particle_rate  # fmt: skip
            self.neutron_scrape_fractions[rxn] = (
                1 - self.yields[rxn] / unscraped if unscraped > 0 else 0.0
            )
            logger.debug(
                f"{self.name}: {rxn} {self.particle.name} yield = {self.yields[rxn]:.4e} "
                f"{self.rate_unit}"
            )

        self.yield_total = sum(self.yields.values())
        if self.yield_total == 0:  # An error, unless isotopes are made (see check_yield)
            self.neutron_scrape_fraction = 0.0
            return
        self.neutron_scrape_fraction = (
            sum(self.yields[rxn] * self.neutron_scrape_fractions[rxn] for rxn in self.reactions)
            / self.yield_total
        )
        logger.debug(
            f"{self.name}: total {self.particle.name} yield = {self.yield_total:.4e} "
            f"{self.rate_unit}, "
            f"{self.neutron_scrape_fraction * 100:.3f} % lost to beam scraping"
        )

    def check_yield(self):
        """Stop a case that produces none of its particle, unless it makes isotopes (see
        calculate_isotopes): then warn that it has no particle source."""
        if self.yield_total > 0:
            return
        if not self.isotope_rates:
            raise ValueError(f"{self.name}: {self._no_particles()}")
        message = ISOTOPES_ONLY.format(particle=self.particle.name, plural=self.particle.plural)
        self.warnings.append(message)
        logger.warning(f"{self.name}: warning: {message}")

    def _no_particles(self):
        """The error message when a case produces none of its particle."""
        if self.particle.name == "neutron":
            return NO_NEUTRONS
        return NO_PARTICLES.format(plural=self.particle.plural)

    def unique_materials(self):
        """Return the materials used, each once, in order of first use."""
        unique = []
        for material in self.materials:
            if all(material is not m for m in unique):
                unique.append(material)
        return unique
