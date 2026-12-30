# beam-target

[![tests](https://github.com/lucasjacobson/beam-target/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/lucasjacobson/beam-target/actions/workflows/tests.yml)

Fast, deterministic neutron source terms for light ion beams in gas and solid targets, for MCNP and OpenMC.
The photons and light ions the same reactions emit can be calculated too.

An accelerator-driven neutron generator makes neutrons as a light-ion beam slows down in a gas
or solid target, so each neutron's starting position, direction, and energy are all
correlated. This package calculates that source term deterministically, in seconds to minutes,
with no statistical noise, and writes it as an MCNP SDEF card, OpenMC sources, and an HDF5
file. It handles any light-ion beam on any target that nuclear data cover. Its development
is funded by SHINE Technologies.

## What it calculates

- **Beams:** protons, deuterons, tritons, ³He, and alphas.
- **Targets:** one or more regions in a row, each a gas (any mixture of molecules, by pressure
  and temperature or by density) or a solid (any atoms, by density): for example, a D/T gas
  cell with pumping stages, a titanium deuteride film, or a lithium or beryllium block.
- **The beam:** slowing down with ICRU 49 (or SRIM) stopping powers, spreading with its
  divergence, scraping on each region's wall, and losses to nuclear reactions, with the power
  it deposits along the way.
- **Neutrons:** from the built-in DROSG-2000 reactions D(d,n)³He, T(d,n)⁴He, T(p,n)³He, and
  ⁷Li(p,n)⁷Be, or from any ENDF-6 evaluation (ENDF/B, FENDL, TENDL, etc.), including
  multi-body breakup, converted to the lab frame with relativistic kinematics, on a (position,
  angle, energy) mesh. Two-body lines (the DROSG reactions and the discrete levels of an
  evaluation) are split exactly at the bin edges, so they need no internal angle mesh.
- **Photons and light ions:** `particle = "photon"` (or `"proton"`, `"deuteron"`, `"triton"`,
  `"helion"`, or `"alpha"`) in a case gives the source of that particle instead, from evaluated
  data. A list, such as `particle = ["neutron", "photon"]`, gives a source of each from one case.
  Photon lines are Doppler shifted, and broadened by the recoil of the nucleus
  where the data identify it.
- **Straggling and scattering** (on by default): `energy_straggling` spreads the beam's energy as it
  slows down, and `scattering` (multiple scattering) spreads its direction and widens it. Each can be
  turned off with `false`. With both off, all beam particles at a depth have the same energy and move
  along the axis.
- **Isotope production** (optional, `isotopes = true`): the rate at which the beam makes each
  nuclide in the target, along the beam and in total. Isomers such as ⁹⁹ᵐTc are included where the
  evaluation tells them from the ground state, with a warning where it does not. With
  `irradiation_time = "6 h"`, and `cooling_times = ["1 h", "7 d"]` for times after it, also the
  activity of the target, with the feeding of each nuclide by the decay of others.
  Measured or recommended cross sections can take the place of an evaluation's:
  `isotope_cross_sections = { 100Mo = { 99mTc = "mo100.txt" } }` gives, for a target isotope and
  a nuclide made from it, a text file with the beam energy [MeV] and the cross section [mb] in its
  first two columns. If they include an isomer that decays to the nuclide, as is usual for ⁸⁹Zr, give
  `89Zr = { file = "y89.txt", includes_isomers = true }`, so that the evaluation's isomer is not counted
  too; a warning says where this is unclear. The libraries can be far off for medical isotopes, so check the
  [comparison with measurements](src/beamtarget/data/README.md#other-medical-isotopes) first.
- **Solving for a setting:** give the beam energy wanted at the backstop, and the code finds
  a region's length, pressure, or density; give the neutron yield wanted, and it finds the
  beam current.

## Installation

Python 3.11 or later. From a clone of this repository:

    pip install -e .

This installs the package, its dependencies (numpy, h5py, matplotlib, and numba), and the
`beam-target` command. The first case that uses evaluated data compiles a few routines with
numba, which takes a few seconds once; the compiled code is cached for later runs. The nuclear data it needs are included, except evaluated
libraries, which are optional (see [Nuclear data](#nuclear-data)). Writing OpenMC sources
also needs the `openmc` Python package (0.16 or later). For development,
`pip install -e ".[dev]"` adds pytest (with pytest-xdist) and ruff.

## Quick start

    beam-target examples/simple.toml

runs the case in `examples/simple.toml` and writes its results to `output/DT90/`. The same
works as `python -m beamtarget`. Options: `-c NAME` runs one case, `-o DIR` sets the
output directory, `-j N` sets the number of CPU cores to use (default: all; cases run in
parallel and share them, and a long case takes over the cores of those that finish), `--list`
lists the cases, `--no-plots` skips the plots (about 2 s per case), and `-v` shows more
detail.

Each case's energy-angle surfaces are written as a web page, `surface.html` next to its
`source.h5`: open it in your browser to turn them around with the mouse. It is a WebGL view lit
from a direction you choose, with a choice of colormaps, optional shadows, and the value under
the pointer. It works without an internet connection.

    python -m beamtarget.view output/DT90/source.h5

writes the page again and opens it; give reaction keys (or `all`) to show only those, and
`--energy LOW HIGH` to show only those neutron energies, in the case's unit for them.

From Python:

```python
from beamtarget import load_input, run_case

for name, settings in load_input("examples/simple.toml").items():
    source = run_case(name, settings, output_dir="output")
    print(name, source.yield_total, "n/s")
```

A script runs one thread per case unless told otherwise: `beamtarget.set_parallel(8)` lets
each case use up to 8 threads for its evaluated continua (results are the same either way).

`BeamTarget` can also be built directly from `Material` and `Region` objects; see its
docstring. It takes and holds its values in eV (beam and neutron energies), A, Pa, K, rad, W,
and cm (`beamtarget.units` has the factors), and reports its results in the units of its
`units` argument.

## Input files

Cases are described in TOML input files, and the examples are the reference for every
setting. Values with units are written with them, such as `beam_energy_entry = "280 keV"` or
`pressure = "5 torr"`:

| Quantity | Units |
|---|---|
| Energies (beam energies, `energy_bin_width`) | eV, keV, MeV, GeV |
| Beam current | A, mA, uA, nA |
| Pressure | Pa, kPa, torr (or Torr), mtorr (or mTorr), mbar, bar, atm, psi |
| Temperature | K, degC (or C), degF (or F) |
| Angles (`divergence`, `angle_bin_width`) | rad, mrad, urad, deg |
| Lengths, radii, and positions (`entry_position`, `backstop_position`, one unit per entry) | m, cm, mm, um, nm, in (or inch), ft |
| Density | g/cm3, kg/m3, g/L |

The beam can also enter with a distribution of energies: `beam_energy_entry = { min = "0 MeV",
max = "18 MeV" }` is uniform between the two, and `{ file = "energies.txt" }` takes any other from a
file, with an energy [MeV] and a relative intensity per unit energy on each line (linear between
them). `beam_energy_backstop` is then that of the highest energy.

The beam can point in any direction: `beam_direction` is `"-x"`, `"+x"`, and so on, or a vector such as
`[0.8, 0.6, 0]`.

A `[combined.<name>]` table adds cases together into one source, spread evenly over a ring (or a
cylinder) that emits equally in all directions, for example for the neutrons from protons lost
around the inside of a cyclotron, on aluminum and on iron:

```toml
[combined.cyclotron]
cases        = ["loss_Al", "loss_Fe"]  # each with its own current
center       = ["0 cm", "0 cm", "112 cm"]
axis         = "+z"
inner_radius = "56 cm"
outer_radius = "57 cm"
height       = "2.4 cm"
```

A plain number is an error for all quantities in the table above. Unit names are case-sensitive, and `µ` may be
written for `u`. Only `yield_total` (in n/s) and counts (`position_bins`, `position_substeps`,
and material compositions) are plain numbers. A case's results (summary, text files,
`source.h5`, and plots) are in the units it uses, the first one where it uses several for one
kind of value (beam energies, neutron energies, lengths along the beam, radii, and so on); the
beam power is in kW and emission angles in degrees. The MCNP SDEF card is always in cm and
MeV.

- [`examples/simple.toml`](examples/simple.toml): one case, using every setting that can be
  given together, each explained.
- [`examples/generic.toml`](examples/generic.toml): one case per feature (gas mixtures,
  solid targets, other beams, calculated settings, placement in the MCNP geometry, etc.),
  sharing settings through a `[defaults]` table and named `[materials.<name>]` and
  `[regions.<name>]` tables.

## Outputs

Each case (and each combined source, without what depends on the angle or the beam) writes `source.h5` (the full source), `source.sdef` (an MCNP SDEF card),
`source_correlated.sdef` (a longer one that keeps how the angles and energies change along the
beam; `mcnp_correlated = false` leaves it out),
`summary.toml`, text profiles, plots, and `surface.html` to its own directory. `get_openmc_sources` turns
`source.h5` into OpenMC sources that keep the full correlation between position, angle, and
energy, which an SDEF card cannot; each case also gets a copy of it, `openmc_source.py`, for
OpenMC models to use without beam-target installed. [`docs/outputs.md`](docs/outputs.md)
describes every file.

## Nuclear data

The cross sections of the built-in reactions (DROSG-2000), stopping powers (ICRU 49
and SRIM), atomic masses (AME2020), and natural isotopic compositions (NIST) are included in
[`src/beamtarget/data/`](src/beamtarget/data/). For other reactions, point
the code at evaluated libraries you download (ENDF/B, FENDL, TENDL, etc.); a per-user
configuration file names them once for every input file. The
[data README](src/beamtarget/data/README.md) gives the source of every data file,
how evaluated libraries are set up and used, how the results compare with MCNP and with
measurements, and how to choose between libraries.

## Validation

The test suite (`python -m pytest -m ""`, about 1200 tests) checks the physics and the outputs,
including:

- **MCNP and OpenMC sampling:** MCNP and OpenMC sample the generated sources, and the sampled
  positions, angles, and energies are checked against the calculation. These tests are
  skipped without MCNP and mcnptools, or without the `openmc` package.
- **Thick-target yields:** with evaluated data, the neutron yields of beams stopping in a
  target agree with MCNP's own calculation from the same data within 1-5%: protons,
  deuterons, and alphas on beryllium, protons and deuterons on aluminum, tantalum, and
  uranium, and protons on thorium (tested in `tests/test_endf.py`, up to 30 MeV; see the
  [data README](src/beamtarget/data/README.md)). This tests the calculation, not the data:
  for deuterons on uranium and protons on thorium, the data lack or may lack fission
  neutrons.
- **Photons and light ions:** the photons, protons, deuterons, tritons, helions, and alphas
  created in thick targets are compared with MCNP 6.3's from the same data. They agree, except
  that MCNP makes 10% more protons in 18 MeV p + ⁹Be than its own data give, and 4% more helions in
  2.4 MeV p + ⁶Li, from its lower stopping power (see the
  [data README](src/beamtarget/data/README.md#photons-and-light-ions)).
- **Photons, against measurements:** with FENDL-3.2c, 4 MeV protons on thick lithium give 10-20%
  more photons than measured. For carbon, the evaluations give about 30% less of the 4.44 MeV line
  than measured at 19.5 MeV, but measured cross sections in this code's slowing-down agree. For
  other light targets the evaluations can be off by several times (see the data README).
- **Straggling:** the energy spread agrees with MCNP 6.3's within 3% for protons in beryllium
  (to a third of their energy) and lithium, and with a random walk of single particles. The
  angles that hold 50% and 90% of the beam agree within 4%, and in lithium the 99% angle within 1%
  (in beryllium at 18 MeV MCNP's is larger, as nuclei scatter protons elastically too). The beam's
  sideways spread agrees within 8% (the radius that holds half of it) and 13% (90%). For 300 keV
  deuterons in D/T gas, given MCNP's stopping power, which is lower than ICRU 49's, the energy spread
  agrees within 3%, the 50% and 90% angles within 2%, and those radii within 10% and 15%, down to
  92 keV. MCNP and OpenMC also sample sources with straggling, as above.
- **Isotope production:** from the ¹⁰⁰Mo(p,2n)⁹⁹ᵐTc cross sections measured by
  [Dellepiane et al.](https://arxiv.org/abs/2610.36949), the ⁹⁹ᵐTc yields they calculated for
  four targets are reproduced within 3%. With an evaluation, the yields are as good as its cross
  sections: TENDL-2025's give 15% less in a thick target at 18 MeV.
- **Activity:** agrees with the exact solutions of single decay chains and with OpenMC's depletion
  solver, to better than 10⁻¹¹ (tested in `tests/test_decay.py`).
- **Reference results:** yields for D/T gas targets are pinned, so that any change in them is
  deliberate.

## Assumptions and limitations

- **Energy straggling and scattering** are on by default (`v0.1.0` had neither). They hardly change
  the yields of solid targets; they smooth their spectra, and spread the directions by a few degrees
  late in the range. In long gas targets scattering also widens the beam (by 0.7 cm, 1 sigma, where
  the neutrons are made in the 140 cm of `DT50`), so more of it is lost to the walls: the yield of
  `DT50` is 4% lower than with both off. The energy spread is Bohr's (reduced at low speeds),
  and the directions have the distribution of multiple Coulomb scattering, with its wide-angle tail.
  A widened uniform beam is taken as uniform, with the same mean square radius; in the examples the
  yields with the wall losses are within about 1% of those from following single particles. The rare
  large energy losses, elastic scattering by nuclear forces, and the lengthening of the path by
  scattering (0.1%) are left out, and the spreads are taken as independent at each energy. If the
  divergence given was measured in the gas, it may include the scattering already:
  `scattering = false` then leaves it out. See
  [`straggling.py`](src/beamtarget/straggling.py).
- **Divergence** grows the beam radius in a straight line, and scattering widens the beam further
  (edge² = the diverged edge² + 4 times the variance of the scattering in each direction). It also
  spreads the directions: it is the angle at the beam's edge, which gives half of it (1 sigma) in
  each plane, added in squares to the scattering's. The directions are not in step with the distance
  from the axis. With `energy_straggling` and `scattering` both off it only grows the
  radius, and the beam particles move along the axis. For a Gaussian beam (`beam_sigma`) the
  divergence is 1 sigma instead, not the edge: how fast its standard deviation grows, and the spread
  of the directions in each plane. The same beam as a uniform one has half its divergence.
- **A distribution of beam energies** gives the sum of beams of single energies: within 0.1% of the
  yield for uniform distributions on thick beryllium, on a foil before it, and in D/T gas with no
  losses to the walls. The losses to the walls and to nuclear reactions are averaged over the
  energies at each depth, though slower particles scatter more: for 0 to 280 keV in a gas target
  that loses 2% of the beam power to the wall, the yield is 0.4% low and the power on the wall 18%
  high. The energies are taken to be the same all across the beam.
- **Isotope production** counts only what the beam makes directly, as a rate [atoms/s] (for a
  radioactive nuclide also its saturation activity, in Bq, if nothing feeds it), with no reactions of
  neutrons or other secondary particles. The activity (`irradiation_time`) is for a constant beam current;
  what is made stays where it is made, the beam uses none of it up, and the target's own
  radioactivity, such as its tritium's, is not included. The products of spontaneous fission are left
  out. The beam's own nuclide and the target's are left out, as most of those are
  scattered. Fission products are not given by the evaluations. With only the built-in data,
  just the neutron-producing reactions count. A warning says where products are missing or do not
  add up, as for p + ⁹Be in ENDF/B and p + ¹⁸O in JENDL-5. It counts what `isotope_cross_sections`
  adds, and names nuclei that are left out though the light particles made with them are listed, such
  as ⁶Li from the alphas of p + ⁹Be. A warning also says where an evaluation is passed
  over because its format is not supported. A case that makes isotopes but none of its
  `particle` runs with a warning and has no particle source, only the isotope rates and the beam
  (see [docs/outputs.md](docs/outputs.md)).
- **Beam profile:** by default (`beam_radius_entry`) the beam is uniform across its radius
  and expands self-similarly, so the scraped fraction is that of a flat profile. This is not
  necessarily conservative: it scrapes more than a centrally peaked beam, but less than a
  hollow one. A round Gaussian beam (`beam_sigma`, its standard deviation across the beam)
  is cut off by the walls, and what is beyond them is scraped; the rest spreads again past an aperture.
  Its center can be wobbled around a circle (`beam_wobble_radius`; the time average is used),
  which stays the same size along the beam, and it can have its own outer radius (`beam_max_radius`), within which all of the
  current lies. Only the neutrons' birth positions and the scraping depend on the profile.
- **Compounds and mixtures** stop the beam as the sum of their atoms (Bragg additivity). SRIM's
  compound corrections (for water vapor, CO₂, air, etc.) are not applied, a few-percent
  effect for such additives; there are none for D/T gas or metal hydrides.
- **Stopping powers** are ICRU Report 49's by default (`stopping_power = "icru49"`): NIST
  PSTAR and ASTAR for the 25 elements they cover, and ICRU 49's model (as in Geant4) for the
  others, within a few percent of the tables; the same for gas and solid targets. SRIM's
  (`"srim"`) give yields 2–3% different (see the
  [data README](src/beamtarget/data/README.md#how-the-two-compare)).
- **Open neutron channels** that are not modeled, such as the competing channels of the
  built-in reactions or reactions on other isotopes in the target, are reported as warnings
  (in the log, the summary, and the HDF5 file); the case still runs. When a built-in reaction
  misses channels that an evaluation in your libraries gives (such as FENDL-3.2c's p + ⁷Li
  above 3.7 MeV), a further warning names it and says to list it before `"drosg"`. A beam
  energy beyond the end of a built-in reaction's data is refused.
- **Photons and light ions** come only from evaluated data. Only prompt
  particles made by the beam's nuclear reactions are included: not decay photons,
  bremsstrahlung, atomic x-rays, or elastically scattered beam particles, nor the photons that
  neutrons make in the target (the transport code's job). Many evaluations give no photons,
  ENDF/B-VIII.1's for alphas and for most light targets among them; a warning says so. TENDL-2025
  has only placeholders near 0 keV for many light targets below about 20 MeV: these are left out,
  and another library in `nuclear_data` is used where it has photons, with a warning.
- **Position mesh:** the beam is followed in `position_substeps` steps (default 10) across
  each position bin, and its energy is taken at the middle of each step. A warning names any
  region where the steps are too long: where the two-body neutron lines of neighboring steps
  are more than half an energy bin apart (the energy spectrum then shows stripes, most in the
  first and last angle bins), or where the yield is off by more than 0.1% (estimated with
  Simpson's rule); it gives the `position_substeps` to use.
- **Evaluated data** come with their own limitations, including fission (often missing from
  the libraries) and neutrons from secondary charged particles; see the
  [data README](src/beamtarget/data/README.md).
- **Target (n,2n) multiplication** and any other transport of the neutrons in the target are
  left to the transport code, which models the target.

## Development

Run the tests with `python -m pytest`: in parallel, and without the slow ones (MCNP and OpenMC
sampling, convergence, and regression), about a minute on 16 cores. `python -m pytest -m slow` runs
those alone (two to three minutes), and `python -m pytest -m ""` runs everything. Tests that need
full nuclear-data libraries find them in your configuration file (see the
[data README](src/beamtarget/data/README.md#evaluated-nuclear-data-libraries-nuclear_data)) and
are skipped without them: every library named there is read, for every particle and for isotope
production (a sample of TENDL), and two look for
the names `endfb81` and `fendl32c` (or the directories in `BEAM_TARGET_ENDFB_DIR` and
`BEAM_TARGET_FENDL_DIR`). One more needs all five TENDL-2025 variants of p + ⁹Be and d + ⁹Be, in
the directory named by `BEAM_TARGET_TENDL_VARIANTS_DIR`. Format and lint
with `ruff format` and `ruff check` (settings in `pyproject.toml`). The naming conventions used in the code are at the top of
[`source.py`](src/beamtarget/source.py).
[`scripts/make_icru49_tables.py`](scripts/make_icru49_tables.py) and
[`scripts/make_srim_tables.py`](scripts/make_srim_tables.py) regenerate the stopping-power
tables, and [`docs/figures/`](docs/figures/) holds the figures in the data README and the
scripts that draw them.

The version comes from the git tags (setuptools-scm): `0.1.0` at the tag `v0.1.0`, and a
development version such as `0.1.1.dev5+g1234abc` between releases. To release, set the
`version` and `date-released` in [`CITATION.cff`](CITATION.cff), describe the changes in
[`CHANGELOG.md`](CHANGELOG.md), commit, and tag the commit `vX.Y.Z`. Output files record the exact git commit when the code runs from a git checkout,
and the package version otherwise.

## Citing

If you use this package in published work, please cite it; [`CITATION.cff`](CITATION.cff)
gives the details (GitHub shows them under "Cite this repository"). Please also cite the
nuclear data you use (see the [data README](src/beamtarget/data/README.md)).

## License

The code and documentation are released under the MIT License (see [`LICENSE`](LICENSE)),
copyright SHINE Technologies, LLC and beam-target contributors. The data files are redistributed
under their own sources' terms; see the [data README](src/beamtarget/data/README.md#licensing).
In particular, the optional SRIM stopping-power tables are SRIM output: free for
non-commercial research, but **commercial use of them, by running beam-target with
`stopping_power = "srim"`, needs a written license from SRIM.org** (see
[`SRIM_LEGAL.txt`](src/beamtarget/data/SRIM_LEGAL.txt)); the default, `"icru49"`, uses no SRIM
data. Each `surface.html` holds a copy of three.js, under its own MIT License (see
[`LICENSE`](src/beamtarget/web/three/LICENSE)). The ICRU 49 stopping uses numbers from Geant4 under its license (see
[`NOTICE_GEANT4.txt`](src/beamtarget/data/NOTICE_GEANT4.txt)): this product includes software
developed by Members of the Geant4 Collaboration (http://cern.ch/geant4).
