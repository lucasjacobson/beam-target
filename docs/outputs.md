# Output files

Each case is written to its own directory, `<output-dir>/<case>/` (`output/<case>/` by
default; set it with `-o`):

| File | Contents | Read it with |
|---|---|---|
| `source.h5` | The full source: neutrons on the (position, angle, energy) mesh for each reaction, the beam along its path, the inputs, the results, and the materials | `h5py`; `get_openmc_sources` for OpenMC |
| `openmc_source.py` | A copy of the OpenMC reader, `get_openmc_sources`, from the same code version as `source.h5`; it needs only numpy, h5py, and openmc | Python, with OpenMC |
| `source.sdef` | An MCNP SDEF source definition, headed by the case summary and notes on using it | MCNP |
| `source_correlated.sdef` | A longer one that keeps how the angles and energies change along the beam (not written with `mcnp_correlated = false`) | MCNP |
| `summary.toml` | The key inputs and results | `tomllib` |
| `axial_profile.txt`, `energy_spectrum.txt`, `angular_distribution.txt` | The source integrated down to one variable | `numpy.loadtxt` |
| `plots/*.png` | Plots of the beam and the source | an image viewer |
| `surface.html` | The energy-angle surface of each reaction (and of all of them), to turn around | a web browser |

A case with `isotopes = true` that makes nuclides but none of its `particle`, such as protons on
¹⁶O below the (p,n) threshold, has no source: only `source.h5` (with a `yield_total` of 0),
`summary.toml`, and `plots/beam.png` are written, with a warning, and the other files are removed
if an earlier run of the case left them.

A case with a list of particles, such as `particle = ["neutron", "photon"]`, has all of these
files for each one, in a folder named after it: `<output-dir>/<case>/neutron/`,
`<output-dir>/<case>/photon/`. When a case is run again with other particles, the files of those
it no longer has are removed.

A [combined source](#combined-sources) has a directory too, with fewer files.

This page describes a neutron source. When the case's `particle` is another one, that particle
takes the neutron's place everywhere, in names too: `photons_<rxn>`, `photon_energy_grid_<rxn>`,
`mean_photon_energy`, `photon_energy.png`, and rates in photons/s, for example.

All the text files are ASCII with Unix (LF) line endings. Values are in the units the case
uses in its input file (see the README; for example, a case that gives `energy_bin_width =
"10 keV"` has its neutron energies in keV), and otherwise in keV (beam energies), MeV (neutron
energies), mA, torr, degC, mrad, cm, and g/cm3; beam powers are in kW. Each file names its
units. Positions are measured along the beam from where it enters the first region; emission
angles are in degrees from the beam direction (0° is forward). The SDEF card is in MCNP's units
(cm and MeV) whatever the case uses. The
calculation itself follows the beam in `position_substeps` steps (default 10) across each
position bin; every file holds the output mesh, set by `position_bins` (per region),
`angle_bin_width`, and `energy_bin_width`.

Each reaction has a key, used in dataset and field names: `DD`, `DT`, `pT`, `tD`, `p7Li_n0`,
and so on for the built-in DROSG reactions, and `<beam><target>_xn` (such as `p9Be_xn`) for
one taken from an evaluated library (`_xg` for photons, and `_xp`, `_xd`, `_xt`, `_xh`, and
`_xa` for protons, deuterons, tritons, ³He, and alphas). Only reactions whose target isotope is in the target
appear.

## `source.h5`

The complete result, from which the other files can all be remade. Its file attributes are:

| Attribute | Meaning |
|---|---|
| `format`, `format_version` | `"beam-target"`, and the layout version, increased whenever the layout changes |
| `name`, `created`, `code_version` | Case name, UTC creation time, and the code version: the git commit (with `-dirty` if there were uncommitted changes) when run from a checkout, otherwise the package version |
| `particle` | The particle emitted: `"neutron"`, `"photon"`, `"proton"`, `"deuteron"`, `"triton"`, `"helion"`, or `"alpha"` (since `format_version` 14; earlier files hold neutrons) |
| `code_url` | Where the code lives (its repository) |
| `input_file` | The input file, when run from one |
| `direction`, `entry_position`, `backstop_position` | Where the source was placed for the case: the beam direction (a name such as `"-z"`, or since `format_version` 20 a unit vector if it is along no axis), and the points where the beam enters and reaches the backstop [cm] |
| `beam_profile` | `"uniform"` (a beam uniform across its edge radius) or `"gaussian"` (a round Gaussian cut off at its edge radius) |
| `beam_sigma`, `beam_wobble_radius`, `beam_sigma_units` | For a Gaussian beam: its standard deviation in each direction across the beam as it enters, and the radius of the circle its center is wobbled around (0 for none), both in `beam_sigma_units` |
| `warnings` | Open neutron channels that were not modeled (or, for another particle, reactions whose data do not give it), evaluations skipped because their format is not supported, and regions whose position mesh is too coarse (empty if none) |

Every dataset has a `units` attribute (the case's units, as in the text files), and those at
the top level a `description` too. Arrays
named `*_grid` hold values at mesh boundaries (one more entry than there are bins); `*_mids`
hold one value per bin.

| Dataset | Contents |
|---|---|
| `x_grid` | Position mesh along the beam |
| `beam_energy_grid`, `radius_grid`, `scrape_grid`, `current_grid` | Beam energy, edge radius, fraction scraped off, and current at each position grid point |
| `beam_energy_mids`, `radius_mids`, `scrape_mids`, `current_mids` | The same per position bin, as used in the SDEF card and `axial_profile.txt` |
| `angle_grid` | Emission-angle mesh [deg] |
| `beam_sigma_mids` | For a Gaussian beam: its standard deviation across it over each position bin, before the walls cut it off (since `format_version` 17). It grows along the beam with the divergence, and with scattering unless that is `false` |
| `beam_energy_mean_mids` | For a beam with a distribution of energies only: the mean energy of the particles still moving in each position bin (since `format_version` 19). `beam_energy_grid` and `beam_energy_mids` are then those of the highest energy, and `inputs` has `beam_energy_mean`, and the distribution in `beam_energy_distribution` and `beam_intensity` |
| `beam_energy_sigma_mids`, `beam_angle_sigma_mids` | Unless `energy_straggling` and `scattering` are both `false` and the beam enters with one energy: the standard deviations of the beam's energy, and of its direction [deg] in each plane (its divergence included), over each position bin. `beam_energy_grid` stays the energy without straggling. (Since `format_version` 18, `inputs` holds the two settings in place of `straggling`) |
| `isotope_rates` | With `isotopes` only: the rate at which each nuclide is made [atoms/s] in each position bin, shape `(nuclides, len(x_grid) - 1)`; attributes `nuclides` (names, such as `99mTc`) and `dimensions` |
| `activities` | With `irradiation_time` only: the activity of each radioactive nuclide [Bq] at each time in each position bin, shape `(nuclides, times, len(x_grid) - 1)`; attributes `nuclides` and `dimensions` (since `format_version` 16) |
| `activity_times` | With `irradiation_time` only: those times, after the end of the irradiation: 0, then the `cooling_times` |
| `neutron_energy_grid_<rxn>` | Neutron energy mesh of each reaction |
| `neutrons_<rxn>` | Neutrons emitted [n/s] in each (position, angle, energy) bin, shape `(len(x_grid) - 1, len(angle_grid) - 1, len(neutron_energy_grid_<rxn>) - 1)`; attributes `dimensions` (the axes), `reaction` (such as `D(d,n)3He`), and `data` (the nuclear data used). With `single_precision = true` they are stored as 32-bit numbers (about 7 digits) in place of 64-bit ones, for a smaller file; everything else stays in double precision |

| Group | Contents |
|---|---|
| `inputs` | Every input, one dataset each; values per region are arrays in beam order. A value the calculation solved for (a length, pressure, or density, or the current) says so in its `units` |
| `results` | The key results, the same as `[results]` in `summary.toml` |
| `materials/<name>` | Each material used, as attributes: `phase`, `density` (solids, in `density_units`), its composition (`composition_kind`, which is `"atoms"` or `"molecules"`, `composition_formulas`, and `composition_amounts`), and its atom and isotope fractions |

For example, the neutrons per emission angle, summed over position and energy:

```python
import h5py

with h5py.File("output/DT90/source.h5") as f:
    angles = f["angle_grid"][()]
    per_angle = f["neutrons_DT"][()].sum(axis=(0, 2))  # n/s in each angle bin
```

## `source.sdef`

An MCNP source definition. The comment lines at the top hold the case summary (the same as
`summary.toml`) and notes on using the source; the cards follow. Copy them into the data block
of an MCNP input.

The source is a cylinder along the beam axis, from where the beam enters the first region to
the backstop:

| Distribution | Variable | Depends on |
|---|---|---|
| `d1` | Position along the axis (`EXT`) | |
| `d2` | Emission direction: cosine of the angle to `VEC`, the beam direction (left out for an isotropic source) | |
| `d3` | Radius (`RAD`): uniform in area out to the beam edge radius, or for a Gaussian beam the Gaussian (wobbled or not) cut off there, tabulated as a density (`si3 A`) | Position, through distributions 101, 102, etc., when the beam diverges or a narrower wall cuts a Gaussian beam |
| `d4` | Neutron energy (`ERG`) | Direction, through distributions 501, 502, etc. (one per angle bin) |

- **Particle.** `PAR` names the particle: `n`, or `p` (photon), `h` (proton), `d`, `t`, `s`
  (³He), or `a`. The input's `MODE` card must include it.
- **Normalization.** MCNP tallies are per source neutron: multiply them by `yield_total` (in
  the summary) for absolute rates.
- **Placement.** The `beam_direction` and the `entry_position` or `backstop_position` settings
  place the source (see `examples/generic.toml`). For `-z` the card runs along +z with `POS`
  at the backstop end; for every other direction, any vector included, `POS` is where the beam enters.
  ADVANTG 3.2 accepts a tilted beam, in this card and the correlated one: behind 60 cm of water, the
  biased fluxes above 0.1 MeV are within 5% of the unbiased ones, about their statistical uncertainty.
- **What this card cannot hold.** An SDEF distribution can depend on only one other variable, so
  the neutron energy depends on emission angle but not on position along the beam, and the
  angular distribution is averaged over position. The OpenMC source and `source.h5` keep the
  full correlation between position, angle, and energy, and `source_correlated.sdef` most of it.

### `source_correlated.sdef`

A second card, written by default, gets around that limit: the position, direction,
radius, and energy all depend on one hidden index, the number of a (position bin, angle bin)
pair. The index has to be a variable of the card, and the source time, `TME`, is used because it
changes nothing here: every value is 0. To leave this card out, set `mcnp_correlated = false` in the
case or in `[defaults]`; `source.sdef` never uses `TME`. A case that needs more than MCNP's 999
distributions gets a warning instead of this card.

- **Exact:** the emission angles and the beam radius in every position bin.
- **In zones:** the energy spectra. MCNP has at most 999 distributions, too few for one for each
  pair, so neighboring position bins share theirs, in as many zones as fit, over each of which
  the beam loses about the same energy. With 3° angle bins that is about 11 zones for 140
  position bins (a note in the card says how many); wider angle bins give more.
- **What it gains:** the mean neutron energy at each position and angle, averaged over the source, is off
  by 1.3 MeV in the standard card and 0.1 MeV in this one for 18 MeV protons stopping in beryllium
  (`p_Be_thick`), and by 128 and 16 keV for the D/T gas case `DT50`.
- **Checks:** MCNP itself samples it in the tests, for every case the standard card is tested with.
- **ADVANTG** 3.2 accepts it, for CADIS and FW-CADIS, and biases the index and the energy spectra.
  It samples the source up to 10⁸ times to find those probabilities; `mcnp_max_sb_samples` sets a
  lower limit (10⁷ took under 20 s). Behind 60 cm of water, the biased and unbiased fluxes above
  0.1 MeV agree within 2%, about their statistical uncertainty.
- **Its numbers** can clash with those of the input it is copied into: it uses most distribution
  numbers.
- **A source that is spread in time** cannot use this card, whose `TME` is taken: use `source.sdef`.
- **To move the source,** run the case with another placement, or add `tr = n` to the card and a
  `TRn` card, which ADVANTG does not accept.

## OpenMC

`get_openmc_sources` turns a `source.h5` file into OpenMC sources, one for each (position bin,
angle bin), each with its own energy spectrum (all reactions together), so the full
correlation between position, angle, and energy is kept:

```python
from beamtarget.openmc_source import get_openmc_sources

settings.source = get_openmc_sources("output/DT90/source.h5")
```

Each case's directory also holds a copy of this module, `openmc_source.py`, written by the same
code version as its `source.h5`. It imports nothing from beam-target, only numpy, h5py, and
openmc, so an OpenMC model can use it without beam-target installed, for example by keeping it
with the `source.h5` it reads:

```python
import sys

sys.path.insert(0, "output/DT90")
from openmc_source import get_openmc_sources

settings.source = get_openmc_sources("output/DT90/source.h5")
```

For a case with a list of particles, such as `particle = ["neutron", "photon"]`, give the case's
directory to get the sources of all of them together; the strengths stay absolute rates:

```python
settings.source = get_openmc_sources("output/p_Be_both")
```

An SDEF card holds one particle, so MCNP needs a run for each: multiply the tallies of each run by
its own `yield_total`, then add them.

The first lines of `openmc_source.py` name the beam-target version that wrote it, and it carries beam-target's MIT
license notice, which must stay with it.

Each source's strength is the neutrons it emits [n/s], and OpenMC scales tallies by the total
of the strengths, so OpenMC tallies come out as absolute rates (per second) with no further
normalization, unlike MCNP's. It needs the `openmc` Python package (0.16 or later); the rest of
the package runs without it. It can also move or turn the source; see its docstring.

## Combined sources

A `[combined.<name>]` table (see `examples/generic.toml`) adds the neutrons of several cases, as
absolute rates, and spreads them evenly over a ring, or a cylinder if `inner_radius` is 0. They leave
equally in all directions, and have the same spectrum everywhere: how the cases' own neutrons are
spread in position and angle is not used. The directory `<output-dir>/<name>/` holds:

- `source.sdef`: `RAD` (even in area), `EXT` (from the middle of the ring), and `ERG`, independent of
  each other; `yield_total` in its summary is that of all the cases. ADVANTG 3.2 accepts it, tilted too: biased and unbiased fluxes behind
  thin water agree within their statistical uncertainty of 6 to 10%.
- `source.h5`: the attributes `kind` (`"combined"`), `center`, `axis`, `inner_radius`, `outer_radius`, and `height`
  [cm]; `neutron_energy_grid`; and `neutrons`, the rate of each case in each energy bin, shape
  `(cases, energies)`, with the names in its attribute `cases`.
- `openmc_source.py`: `get_openmc_sources` returns one source for it, which `center = [x, y, z]` and
  `axis` move or turn.
- `summary.toml`, with the beam current, yield, and mean energy of each case in `[cases.<name>]`;
  `energy_spectrum.txt`, with a column for each case; and `plots/neutron_energy.png` and
  `neutron_energy_log.png`.

If the cases have a list of particles, there is a folder of these for each.

## `summary.toml`

The key inputs and results as TOML, with units in comments, in these tables:

- `[run]`: case name, code version and repository URL, creation time, input file, the source
  placement, and any warnings.
- `[inputs]`: every input; values per region are lists in beam order.
- `[results]`: the yield of each reaction and in total, the share of each reaction, the mean
  neutron energy over all reactions and of each one, the atom density and the beam energy at the end of each region, the beam
  energy, current, and radius at the backstop, the beam power (entering, deposited in the
  target, carried onto the wall by scraping, lost to nuclear reactions, and reaching the
  backstop), and the fractions of the beam and of the neutrons lost.
- `[isotopes]` (with `isotopes` only): the total rate of each nuclide made in the target
  [atoms/s], largest first, and `[isotope_data]`: the nuclear data for each target isotope, with the files of `isotope_cross_sections`.
- `[activity]` (with `irradiation_time` only): the activity of the target [Bq] at the end of the
  irradiation and after each of the `cooling_times`, in total and for each nuclide with over 10⁻⁶ of it
  at any of those times (`source.h5` has them all).
- `[materials.<name>]`: each material's phase, density (solids), and composition.
- `[reactions.<rxn>]`: each reaction present, and the nuclear data it came from.

## Profiles: `axial_profile.txt`, `energy_spectrum.txt`, `angular_distribution.txt`

The source integrated over all but one variable, one row per output bin, with a column for
each reaction and one for the total. Each file's header (lines starting with `#`) lists its
columns and units.

- `axial_profile.txt`: neutrons per position bin, with the beam energy, radius, and scraped
  fraction, and the beam power deposited in the target and carried onto the wall in each bin.
- `energy_spectrum.txt`: neutrons per energy bin.
- `angular_distribution.txt`: neutrons per emission-angle bin, and per steradian.

## Plots

| File | Shows |
|---|---|
| `beam.png` | Beam energy, radius (with the wall), current, and deposited power along the beam |
| `neutron_position.png`, `neutron_position_log.png` | Neutrons per unit length along the beam |
| `neutron_angle.png` | Neutrons per steradian against emission angle |
| `neutron_energy_angle_<rxn>.png` | Neutron energy against emission angle, colored by intensity, for each reaction (and `_all` for all of them, if there are several) |
| `neutron_energy.png`, `neutron_energy_log.png` | The neutron energy spectrum, integrated over angle |
| `neutron_energy_0deg.png`, `neutron_energy_0deg_log.png` | The neutron energy spectrum at 0° (in the first angle bin), per unit solid angle |

Position plots mark the boundaries between regions with dashed lines.

## `surface.html`

The neutrons per unit energy and solid angle against emission angle and neutron energy, as a
surface with a linear vertical axis, for each reaction and (if there are several) for all of
them together, which it shows first. Open it in a web browser: drag to turn it, right-drag to
move it, scroll to zoom, and point at the surface to read a value. Its controls set the
colormap, the light (direction, height, fill light, gloss, and shadows), and the vertical
scale, and save the view as a PNG. Every bin with anything in it is drawn, however little; only
empty bins show the floor. White gridlines follow the surface at the ticks of the angle and energy
axes (a checkbox hides them). No bins are averaged together, so a case with thousands of energy bins
makes a larger page that turns more slowly. The energy axis leaves off the energies at either end
where nothing reaches 5×10⁻⁶ of the peak (`--energy` shows them). The page holds its own data and three.js
(about 1 MB), so it works without an internet connection. `python -m beamtarget.view
<case>/source.h5` writes it again from source.h5 and opens it; `--energy LOW HIGH` sets the
energies shown.
