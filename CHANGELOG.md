# Changelog

Versions follow `MAJOR.MINOR.PATCH`. Before 1.0, a minor version can change results, inputs, or
output files, and a patch version does not.

## 0.2.0 (2026-12-30)

### Results that change

The same input can give different results than with 0.1.0:

- **The beam now spreads in energy, direction, and width as it slows down.** Two settings,
  `energy_straggling` and `scattering`, are on by default. In long gas targets the wider beam loses
  more to the walls: the yield of the example `DT50` falls by 4.4%, those of others by up to 6.5%, and
  that of `DD` by 1.3%. The yields of solid targets change by 0.1% or less, but their spectra are smoother. Set both
  to `false` for the results of 0.1.0, which the 18 examples of that version then reproduce to rounding.
- **Alphas on ⁹Be, ¹⁷O, and ¹⁸O with ENDF/B-VIII.1:** the total neutron production (MT=201) is no
  longer counted as one more reaction that uses up the beam. The yield of 10 MeV alphas on beryllium
  rises by 0.02%.

### Changes that can break scripts

- **`source.h5`** goes from `format_version` 11 to 20. Everything in the old layout is still there under the
  same names, and `get_openmc_sources` still reads old files. What can need a change: `direction` is a
  vector for a beam along no axis, the data are named after the particle when it is not the neutron
  (`photons_<rxn>`), and a combined source has a simpler layout.
- **Larger files:** with the spreading on, `source.h5` is 8 to 18 times larger for the examples with gas targets
  and thin films (15 MB for `DT50`, from 1 MB), since the neutrons reach many more bins. `single_precision = true` stores its
  tables as 32-bit numbers.
- **More output:** each case also writes `source_correlated.sdef`; `mcnp_correlated = false` leaves it out.
- **Python:** functions that moved from `beamtarget.source` to other modules, such as `get_code_version`
  and `dt_gas`, are no longer there. `from beamtarget import ...` works as before.

### Added

- **Photons and light ions:** `particle` takes `"photon"`, `"proton"`, `"deuteron"`, `"triton"`, `"helion"`,
  or `"alpha"`, or a list of them, from evaluated data. Every output is written for each.
- **Isotope production:** `isotopes = true` gives the rate at which the beam makes each nuclide.
  `irradiation_time` and `cooling_times` give the activities, and `isotope_cross_sections` takes measured
  cross sections in place of an evaluation's.
- **Beam shapes:** Gaussian beams (`beam_sigma`), wobbled around a circle (`beam_wobble_radius`), and with
  their own outer radius (`beam_max_radius`).
- **A distribution of beam energies:** `beam_energy_entry` takes `{ min, max }` or `{ file }`.
- **Any beam direction:** `beam_direction` also takes a vector.
- **Combined sources:** a `[combined.<name>]` table adds cases together and spreads them over a ring or a
  cylinder that emits equally in all directions.
- **A correlated MCNP card,** `source_correlated.sdef`, which keeps how the angles and energies change along
  the beam. ADVANTG 3.2 accepts it.
- **More evaluations:** phase-space (LAW=6) and isotropic two-body (LAW=3) neutrons, such as protons on
  natural hydrogen or deuterium and alphas on natural oxygen, which used to stop with an error, and
  charged-particle interpolation (INT=6).

### Improved

- An evaluation that has only elastic scattering, or a format that is not supported, no longer stops a
  case: the next library is used.
- `surface.html` works offline, shows every bin, has gridlines on the surface, and ends its energy axis where the
  surface ends.
- The command line lists each warning once, at the end, with the cases it applies to.
- MCNP card lines stay within 80 columns, and radii are written in full.
- The [data README](src/beamtarget/data/README.md) compares yields with many more measurements: photons,
  medical isotopes, D/T gas targets, and deuterons on beryllium.

### Known gaps

[`TODO.md`](TODO.md) lists the open items. Among them: evaluations lack the fission neutrons of deuterons
on uranium, and ENDF/B-VIII.1 lacks most 3.56 MeV photons of p + ⁹Be below about 4 MeV.

## 0.1.0 (2026-11-25)

First release.
