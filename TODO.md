# TODO

Open items on `main`, as of 24 December 2026. The most useful items come
first in each list. What the code leaves out on purpose is described under
[Assumptions and limitations](README.md#assumptions-and-limitations).

## Tests

- [ ] Add a slow test that reads every file of the installed libraries. It would have found
      the files that used to stop a case.
- [ ] Make the three tests that need full libraries easier to run. They are skipped unless
      `BEAM_TARGET_ENDFB_DIR`, `BEAM_TARGET_FENDL_DIR`, and `BEAM_TARGET_TENDL_VARIANTS_DIR` are
      set, which the README doesn't mention. All three pass with them set.
- [ ] Add Python 3.14 to the GitHub tests, which stop at 3.13.
- [ ] Run the OpenMC sampling tests on GitHub. The MCNP and OpenMC sampling tests only run on
      machines that have those codes.
- [ ] Turn more of the MCNP yield comparisons into tests. Only protons and deuterons on beryllium
      are tested; alphas, aluminum, tantalum, uranium, and thorium are only reported in the data
      README.

## Validation

- [ ] Compare D/T gas target yields with measurements. They are pinned against changes, but the
      measurements in the data README cover only lithium and beryllium targets.
- [ ] Find out why FENDL-3.2c gives only 77–78% of Lone's 0° yields for deuterons on thick beryllium
      at 14.8–23 MeV.

## Features

- [ ] Tilt the neutron directions with the beam's divergence, which now only grows the beam radius.
- [ ] Find a source of fission neutrons for the beams and actinides whose evaluations leave them out,
      such as deuterons on uranium. The code only warns now.
- [ ] Look for a way to keep more of the correlation between position, angle, and energy in MCNP,
      such as one SDEF card per region. A single card averages energy and angle over position.
- [ ] Put three.js inside `surface.html`, so the page opens without an internet connection.

## Release and upkeep

- [ ] Release a new version. Gaussian and wobbled beams and the beam's maximum radius came after
      `v0.1.0`. `CITATION.cff` needs the new version and date.
- [ ] Consider splitting `source.py` (about 3,400 lines), for example by moving the SDEF, HDF5, text, and
      plot output into their own modules.
