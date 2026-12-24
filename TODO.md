# TODO

Open items as of 24 December 2026. The most useful items come first in each list.
What the code leaves out on purpose is described under
[Assumptions and limitations](README.md#assumptions-and-limitations).

## Validation

- [ ] Compare D/T gas target yields with measurements. They are pinned against changes, but the
      measurements in the data README cover only lithium and beryllium targets.
- [ ] Find out why FENDL-3.2c gives only 77–78% of Lone's 0° yields for deuterons on thick beryllium
      at 14.8–23 MeV.

## Features

- [ ] Tilt the particles' directions with the beam's divergence, in step with their distance from the
      axis. By default it only grows the beam radius; `straggling = true` spreads the directions, but
      not in step.
- [ ] Find a source of fission neutrons for the beams and actinides whose evaluations leave them out,
      such as deuterons on uranium. The code only warns now.
- [ ] Look for a way to keep more of the correlation between position, angle, and energy in MCNP,
      such as one SDEF card per region. A single card averages energy and angle over position.

## Photons and light ions

Checks:

- [ ] Compare photon yields with measurements, starting with thick-target yields for protons on
      ⁹Be or ¹²C. No photon or light-ion result has been compared with measurements yet.
- [ ] Compare the p + T capture photon and the ³He + ⁷Li 3.562 MeV line with MCNP. They have only
      been checked against the files' cross sections and the kinematics.
- [ ] Compare helion (³He) sources with MCNP.
- [ ] Rerun tritons from p + ⁹Be with better statistics: 11% below MCNP, whose error was 16%.
- [ ] Test the other particles and isotope production on every evaluation of the libraries on this
      machine, as `tests/test_libraries.py` does for neutrons.
- [ ] Look for MCNP's oversampling of MT=5, found in p + ⁹Be, in other evaluations that mix MT=5
      with neutron-only levels.

Features:

- [ ] Emit several kinds of particles from one case, such as neutrons and photons together.
- [ ] Let the emitting nucleus slow down before it emits. Lines from long-lived levels in solids,
      such as ¹⁶O at 6.13 MeV, come out too wide.
- [ ] Broaden photon lines in lumped (MT=5) and breakup channels, where the evaluation doesn't say
      which nucleus emits. These lines are only shifted now, except the 3.56 MeV line of p + ⁹Be.

## Straggling

Checks:

- [ ] Validate it for deuterons in D/T gas below the first few centimeters. MCNP slows 300 keV
      deuterons much less than ICRU 49 does, so only the shallowest depth could be compared.
      Find out why the two stopping powers differ.
- [ ] Sample sources made with `straggling = true` in MCNP and OpenMC, as the slow tests do for the
      others.

Features:

- [ ] Add the wide-angle tail of the scattering. The direction spread is 5–12% narrower than
      MCNP's without it.
- [ ] Add the sideways spread of the beam and the lengthening of its path.
- [ ] Decide whether straggling should be on by default. That would change the pinned reference
      results.

## Isotope production

Checks:

- [ ] Compare ¹⁸F from ¹⁸O(p,n) and ⁶⁴Cu from ⁶⁴Ni(p,n) with the IAEA's recommended yields. Only
      ⁹⁹ᵐTc has been compared with published data.
- [ ] Compare the libraries for ¹⁰⁰Mo(p,2n)⁹⁹ᵐTc. Against two irradiations, TENDL-2025 gave about
      30% too much at 10.4 MeV and 12% too little at 16.1 MeV.

Features:

- [ ] Add decay: activity after an irradiation and cooling time, and feeding from parent nuclides.
      This is also what decay photon sources would need.
- [ ] Accept measured or recommended cross sections, such as the IAEA's, in place of an evaluation.
- [ ] Let a case make isotopes without emitting any of its `particle`. It stops with an error now.
- [ ] Read isomer production from MF=9 as well as MF=10.

## Release and upkeep

- [ ] Release a new version. Gaussian and wobbled beams, the beam's maximum radius, sources of
      photons and light ions, straggling, and isotope production came after `v0.1.0`.
      `CITATION.cff` needs the new version and date. The HDF5 `format_version` went from 13 to 15,
      so check that whatever reads those files accepts it.
