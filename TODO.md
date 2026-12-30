# TODO

Open items as of 30 December 2026. The most useful items come first in each list.
What the code leaves out on purpose is described under
[Assumptions and limitations](README.md#assumptions-and-limitations).

## Validation

- [ ] Find a better measurement of D/T gas target yields. One tritium gas target agrees within its 17%
      uncertainty, but another from the same group gives less than a third of the calculated yield
      (see the data README). Their full papers may say why. A run of a D₂ or D/T gas target with known
      beam current and energy, gas pressure, and length would also do.
- [ ] Check ²²⁵Ac from ²²⁶Ra against newer cross sections (Horn et al. 2024, Lebeda et al. 2025) or a
      measured thick-target yield. Only five points from 2005 could be used (see the data README).

## Features

- [ ] Tilt the particles' directions with the beam's divergence, in step with their distance from the
      axis. The directions are spread by it now, but not in step. An SDEF card and OpenMC's
      independent sources cannot tie a direction to a radius, so this needs a compiled source or a
      particle file.
- [ ] Add fission neutrons for the beams and actinides whose evaluations leave them out, starting with
      deuterons on ²³⁸U, where the code gives only about a third of the neutrons. Measured fission cross
      sections exist up to about 190 MeV, but neutrons per fission were found only for protons, and
      their energy spectrum still has to be found (see the data README). The code only warns now.

## Photons and light ions

- [ ] Use the measured cross section of the 3.56 MeV photons of p + ⁹Be from 1.96 to 5.24 MeV, where
      ENDF/B-VIII.1 lacks most of them (see the data README). It adds 9% to the photons of 18 MeV protons that
      stop in beryllium, and far more below about 5 MeV. ENDF/B-VIII.1 is still unchecked above 5.24 MeV.
- [ ] Broaden photon lines in lumped (MT=5) and breakup channels, where the evaluation doesn't say
      which nucleus emits. These lines are only shifted now, except the 3.56 MeV line of p + ⁹Be.

## Release and upkeep

- [ ] Release a new version. Gaussian and wobbled beams, the beam's maximum radius, sources of
      photons and light ions, any beam direction, combined ring sources, straggling and scattering, isotope production, and activity came after `v0.1.0`.
      `CITATION.cff` needs the new version and date. The HDF5 `format_version` went from 13 to 20,
      so check that whatever reads those files accepts it.
