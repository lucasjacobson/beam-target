# TODO

Open items as of 26 December 2026. The most useful items come first in each list.
What the code leaves out on purpose is described under
[Assumptions and limitations](README.md#assumptions-and-limitations).

## Validation

- [ ] Find a better measurement of D/T gas target yields. One tritium gas target agrees within its 17%
      uncertainty, but another from the same group gives less than a third of the calculated yield
      (see the data README). Their full papers may say why.

## Features

- [ ] Tilt the particles' directions with the beam's divergence, in step with their distance from the
      axis. The directions are spread by it now, but not in step. An SDEF card and OpenMC's
      independent sources cannot tie a direction to a radius, so this needs a compiled source or a
      particle file.
- [ ] Find a source of fission neutrons for the beams and actinides whose evaluations leave them out,
      such as deuterons on uranium. The code only warns now.

## Photons and light ions

Checks:

- [ ] Find a measured thick-target yield of the 3.56 MeV photons of ⁹Be. ENDF/B-VIII.1 may lack most of
      them below about 4 MeV (see the data README), but the one cross section found is an upper limit.

Features:

- [ ] Broaden photon lines in lumped (MT=5) and breakup channels, where the evaluation doesn't say
      which nucleus emits. These lines are only shifted now, except the 3.56 MeV line of p + ⁹Be.

## Release and upkeep

- [ ] Release a new version. Gaussian and wobbled beams, the beam's maximum radius, sources of
      photons and light ions, straggling and scattering, isotope production, and activity came after `v0.1.0`.
      `CITATION.cff` needs the new version and date. The HDF5 `format_version` went from 13 to 19,
      so check that whatever reads those files accepts it.
