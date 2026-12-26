# TODO

Open items as of 25 December 2026. The most useful items come first in each list.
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
- [ ] Allow beams that are not flat (Gaussian and wobbled, `beam_sigma`) to have a divergence. Now
      only scattering widens them, and a divergence is an error.
- [ ] Find a source of fission neutrons for the beams and actinides whose evaluations leave them out,
      such as deuterons on uranium. The code only warns now.

## Photons and light ions

Checks:

- [ ] Compare the photon yields of ⁹Be (3.56 MeV) and of heavier targets with measurements. Those of
      Li, B, C, F, Na, Mg, Al, Si, and P are done: the evaluations are often far off.

Features:

- [ ] Broaden photon lines in lumped (MT=5) and breakup channels, where the evaluation doesn't say
      which nucleus emits. These lines are only shifted now, except the 3.56 MeV line of p + ⁹Be.

## Isotope production

Checks:

- [ ] Compare ¹⁸F from ¹⁸O(p,n) and ⁶⁴Cu from ⁶⁴Ni(p,n) with the IAEA's recommended yields. Only
      ⁹⁹ᵐTc has been compared with published data. `isotope_cross_sections` can take the IAEA's
      tables, but its site has to be read by hand.

## Release and upkeep

- [ ] Release a new version. Gaussian and wobbled beams, the beam's maximum radius, sources of
      photons and light ions, straggling and scattering, isotope production, and activity came after `v0.1.0`.
      `CITATION.cff` needs the new version and date. The HDF5 `format_version` went from 13 to 18,
      so check that whatever reads those files accepts it.
