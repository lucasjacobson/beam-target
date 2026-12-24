"""Every evaluation of the full nuclear-data libraries on this machine can be used, for every
particle and for isotope production.

The libraries are those named in the user's configuration file (~/.beam-target.toml); skipped
without any. All the files of a library are read, or an evenly spaced sample of a large one
(TENDL has thousands for each beam).
"""

from pathlib import Path

import numpy as np
import pytest
from conftest import make_source, user_libraries

from beamtarget import Material
from beamtarget.endf import ParticleProduction, library_index
from beamtarget.isotopes import IsotopeProduction
from beamtarget.nuclear import BEAMS, PARTICLES

# Slow: skipped by default; run with pytest -m slow (see pyproject.toml)
pytestmark = pytest.mark.slow

MAX_FILES = 200  # Read them all up to this many files for one beam, else a sample ...
SAMPLE = 40  # ... of this many
PARTS = 4  # Each library's files for a beam are shared out between tests, to run in parallel

# Evaluations known to give a particle in a form that is not supported, which the code says (and
# goes on to the next library): (file, particle) -> part of the message
UNSUPPORTED = {
    ("d-001_H_003.endf", "proton"): "MT=51 LAW=6 has 2 bodies",
    ("d-001_H_003.endf", "triton"): "MT=51 LAW=6 has 2 bodies",
    ("p_0128_1-H-2.endf", "photon"): "primary photons",
    ("p_0128_1-H-2.endf", "helion"): "helions use LAW=0",
}


def check(path, particle="neutron", energies=(0.3, 0.9)):
    """Read an evaluation's production of a particle and calculate a (coarse) spectrum from it at
    beam energies, as fractions of its highest."""
    x = ParticleProduction(path, particle)
    angles = np.arange(0, 181, 30.0)
    for E in np.multiply(energies, x.emax):
        sigma = x.production_cross_section(E)
        assert np.isfinite(sigma) and sigma >= 0, f"production cross section {sigma} b"
        assert 0 <= x.missing_fraction(E) <= 1
        assert np.all(x.nonelastic_cross_section(E) >= 0)
        edges = np.linspace(0, max(x.max_lab_energy(E), 1.0), 21)
        spectrum, total = x.lab_spectrum(E, angles, edges, num_cm_angles=36)
        assert np.all(np.isfinite(spectrum))
        assert spectrum.sum() == pytest.approx(total, rel=1e-6)
        assert total == pytest.approx(sigma, rel=1e-6)
        assert 0 <= x.placeholder_fraction(E, 0.1 * E) <= 1
    for channel in x.channels:  # Placeholder photons are left out, unless there is nothing else
        placeholders = [getattr(d, "is_placeholder", False) for d in channel.distributions]
        if particle == "photon" and any(placeholders):
            assert channel.gaps == [(0.0, np.inf)]


def check_isotopes(path):
    """Read an evaluation's production of nuclides and calculate it at several beam energies."""
    x = IsotopeProduction(path)
    E = np.linspace(0.05, 1, 8) * x.emax
    for nuclide, sigma in x.cross_sections(E).items():
        assert np.all(np.isfinite(sigma)) and np.all(sigma >= 0), f"cross section of {nuclide}"
    assert np.all(np.isfinite(x.unbalanced_cross_section(E)))
    # The non-elastic cross section is that of ParticleProduction, at its tabulated energies (between
    # them it can differ: ParticleProduction interpolates the sum of the channels linearly)
    other = ParticleProduction(path)
    E = np.unique(other.nonelastic.x)[1:-1] / 1e6
    expected = other.nonelastic_cross_section(E)
    assert x.nonelastic_cross_section(E) == pytest.approx(expected, rel=1e-6, abs=1e-12)


def evaluations(name, beam, part):
    """The files of one part of a library's evaluations for a beam (skips if there are none)."""
    index = library_index(str(user_libraries()[name]))
    paths = sorted(p for key, variants in index.items() if key[0] == beam for p in variants)
    if len(paths) > MAX_FILES:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, SAMPLE).astype(int)]
    paths = paths[part::PARTS]
    if not paths:
        pytest.skip(f"{name} has no (more) evaluations for this beam")
    return paths


def assert_no_problems(paths, checks):
    """Run the checks ({what: function of the path}) on every file, and list all that fail."""
    problems = []
    for path in paths:
        for what, function in checks.items():
            try:
                function(path)
            except Exception as e:  # Any error
                known = UNSUPPORTED.get((Path(path).name, what))
                if known and isinstance(e, NotImplementedError) and known in str(e):
                    continue
                problems.append(f"{path}, {what}: {type(e).__name__}: {str(e).splitlines()[0]}")
    assert not problems, f"{len(problems)} in {len(paths)} files:\n" + "\n".join(problems)


@pytest.mark.parametrize("part", range(PARTS))
@pytest.mark.parametrize("beam", list(BEAMS))
@pytest.mark.parametrize("name", list(user_libraries()))
def test_every_evaluation_can_be_used(name, beam, part):
    assert_no_problems(evaluations(name, beam, part), {"neutron": check})


@pytest.mark.parametrize("part", range(PARTS))
@pytest.mark.parametrize("beam", list(BEAMS))
@pytest.mark.parametrize("name", list(user_libraries()))
def test_every_evaluation_can_be_used_for_other_particles_and_isotopes(name, beam, part):
    checks = {
        particle: lambda path, particle=particle: check(path, particle, [0.7])
        for particle in PARTICLES
        if particle != "neutron"
    }
    assert_no_problems(evaluations(name, beam, part), checks | {"isotopes": check_isotopes})


@pytest.mark.parametrize(
    "element, density, energy, line, measured, ratio",
    [
        # Photons/(sr uC) from thick elements: Savidou et al., NIM B 152 (1999) 12, at 90 deg
        ("Li", 0.534, 4.0, (0.45, 0.55), 8.1e7, 1.18),
        ("Li", 0.534, 4.0, (0.30, 0.45), 2.6e7, 1.10),
        ("Na", 0.97, 4.0, (1.55, 1.75), 2.6e7, 1.00),
        # arXiv:1911.05458, at 0 deg, +/- 25%; FENDL's cross sections are too low
        ("C", 1.8, 19.5, (3.9, 5.6), 2.44e9, 0.64),
    ],
)
def test_photon_yields_against_measurements(element, density, energy, line, measured, ratio):
    """Thick-target yields with FENDL-3.2c, over measured ones, stay as the data README says."""
    fendl = [p for p in user_libraries().values() if "FENDL-3.2c" in str(p)]
    if not fendl:
        pytest.skip("no FENDL-3.2c")
    s = make_source(
        beam="proton",
        particle="photon",
        beam_energy_entry=energy * 1e3,
        pressure=[None],
        temperature=[None],
        divergence=[0.0],
        length=[0.06 if element == "Li" else 0.4],
        material=Material(element, "solid", atoms={element: 1}, density=density),
        position_bins=[40],
        position_substeps=[10],
        energy_bin_width=0.01,
        angle_bin_width=10.0,
        nuclear_data=[str(fendl[0])],
    )
    assert s.beam_energy_grid[-1] == 0  # The target stops the beam
    edges, reactions = s.neutrons_by_angle_and_energy()
    per_uC = sum(reactions.values()) / s.particle_rate * 1e-6 / 1.602176634e-19
    keep = (edges[:-1] >= line[0] * 1e6 - 1) & (edges[1:] <= line[1] * 1e6 + 1)
    # FENDL's photons are isotropic here, so any angle will do
    per_sr = per_uC[:, keep].sum() / (4 * np.pi)
    assert per_sr / measured == pytest.approx(ratio, rel=0.03)
