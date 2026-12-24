"""Every evaluation of the full nuclear-data libraries on this machine can be used.

The libraries are those named in the user's configuration file (~/.beam-target.toml); skipped
without any. All the files of a library are read, or an evenly spaced sample of a large one
(TENDL has thousands for each beam).
"""

import numpy as np
import pytest
from conftest import user_libraries

from beamtarget.endf import ParticleProduction, library_index
from beamtarget.nuclear import BEAMS

# Slow: skipped by default; run with pytest -m slow (see pyproject.toml)
pytestmark = pytest.mark.slow

MAX_FILES = 200  # Read them all up to this many files for one beam, else a sample ...
SAMPLE = 40  # ... of this many
PARTS = 4  # Each library's files for a beam are shared out between tests, to run in parallel


def check(path):
    """Read an evaluation and calculate a (coarse) spectrum from it at two beam energies."""
    x = ParticleProduction(path)
    angles = np.arange(0, 181, 30.0)
    for E in (0.3 * x.emax, 0.9 * x.emax):
        sigma = x.production_cross_section(E)
        assert np.isfinite(sigma) and sigma >= 0, f"production cross section {sigma} b"
        assert 0 <= x.missing_fraction(E) <= 1
        assert np.all(x.nonelastic_cross_section(E) >= 0)
        edges = np.linspace(0, max(x.max_lab_energy(E), 1.0), 21)
        spectrum, total = x.lab_spectrum(E, angles, edges, num_cm_angles=36)
        assert np.all(np.isfinite(spectrum))
        assert spectrum.sum() == pytest.approx(total, rel=1e-6)
        assert total == pytest.approx(sigma, rel=1e-6)


@pytest.mark.parametrize("part", range(PARTS))
@pytest.mark.parametrize("beam", list(BEAMS))
@pytest.mark.parametrize("name", list(user_libraries()))
def test_every_evaluation_can_be_used(name, beam, part):
    index = library_index(str(user_libraries()[name]))
    paths = sorted(p for key, variants in index.items() if key[0] == beam for p in variants)
    if len(paths) > MAX_FILES:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, SAMPLE).astype(int)]
    paths = paths[part::PARTS]
    if not paths:
        pytest.skip(f"{name} has no (more) evaluations for this beam")
    problems = []
    for path in paths:
        try:
            check(path)
        except Exception as e:  # Any error: list every file that has one
            problems.append(f"{path}: {type(e).__name__}: {str(e).splitlines()[0]}")
    assert not problems, f"{len(problems)} of {len(paths)} files:\n" + "\n".join(problems)
