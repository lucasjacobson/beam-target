"""Shared helpers for the test suite."""

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom, norm

from beamtarget import BeamTarget, CombinedSource, Material, Region
from beamtarget.config import ConfigError, config_path, load_config
from beamtarget.material import dt_gas
from beamtarget.openmc_source import DIRECTIONS
from beamtarget.source import DEFAULT_DATA_DIR
from beamtarget.units import to_internal

REPO_DIR = Path(__file__).resolve().parents[1]

# The user's own configuration file, for local_library only. Kept in the environment because
# pytest-xdist's workers start after BEAM_TARGET_CONFIG is replaced below, and inherit it.
USER_CONFIG = os.environ.setdefault("BEAM_TARGET_TESTS_USER_CONFIG", config_path())

# Ignore the user's own configuration file (their nuclear-data libraries), so the results do
# not depend on the machine: point it at a file that does not exist. Set before any source is
# made; tests of the configuration set it themselves (monkeypatch).
os.environ["BEAM_TARGET_CONFIG"] = str(REPO_DIR / "tests" / "no-user-config.toml")
EXAMPLE_INPUT = REPO_DIR / "examples" / "generic.toml"


def user_libraries():
    """{name: directory} of the full nuclear-data libraries in the user's configuration file
    that exist on this machine (empty without the file, as on GitHub)."""
    try:
        libraries = load_config(USER_CONFIG)["libraries"]
    except ConfigError:
        return {}
    return {name: Path(d) for name, d in libraries.items() if os.path.isdir(d)}


def local_library(variable, name=None):
    """A full library on this machine (None if there is none), for the few tests that need
    files not bundled in tests/data/endf: the directory in an environment variable, or else
    the library called name in the user's configuration file."""
    value = os.environ.get(variable)
    return Path(value) if value else user_libraries().get(name)


def data_path(fname):
    """Path of a file in the package's data directory."""
    return os.path.join(DEFAULT_DATA_DIR, fname)


# A small, fast case: a 50 cm, 5 torr D/T gas target that the beam passes through (it does not
# stop), with a 1 cm wall radius so that part of the diverging beam is scraped. The region
# settings are lists (one entry per region); make_source turns them into Regions.
SMALL_CASE = dict(
    name="test",
    material=dt_gas(0.5),
    beam_energy_entry=280.0,
    beam_current=10.0,
    pressure=[5.0],
    temperature=[25.0],
    density=None,
    length=[50.0],
    beam_radius_entry=0.2,
    wall_radius=1.0,
    divergence=[30.0],
    position_bins=[10],
    position_substeps=[4],
    angle_bin_width=10.0,
    energy_bin_width=0.01,
    energy_straggling=False,
    scattering=False,  # Most tests compare with exact results for a beam that does not spread
)

# Region settings: one value per region (a scalar applies to every region)
REGION_SETTINGS = (
    "material",
    "length",
    "pressure",
    "temperature",
    "density",
    "wall_radius",
    "divergence",
    "position_bins",
    "position_substeps",
)


def channel_warnings(source):
    """The warnings of a case other than the position-mesh one (see
    BeamTarget.check_position_mesh), for tests that use coarse meshes for speed."""
    return [w for w in source.warnings if "position mesh is too coarse" not in w]


def make_regions(settings):
    """Split per-region settings (lists, or scalars for every region) into Regions."""
    n = len(settings["length"]) if isinstance(settings["length"], list) else 1

    def value(key, r):
        v = settings.get(key)
        return v[r] if isinstance(v, (list, tuple)) else v

    return [Region(**{key: value(key, r) for key in REGION_SETTINGS}) for r in range(n)]


# The units the test settings are written in, which BeamTarget takes in its own (see units.py)
TEST_UNITS = {
    "beam_energy_entry": "keV",
    "beam_energy_backstop": "keV",
    "beam_current": "mA",
    "energy_bin_width": "MeV",
    "pressure": "torr",
    "temperature": "degC",
    "divergence": "mrad",
}


def in_code_units(settings):
    """Return settings (scalars, or lists for regions; None stays None) with those of
    TEST_UNITS converted from those units to the code's."""

    def convert(v, unit):
        if isinstance(v, (list, tuple)):
            return [convert(x, unit) for x in v]
        return None if v is None else to_internal(v, unit)

    return {k: convert(v, TEST_UNITS[k]) if k in TEST_UNITS else v for k, v in settings.items()}


def make_source(**overrides):
    """Return a BeamTarget for SMALL_CASE with some settings overridden, in the units of
    TEST_UNITS (keV, mA, MeV, torr, degC, mrad). Region settings are lists, one entry per
    region. T_frac=x is short for material=dt_gas(x), a D/T gas with that tritium fraction."""
    if "T_frac" in overrides:
        overrides["material"] = dt_gas(overrides.pop("T_frac"))
    settings = in_code_units({**SMALL_CASE, **overrides})
    regions = make_regions(settings)
    rest = {k: v for k, v in settings.items() if k not in REGION_SETTINGS}
    return BeamTarget(regions=regions, **rest)


@pytest.fixture(scope="session")
def mixed_source():
    """A 50/50 D/T case, shared by tests that only read its results."""
    return make_source()


# Sources with straggling, for the MCNP and OpenMC sampling tests: make_source overrides
_BARE = dict(
    beam="proton",
    pressure=[None],
    temperature=[None],
    divergence=[0.0],
    energy_straggling=True,
    scattering=True,
)
STRAGGLED = {
    # A diverging beam in gas: its directions are spread by the divergence and by scattering
    "DT50_straggling": dict(energy_straggling=True, scattering=True),
    # A wobbled Gaussian beam, which scattering widens on the way to the wall
    "gaussian_straggling": dict(
        energy_straggling=True, scattering=True, beam_radius_entry=None, beam_sigma=0.1,
        beam_wobble_radius=0.15, divergence=[0.0], wall_radius=0.8,
    ),
    # A thin film, which the beam leaves with a spread of energies
    "lithium_straggling": _BARE | dict(
        material=Material("7Li", "solid", atoms={"7Li": 1}, density=0.534), length=[1e-3],
        beam_energy_entry=2500.0, position_bins=[5], position_substeps=[4],
    ),
    # A beam that stops: the spreads are largest at the end of its range (0.23 cm), beyond which
    # some position bins hold few particles or none
    "p_Be_straggling": _BARE | dict(
        material=Material("Be", "solid", atoms={"Be": 1}, density=1.848), length=[0.3],
        beam_energy_entry=18000.0, position_bins=[15], position_substeps=[10],
        energy_bin_width=0.1,
        nuclear_data=["drosg", str(REPO_DIR / "tests" / "data" / "endf" / "ENDF-B-VIII.1")],
    ),
}  # fmt: skip


# --- Statistical checks of sampled source particles (OpenMC and MCNP sampling tests) ---------

MAX_Z = 5.0  # Largest deviation allowed in any bin, in standard deviations


def assert_counts_match(counts, probabilities, what):
    """Check sampled counts per bin against expected probabilities: none where the
    probability is zero, and within MAX_Z standard deviations everywhere else."""
    counts = np.asarray(counts, dtype=float).ravel()
    p = np.asarray(probabilities, dtype=float).ravel()
    p = p / p.sum()
    n = counts.sum()
    assert np.all(counts[p == 0] == 0), f"{what}: particles in bins with no neutrons"
    filled = (p > 0) & (p < 1)  # A bin holding everything carries no information
    if not np.any(filled):
        return
    counts, p = counts[filled], p[filled]
    # The bins expecting less than one particle are also checked together, where an excess
    # too small to see in any one of them shows
    faint = n * p < 1
    if np.any(faint) and not np.all(faint):
        counts, p = np.append(counts, counts[faint].sum()), np.append(p, p[faint].sum())
    # Exact binomial tails, as standard deviations of a normal distribution: the same as
    # (counts - n p) / sqrt(n p (1 - p)) for many particles, and right for few
    tail = np.minimum(binom.sf(counts - 1, n, p), binom.cdf(counts, n, p))
    z = norm.isf(np.clip(tail, 1e-300, 0.5))
    assert np.max(z) < MAX_Z, f"{what}: max deviation {np.max(z):.1f} sigma"


def assert_mean_matches(values, mean, variance, what):
    """Check a sample mean against the expected mean, within MAX_Z standard errors."""
    error = np.sqrt(variance / len(values))
    z = (np.mean(values) - mean) / error
    assert abs(z) < MAX_Z, f"{what}: mean off by {z:.1f} sigma"


# Combined sources to sample: changes to the ring of make_ring
RING = {
    "ring": {},
    "cylinder": dict(inner_radius=0.0, axis="-x"),
    "tilted": dict(axis=(-1.0, 2.0, -2.0)),
}


def make_ring(directory, **changes):
    """A CombinedSource of D/T and pure D cases over a thin ring, and the path of its source.h5."""
    paths = {}
    for name, T_frac in (("mix", 0.02), ("pureD", 0.0)):
        paths[name] = Path(directory, name, "source.h5")
        make_source(T_frac=T_frac).write_hdf5(paths[name])
    settings = dict(inner_radius=56.0, outer_radius=57.0, height=2.4, center=(1.0, 2.0, 3.0))
    ring = CombinedSource("ring", paths, **{**settings, **changes})
    path = Path(directory, "ring", "source.h5")
    ring.write_hdf5(path)
    return ring, path


def check_ring(ring, r, u, E):
    """Particles (positions, directions, energies [eV]) fill the ring evenly at every azimuth, go
    equally in all directions, and have its spectrum, independently of each other."""
    axis = np.array(DIRECTIONS[ring.axis] if isinstance(ring.axis, str) else ring.axis)
    d = r - np.array(ring.center)
    along = d @ axis
    across = d - along[:, None] * axis
    rho = np.linalg.norm(across, axis=1)
    inner, outer, half = ring.inner_radius, ring.outer_radius, ring.height / 2
    assert np.all(np.abs(along) <= half * (1 + 1e-6))
    assert np.all((rho >= inner * (1 - 1e-6)) & (rho <= outer * (1 + 1e-6)))
    area = (rho**2 - inner**2) / (outer**2 - inner**2)
    counts = np.histogram2d(area, along, [np.linspace(0, 1, 11), np.linspace(-half, half, 7)])[0]
    assert_counts_match(counts, np.ones((10, 6)), "area x height")
    for v in (across / rho[:, None], u, u * np.sign(along)[:, None]):  # Isotropic: average 0
        assert np.all(np.abs(np.mean(v, axis=0)) < MAX_Z * np.sqrt(0.5 / len(v)))
    for i in range(3):  # Each component of an isotropic direction is uniform
        counts, _ = np.histogram(u[:, i], np.linspace(-1, 1, 21))
        assert_counts_match(counts, np.ones(20), f"direction component {i}")
    counts, _ = np.histogram(E, ring.energy_grid)
    assert counts.sum() == len(E)
    assert_counts_match(counts, ring.spectrum, "energies")
