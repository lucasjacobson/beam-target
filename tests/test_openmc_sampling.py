"""OpenMC itself samples the sources from get_openmc_sources, and the particles are checked
against the calculated source: position along the beam, distance from the axis, emission
angle, energy, and their correlations, for the case's placement and for moved and turned
ones.

Uses openmc.lib (the compiled OpenMC library) to sample source particles exactly as a
transport run would, without transporting them. Skipped if it is not available.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    MAX_Z,
    RING,
    STRAGGLED,
    assert_counts_match,
    assert_mean_matches,
    check_ring,
    make_ring,
    make_source,
)

openmc = pytest.importorskip("openmc")
try:
    import openmc.lib
except (ImportError, OSError):  # No compiled library
    pytest.skip("openmc.lib is not available", allow_module_level=True)

from beamtarget import Material  # noqa: E402
from beamtarget.openmc_source import get_openmc_sources  # noqa: E402
from beamtarget.plots import sum_on_common_grid  # noqa: E402

# Slow: skipped by default; run with pytest -m slow (see pyproject.toml)
pytestmark = pytest.mark.slow

NUM_SAMPLES = 200_000
ENDF_DIR = Path(__file__).parent / "data" / "endf" / "ENDF-B-VIII.1"

# Placements: get_openmc_sources arguments, and the expected beam axis and entry point
# ("backstop" means the backstop is at that point, so entry = backstop - L * axis)
PLACEMENTS = {
    "case": ({}, (0, 0, -1), ("backstop", (0, 0, 0))),
    "moved": (dict(backstop_position=[5.0, -3.0, 10.0]), (0, 0, -1), ("backstop", (5, -3, 10))),
    "turned": (dict(direction="+x", backstop_position=[0.0, 0.0, 0.0]), (1, 0, 0),
               ("backstop", (0, 0, 0))),
    "tilted": (dict(direction=[1.0, 2.0, 2.0], entry_position=[1.0, 2.0, 3.0]), (1, 2, 2),
               ("entry", (1, 2, 3))),
}  # fmt: skip


def sample(directory, sources, n=NUM_SAMPLES):
    """Return (positions, directions, energies [eV]) of n source particles sampled by OpenMC
    from sources, in a void sphere with no materials."""
    directory.mkdir(parents=True, exist_ok=True)
    # OpenMC needs a cross-section library file even with no materials; it only opens the
    # data files of nuclides that are used, so a placeholder entry will do
    library = directory / "cross_sections.xml"
    library.write_text(
        '<?xml version="1.0"?>\n<cross_sections>\n'
        '  <library materials="H1" path="unused.h5" type="neutron"/>\n</cross_sections>\n'
    )
    sphere = openmc.Sphere(r=1e4, boundary_type="vacuum")
    model = openmc.Model(
        geometry=openmc.Geometry([openmc.Cell(region=-sphere)]), materials=openmc.Materials()
    )
    model.settings = openmc.Settings(run_mode="fixed source", particles=100, batches=1)
    model.settings.source = sources
    model.export_to_xml(directory)

    cwd, old_library = os.getcwd(), os.environ.get("OPENMC_CROSS_SECTIONS")
    os.environ["OPENMC_CROSS_SECTIONS"] = str(library)
    os.chdir(directory)
    try:
        openmc.lib.init(output=False)
        try:
            sites = openmc.lib.sample_external_source(n, prn_seed=12345)
        finally:
            openmc.lib.finalize()
    finally:
        os.chdir(cwd)
        if old_library is None:
            del os.environ["OPENMC_CROSS_SECTIONS"]
        else:
            os.environ["OPENMC_CROSS_SECTIONS"] = old_library
    r = np.array([site.r for site in sites])
    u = np.array([site.u for site in sites])
    E = np.array([site.E for site in sites])
    return r, u, E


@pytest.fixture(scope="module")
def h5_path(tmp_path_factory, mixed_source):
    path = tmp_path_factory.mktemp("sampling") / "source.h5"
    mixed_source.write_hdf5(path, direction="-z", backstop_position=[0.0, 0.0, 0.0])
    return path


@pytest.fixture(scope="module", params=[*PLACEMENTS, "tilted_case", *STRAGGLED])
def sampled(request, h5_path, mixed_source, tmp_path_factory):
    """Particles sampled by OpenMC for one placement of mixed_source, or for a source with
    straggling, in beam coordinates: distance along the beam from the entry point, distance from
    the axis, cosine of the direction with the beam, energy, and the unit vectors of position and
    direction across the axis."""
    s = mixed_source
    if request.param in STRAGGLED:
        s = make_source(**STRAGGLED[request.param])
        h5_path = tmp_path_factory.mktemp("straggled") / "source.h5"
        s.write_hdf5(h5_path, direction="-z", backstop_position=[0.0, 0.0, 0.0])
    kwargs, axis, (end, point) = PLACEMENTS.get(request.param, PLACEMENTS["case"])
    if request.param == "tilted_case":  # Along no axis in the file itself
        axis, end, point = (-1, 2, -2), "backstop", (4, 5, 6)
        h5_path = tmp_path_factory.mktemp("tilted_case") / "source.h5"
        s.write_hdf5(h5_path, direction=axis, backstop_position=point)
    axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    L = s.x_grid_out[-1]
    entry = np.array(point, dtype=float) - (L * axis if end == "backstop" else 0)
    sources = get_openmc_sources(h5_path, **kwargs)
    r, u, E = sample(tmp_path_factory.mktemp(request.param), sources)
    d = r - entry
    along = d @ axis
    across = d - along[:, None] * axis
    rho = np.linalg.norm(across, axis=1)
    mu = u @ axis
    u_across = u - mu[:, None] * axis
    return {
        "name": request.param,
        "source": s,
        "along": along,
        "rho": rho,
        "mu": mu,
        "E": E,
        "across_unit": across / rho[:, None],
        "u_across_unit": u_across / np.linalg.norm(u_across, axis=1)[:, None],
        "axis": axis,
    }


@pytest.mark.parametrize("wobble", [None, 0.3])
def test_gaussian_beam(tmp_path, wobble):
    """A diverging Gaussian beam, wobbled or not, cut off by its walls, the second narrower: within
    each position bin, the radius follows the profile cut off at that bin's edge, and the
    axial profile follows the source."""
    from conftest import make_source

    s = make_source(
        beam_radius_entry=None, beam_sigma=0.4, beam_wobble_radius=wobble, length=[20.0, 30.0],
        pressure=[5.0, 5.0], temperature=[25.0, 25.0], wall_radius=[1.0, 0.5],
        divergence=[10.0, 10.0], position_bins=[2, 3], position_substeps=[5, 5],
    )  # fmt: skip
    path = tmp_path / "source.h5"
    s.write_hdf5(path, direction="+y", entry_position=[1.0, 2.0, 3.0])
    r, _, _ = sample(tmp_path / "run", get_openmc_sources(path))
    axis = np.array([0.0, 1.0, 0.0])
    d = r - np.array([1.0, 2.0, 3.0])
    along = d @ axis
    rho = np.linalg.norm(d - along[:, None] * axis, axis=1)
    counts, _ = np.histogram(along, s.x_grid_out)
    axial = sum(np.sum(s.neutrons[rxn], (1, 2)) for rxn in s.reactions)
    assert_counts_match(counts, axial, "gaussian: axial profile")
    i = np.searchsorted(s.x_grid_out, along, side="right") - 1
    for k, (R, sigma) in enumerate(zip(s.radius_mids_out, s.sigma_mids_out, strict=True)):
        in_bin = rho[i == k]
        assert np.all(in_bin <= R * (1 + 1e-9)), f"gaussian: outside the edge, bin {k}"
        within = s.beam_radial_cdf(np.append(in_bin, R), sigma)
        assert_mean_matches(within[:-1] / within[-1], 0.5, 1 / 12, f"gaussian: radius, bin {k}")


def _bins(s, sampled):
    """Output-mesh bin of each particle: position i, angle j."""
    i = np.searchsorted(s.x_grid_out, sampled["along"], side="right") - 1
    angle = np.degrees(np.arccos(np.clip(sampled["mu"], -1, 1)))
    j = np.minimum((angle / s.angle_bin_width).astype(int), s.num_angle_bins_out - 1)
    return i, j


def test_photon_source(tmp_path):
    """Photons of 18 MeV protons on beryllium: OpenMC samples photons, with the energies of the
    3.56 MeV line of 6Li, Doppler shifted and broadened."""
    s = make_source(
        beam="proton", particle="photon", beam_energy_entry=18000.0, length=[0.2],
        material=Material("Be", "solid", atoms={"Be": 1}, density=1.848), pressure=[None],
        temperature=[None], divergence=[0.0], nuclear_data=[str(ENDF_DIR)],
    )  # fmt: skip
    s.write_hdf5(tmp_path / "source.h5", direction="+z")
    sources = get_openmc_sources(tmp_path / "source.h5")
    assert {str(source.particle) for source in sources} == {"photon"}
    _, u, E = sample(tmp_path / "run", sources)
    j = np.degrees(np.arccos(np.clip(u[:, 2], -1, 1))) // s.angle_bin_width
    ((rxn, photons),) = s.neutrons.items()
    by_angle = photons.sum(axis=0)
    assert_counts_match(np.bincount(j.astype(int), minlength=18), by_angle.sum(axis=1), "angles")
    lines = slice(330, 390)  # 3.3 to 3.9 MeV: all but about 1e-5 of the photons
    assert by_angle[:, lines].sum() > 0.9999 * by_angle.sum()
    for k in (0, 9, 17):
        counts, _ = np.histogram(E[j == k], s.neutron_energy_grid[rxn][330:391])
        assert_counts_match(counts, by_angle[k, lines], f"energies in angle bin {k}")


def test_positions_along_the_beam(sampled):
    """Every particle lies on the segment from the entry point to the backstop, and the
    numbers per position bin follow the axial profile."""
    s = sampled["source"]
    along = sampled["along"]
    outside = np.sum((along < 0) | (along > s.x_grid_out[-1]))
    assert outside == 0, f"{sampled['name']}: {outside} particles off the beam segment"
    counts, _ = np.histogram(along, s.x_grid_out)
    axial = sum(np.sum(s.neutrons[rxn], (1, 2)) for rxn in s.reactions)
    assert_counts_match(counts, axial, f"{sampled['name']}: axial profile")


def test_radius_and_azimuth(sampled):
    """Within each position bin, particles fill a disc of the beam edge radius uniformly in
    area (rho^2 / R^2 uniform on [0, 1]), or as the Gaussian cut off there, at every azimuth
    around the axis."""
    s = sampled["source"]
    i, _ = _bins(s, sampled)
    for k in range(s.position_bins_total):
        in_bin = i == k
        if not np.any(in_bin):  # Past where the beam stops (the axial profile covers that)
            continue
        R = s.radius_mids_out[k]
        rho = sampled["rho"][in_bin]
        assert np.all(rho <= R * (1 + 1e-9)), f"{sampled['name']}: outside the beam radius"
        fraction = (rho / R) ** 2
        if s.beam_profile == "gaussian":
            sigma = s.sigma_mids_out[k]
            fraction = s.beam_radial_cdf(rho, sigma) / s.beam_radial_cdf(R, sigma)
        assert_mean_matches(fraction, 0.5, 1 / 12, f"{sampled['name']}: radius, bin {k}")
    n = len(sampled["rho"])
    for key in ("across_unit", "u_across_unit"):  # Uniform azimuth: unit vectors average 0
        mean = np.mean(sampled[key], axis=0)
        assert np.all(np.abs(mean) < MAX_Z * np.sqrt(0.5 / n)), f"{sampled['name']}: {key}"


def test_angles_and_their_correlation_with_position(sampled):
    """The emission angle from the beam direction follows the angular distribution, and the
    joint (position, angle) distribution matches the source bin by bin."""
    s = sampled["source"]
    i, j = _bins(s, sampled)
    joint = np.zeros((s.position_bins_total, s.num_angle_bins_out))
    np.add.at(joint, (i, j), 1)
    expected = sum(np.sum(s.neutrons[rxn], 2) for rxn in s.reactions)
    assert_counts_match(joint.sum(0), expected.sum(0), f"{sampled['name']}: angles")
    assert_counts_match(joint, expected, f"{sampled['name']}: position x angle")


def test_energies_and_their_correlation(sampled):
    """The energy spectrum matches bin by bin (no particles outside the filled bins, so the
    histogram is not smeared or shifted), and the mean energy in each angle bin and in each
    position bin matches the source (the energy keeps its correlation with angle and
    position)."""
    s = sampled["source"]
    grid, by_angle = s.neutrons_by_angle_and_energy()
    counts, _ = np.histogram(sampled["E"], grid)
    spectrum = sum(np.sum(by_angle[rxn], 0) for rxn in s.reactions)
    assert_counts_match(counts, spectrum, f"{sampled['name']}: energy spectrum")

    # Expected mean and variance of the energy, uniform within each energy bin
    width = s.energy_bin_width
    mids = {rxn: s.neutron_energy_mids[rxn] for rxn in s.reactions}
    i, j = _bins(s, sampled)
    groups = [("angle", j, s.num_angle_bins_out), ("position", i, s.position_bins_total)]
    for axis_name, index, num in groups:
        for k in range(num):
            weights = {
                rxn: (s.neutrons[rxn][:, k, :] if axis_name == "angle" else s.neutrons[rxn][k])
                for rxn in s.reactions
            }
            w = {rxn: np.sum(weights[rxn], 0) for rxn in s.reactions}  # Per energy bin
            total = sum(np.sum(w[rxn]) for rxn in s.reactions)
            if not np.any(index == k):  # Too few there (the counts per bin cover that)
                continue
            mean = sum(np.sum(w[rxn] * mids[rxn]) for rxn in s.reactions) / total
            second = sum(np.sum(w[rxn] * (mids[rxn] ** 2 + width**2 / 12)) for rxn in s.reactions)
            variance = second / total - mean**2
            assert_mean_matches(
                sampled["E"][index == k], mean, variance,
                f"{sampled['name']}: mean energy, {axis_name} bin {k}",
            )  # fmt: skip


def test_checks_detect_a_wrong_axis(sampled):
    """The checks have the power to catch a mistake: read along the opposite axis, the same
    particles fail the angular distribution."""
    s = sampled["source"]
    flipped = {**sampled, "mu": -sampled["mu"]}
    _, j = _bins(s, flipped)
    counts = np.bincount(j, minlength=s.num_angle_bins_out)
    expected = sum(np.sum(s.neutrons[rxn], (0, 2)) for rxn in s.reactions)
    with pytest.raises(AssertionError):
        assert_counts_match(counts, expected, "flipped")


def joint_energies(s, sampled, index, axis):
    """Particles per (position or angle bin, energy bin): sampled, and those of the source (axis:
    the one of (position, angle, energy) summed over)."""
    grid, expected = sum_on_common_grid(
        [s.neutron_energy_grid[rxn] for rxn in s.reactions],
        [np.sum(s.neutrons[rxn], axis) for rxn in s.reactions],
    )
    k = np.searchsorted(grid, sampled["E"], side="right") - 1
    counts = np.zeros(expected.shape)
    np.add.at(counts, (index, k), 1)
    return counts, expected


def test_energies_in_each_angle_and_position_bin(sampled):
    """The joint (angle, energy) and (position, energy) distributions match bin by bin. This is
    where straggling shows: it hardly changes the sums over position and angle."""
    s = sampled["source"]
    i, j = _bins(s, sampled)
    for name, index, axis in (("angle", j, 0), ("position", i, 1)):
        counts, expected = joint_energies(s, sampled, index, axis)
        assert_counts_match(counts, expected, f"{sampled['name']}: {name} x energy")


@pytest.mark.parametrize("sampled", list(STRAGGLED), indirect=True)
def test_checks_detect_straggling(sampled):
    """The checks have the power to tell: particles of a source with straggling do not match the
    same source calculated without it."""
    without = make_source(
        **STRAGGLED[sampled["name"]] | dict(energy_straggling=False, scattering=False)
    )
    i, _ = _bins(without, sampled)
    counts, expected = joint_energies(without, sampled, i, 1)
    with pytest.raises(AssertionError):
        assert_counts_match(counts, expected, "without straggling")


@pytest.mark.parametrize("changes", RING.values(), ids=RING)
def test_combined_ring(tmp_path, changes):
    """Two cases spread over a ring (or a cylinder), along an axis or tilted."""
    ring, path = make_ring(tmp_path, **changes)
    check_ring(ring, *sample(tmp_path / "run", get_openmc_sources(path)))


def test_moved_ring(tmp_path):
    ring, path = make_ring(tmp_path)
    sources = get_openmc_sources(path, center=[7, 8, 9], axis=[1, 1, 0])
    particles = sample(tmp_path / "run", sources)
    ring.center, ring.axis = (7.0, 8.0, 9.0), (0.5**0.5, 0.5**0.5, 0.0)
    check_ring(ring, *particles)
    ring.center = (7.0, 8.0, 9.1)  # The check has the power to tell
    with pytest.raises(AssertionError):
        check_ring(ring, *particles)
