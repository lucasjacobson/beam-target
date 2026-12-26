"""Straggling of the beam's energy and direction (straggling.py)."""

import tomllib

import h5py
import numpy as np
import pytest
from conftest import channel_warnings, make_source
from regression_cases import BE, LI7, LIBRARIES

from beamtarget import BeamTarget, Region, load_input
from beamtarget.cli import InputError
from beamtarget.straggling import DirectionSpread, RangeTable, _slowed, energy_variance
from beamtarget.units import KEV, MEV, MILLIAMPERE

LIB_BE = str(LIBRARIES / "ENDF-B-VIII.1")

# MCNP 6.3 (mode h, 400000 protons): the depth [cm] in a target, and there the median energy
# [MeV] of the beam, half the width between the 16th and 84th percentiles of its energy [keV],
# and the standard deviation of its projected direction [deg] (from the median angle)
MCNP_SPREADS = {
    "Be": [(0.05, 15.7225, 86.19, 0.757), (0.1, 13.1420, 129.67, 1.208),
           (0.15, 10.0574, 185.31, 1.697), (0.2, 5.8677, 308.02, 2.454)],
    "Li": [(2e-4, 2.4882, 2.62, 0.110), (5e-4, 2.4699, 4.22, 0.189), (1e-3, 2.4393, 5.99, 0.283)],
}  # fmt: skip


# MCNP 6.3 (400000 protons, as above): the angles [deg] that hold 50%, 90%, and 99% of the beam
MCNP_ANGLES = [
    (2e-4, 0.130, 0.285, 0.662),
    (5e-4, 0.223, 0.462, 1.069),
    (1e-3, 0.333, 0.681, 1.531),
]
# MCNP 6.3 (150000 protons, 18 MeV in beryllium): the radii [cm] that hold 50% and 90% of the beam,
# which starts on the axis
MCNP_RADII = [(0.1, 0.00114, 0.00230), (0.15, 0.00237, 0.00470), (0.2, 0.00404, 0.00807)]


def protons(material, energy, length, straggling=True, **kw):
    settings = dict(
        name="test",
        regions=[Region(material, length, wall_radius=10.0, position_bins=20)],
        beam_energy_entry=energy * MEV,
        beam_current=1 * MILLIAMPERE,
        beam_radius_entry=0.1,
        angle_bin_width=10.0,
        energy_bin_width=0.1 * MEV,
        beam="proton",
        nuclear_data=["drosg", LIB_BE],
        energy_straggling=straggling,
        scattering=straggling,
    )
    return BeamTarget(**settings | kw)


@pytest.fixture(scope="module")
def beryllium():
    """18 MeV protons into 2 mm of beryllium, without and with straggling."""
    return [protons(BE, 18.0, 0.2, energy_straggling=s, scattering=s) for s in (False, True)]


def energies_at(source, depth, probabilities):
    """Energies [eV] below which these fractions of the beam lie, at a depth of a target of
    one region."""
    table = RangeTable(
        source.beam, source.materials[0], source.atom_density_per_region[0],
        *source.stopping_per_region[0], source.beam_energy_entry,
    )  # fmt: skip
    start = np.array([source.beam_energy_entry])
    E = np.linspace(table.bottom, start[0], 20000)
    below = _slowed(
        np.array([depth]), E, table.range_at(E), -table.variance_at(E),
        table.range_at(start), -table.variance_at(start), start, np.ones(1),
    )  # fmt: skip
    return np.interp(probabilities, below + 1e-13 * np.arange(len(E)), E)


@pytest.mark.parametrize("name", MCNP_SPREADS)
def test_spreads_agree_with_mcnp(name, beryllium):
    """The energy spread agrees with MCNP's Vavilov straggling to 3%, near the end of the range
    too. The direction spread is up to 15% narrower: a Gaussian leaves out the tails."""
    source = beryllium[1] if name == "Be" else protons(LI7, 2.5, 1e-3)
    for depth, median, width, angle in MCNP_SPREADS[name]:
        low, middle, high = energies_at(source, depth, [0.16, 0.5, 0.84]) / KEV
        assert middle == pytest.approx(median * 1000, rel=5e-3)
        assert (high - low) / 2 == pytest.approx(width, rel=0.03)
        mean = np.interp(depth, source.x_grid, source.beam_energy_grid)
        cell = np.argmin(np.abs(source.occupancy.energy - mean))
        sigma = np.degrees(np.sqrt(source.occupancy.angle_variance[cell]))
        assert 0.85 * angle < sigma < 1.02 * angle


def test_wide_angles_agree_with_mcnp():
    """The whole distribution of the beam's direction agrees with MCNP's, its tail too: the angle
    that holds 99% of the beam is twice that of a Gaussian of the same middle."""
    source = protons(LI7, 2.5, 1e-3)
    beam = source.occupancy
    edges = np.append(np.linspace(0, 12, 1201), np.linspace(13, 180, 60))
    spread = DirectionSpread(edges)
    for depth, *angles in MCNP_ANGLES:
        mean = np.interp(depth, source.x_grid, source.beam_energy_grid)
        cell = np.argmin(np.abs(beam.energy - mean))
        ahead = spread.matrix(beam.scattering[cell], beam.screening[cell])[:, 0]
        found = np.interp([0.5, 0.9, 0.99], np.cumsum(ahead), edges[1:])
        assert found == pytest.approx(angles, rel=0.05)
        gaussian = np.degrees(np.sqrt(-2 * np.log(0.01) * beam.angle_variance[cell]))
        assert found[2] > 1.8 * gaussian


def test_sideways_spread_agrees_with_mcnp(beryllium):
    source = beryllium[1]
    for depth, half, most in MCNP_RADII:
        sigma = np.sqrt(np.interp(depth, source.x_grid, source.occupancy.sideways_variance))
        assert sigma * np.sqrt(2 * np.log(2)) == pytest.approx(half, rel=0.08)
        assert sigma * np.sqrt(2 * np.log(10)) == pytest.approx(most, rel=0.13)


@pytest.mark.parametrize("wobble", [None, 0.5])
def test_scattering_widens_the_beam(wobble):
    """Scattering adds its variance to a uniform beam's and to a Gaussian one's, and the wall
    takes what it spreads that far; a beam's own maximum radius grows with it."""
    gas = dict(divergence=[0.0], wall_radius=50.0)
    plain, spread = (make_source(energy_straggling=s, scattering=s, **gas) for s in (False, True))
    added = spread.occupancy.sideways_variance
    assert added[0] == 0 and np.all(np.diff(added) > 0)
    assert spread.radius_grid**2 == pytest.approx(plain.radius_grid**2 + 4 * added)
    round_beam = gas | dict(
        beam_radius_entry=None,
        beam_sigma=0.3,
        beam_wobble_radius=wobble,
        energy_straggling=True,
        scattering=True,
    )
    free = make_source(**round_beam, beam_max_radius=1.0)
    assert free.sigma_grid**2 == pytest.approx(0.09 + added)
    assert np.all(free.scrape_grid == 0) and np.all(np.diff(free.radius_grid[1:]) > 0)
    walled = make_source(**round_beam | dict(wall_radius=2.0))
    inside = walled.beam_radial_cdf(2.0, walled.sigma_grid[-1])
    assert 1 - walled.scrape_grid[-1] == pytest.approx(inside, rel=1e-3)
    assert walled.yield_total < free.yield_total
    for correlated in (False, True):  # MCNP5 stops at longer lines
        lines = free.get_mcnp_sdef(correlated=correlated).splitlines()
        assert all(len(x) <= 80 for x in lines if not x.startswith("c"))


def test_energy_spread_matches_a_random_walk(beryllium):
    """The spread over depth is that of particles followed one by one with the same stopping
    power and energy variance."""
    source = beryllium[1]
    density = source.atom_density_per_region[0]
    rng = np.random.default_rng(1)
    steps, bins = 2000, source.position_bins_total
    dx = source.x_grid[-1] / steps
    E = np.full(20000, source.beam_energy_entry)
    sums = np.zeros((bins, 2))
    for i in range(steps):
        loss = np.interp(E, *source.stopping_per_region[0]) * density * dx
        variance = energy_variance("p", 4, E) * density * dx
        middle = E - loss / 2
        sums[i * bins // steps] += middle.mean(), (middle**2).mean()
        E = E - loss + np.sqrt(variance) * rng.standard_normal(len(E))
    mean, square = (sums / (steps / bins)).T
    sigma = np.sqrt(square - mean**2)
    assert source.beam_energy_sigma_out == pytest.approx(sigma, rel=0.05)


def test_yield_and_power_are_kept(beryllium):
    plain, spread = beryllium
    assert spread.yield_total == pytest.approx(plain.yield_total, rel=1e-3)
    path = spread.occupancy.per_step(np.ones(len(spread.occupancy.energy)), len(spread.dx))
    assert path == pytest.approx(spread.dx, rel=1e-6)  # No particle has stopped
    for source in beryllium:
        total = source.deposited_power + source.wall_power + source.backstop_power
        assert total == pytest.approx(source.beam_power_entry, rel=1e-9)
    # A target that stops the beam: the last of it stops at different depths
    plain, spread = (
        protons(BE, 18.0, 0.4, energy_straggling=s, scattering=s) for s in (False, True)
    )
    assert spread.yield_total == pytest.approx(plain.yield_total, rel=1e-3)
    assert spread.backstop_power == pytest.approx(0, abs=1e-6 * spread.beam_power_entry)


def test_regions_can_be_divided():
    """Two regions of one material give what one region of their length gives."""
    one = protons(BE, 18.0, 0.2)
    halves = [Region(BE, 0.1, wall_radius=10.0, position_bins=10) for _ in range(2)]
    two = protons(BE, 18.0, None, regions=halves)
    assert two.yield_total == pytest.approx(one.yield_total, rel=1e-3)
    assert two.beam_energy_sigma_out == pytest.approx(one.beam_energy_sigma_out, rel=0.03)
    rows = [s.neutrons["p9Be_xn"].sum(axis=(1, 2)) for s in (one, two)]
    assert rows[1] == pytest.approx(rows[0], rel=5e-3)


@pytest.mark.parametrize("width", [2.0, 5.0])
def test_direction_diffusion(width):
    """Diffusion on the sphere conserves particles, leaves an isotropic source alone, and
    lowers the mean cosine by exp(-variance)."""
    edges = np.linspace(0, 180, int(180 / width) + 1)
    diffusion = DirectionSpread(edges)
    middle = np.radians((edges[1:] + edges[:-1]) / 2)
    size = -np.diff(np.cos(np.radians(edges)))
    variance = np.radians(12.0) ** 2
    matrix = diffusion.matrix(variance=variance)
    assert matrix.sum(axis=0) == pytest.approx(1, abs=1e-9)
    assert matrix @ size == pytest.approx(size, rel=1e-9)
    ahead = size * np.exp(5 * np.cos(middle))
    mean = [np.sum(np.cos(middle) * f) / np.sum(f) for f in (ahead, matrix @ ahead)]
    assert mean[1] / mean[0] == pytest.approx(np.exp(-variance), rel=2e-3)


@pytest.mark.parametrize("width", [1.0, 5.0])
def test_direction_spread_leaves_no_rounding_noise(width):
    """A narrow spread reaches one unbroken range of bins around each, and no others; the wide
    angles of multiple scattering reach them all."""
    spread = DirectionSpread(np.arange(0, 180 + width / 2, width))
    narrow = spread.matrix(variance=0.036**2 / 4)
    assert narrow.sum(axis=0) == pytest.approx(1, abs=1e-12)
    for i, column in enumerate(narrow.T):
        reached = np.flatnonzero(column)
        assert np.all(np.diff(reached) == 1)
        assert reached[0] <= i <= reached[-1]
        assert np.ptp(reached) * width < 90  # Coarse bins spread a little further
    assert np.all(spread.matrix(1e-3, 12.0) > 0)


def test_divergence_tilts_the_directions():
    """With straggling, a diverging beam's own directions count too: a disc of radius div."""
    plain, wide = (
        make_source(energy_straggling=True, scattering=True, divergence=[d], wall_radius=50.0)
        for d in (0.0, 200.0)
    )
    added = np.sqrt(wide.beam_angle_sigma_out**2 - plain.beam_angle_sigma_out**2)
    assert added == pytest.approx(0.1, rel=1e-6)
    assert wide.yield_total == pytest.approx(plain.yield_total, rel=1e-9)
    ahead = [s.neutrons["DT"].sum(axis=(0, 2))[0] for s in (plain, wide)]
    assert ahead[1] < ahead[0]


def test_isotropic_mesh_and_outputs(tmp_path):
    source = make_source(
        energy_straggling=True, scattering=True, angle_bin_width=180.0, wall_radius=50.0
    )
    assert source.yield_total == pytest.approx(make_source(wall_radius=50.0).yield_total, rel=2e-3)
    assert not channel_warnings(source)
    source.write_hdf5(tmp_path / "source.h5")
    with h5py.File(tmp_path / "source.h5") as f:
        assert f["beam_energy_sigma_mids"].shape == (source.position_bins_total,)
        assert f["beam_energy_sigma_mids"].attrs["units"] == "keV"
        assert np.all(np.diff(f["beam_angle_sigma_mids"][()]) > 0)
        assert f["inputs/energy_straggling"][()] and f["inputs/scattering"][()]
    assert "energy_straggling " in source.get_summary()


def test_setting(tmp_path):
    text = """
[materials.Li]
phase = "solid"
density = "0.534 g/cm3"
atoms = { Li = 1 }
[cases.a]
beam = "proton"
regions = [{ material = "Li", length = "10 um", position_bins = 5 }]
beam_energy_entry = "2.5 MeV"
beam_current = "1 mA"
beam_radius_entry = "1 cm"
angle_bin_width = "10 deg"
energy_bin_width = "10 keV"
"""
    path = tmp_path / "in.toml"
    keys = ("energy_straggling", "scattering")
    path.write_text(text)
    assert [load_input(path)["a"]["source"][k] for k in keys] == [True, True]  # The default
    for key in keys:
        path.write_text(text + f"{key} = false\n")
        assert [load_input(path)["a"]["source"][k] for k in keys] == [k != key for k in keys]
        for wrong in ('"yes"', "1", "[true]"):
            path.write_text(text + f"{key} = {wrong}\n")
            with pytest.raises(InputError, match=f"{key} must be bool"):
                load_input(path)
        for wrong in ("yes", 1, [True], None):
            with pytest.raises(ValueError, match=f"{key} must be true or false"):
                make_source(**{key: wrong})


GASES = dict(
    pressure=[5.0, 8.0], temperature=[25.0, 25.0], length=[20.0, 30.0], position_bins=[4, 6],
    position_substeps=[4, 4], T_frac=0.5,
)  # fmt: skip


@pytest.mark.parametrize("divergence", [0.0, 30.0])
def test_each_part_of_straggling_alone(divergence):
    """Each part gives its own effects as with both, and none of the other's (two regions)."""
    kw = GASES | dict(divergence=[0.0, divergence], wall_radius=0.6)
    off, energy, scattering, both = (
        make_source(energy_straggling=e, scattering=s, **kw)
        for e, s in ((False, False), (True, False), (False, True), (True, True))
    )
    # Losses to the walls and directions follow the scattering
    assert np.array_equal(energy.scrape_grid, off.scrape_grid)
    assert np.array_equal(scattering.scrape_grid, both.scrape_grid)
    assert both.scrape_grid[-1] > off.scrape_grid[-1]
    tilt = energy.divergence_mids[energy.out_grid_inds[:-1]] / 2  # Only that of the divergence
    np.testing.assert_allclose(energy.beam_angle_sigma_out, tilt, atol=1e-12)
    # At one depth the directions are those at the mean energy, or over a spread of energies
    np.testing.assert_allclose(
        scattering.beam_angle_sigma_out, both.beam_angle_sigma_out, rtol=1e-2
    )
    # Energies follow the energy straggling
    assert np.array_equal(scattering.mean_energy_grid, off.mean_energy_grid)
    assert np.array_equal(energy.mean_energy_grid, both.mean_energy_grid)
    assert np.array_equal(energy.beam_energy_sigma_out, both.beam_energy_sigma_out)
    assert np.all(scattering.beam_energy_sigma_out[1:] < energy.beam_energy_sigma_out[1:])


@pytest.mark.parametrize("length", [0.1, 0.4])
def test_scattering_alone_only_turns_the_neutrons(length):
    """Without a wall near, scattering alone gives as many neutrons in each position and energy bin as
    neither part, for a beam that leaves the target and one that stops in it."""
    off, turned = (
        protons(BE, 18.0, length, energy_straggling=False, scattering=s) for s in (False, True)
    )
    (a,), (b,) = off.neutrons.values(), turned.neutrons.values()
    if length == 0.1:  # Where the beam stops, its last step is divided more finely
        np.testing.assert_allclose(b.sum(axis=1), a.sum(axis=1), rtol=1e-9, atol=1e-3)
    assert turned.yield_total == pytest.approx(off.yield_total, rel=1e-5)
    assert not np.allclose(a, b, rtol=1e-3)


@pytest.mark.parametrize("on", ["energy_straggling", "scattering"])
def test_outputs_name_the_part(on, tmp_path):
    source = make_source(**{on: True})  # SMALL_CASE turns both off
    settings = {key: key == on for key in ("energy_straggling", "scattering")}
    source.write_hdf5(tmp_path / "source.h5")
    with h5py.File(tmp_path / "source.h5") as f:
        assert {key: f["inputs"][key][()] for key in settings} == settings
    summary = tomllib.loads(source.get_summary())  # In one of its tables
    (inputs,) = (t for t in summary.values() if "scattering" in t)
    assert {key: inputs[key] for key in settings} == settings
