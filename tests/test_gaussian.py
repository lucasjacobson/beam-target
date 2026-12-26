"""A Gaussian beam (beam_sigma): cut off by the walls, the part beyond scraped; its outputs."""

import tomllib

import h5py
import numpy as np
import pytest
from conftest import make_source
from test_cli import BASE as BASE_INPUT

from beamtarget import load_input
from beamtarget.openmc_source import GAUSSIAN_RADIAL_INTERVALS, gaussian_radial_table
from beamtarget.source import GAUSSIAN_EDGE_SIGMAS

SIGMA = 0.4  # cm; SMALL_CASE's wall is 1 cm, 2.5 sigma, so 4.4% of the beam is cut off


def gaussian(**overrides):
    return make_source(**{"beam_radius_entry": None, "beam_sigma": SIGMA, "divergence": [0.0],
                          **overrides})  # fmt: skip


def tail(a, sigma=SIGMA):
    """Fraction of a round Gaussian beyond radius a."""
    return np.exp(-(a**2) / (2 * sigma**2))


@pytest.fixture(scope="module")
def pair():
    """The same parallel beam, Gaussian and uniform (within the wall: nothing scraped)."""
    return gaussian(), make_source(divergence=[0.0])


def test_tail_beyond_the_wall_is_scraped(pair):
    """The Gaussian beyond the 1 cm wall is scraped in the first step, so the beam left, and
    the yield, are 1 - exp(-a^2 / 2 sigma^2) of the uniform beam's."""
    g, u = pair
    assert g.scrape_grid[0] == 0 and g.scrape_grid[-1] == pytest.approx(tail(1.0), rel=1e-12)
    assert g.current_grid[-1] / u.current_grid[-1] == pytest.approx(1 - tail(1.0), rel=1e-12)
    # The first step is part-scraped, a tiny difference over 100 steps
    assert g.yield_total / u.yield_total == pytest.approx(1 - tail(1.0), rel=1e-3)


def test_power_adds_up(pair):
    g, _ = pair
    assert g.wall_power > 0
    total = g.deposited_power + g.wall_power + g.backstop_power
    assert total == pytest.approx(g.beam_power_entry, rel=1e-12)
    # The tail is scraped in the first step, at its middle's beam energy (here 0.4% below
    # the entry energy)
    assert g.wall_power == pytest.approx(tail(1.0) * g.beam_power_entry, rel=1e-2)
    assert g.wall_power < tail(1.0) * g.beam_power_entry


def test_edge_is_the_wall_or_six_sigma():
    g = gaussian()
    assert np.all(g.radius_grid == 1.0) and np.all(g.radius_mids_out == 1.0)
    free = gaussian(wall_radius=[None])  # No wall: nothing scraped, cut off at 6 sigma
    assert np.all(free.scrape_grid == 0)
    assert np.all(free.radius_grid == pytest.approx(GAUSSIAN_EDGE_SIGMAS * SIGMA))


def test_narrower_wall_downstream():
    """A narrower second wall cuts the beam again, to the Gaussian left within it."""
    g = gaussian(
        length=[20.0, 30.0], pressure=[5.0, 5.0], temperature=[25.0, 25.0],
        wall_radius=[1.0, 0.5], divergence=[0.0, 0.0], position_bins=[2, 3],
        position_substeps=[5, 5],
    )  # fmt: skip
    assert g.scrape_grid[-1] == pytest.approx(tail(0.5), rel=1e-12)
    assert list(g.radius_mids_out) == pytest.approx([1.0, 1.0] + [0.5] * 3, rel=1e-12)
    sdef = g.get_mcnp_sdef()
    assert "rad = fext = d3" in sdef and "ds3 S" in sdef
    assert sdef.count(" A ") == 5  # One table for each output bin


def test_radial_table():
    """The table's density is r exp(-r^2/2 sigma^2); its integral to r is the cut-off
    Gaussian's fraction within r."""
    r, f = gaussian_radial_table(SIGMA, 1.0)
    assert len(r) == GAUSSIAN_RADIAL_INTERVALS + 1 and r[0] == 0 and r[-1] == 1.0
    cdf = np.concatenate(([0], np.cumsum((f[:-1] + f[1:]) / 2 * np.diff(r))))
    exact = (1 - tail(r)) / (1 - tail(1.0))
    np.testing.assert_allclose(cdf / cdf[-1], exact, atol=2e-4)


def test_sdef_card():
    sdef = gaussian().get_mcnp_sdef()
    assert "Gaussian, sigma = 0.4 cm, cut off" in sdef
    assert "  si3   A 0 99i 1.0\n" in sdef and "  sp3   0.00000e+00" in sdef
    assert "rad = d3\n" in sdef  # One distribution: the edge is the same all along
    card = [line for line in sdef.splitlines() if not line.startswith("c")]
    assert max(map(len, card)) <= 80


def test_outputs(tmp_path):
    g = gaussian()
    path = tmp_path / "source.h5"
    g.write_hdf5(path)
    with h5py.File(path) as f:
        assert f.attrs["beam_profile"] == "gaussian"
        assert f.attrs["beam_sigma"] == SIGMA and f.attrs["beam_sigma_units"] == "cm"
        assert f["inputs/beam_profile"][()] == b"gaussian"
    inputs = tomllib.loads(g.get_summary())["inputs"]
    assert inputs["beam_profile"] == "gaussian" and inputs["beam_sigma"] == SIGMA
    assert "beam_radius_entry" not in inputs
    uniform = tomllib.loads(make_source().get_summary())["inputs"]
    assert uniform["beam_profile"] == "uniform" and "beam_sigma" not in uniform


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(beam_sigma=0.0), "beam_sigma must be positive"),
        (dict(beam_radius_entry=0.2), "give one of beam_radius_entry .* and beam_sigma"),
        (dict(beam_sigma=None), "give one of beam_radius_entry .* and beam_sigma"),
    ],
)
def test_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        gaussian(**overrides)


def test_input_file(tmp_path):
    """An input file gives one of beam_radius_entry and beam_sigma, with units."""
    text = BASE_INPUT.replace('beam_radius_entry = "0.2 cm"', 'beam_sigma = "4 mm"')
    text = text.replace('divergence = "30 mrad"', 'divergence = "0 mrad"')
    path = tmp_path / "in.toml"
    path.write_text(text + "\n[cases.a]\n")
    source = load_input(path)["a"]["source"]
    assert source["beam_sigma"] == pytest.approx(0.4) and source["beam_radius_entry"] is None
    path.write_text(text + '\n[cases.a]\nbeam_radius_entry = "2 mm"\n')
    source = load_input(path)["a"]["source"]  # The case's own setting wins over [defaults]
    assert source["beam_radius_entry"] == pytest.approx(0.2) and source["beam_sigma"] is None


# --- Divergence ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        dict(wall_radius=[2.0, 2.0, 1.0]),
        dict(wall_radius=[2.0, 0.5, 3.0]),  # The beam spreads again past the aperture
        dict(wall_radius=[2.0, 1.5, 1.2], beam_wobble_radius=0.5),
        dict(wall_radius=[None] * 3, beam_wobble_radius=0.0, beam_max_radius=0.9),
    ],
    ids=["one wall", "aperture", "wobbled", "maximum radius"],
)
def test_divergence_matches_single_particles(overrides):
    """A diverging Gaussian beam against particles that move in straight lines, each at an angle
    in step with its distance from the center of the beam, 1 sigma of it at the divergence."""
    s = gaussian(
        length=[10.0, 10.0, 30.0], pressure=[5.0] * 3, temperature=[25.0] * 3,
        divergence=[20.0] * 3, position_bins=[5] * 3, position_substeps=[10] * 3,
        energy_straggling=False, scattering=False, **overrides,
    )  # fmt: skip
    growth = 0.02 * s.x_grid
    np.testing.assert_allclose(s.sigma_grid, SIGMA + growth, rtol=1e-12)
    wobble = overrides.get("beam_wobble_radius", 0.0)
    offset = np.random.default_rng(1).normal(scale=SIGMA, size=(400_000, 2))
    center = np.array([wobble, 0.0])
    entry = np.linalg.norm(center + offset, axis=1)
    offset = offset[entry < overrides.get("beam_max_radius", np.inf)]
    alive = np.ones(len(offset), dtype=bool)
    for grown, wall in zip(growth[1:], s.wall_grid[1:], strict=True):
        r = np.linalg.norm(center + offset * (1 + grown / SIGMA), axis=1)
        alive &= r < wall
    assert 1 - s.scrape_grid[-1] == pytest.approx(alive.mean(), abs=0.004)
    assert s.radius_grid[-1] >= r[alive].max() * 0.99
    radius, f = gaussian_radial_table(s.sigma_grid[-1], s.radius_grid[-1], wobble, 20000)
    rms = np.sqrt(np.sum(f * radius**2) / np.sum(f))
    assert rms == pytest.approx(np.sqrt(np.mean(r[alive] ** 2)), rel=0.01)


def test_divergence_is_one_sigma_of_the_directions():
    """The divergence of a Gaussian beam is 1 sigma in each plane; of a uniform one, its edge."""
    kw = dict(energy_straggling=True, scattering=True, wall_radius=[50.0])
    g = [gaussian(divergence=[d], **kw).beam_angle_sigma_out for d in (0.0, 100.0)]
    assert np.sqrt(g[1] ** 2 - g[0] ** 2) == pytest.approx(0.1, rel=1e-6)
    # So a uniform beam that diverges twice as much has the same directions
    u = make_source(divergence=[200.0], **kw).beam_angle_sigma_out
    np.testing.assert_allclose(u, g[1], rtol=1e-9)


def test_scattered_beam_is_not_cut_again_past_an_aperture():
    """Past a narrow wall, in one it cannot reach, scattering spreads the beam but loses none."""
    s = gaussian(
        length=[10.0, 10.0, 30.0], pressure=[5.0] * 3, temperature=[25.0] * 3,
        divergence=[0.0] * 3, position_bins=[5] * 3, position_substeps=[10] * 3,
        wall_radius=[2.0, 0.5, 50.0], energy_straggling=True, scattering=True,
    )  # fmt: skip
    assert s.scrape_grid[-1] == pytest.approx(s.scrape_grid[200 // 2], rel=1e-9)
    assert s.radius_grid[-1] > 0.5


# --- Wobbled beams and a maximum radius -------------------------------------------------------


def test_no_wobble_is_the_plain_gaussian():
    r, f = gaussian_radial_table(SIGMA, 1.0)
    r0, f0 = gaussian_radial_table(SIGMA, 1.0, wobble=0.0)
    np.testing.assert_array_equal(f, f0)
    np.testing.assert_allclose(f, r * tail(r), rtol=1e-15)
    # The numerical fraction within a radius, for a tiny wobble, against the exact one
    g = gaussian(beam_wobble_radius=1e-9)
    radii = np.array([0.1, 0.4, 0.8, 1.2, 2.0, np.inf])
    np.testing.assert_allclose(g.beam_radial_cdf(radii), 1 - tail(radii), atol=1e-8)


@pytest.mark.parametrize("wobble", [0.2, 0.8, 3.0])
def test_wobbled_profile(wobble):
    """A Gaussian wobbled around a circle of radius r0 has <r^2> = r0^2 + 2 sigma^2; it peaks
    near r0 when r0 is several sigma."""
    edge = wobble + 12 * SIGMA
    r, f = gaussian_radial_table(SIGMA, edge, wobble=wobble, intervals=20000)
    mean_r2 = np.sum((f * r**2)[1:] + (f * r**2)[:-1]) / np.sum(f[1:] + f[:-1])
    assert mean_r2 == pytest.approx(wobble**2 + 2 * SIGMA**2, rel=1e-6)
    if wobble > 2 * SIGMA:
        assert r[np.argmax(f)] == pytest.approx(wobble, abs=0.1 * SIGMA)


def test_large_wobble_does_not_overflow():
    """I0 overflows at 710; the table uses I0(x) exp(-x)."""
    r, f = gaussian_radial_table(0.01, 10.0, wobble=5.0)
    assert np.all(np.isfinite(f)) and r[np.argmax(f)] == pytest.approx(5.0, abs=0.1)


def test_max_radius_renormalizes():
    """All of the current lies within beam_max_radius: inside a wider wall nothing is
    scraped, so the neutrons equal the uniform beam's; only where they start differs."""
    g = gaussian(beam_wobble_radius=0.2, beam_max_radius=0.8)
    u = make_source(divergence=[0.0])
    assert np.all(g.scrape_grid == 0) and np.all(g.radius_mids_out == 0.8)
    assert g.yield_total == pytest.approx(u.yield_total, rel=1e-12)
    assert g.wall_power == 0


def test_wall_inside_max_radius_scrapes():
    """A wall inside beam_max_radius scrapes the part between them: 1 - F(a) / F(c)."""
    g = gaussian(beam_wobble_radius=0.2, beam_max_radius=1.5)  # The wall is at 1 cm
    F = g.beam_radial_cdf
    assert g.scrape_grid[-1] == pytest.approx(1 - F(1.0) / F(1.5), rel=1e-9)
    assert 0 < g.scrape_grid[-1] < 1 - F(1.0)  # Less than without the maximum radius
    assert np.all(g.radius_mids_out == 1.0)


def test_wobbled_outputs(tmp_path):
    g = gaussian(beam_wobble_radius=0.25, beam_max_radius=0.9)
    sdef = g.get_mcnp_sdef()
    assert "sigma = 0.4 cm, wobbled at 0.25 cm, cut off" in sdef and "A 0 99i 0.9\n" in sdef
    path = tmp_path / "source.h5"
    g.write_hdf5(path)
    with h5py.File(path) as f:
        assert f.attrs["beam_wobble_radius"] == 0.25
    inputs = tomllib.loads(g.get_summary())["inputs"]
    assert inputs["beam_wobble_radius"] == 0.25 and inputs["beam_max_radius"] == 0.9
    plain = tomllib.loads(gaussian().get_summary())["inputs"]
    assert plain["beam_wobble_radius"] == 0.0 and "beam_max_radius" not in plain


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(beam_wobble_radius=-0.1), "beam_wobble_radius must not be negative"),
        (dict(beam_max_radius=0.0), "beam_max_radius must be positive"),
        (dict(beam_sigma=None, beam_radius_entry=0.2, beam_wobble_radius=0.1),
         "beam_wobble_radius and beam_max_radius are for a Gaussian beam"),
        (dict(beam_sigma=None, beam_radius_entry=0.2, beam_max_radius=0.5),
         "beam_wobble_radius and beam_max_radius are for a Gaussian beam"),
    ],
)  # fmt: skip
def test_wobble_and_max_radius_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        gaussian(**overrides)


def test_wobble_and_max_radius_in_input_file(tmp_path):
    text = BASE_INPUT.replace('beam_radius_entry = "0.2 cm"', 'beam_sigma = "4 mm"')
    text = text.replace('divergence = "30 mrad"', 'divergence = "0 mrad"')
    path = tmp_path / "in.toml"
    path.write_text(text + '\n[cases.a]\nbeam_wobble_radius = "3 mm"\nbeam_max_radius = "0.9 cm"\n')
    source = load_input(path)["a"]["source"]
    assert source["beam_wobble_radius"] == pytest.approx(0.3)
    assert source["beam_max_radius"] == pytest.approx(0.9)
