"""Sources of particles other than neutrons: photons and light ions, from evaluated data."""

import h5py
import numpy as np
import pytest
from conftest import assert_counts_match
from regression_cases import BE, C12, LI7, LIBRARIES, W184, unpacked_library

from beamtarget import BeamTarget, Region, endf, load_input, openmc_source, run_case
from beamtarget.endf import (
    GROUND_STATES,
    ParticleProduction,
    _Channel,
    _Continuum,
    _drop_placeholders,
    _Recoil,
)
from beamtarget.material import dt_gas
from beamtarget.nuclear import PARTICLES, nuclear_mass, two_body_energy_range
from beamtarget.plots import _plot_label
from beamtarget.units import KEV, MEV, MILLIAMPERE
from beamtarget.view import read_surfaces
from beamtarget.webview import surface_page

ENDFB, FENDL, TENDL = "ENDF-B-VIII.1", "FENDL-3.2c", "TENDL-2025"
LIB_BE = str(LIBRARIES / ENDFB)  # Its beryllium files are not compressed
# The two evaluations with photons in MF=12 to 15
HE3_LI7 = LIBRARIES / ENDFB / "helium3s" / "h-003_Li_007.endf"
P_T = LIBRARIES / ENDFB / "protons" / "p-001_H_003.endf"
BE9 = LIBRARIES / ENDFB / "protons" / "p-004_Be_009.endf"

# MCNP 6.3 with the same evaluation (its .32h data): photons created by proton reactions
# ("tabular sampling") per 30 MeV proton in thick 12C, with a 1.3% statistical error
MCNP_C12_PHOTONS = 5.4083e-3
# The same per 18 MeV proton in thick 9Be (ENDF/B-VII.0, the same evaluation as
# ENDF/B-VIII.1), with 4.2%, 2.1%, and 0.8% statistical errors
MCNP_BE9 = {"photon": 2.646e-4, "deuteron": 4.131e-3, "alpha": 2.669e-2}


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    directory = tmp_path_factory.mktemp("libraries")
    return lambda name: str(unpacked_library(name, directory))


def thick(material, beam, energy, nuclear_data, particle, **kw):
    settings = dict(
        name="test",
        regions=[Region(material, wall_radius=10.0, position_bins=10)],
        beam_energy_entry=energy * MEV,
        beam_energy_backstop=10 * KEV,
        beam_current=1 * MILLIAMPERE,
        beam_radius_entry=0.1,
        angle_bin_width=10.0,
        energy_bin_width=0.1 * MEV,
        beam=beam,
        particle=particle,
        nuclear_data=nuclear_data,
    )
    return BeamTarget(**settings | kw)


@pytest.fixture(scope="module")
def be_photons():
    """3.56 MeV photons (6Li*, from 9Be(p,a)) of 18 MeV protons on thick beryllium."""
    return thick(BE, "proton", 18.0, [LIB_BE], "photon")


# --- The kinematics and binning of photons ---------------------------------------------------


def photon_bins(dist, frame="cm", beta=0.05, angle_edges=None, cells=180, width=0.01, top=6.0):
    angle_edges = np.linspace(0, 180, 19) if angle_edges is None else angle_edges
    edges = np.arange(int(round(top / width)) + 1) * width
    grid = (angle_edges, edges, width, (len(angle_edges) - 1, len(edges) - 1))
    gamma = 1 / np.sqrt(1 - beta**2)
    out = ParticleProduction._bin_photons(dist, 1.0, 1.0, frame, beta, gamma, cells, grid)
    return angle_edges, edges, out


def isotropic_line(E):
    none = np.empty(0)
    line = _Continuum(np.array([E]), np.array([1.0]), 1, "isotropic", np.empty((1, 0)))
    return _Continuum(none, none, 1, "isotropic", np.empty((0, 0)), line)


def test_photon_line_doppler_shift_and_aberration():
    """An isotropic line in a CM moving at beta: the lab angular distribution is
    (1 - beta^2) / (2 (1 - beta mu)^2) and the energy at a lab cosine mu is
    E sqrt(1 - beta^2) / (1 - beta mu), both exact."""
    beta, E = 0.05, 4.0
    angles, edges, out = photon_bins(isotropic_line(E), beta=beta)
    mu = np.cos(np.radians(angles))
    cumulative = (1 - beta**2) / (2 * beta * (1 - beta * mu))
    assert np.allclose(out.sum(axis=1), cumulative[:-1] - cumulative[1:], rtol=1e-12)
    mids = (edges[:-1] + edges[1:]) / 2
    for j, spectrum in enumerate(out):
        filled = np.flatnonzero(spectrum)
        high, low = E * np.sqrt(1 - beta**2) / (1 - beta * mu[j : j + 2])
        assert edges[filled[0]] <= low + 1e-9 and edges[filled[-1] + 1] >= high - 1e-9
        assert filled[-1] - filled[0] <= (high - low) / 0.01 + 1
        assert low - 0.01 < np.average(mids, weights=spectrum) < high + 0.01


def test_photon_line_in_the_lab_stays_in_its_bin():
    """Also exactly on a bin edge, where it goes in the bin above."""
    for E, k in [(4.439, 443), (0.3, 30), (5.7, 570)]:
        _, _, out = photon_bins(isotropic_line(E), frame="lab")
        assert np.flatnonzero(out.sum(axis=0)).tolist() == [k]
        assert out.sum() == pytest.approx(1)


@pytest.mark.parametrize("bins", [7, 18, 36, 180])
def test_photon_continuum_has_no_angular_stripes(bins):
    """The photons per steradian change smoothly from bin to bin, for any angle bins."""
    flat = _Continuum(np.array([0.0, 5.0]), np.array([0.2, 0.2]), 2, "isotropic", np.empty((2, 0)))
    angles, _, out = photon_bins(flat, angle_edges=np.linspace(0, 180, bins + 1), beta=0.04)
    per_sr = out.sum(axis=1) / -np.diff(np.cos(np.radians(angles)))
    assert out.sum() == pytest.approx(1, rel=1e-12)
    assert np.all(np.diff(per_sr) < 0)  # Forward peaked by the boost, steadily


@pytest.mark.parametrize("lep, expected", [(1, [0.5, 0.5, 0, 0]), (2, [3 / 7, 3 / 7, 1 / 7, 0])])
def test_photon_continuum_is_integrated_exactly(lep, expected):
    if lep == 1:
        energies, f0 = np.array([0.0, 2.0]), np.array([0.5, 0.0])
    else:
        energies, f0 = np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.25, 0.5, 0.25, 0.0])
    dist = _Continuum(energies, f0, lep, "isotropic", np.empty((len(energies), 0)))
    _, _, out = photon_bins(dist, frame="lab", width=1.0, top=4.0)
    assert np.allclose(out.sum(axis=0), expected, atol=1e-12)


def test_photon_legendre_anisotropy():
    """f(mu) = 1/2 + 3/2 a1 mu, for a line and for a continuum (coefficients as densities)."""
    a1 = 0.2
    E, f0 = np.array([1.0, 3.0]), np.array([0.5, 0.5])
    one = np.array([1.0])
    line = _Continuum(np.array([2.0]), one, 1, "legendre", one[:, None] * a1)
    none = _Continuum(np.empty(0), np.empty(0), 1, "legendre", np.empty((0, 1)), line)
    for dist in (none, _Continuum(E, f0, 2, "legendre", f0[:, None] * a1)):
        angles, _, out = photon_bins(dist, frame="lab")
        mu = np.cos(np.radians(angles))
        F = mu / 2 + 0.75 * a1 * mu**2
        assert np.allclose(out.sum(axis=1), F[:-1] - F[1:], rtol=1e-12)


def test_photons_mix_as_the_evaluation_says():
    """Each interval of incident energies by its own code: 1 keeps the lower distribution, 2
    mixes them, and 22 stretches the continuum."""
    dists = [
        _Continuum(np.array([0.0, top]), np.ones(2) / top, 2, "isotropic", np.empty((2, 0)))
        for top in (1.0, 2.0, 3.0, 4.0)
    ]
    c = _Channel(5, 1, None, None, "lab", np.arange(1.0, 5.0), dists, np.array([1, 2, 22]))
    assert c.mixture(1.5) == [(1.0, dists[0], 1.0)]
    assert c.mixture(2.5) == [(0.5, dists[1], 1.0), (0.5, dists[2], 1.0)]
    assert c.mixture(3.5) == [(0.5, dists[2], 3.5 / 3), (0.5, dists[3], 3.5 / 4)]


# --- Reading evaluations ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, particle, energy",
    [
        (f"{ENDFB}/protons/p-004_Be_009.endf", "photon", 18.0),  # Line and continuum
        (f"{ENDFB}/protons/p-004_Be_009.endf", "alpha", 18.0),  # Kalbach-Mann
        (f"{ENDFB}/protons/p-074_W_184.endf", "photon", 40.0),  # Histogram, CM
        (f"{ENDFB}/protons/p-074_W_184.endf", "deuteron", 40.0),
        (f"{FENDL}/proton/p_0625_6-C-12.endf", "photon", 30.0),  # Histogram incident energies
        (f"{FENDL}/proton/p_0328_3-Li-7.endf", "photon", 10.0),  # Lines only
        (f"{FENDL}/proton/p_0328_3-Li-7.endf", "alpha", 5.0),  # Two-body and its recoil
        (f"{FENDL}/deuteron/d_0425_4-Be-9.endf", "triton", 18.0),  # Lab-frame tables
        (f"{TENDL}/h/h-Li007.tendl", "photon", 25.0),  # 100 lines
        (f"{TENDL}/h/h-Li007.tendl", "helion", 60.0),
    ],
)
def test_lab_spectrum_conserves_the_total(path, particle, energy, library):
    name, rest = path.split("/", 1)
    x = ParticleProduction(f"{library(name)}/{rest}", particle)
    edges = np.arange(np.ceil(x.max_lab_energy(energy) / 0.1) + 1) * 0.1
    out, total = x.lab_spectrum(energy, np.arange(0, 181, 10.0), edges)
    assert total > 0
    assert total == pytest.approx(x.production_cross_section(energy), rel=1e-9)
    assert out.sum() == pytest.approx(total, rel=1e-9)
    assert np.all(out >= 0)


def test_neutron_reading_is_the_default(library):
    path = f"{library(ENDFB)}/protons/p-004_Be_009.endf"
    assert ParticleProduction(path).particle is PARTICLES["neutron"]


def test_recoil_of_a_two_body_reaction(library):
    """7Li(p,a)4He: the two alphas leave back to back in the CM, so their energies add up to
    the beam energy plus Q (17.35 MeV), a mean of half that each."""
    x = ParticleProduction(f"{library(FENDL)}/proton/p_0328_3-Li-7.endf", "alpha")
    first, second = [c for c in x.channels if c.mt == 800]
    a, b = first.distributions[3], second.distributions[3]
    assert isinstance(b, _Recoil)
    mu = np.linspace(-1, 1, 9)
    assert np.allclose(b.cumulative(mu), 1 - a.cumulative(-mu))
    E = 3.0
    edges = np.arange(0, 22, 0.01)
    x.channels = [first, second]
    out, sigma = x.two_body_spectrum([E], [1.0], [0], 1, [0.0, 180.0], edges)
    mean = np.sum(out[0].sum(axis=0) * (edges[:-1] + edges[1:]) / 2) / sigma[0]
    Q = nuclear_mass(1, 1) + nuclear_mass(3, 7) - 2 * nuclear_mass(2, 4)
    assert Q == pytest.approx(17.346, abs=0.002)
    assert mean == pytest.approx((E + Q) / 2, abs=0.005)


def test_two_body_kinematics_of_a_photon():
    """D(p,g)3He: a photon of about Q + 2/3 of the beam energy (massless kinematics)."""
    m1, m2, m4 = nuclear_mass(1, 1), nuclear_mass(1, 2), nuclear_mass(2, 3)
    low, high = two_body_energy_range(1.0, m1, m2, 0.0, m4)
    assert 0 < low < high
    assert (low + high) / 2 == pytest.approx(m1 + m2 - m4 + 2 / 3, abs=0.02)


@pytest.mark.parametrize("name", ["proton", "deuteron", "triton", "helion", "alpha"])
def test_kalbach_slope_matches_openmc(name, monkeypatch, library):
    """The slope for every emitted light ion against OpenMC's, which takes only neutrons as
    the beam: compare the emission side, for a neutron-like beam of the same formula."""
    kalbach = pytest.importorskip("openmc.data.kalbach_mann")
    x = ParticleProduction(f"{library(ENDFB)}/protons/p-074_W_184.endf", name)
    from beamtarget.nuclear import Beam

    monkeypatch.setitem(endf.BEAMS, "n", Beam("n", "neutron", 0, 1, charge=0))
    monkeypatch.setitem(endf.KALBACH_M, "n", 1.0)
    monkeypatch.setitem(endf.BREAKUP_ENERGY, (0, 1), 0.0)
    x.beam, x.awi = "n", 1.0
    for E_a, E_b in [(20.0, 5.0), (60.0, 30.0)]:
        theirs = kalbach.kalbach_slope(E_a * 1e6, E_b * 1e6, 1, PARTICLES[name].zap, 74184)
        assert x.kalbach_slope(E_a, E_b) == pytest.approx(theirs, rel=2e-3)


def test_silent_fraction(library):
    """9Be(p,n) to excited levels of 9B gives no photon data; the ground state (MT=50) has no
    photons to give."""
    x = ParticleProduction(f"{library(ENDFB)}/protons/p-004_Be_009.endf", "photon")
    levels = sum(float(x.parts[mt](18e6)[0]) for mt in range(51, 56))
    assert 50 in GROUND_STATES
    assert x.silent_fraction(18.0) == pytest.approx(levels / float(x.nonelastic(18e6)[0]))


def test_placeholder_photons_are_left_out():
    """A spectrum of one bin near 0 keV with no lines is a placeholder: next to a real one, that
    one is used instead; elsewhere the photons are not known."""
    none = np.empty((2, 0))
    fake = _Continuum(np.array([0.0, 1.5e-3]), np.array([1 / 1.5e-3, 0.0]), 1, "isotropic", none)
    real, other = isotropic_line(4.44), isotropic_line(1.0)
    with_lines = _Continuum(fake.energies, fake.f0, 1, "isotropic", none, real.lines)
    assert fake.is_placeholder
    assert not (real.is_placeholder or with_lines.is_placeholder)

    def drop(*dists, unit_base=True):
        incident = np.arange(1.0, len(dists) + 1)
        incident, dists, unit_base, gaps = _drop_placeholders(incident, list(dists), unit_base)
        return list(incident), dists, unit_base, gaps

    assert drop(real, other) == ([1, 2], [real, other], True, [])
    assert drop(fake, real, other) == ([2, 3], [real, other], True, [])  # At the threshold
    assert drop(fake, fake, real)[0::3] == ([3], [(0, 2)])
    assert drop(real, fake, other)[0::3] == ([1, 3], [])
    assert drop(real, fake, fake, other)[0::3] == ([1, 4], [(2, 3)])
    assert drop(real, fake)[0::3] == ([1], [(2, np.inf)])
    assert drop(fake, fake)[3] == [(0, np.inf)]
    codes = drop(real, fake, other, real, unit_base=np.array([1, 22, 2]))[2]
    assert list(codes) == [1, 2]


def test_placeholder_photons_of_an_evaluation(library):
    """TENDL-2025's helion + 7Li gives 7Li(h,n) no photon energies up to 7 MeV."""
    x = ParticleProduction(f"{library(TENDL)}/h/h-Li007.tendl", "photon")
    (channel,) = (c for c in x.channels if c.mt == 4)
    assert channel.gaps == [(0.0, 7.0)]
    assert channel.production(6.9) == 0 < channel.production(7.0)
    assert channel.xs(6.9e6)[0] > 0
    assert 0.6 < x.placeholder_fraction(5.0) < 0.8
    assert 0 < x.placeholder_fraction(15.0, 5.0) < x.placeholder_fraction(5.0)
    assert x.placeholder_fraction(40.0) == 0
    edges = np.linspace(0, 30, 15001)  # 2 keV
    spectrum, total = x.lab_spectrum(5.0, [0, 180], edges)
    assert spectrum.sum() == pytest.approx(total)
    assert spectrum[0, 0] < 1e-3 * total
    neutrons = ParticleProduction(f"{library(TENDL)}/h/h-Li007.tendl")
    assert neutrons.placeholder_fraction(5.0) == 0


# --- Cases -----------------------------------------------------------------------------------


def test_lithium_line(library):
    """10 MeV protons on 7Li: 0.478 MeV photons of its first excited state, isotropic."""
    s = thick(LI7, "proton", 10.0, [library(FENDL)], "photon")
    ((key, photons),) = s.neutrons.items()
    assert key == "p7Li_xg" and s.reactions[key].label == "7Li(p,xg)"
    spectrum = photons.sum(axis=(0, 1))
    assert spectrum[4] > 0.99 * spectrum.sum()  # 0.4 to 0.5 MeV


def test_mcnp_photon_yield(library):
    s = thick(C12, "proton", 30.0, [library(FENDL)], "photon")
    assert s.yield_total / s.particle_rate == pytest.approx(MCNP_C12_PHOTONS, rel=0.04)


@pytest.mark.parametrize("particle", list(MCNP_BE9))
def test_mcnp_beryllium_yields(particle):
    s = thick(BE, "proton", 18.0, [LIB_BE], particle)
    tolerance = 0.1 if particle == "photon" else 0.05
    assert s.yield_total / s.particle_rate == pytest.approx(MCNP_BE9[particle], rel=tolerance)


def test_beam_does_not_depend_on_the_particle(be_photons):
    neutrons = thick(BE, "proton", 18.0, [LIB_BE], "neutron")
    assert np.array_equal(neutrons.survival_grid, be_photons.survival_grid)
    assert neutrons.length == be_photons.length
    assert neutrons.yield_total != be_photons.yield_total


def test_yield_total_is_the_particles():
    s = thick(BE, "proton", 18.0, [LIB_BE], "photon", beam_current=None, yield_total=1e12)
    assert s.yield_total == pytest.approx(1e12, rel=1e-9)
    assert ("yield_total", s.yield_total, "photons/s") in s.get_results()


def test_position_mesh_check_uses_the_particle(library):
    """Alpha lines of 7Li(p,a) move with the beam energy and are checked as alphas."""
    s = thick(LI7, "proton", 10.0, [library(FENDL)], "alpha", energy_bin_width=0.02 * MEV)
    assert any("alpha lines move" in w for w in s.warnings)


def test_unknown_particle():
    with pytest.raises(ValueError, match="particle must be one of"):
        thick(BE, "proton", 18.0, [LIB_BE], "muon")


def test_built_in_data_give_only_neutrons():
    gas = Region(dt_gas(0.5), length=10.0, density=1e-5, wall_radius=1.0, position_bins=5)
    with pytest.raises(ValueError, match="no photons are produced.*built-in DROSG data"):
        thick(gas.material, "deuteron", 0.3, ["drosg"], "photon", regions=[gas],
              beam_energy_backstop=None)  # fmt: skip


def test_evaluation_without_the_particle():
    """The alpha + 9Be evaluation gives no photons, so there is nothing to make a source of."""
    with pytest.raises(ValueError, match="no photons are produced"):
        thick(BE, "alpha", 10.0, [LIB_BE], "photon")


def test_isotope_without_the_particle_warns():
    """In a target of 9Be and C, only 9Be has photon data here."""
    from beamtarget import Material

    mixed = Material("Be2C", "solid", atoms={"Be": 2, "12C": 1}, density=1.9)
    s = thick(mixed, "proton", 18.0, ["drosg", LIB_BE], "photon")
    assert any(w.startswith("no photons from 12C") for w in s.warnings)
    assert any("no photon data for channels making up" in w for w in s.warnings)


def test_first_evaluation_with_the_particle_is_used(library, tmp_path):
    """An evaluation whose photons are in a form that is not read is passed over for the next
    library's, saying why."""
    directory = tmp_path / "library" / "helium3s"
    directory.mkdir(parents=True)
    text = HE3_LI7.read_text()
    head = " 3.007000+3 6.955734+0          1          0          1          0"
    line = next(x for x in text.splitlines() if x.startswith(head) and x[70:75] == "12802")
    changed = line.replace("          1          0          1", "          2          0          1")
    (directory / HE3_LI7.name).write_text(text.replace(line, changed))
    s = thick(LI7, "helion", 15.0, [str(tmp_path / "library"), library(TENDL)], "photon")
    (reaction,) = s.reactions.values()
    assert reaction.path.endswith("h-Li007.tendl")
    assert "LO=2" in s.unsupported_data[(3, 7)][0]
    assert any("not supported" in w and "LO=2" in w and "TENDL-2025" in w for w in s.warnings)
    s = thick(LI7, "helion", 15.0, [library(ENDFB), library(TENDL)], "photon")
    assert next(iter(s.reactions.values())).path.endswith("h-003_Li_007.endf")


def test_evaluation_with_placeholder_photons(library):
    """An evaluation with placeholders for most photons is passed over if another library has
    some, and else used without them; both with a warning."""
    s = thick(LI7, "helion", 5.0, [library(TENDL), library(ENDFB)], "photon")
    assert next(iter(s.reactions.values())).path.endswith("h-003_Li_007.endf")
    (message,) = (w for w in s.warnings if "placeholders" in w)
    assert "h-Li007.tendl" in message and "is used instead" in message
    s = thick(LI7, "helion", 5.0, [library(TENDL)], "photon")
    assert next(iter(s.reactions.values())).path.endswith("h-Li007.tendl")
    (message,) = (w for w in s.warnings if "placeholders" in w)
    assert "they are left out" in message
    # At 15 MeV most reactions have photons, but not as the beam slows down
    s = thick(LI7, "helion", 15.0, [library(TENDL), library(ENDFB)], "photon")
    assert next(iter(s.reactions.values())).path.endswith("h-Li007.tendl")
    assert any("they are left out" in w for w in s.warnings)
    s = thick(LI7, "helion", 15.0, [library(TENDL)], "neutron")
    assert not any("placeholders" in w for w in s.warnings)


def test_photon_lines_from_multiplicities():
    """3He + 7Li -> 4He + 6Li*(3.56 MeV): one 3.562 MeV photon per reaction (MF=12, LF=2)."""
    x = ParticleProduction(HE3_LI7, "photon")
    (channel,) = x.channels
    assert channel.mt == 802 and channel.partner is not None
    assert list(channel.distributions[0].lines.energies) == [3.562]
    assert x.production_cross_section(15.0) == pytest.approx(channel.xs(15e6)[0], rel=1e-12)
    assert ParticleProduction(HE3_LI7, "alpha").channels  # Read as before


def simulated_decays(beam, target, ejectile, m4, line, E, cosines, rng):
    """Lab angles [deg] and energies [MeV] of photons (line [MeV]) emitted isotropically by
    nuclei of mass m4 [MeV] moving opposite ejectiles at the given CM cosines."""
    n = len(cosines)
    m1, m2, m3 = nuclear_mass(*beam), nuclear_mass(*target), nuclear_mass(*ejectile)
    s = (m1 + m2) ** 2 + 2 * m2 * E
    p = np.sqrt((s - (m3 + m4) ** 2) * (s - (m3 - m4) ** 2) / (4 * s))
    b, g = p / np.hypot(p, m4), np.hypot(p, m4) / m4

    def directions(z):
        phi, r = 2 * np.pi * rng.random(n), np.sqrt(1 - z**2)
        return np.stack((r * np.cos(phi), r * np.sin(phi), z))

    v = directions(-cosines)
    k = line * directions(2 * rng.random(n) - 1)  # Momentum, in the frame of the nucleus
    along = np.sum(k * v, axis=0)
    k_z = k[2] + v[2] * ((g - 1) * along + g * b * line)  # In the CM
    energy = g * (line + b * along)
    beta = np.sqrt(E * (E + 2 * m1)) / (E + m1 + m2)
    gamma = 1 / np.sqrt(1 - beta**2)
    lab = gamma * (energy + beta * k_z)
    return np.degrees(np.arccos(np.clip(gamma * (k_z + beta * energy) / lab, -1, 1))), lab


@pytest.mark.parametrize("reaction", ["9Be(p,a)6Li*", "7Li(h,a)6Li*"])
def test_lines_are_broadened_by_the_recoil(reaction):
    """The 3.56 MeV line of 6Li* in flight, against a simulation of its decay: isotropic nuclei
    (the lumped channel of p + 9Be), and nuclei with the angular distribution of the 4He."""
    rng, n = np.random.default_rng(1), 2_000_000
    if reaction == "9Be(p,a)6Li*":
        x, E, beam, target = ParticleProduction(BE9, "photon"), 16.0, (1, 1), (4, 9)
        line = 3.5629
        m4 = nuclear_mass(3, 6) + line
        cosines = 2 * rng.random(n) - 1
    else:
        x, E, beam, target = ParticleProduction(HE3_LI7, "photon"), 15.0, (2, 3), (3, 7)
        line, (channel,) = 3.562, x.channels
        m4 = nuclear_mass(*beam) + nuclear_mass(*target) - nuclear_mass(2, 4) - channel.q
        incident, dists = channel.partner
        k = np.searchsorted(incident, E, side="right") - 1
        t = (E - incident[k]) / (incident[k + 1] - incident[k])
        grid = np.linspace(-1, 1, 20001)
        F = (1 - t) * dists[k].cumulative(grid) + t * dists[k + 1].cumulative(grid)
        cosines = np.interp(rng.random(n), F, grid)
    theta, energy = simulated_decays(beam, target, (2, 4), m4, line, E, cosines, rng)
    angles, edges = np.linspace(0, 180, 19), np.arange(0, 4.0001, 0.02)
    out, total = x.lab_spectrum(E, angles, edges)
    # Between 3.2 and 3.96 MeV: p + 9Be has a faint continuum too, about 1e-4 of the photons
    lines = slice(160, 198)
    counts, _, _ = np.histogram2d(theta, energy, (angles, edges[160:199]))
    assert counts.sum() == n
    assert out[:, lines].sum() == pytest.approx(total, rel=3e-4)
    assert_counts_match(counts, out[:, lines], reaction)
    assert x.max_lab_energy(E) >= energy.max()


def test_recoil_is_only_used_where_it_is_known():
    """No broadening in a lumped channel but for the line known to come from one reaction, in a
    channel that emits several particles, or below the threshold of the level."""
    x = ParticleProduction(BE9, "photon")
    lines = _Continuum(np.array([3.5629, 2.0]), np.ones(2), 1, "isotropic", np.zeros((2, 0)))

    def speeds(mt, E, frame="cm"):
        channel = _Channel(mt, 1, None, None, frame, None, None, False)
        return x._recoil_speeds(channel, lines, E)

    assert speeds(5, 18.0)[0] == pytest.approx(0.0458, abs=1e-4) and speeds(5, 18.0)[1] == 0
    assert np.all(speeds(28, 18.0) == 0)  # (p,np)
    assert np.all(speeds(107, 18.0, "lab") == 0)
    fast, faster = speeds(107, 18.0)  # A lower level leaves the nucleus faster
    assert 0 < fast < faster
    assert speeds(107, 1.5)[0] == 0 and speeds(107, 1.5)[1] > 0


def test_long_lived_lines_come_from_nuclei_at_rest():
    """16O at 6.13 MeV lives 27 ps, long enough to stop in a solid: its line, from (p,p') or a lumped
    channel, is then at its own energy at every angle, and in a gas it is shifted. The
    others of the same channel (here 6.9 MeV) are not affected."""
    x = ParticleProduction(BE9, "photon")
    x.target, x.awr = (8, 16), 15.8575
    none = np.zeros(0)
    lines = _Continuum(np.array([6.1299, 6.9171]), np.array([0.7, 0.3]), 1, "isotropic",
                       np.zeros((2, 0)))  # fmt: skip
    dist = _Continuum(none, none, 1, "isotropic", np.zeros((0, 0)), lines)

    class Channel(_Channel):
        def production(self, E):
            return 2.0

        def mixture(self, E):
            return [(1.0, dist, 1.0)]

    angles, edges = np.linspace(0, 180, 7), np.arange(0, 8.0001, 0.02)
    for mt in (103, 5, 4):  # (p,p') and a lumped channel can leave 16O; (p,n) leaves 16F
        x.channels = [Channel(mt, 1, None, None, "cm", None, None, False)]
        gas, total = x.lab_spectrum(18.0, angles, edges)
        solid, same = x.lab_spectrum(18.0, angles, edges, solid=True)
        assert total == same == pytest.approx(2.0) and solid.sum() == pytest.approx(2.0)
        still = solid[:, 306]
        if mt != 4:
            assert still.sum() == pytest.approx(1.4)
            sizes = -np.diff(np.cos(np.radians(angles))) / 2
            assert still == pytest.approx(1.4 * sizes)
            assert np.all(gas[[0, -1], 306] < 0.1 * still[[0, -1]])  # Shifted away
            assert solid[:, 325:].sum() == pytest.approx(gas[:, 325:].sum(), rel=0.02)
        else:
            assert np.array_equal(solid, gas)


@pytest.mark.parametrize("E", [0.1, 5.0, 20.0])
def test_capture_photon_follows_the_kinematics(E):
    """T(p,g)4He: one photon per capture, at the energy of the two-body kinematics (the file's
    own spectrum, in MF=15, is 1.2 MeV too high at 20 MeV)."""
    x = ParticleProduction(P_T, "photon")
    (channel,) = x.channels
    assert channel.mt == 102 and channel.law == 2
    angles, edges = np.linspace(0, 180, 181), np.arange(18.0, 38.0001, 0.01)
    out, total = x.lab_spectrum(E, angles, edges)
    assert total == pytest.approx(channel.xs(E * 1e6)[0], rel=1e-9)
    m_p, m_t, m_a = nuclear_mass(1, 1), nuclear_mass(1, 3), nuclear_mass(2, 4)
    energy, momentum = E + m_p + m_t, np.sqrt(E * (E + 2 * m_p))
    mids = (edges[1:] + edges[:-1]) / 2
    for row in (0, 45, 90, 135, 179):
        cosine = np.cos(np.radians(row + 0.5))
        expected = (energy**2 - momentum**2 - m_a**2) / (2 * (energy - momentum * cosine))
        assert np.average(mids, weights=out[row]) == pytest.approx(expected, abs=0.01)


def test_capture_photons_of_a_tritium_target():
    """The whole calculation: 5 MeV protons through tritium gas."""
    region = Region(dt_gas(1.0), length=10.0, pressure=1e5, temperature=300.0, position_bins=5)
    s = thick(
        None, "proton", 5.0, [LIB_BE], "photon", regions=[region], beam_energy_backstop=None
    )  # fmt: skip
    assert s.reactions_present() == ["pT_xg"]
    atoms = 2 * 1e5 / (1.380649e-23 * 300.0) * 1e-6 * 10.0  # T atoms/cm2
    sigma = ParticleProduction(P_T, "photon").production_cross_section(4.99)
    assert s.yield_total / s.particle_rate == pytest.approx(atoms * sigma * 1e-24, rel=0.01)
    assert 22.8 * MEV < s.mean_neutron_energy() < 24.2 * MEV


# --- Outputs ---------------------------------------------------------------------------------


def test_outputs_name_the_particle(be_photons, tmp_path):
    s = be_photons
    s.write_hdf5(tmp_path / "source.h5")
    s.write_text_files(tmp_path)
    s.make_plots(tmp_path / "plots")
    with h5py.File(tmp_path / "source.h5") as f:
        assert f.attrs["particle"] == "photon"
        assert f["photons_p9Be_xg"].attrs["units"] == "photons/s"
        assert np.array_equal(f["photons_p9Be_xg"][()], s.neutrons["p9Be_xg"])
        assert "photon_energy_grid_p9Be_xg" in f
        assert not [k for k in f if "neutron" in k]
    assert "\n  sdef  par = p\n" in s.get_mcnp_sdef()
    texts = [p.read_text() for p in tmp_path.glob("*.txt")] + [s.get_mcnp_sdef()]
    for text in texts + [(tmp_path / "summary.toml").read_text()]:
        assert "photon" in text and "neutron" not in text.lower().replace("non-elastic", "")
    plots = {p.name for p in (tmp_path / "plots").iterdir()}
    assert {"photon_energy.png", "photon_angle.png", "photon_position.png"} <= plots
    assert not [p for p in plots if "neutron" in p]
    ((title, *_),) = read_surfaces(tmp_path / "source.h5")
    assert title == "$^{9}$Be(p,xγ) photon energy against emission angle (test)"
    page = surface_page(tmp_path / "source.h5")
    assert '"particle":"photon"' in page and '"label_text":"9Be(p,x\\u03b3)"' in page


@pytest.mark.parametrize("name", list(PARTICLES))
def test_sdef_particle(name):
    letters = {"neutron": "n", "photon": "p", "proton": "h", "deuteron": "d", "triton": "t",
               "helion": "s", "alpha": "a"}  # fmt: skip
    assert PARTICLES[name].mcnp == letters[name]


def test_openmc_particles(be_photons, tmp_path):
    openmc = pytest.importorskip("openmc")
    assert set(openmc_source.PARTICLES) == set(PARTICLES)
    for name, theirs in openmc_source.PARTICLES.items():
        particle = openmc.IndependentSource(particle=theirs).particle
        if name == "proton":
            assert particle.pdg_number == 2212
        elif PARTICLES[name].Z:
            assert particle.zam[:2] == (PARTICLES[name].Z, PARTICLES[name].A)
        else:
            assert str(particle) == name
    be_photons.write_hdf5(tmp_path / "source.h5")
    sources = openmc_source.get_openmc_sources(tmp_path / "source.h5")
    assert {str(s.particle) for s in sources} == {"photon"}
    assert sum(s.strength for s in sources) == pytest.approx(be_photons.yield_total)


def test_particle_setting(tmp_path):
    text = f"""
    [materials.Be]
    phase = "solid"
    atoms = {{ Be = 1 }}
    density = "1.848 g/cm3"
    [cases.photons]
    beam = "proton"
    particle = "photon"
    regions = [{{ material = "Be", length = "2 mm", wall_radius = "1 cm", divergence = "0 mrad", position_bins = 5 }}]
    beam_energy_entry = "18 MeV"
    beam_current = "1 mA"
    beam_radius_entry = "1 mm"
    angle_bin_width = "30 deg"
    energy_bin_width = "0.1 MeV"
    nuclear_data = ['{LIB_BE}']
    """
    path = tmp_path / "input.toml"
    path.write_text(text)
    settings = load_input(path)["photons"]
    assert settings["source"]["particle"] == "photon"
    s = run_case("photons", settings, output_dir=tmp_path, plots=False)
    assert s.particle.name == "photon" and s.yield_total > 0
    path.write_text(text.replace('"photon"', '"gluon"'))
    with pytest.raises(ValueError, match="particle must be one of"):
        load_input(path)


SEVERAL = f"""
[materials.Be]
phase = "solid"
atoms = {{ Be = 1.0 }}
density = "1.848 g/cm3"

[cases.Be]
beam = "proton"
particle = ["neutron", "photon"]
regions = [{{ material = "Be", length = "2 mm", wall_radius = "1 cm", position_bins = 5 }}]
beam_energy_entry = "18 MeV"
beam_current = "1 mA"
beam_radius_entry = "1 mm"
angle_bin_width = "30 deg"
energy_bin_width = {{ neutron = "0.2 MeV", photon = "50 keV" }}
nuclear_data = ['{LIB_BE}']
"""


def run_text(tmp_path, text, plots=False):
    path = tmp_path / "input.toml"
    path.write_text(text)
    return run_case("Be", load_input(path)["Be"], output_dir=tmp_path / "out", plots=plots)


def files_in(directory):
    return {str(p.relative_to(directory).as_posix()) for p in directory.rglob("*") if p.is_file()}


def test_several_particles_match_cases_of_their_own(tmp_path):
    """A list of particles gives the same source of each as a case with that particle alone."""
    sources = run_text(tmp_path, SEVERAL)
    assert [s.particle.name for s in sources] == ["neutron", "photon"]
    assert [s.energy_bin_width for s in sources] == [0.2 * MEV, 50 * KEV]
    assert [s.units["neutron_energy"] for s in sources] == ["MeV", "keV"]
    assert files_in(tmp_path / "out/Be") == {
        f"{particle}/{file}"
        for particle in ("neutron", "photon")
        for file in (
            "source.h5", "source.sdef", "source_correlated.sdef", "summary.toml", "openmc_source.py",
            "axial_profile.txt", "energy_spectrum.txt", "angular_distribution.txt",
        )
    }  # fmt: skip
    for s in sources:
        text = SEVERAL.replace('["neutron", "photon"]', f'"{s.particle.name}"')
        alone = run_text(tmp_path, text)
        assert alone.energy_bin_width == s.energy_bin_width
        assert alone.neutrons.keys() == s.neutrons.keys()
        for rxn in s.neutrons:
            assert np.array_equal(alone.neutrons[rxn], s.neutrons[rxn])


def test_several_particles_from_a_yield(tmp_path):
    """The yield is that of the first particle, and sets the current for all of them."""
    text = SEVERAL.replace('beam_current = "1 mA"', "yield_total = 1e12")
    neutron, photon = run_text(tmp_path, text)
    assert neutron.yield_total == pytest.approx(1e12, rel=1e-12)
    assert photon.beam_current == neutron.beam_current
    (reference, _) = run_text(tmp_path, SEVERAL)
    per_ampere = neutron.yield_total / neutron.beam_current
    assert reference.yield_total / reference.beam_current == pytest.approx(per_ampere, rel=1e-12)


def test_changing_the_particles_leaves_no_old_outputs(tmp_path):
    """Outputs of an earlier run for other particles go; the user's own files stay."""
    single = SEVERAL.replace('["neutron", "photon"]', '"photon"')
    run_text(tmp_path, single, plots=True)
    out = tmp_path / "out/Be"
    (out / "notes.txt").write_text("mine")
    assert (out / "source.h5").exists() and (out / "plots/photon_energy.png").exists()
    run_text(tmp_path, SEVERAL)
    assert {f.split("/")[0] for f in files_in(out)} == {"neutron", "photon", "notes.txt"}
    (out / "photon/notes.txt").write_text("mine")
    run_text(tmp_path, SEVERAL.replace('["neutron", "photon"]', '["neutron"]'))
    assert files_in(out / "photon") == {"notes.txt"}
    assert (out / "neutron/source.h5").exists()
    run_text(tmp_path, single)
    assert (out / "source.h5").exists() and not (out / "neutron").exists()


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('["neutron", "photon"]', "[]", "at least one particle"),
        ('["neutron", "photon"]', '["photon", "photon"]', "each once"),
        ('["neutron", "photon"]', '["neutron", 1]', "particle must be one of"),
        (', photon = "50 keV"', "", "energy_bin_width has no value for photon"),
        ("photon = ", "gluon = ", "unknown particle.* gluon"),
        ('"50 keV"', '"50 cm"', "energy_bin_width"),
    ],
)
def test_invalid_particle_lists(tmp_path, old, new, message):
    path = tmp_path / "input.toml"
    path.write_text(SEVERAL.replace(old, new))
    with pytest.raises(ValueError, match=message):
        load_input(path)


def test_plot_label():
    assert _plot_label("184W(p,xg)") == "$^{184}$W(p,xγ)"


def test_thick_tungsten_photons(library):
    """Photons from a heavy target: a continuum, nearly isotropic."""
    s = thick(W184, "proton", 30.0, [library(ENDFB)], "photon")
    per_sr = sum(s.neutrons.values()).sum(axis=(0, 2)) / s.solid_angles_out
    assert np.ptp(per_sr) / per_sr.mean() < 0.02
