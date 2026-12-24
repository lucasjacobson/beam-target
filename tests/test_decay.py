"""Decay of what the beam makes (decay.py), and the activity of a target."""

import tomllib
from decimal import Decimal, getcontext

import h5py
import numpy as np
import pytest
from conftest import make_source
from regression_cases import unpacked_library

from beamtarget import BeamTarget, Material, Region, load_input
from beamtarget.cli import InputError
from beamtarget.decay import DecayChains, daughters, decay_data, half_life
from beamtarget.units import MEV, MICROAMPERE

HOUR, DAY = 3600.0, 86400.0
MO99, TC99M, TC99 = (42, 99, 0), (43, 99, 1), (43, 99, 0)


def test_table():
    assert half_life((1, 3, 0)) == pytest.approx(12.32 * 365.25 * DAY, rel=1e-3)
    assert half_life(TC99M) == pytest.approx(6.0067 * HOUR)
    assert half_life((2, 4, 0)) == half_life((20, 46, 0)) == np.inf  # 46Ca: decay not seen
    assert half_life((120, 400, 0)) is None
    fractions = [sum(f for _, _, f in branches) for _, branches in decay_data().values()]
    unstable = [life < np.inf for life, _ in decay_data().values()]
    assert np.array(fractions)[unstable] == pytest.approx(1, abs=0.02)


def test_daughters():
    assert daughters(MO99) == [(TC99, 0.1211359), (TC99M, 0.8788641)]
    assert dict(daughters((29, 64, 0))) == {(28, 64, 0): 0.615, (30, 64, 0): 0.385}
    assert ((2, 4, 0), 1.0) in daughters((84, 210, 0)) and ((82, 206, 0), 1.0) in daughters(
        (84, 210, 0)
    )
    # Beta-delayed neutrons, and the two alphas of 8Li by way of 8Be
    assert any(d == (2, 4, 0) for d in DecayChains([(3, 8, 0)]).nuclides)
    assert daughters((2, 4, 0)) == []


def exact(parent, irradiation, cooling):
    """The atoms of each nuclide after making a parent at 1 atom/s, from the solution for each chain
    of decays (Bateman's), with enough digits that the cancellation does no harm."""
    getcontext().prec = 120
    atoms = {}

    def walk(chain, constants, product):
        total = Decimal(0)
        for i, a in enumerate(constants):
            others = Decimal(1)
            for j, b in enumerate(constants):
                if j != i:
                    others *= b - a
            on = (1 - (-a * Decimal(irradiation)).exp()) / a
            total += on * (-a * Decimal(cooling)).exp() / others
        atoms[chain[-1]] = atoms.get(chain[-1], 0) + float(product * total)
        for daughter, fraction in daughters(chain[-1]):
            constant = Decimal(float(np.log(2) / half_life(daughter)))
            constant += Decimal(len(chain) + 1) * Decimal("1e-60")  # None equal, and none zero
            step = Decimal(fraction) * constants[-1]
            walk([*chain, daughter], [*constants, constant], product * step)

    walk([parent], [Decimal(float(np.log(2) / half_life(parent)))], Decimal(1))
    return atoms


@pytest.mark.parametrize("times", [(60, 0), (DAY, 6 * HOUR), (30 * DAY, 365 * DAY)])
@pytest.mark.parametrize("parent", [MO99, (38, 90, 0), (88, 223, 0), (92, 230, 0), (4, 11, 0)])
def test_chains_match_the_exact_solution(parent, times):
    """Half-lives from 0.1 ms (215At) to 2e5 years (99Tc), over times from minutes to a year."""
    chains = DecayChains([parent])
    atoms = chains.cool(chains.irradiate([1.0], times[0]), times[1])
    expected = exact(parent, *times)
    assert set(chains.nuclides) == set(expected)
    for nuclide, n in zip(chains.nuclides, atoms):
        assert n == pytest.approx(expected[nuclide], rel=1e-11, abs=1e-250)


def test_many_nuclides_match_openmc():
    """A random 150 nuclides and all their daughters, against OpenMC's depletion solver."""
    cram = pytest.importorskip("openmc.deplete.cram")
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(1)
    table = list(decay_data())
    chains = DecayChains([table[i] for i in rng.choice(len(table), 150, replace=False)])
    rates = rng.random(150) * 1e9
    atoms = chains.irradiate(rates, DAY)
    n = len(chains.nuclides)
    matrix = np.zeros((n + 1, n + 1))  # The rates as the feeding by one that does not decay
    matrix[:n, :n] = chains._matrix
    matrix[:150, n] = rates
    start = np.zeros(n + 1)
    start[n] = 1
    theirs = cram.CRAM48(sparse.csc_matrix(matrix), start, DAY)[:n]
    many = theirs > 1e-9 * theirs.max()
    assert atoms[many] == pytest.approx(theirs[many], rel=1e-9)
    assert np.all(atoms >= 0)


def test_unknown_nuclides_are_stable():
    chains = DecayChains([(120, 400, 0), MO99])
    assert chains.unknown == [(120, 400, 0)]
    assert chains.irradiate([1.0, 0.0], 10.0)[0] == pytest.approx(10)


# --- Cases -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def molybdenum(tmp_path_factory):
    tendl = unpacked_library("TENDL-2025", tmp_path_factory.mktemp("libraries"))
    return BeamTarget(
        name="test",
        regions=[Region(Material("100Mo", "solid", atoms={"100Mo": 1}, density=10.28), 0.08,
                        wall_radius=10.0, position_bins=20)],
        beam_energy_entry=18 * MEV,
        beam_current=1 * MICROAMPERE,
        beam_radius_entry=0.1,
        angle_bin_width=30.0,
        energy_bin_width=0.5 * MEV,
        beam="proton",
        nuclear_data=[str(tendl)],
        isotopes=True,
        irradiation_time=6 * HOUR,
        cooling_times=[30 * DAY, HOUR],
    )  # fmt: skip


def test_activity(molybdenum):
    s = molybdenum
    assert list(s.activity_times) == [0, HOUR, 30 * DAY]
    mo, tc = (np.log(2) / half_life(n) for n in (MO99, TC99M))
    T = 6 * HOUR
    made = s.isotope_rates[MO99], s.isotope_rates[TC99M]
    assert s.activities[MO99][0] == pytest.approx(made[0] * (1 - np.exp(-mo * T)))
    # 99mTc: made by the beam, and fed by 99Mo
    fed = 1 - (tc * np.exp(-mo * T) - mo * np.exp(-tc * T)) / (tc - mo)
    expected = made[1] * (1 - np.exp(-tc * T)) + 0.8788641 * made[0] * fed
    assert s.activities[TC99M][0] == pytest.approx(expected)
    # A month later only what 99Mo feeds is left, in equilibrium with it
    ratio = s.activities[TC99M][2].sum() / s.activities[MO99][2].sum()
    assert ratio == pytest.approx(0.8788641 * tc / (tc - mo))
    assert (2, 4, 0) not in s.activities  # Stable
    totals = [a.sum(axis=1).max() for a in s.activities.values()]
    assert totals == sorted(totals, reverse=True)
    assert not s.warnings


def test_outputs(molybdenum, tmp_path):
    summary = tomllib.loads(molybdenum.get_summary())
    assert summary["inputs"]["irradiation_time"] == 6  # h
    assert summary["inputs"]["cooling_times"] == summary["activity"]["time"][1:] == [1, 720]
    activity = molybdenum.activities[TC99M].sum(axis=1)
    assert summary["activity"]["99mTc"] == pytest.approx(activity, rel=1e-6)
    assert summary["activity"]["total"][0] > activity[0]
    molybdenum.write_hdf5(tmp_path / "source.h5")
    with h5py.File(tmp_path / "source.h5") as f:
        k = list(f["activities"].attrs["nuclides"]).index("99mTc")
        assert f["activities"][k].sum(axis=1) == pytest.approx(activity)
        assert f["activity_times"].attrs["units"] == "h"


def test_no_irradiation_no_activity():
    s = make_source(isotopes=True)
    assert s.activities == {} and "activity" not in tomllib.loads(s.get_summary())


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (dict(irradiation_time=1.0), "needs isotopes"),
        (dict(isotopes=True, irradiation_time=0.0), "irradiation_time must be positive"),
        (dict(isotopes=True, cooling_times=[1.0]), "cooling_times needs irradiation_time"),
        (dict(isotopes=True, irradiation_time=1.0, cooling_times=[-1.0]), "not be negative"),
    ],
)
def test_wrong_times(settings, message):
    with pytest.raises(ValueError, match=message):
        make_source(**settings)


def test_input_file(tmp_path):
    text = """
[materials.DT]
phase = "gas"
molecules = {{ DT = 1 }}
[regions.gas]
material = "DT"
length = "5 cm"
position_bins = 5
pressure = "5 torr"
temperature = "20 degC"
[cases.a]
beam_energy_entry = "300 keV"
beam_current = "1 mA"
beam_radius_entry = "0.2 cm"
angle_bin_width = "30 deg"
energy_bin_width = "0.5 MeV"
regions = ["gas"]
isotopes = true
{times}
"""
    path = tmp_path / "case.toml"

    def load(times):
        path.write_text(text.format(times=times), encoding="utf-8")
        return load_input(path)["a"]["source"]

    source = load('irradiation_time = "2 d"\ncooling_times = ["30 min", "1 y"]')
    assert source["irradiation_time"] == 2 * DAY
    assert source["cooling_times"] == [1800, 365.25 * DAY]
    assert source["units"]["time"] == "d"
    assert load("")["irradiation_time"] is None
    with pytest.raises(InputError, match="needs a unit"):
        load("irradiation_time = 5")
    with pytest.raises(InputError, match="cooling_times must be a list"):
        load('irradiation_time = "1 h"\ncooling_times = "1 h"')
