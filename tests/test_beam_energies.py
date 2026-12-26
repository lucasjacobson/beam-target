"""Beams that enter with a distribution of energies (straggling.EnergyDistribution), and
source.h5 in single precision."""

import h5py
import numpy as np
import pytest
from regression_cases import BE, LIBRARIES

from beamtarget import BeamTarget, Region, load_input
from beamtarget.cli import InputError, run_case
from beamtarget.material import dt_gas
from beamtarget.straggling import EnergyDistribution
from beamtarget.units import KEV, MEV
from beamtarget.view import read_surfaces

INPUT = """
[materials.gas]
phase = "gas"
molecules = { D2 = 0.25, DT = 0.5, T2 = 0.25 }

[regions.chamber]
material = "gas"
length = "50 cm"
wall_radius = "3 cm"
position_bins = 10
pressure = "5 torr"
temperature = "25 degC"

[cases.a]
regions = ["chamber"]
beam_energy_entry = ENERGY
beam_current = "1 mA"
beam_radius_entry = "1 cm"
angle_bin_width = "10 deg"
energy_bin_width = "0.05 MeV"
"""


def gas_source(energy=None, distribution=None, wall=None, on=(True, True), lengths=(40.0, 60.0)):
    """1 mA of deuterons on two regions of D/T gas, which stop those below about 200 keV."""
    regions = [
        Region(dt_gas(0.5), length=length, position_bins=10, wall_radius=wall, pressure=1000.0,
               temperature=300.0, divergence=0.01)
        for length in lengths
    ]  # fmt: skip
    return BeamTarget(
        "x", regions, energy, 1e-3, 1.0, 10.0, 0.05 * MEV, energy_straggling=on[0],
        scattering=on[1], beam_energy_distribution=distribution,
    )  # fmt: skip


def write_input(tmp_path, energy, extra=""):
    path = tmp_path / "input.toml"
    path.write_text(INPUT.replace("ENERGY", energy) + extra, encoding="utf-8")
    return path


def test_distribution_shares():
    """The shares and mean energies of parts of a beam, and its own mean."""
    uniform = EnergyDistribution([0, 18], [5, 5])
    share, mean = uniform.divide(np.array([18.0, 12.0, 3.0, 0.0]))
    np.testing.assert_allclose(share, [1 / 3, 1 / 2, 1 / 6])
    np.testing.assert_allclose(mean, [15, 7.5, 1.5])
    assert uniform.mean == pytest.approx(9)
    rising = EnergyDistribution([0, 3, 6, 9], [0, 1, 0, 0])  # A triangle; its empty end goes
    assert (rising.low, rising.top, rising.mean) == (0, 6, pytest.approx(3))
    share, mean = rising.divide(np.array([6.0, 3.0, 0.0]))
    np.testing.assert_allclose(share, 0.5)
    np.testing.assert_allclose(mean, [4, 2])


@pytest.mark.parametrize("on", [(True, True), (True, False), (False, False)])
def test_uniform_energies_are_a_sum(on):
    """A uniform distribution gives the sum of beams of single energies: the source, and the
    power."""
    top, num = 280 * KEV, 40
    whole = gas_source(distribution=([0, top], [1, 1]), on=on)
    # Below 5 keV a beam makes next to nothing and stops at once
    singles = [gas_source((i + 0.5) * top / num, on=on) for i in range(1, num)]
    for rxn in ("DT", "DD"):
        for axes in ((1, 2), (0, 2)):  # Along the beam, and over angle
            expected = sum(s.neutrons[rxn].sum(axes) for s in singles) / num
            error = np.abs(whole.neutrons[rxn].sum(axes) - expected).sum()
            assert error < 0.003 * expected.sum()
    entry = np.mean([(i + 0.5) * top / num for i in range(num)]) * 1e-3
    assert whole.beam_power_entry == pytest.approx(entry)
    parts = whole.deposited_power + whole.wall_power + whole.backstop_power
    assert parts == pytest.approx(entry, rel=1e-9)
    expected = sum(s.backstop_power for s in singles) / num
    assert whole.backstop_power == pytest.approx(expected, abs=0.002 * entry)


@pytest.mark.parametrize("on", [(True, True), (False, True)])
def test_narrow_distribution_is_one_energy(on):
    """A narrow distribution gives the results of its mean energy, also with the walls and the
    spreads of the energy, direction and width."""
    one = gas_source(300 * KEV, wall=2.5, on=on)
    narrow = gas_source(distribution=(np.array([299.9, 300.1]) * KEV, [1, 1]), wall=2.5, on=on)
    assert narrow.yield_total == pytest.approx(one.yield_total, rel=0.003)
    assert narrow.wall_power == pytest.approx(one.wall_power, rel=0.03)
    np.testing.assert_allclose(narrow.beam_energy_mean_out, one.beam_energy_mean_out, rtol=0.005)
    np.testing.assert_allclose(
        narrow.beam_angle_sigma_out[1:], one.beam_angle_sigma_out[1:], rtol=0.03
    )
    np.testing.assert_allclose(narrow.radius_grid_out, one.radius_grid_out, rtol=0.01)


def test_beam_grows_smoothly():
    """The beam's radius does not jump as the slowest particles stop one after another."""
    source = gas_source(distribution=([0, 300 * KEV], [1, 1]))
    growth = np.diff(source.radius_grid) / source.dx
    assert np.all(growth > 0)
    assert np.all(np.abs(np.diff(growth)) < 0.1 * growth.mean())


def test_evaluated_data():
    """Protons of 0 to 18 MeV that stop in beryllium: neutrons and isotopes."""

    def source(energy=None, distribution=None):
        return BeamTarget(
            "x", [Region(BE, length=0.3, position_bins=10, wall_radius=None)], energy, 1e-3, 1.0,
            30.0, 0.5 * MEV, beam="proton", nuclear_data=[str(LIBRARIES / "ENDF-B-VIII.1")],
            isotopes=True, energy_straggling=False, scattering=False,
            beam_energy_distribution=distribution,
        )  # fmt: skip

    whole = source(distribution=([0, 18 * MEV], [1, 1]))
    singles = [source((i + 0.5) * MEV) for i in range(2, 18)]  # Threshold: 2.06 MeV
    assert whole.yield_total == pytest.approx(sum(s.yield_total for s in singles) / 18, rel=0.01)
    alphas = sum(s.isotope_rates[2, 4, 0].sum() for s in singles) / 18
    assert whole.isotope_rates[2, 4, 0].sum() == pytest.approx(alphas, rel=0.01)


def test_directions_without_spreads():
    """With both spreads off the beam moves straight along its axis, whatever its divergence."""
    source = gas_source(distribution=([200 * KEV, 300 * KEV], [1, 1]), on=(False, False))
    assert np.nanmax(source.beam_angle_sigma_out) == 0


def test_input_forms(tmp_path):
    """A range or a file of energies gives a distribution; one energy does not."""
    case = load_input(write_input(tmp_path, '{ min = "0 keV", max = "280 keV" }'))["a"]["source"]
    energies, intensities = case["beam_energy_distribution"]
    assert list(energies) == [0, 280 * KEV]
    assert intensities[0] == intensities[1]
    assert case["beam_energy_entry"] == 280 * KEV
    assert case["units"]["beam_energy"] == "keV"
    (tmp_path / "e.txt").write_text("# MeV, relative\n0.1 0\n0.2 1\n0.3 0\n")
    case = load_input(write_input(tmp_path, '{ file = "e.txt" }'))["a"]["source"]
    np.testing.assert_allclose(case["beam_energy_distribution"][0], [1e5, 2e5, 3e5])
    case = load_input(write_input(tmp_path, '"280 keV"'))["a"]["source"]
    assert case["beam_energy_distribution"] is None


@pytest.mark.parametrize(
    "energy, message",
    [
        ('{ min = "5 keV", max = "5 keV" }', "below max"),
        ('{ min = "5 keV" }', "distribution of energies"),
        ('{ min = 0, max = "5 keV" }', "needs a unit"),
        ('{ low = "5 keV", max = "9 keV" }', "unknown setting"),
        ('{ file = "missing.txt" }', "missing.txt"),
        ('["0 keV", "5 keV"]', "must be a number and a unit"),
    ],
)
def test_input_errors(tmp_path, energy, message):
    with pytest.raises(InputError, match=message):
        load_input(write_input(tmp_path, energy))


def test_bad_distribution():
    with pytest.raises(ValueError, match="must increase"):
        gas_source(distribution=([2e5, 1e5], [1, 1]))
    with pytest.raises(ValueError, match="highest energy"):
        gas_source(1e5, distribution=([1e5, 2e5], [1, 1]))


def test_outputs_and_single_precision(tmp_path):
    """The files of a case with a distribution, in double and in single precision."""
    paths = []
    for single in ("false", "true"):
        path = write_input(
            tmp_path, '{ min = "0 keV", max = "280 keV" }', f"single_precision = {single}\n"
        )
        run_case("a", load_input(path)["a"], tmp_path / single, plots=False)
        paths.append(tmp_path / single / "a" / "source.h5")
    with h5py.File(paths[0]) as double, h5py.File(paths[1]) as short:
        assert double["inputs/beam_energy_mean"][()] == pytest.approx(140)
        assert list(double["inputs/beam_energy_distribution"][()]) == [0, 280]
        assert np.all(double["beam_energy_mean_mids"][()] < 280)
        datasets = [key for key in double if isinstance(double[key], h5py.Dataset)]
        tables = [key for key in datasets if double[key].ndim == 3]
        assert tables
        for key in datasets:
            assert short[key].dtype == (np.float32 if key in tables else double[key].dtype)
            np.testing.assert_allclose(short[key][()], double[key][()], rtol=1e-7, atol=1e-30)
        size = [sum(f[key].id.get_storage_size() for key in tables) for f in (double, short)]
    assert size[1] < 0.7 * size[0]
    for a, b in zip(*(read_surfaces(path) for path in paths)):
        np.testing.assert_allclose(b[3], a[3], rtol=1e-6)
    with pytest.raises(InputError, match="single_precision must be bool"):
        load_input(write_input(tmp_path, '"280 keV"', "single_precision = 1\n"))
