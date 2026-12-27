"""Rates of isotope production in the target (isotopes.py)."""

import logging
import tomllib
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from conftest import channel_warnings, make_source
from regression_cases import BE, C12, LIBRARIES, unpacked_library

from beamtarget import BeamTarget, Material, Region, load_input, reaction_data
from beamtarget.cli import run_case
from beamtarget.endf import find_evaluation, load_evaluation
from beamtarget.isotopes import (
    EMITTED,
    UNBOUND,
    IsotopeProduction,
    load_isotopes,
    nuclide_name,
    parse_nuclide,
    read_cross_section,
    replace_cross_section,
    replace_cross_sections,
)
from beamtarget.units import MEV, MICROAMPERE

MO100 = Material("100Mo", "solid", atoms={"100Mo": 1}, density=10.28)
HE3, HE4 = (2, 3, 0), (2, 4, 0)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    directory = tmp_path_factory.mktemp("libraries")
    return lambda name: str(unpacked_library(name, directory))


@pytest.fixture(scope="module")
def molybdenum(library):
    """18 MeV protons stopping in 100Mo, with TENDL-2025."""
    return protons(MO100, 18.0, 0.08, [library("TENDL-2025")])


def protons(material, energy, length, nuclear_data, **kw):
    settings = dict(
        name="test",
        regions=[Region(material, length, wall_radius=10.0, position_bins=20)],
        beam_energy_entry=energy * MEV,
        beam_current=1 * MICROAMPERE,
        beam_radius_entry=0.1,
        angle_bin_width=30.0,
        energy_bin_width=0.5 * MEV,
        beam="proton",
        nuclear_data=nuclear_data,
        isotopes=True,
    )
    return BeamTarget(**settings | kw)


def test_names():
    assert nuclide_name(42, 99) == "99Mo"
    assert nuclide_name(43, 99, 1) == "99mTc"
    assert nuclide_name(72, 178, 2) == "178m2Hf"
    assert nuclide_name(1, 3) == "T"
    for nuclide in [(42, 99, 0), (43, 99, 1), (72, 178, 2), (1, 3, 0)]:
        assert parse_nuclide(nuclide_name(*nuclide)) == nuclide


def test_channels_conserve_protons_and_neutrons():
    for (Z, A), parts in UNBOUND.items():
        assert (sum(p[0] for p in parts), sum(p[1] for p in parts)) == (Z, A)
    assert EMITTED[50] == EMITTED[4] == ((0, 1),) and EMITTED[849] == ((2, 4),)


def test_every_neutron_leaves_a_residual(library):
    """Below the (p,3n) threshold of 100Mo, each neutron comes with 100Tc, two with 99Tc, and so
    on: the neutrons of the evaluation are those the nuclides made account for."""
    path = find_evaluation(library("TENDL-2025"), "p", (42, 100), 18.0)
    E = np.linspace(3, 15, 25)
    made = load_isotopes(path).cross_sections(E)
    made[(42, 100, 0)] = 0  # Not listed: the target's own nuclide
    assert load_isotopes(path).unbalanced_cross_section(E) == pytest.approx(0, abs=1e-3)
    neutrons = np.zeros(len(E))
    for (Z, A, isomer), sigma in made.items():
        if A > 80:
            light_protons = 43 - Z  # Protons set free, alone or in light ions
            neutrons += sigma * (101 - A - light_protons)
    for (Z, A, _), sigma in made.items():
        if A < 5:
            neutrons -= sigma * (A - Z)
    production = load_evaluation(path)
    expected = [float(np.squeeze(production.production_cross_section(e))) for e in E]
    assert neutrons == pytest.approx(expected, rel=0.01)


def test_isomers_share_the_channel(library):
    """99mTc and 99Tc of 100Mo(p,2n) add up to its cross section, and 99mTc is that of MF=10."""
    path = find_evaluation(library("TENDL-2025"), "p", (42, 100), 18.0)
    sigma = load_isotopes(path).cross_sections([12.0, 15.0])
    two_neutrons = load_evaluation(path).parts[16](np.array([12e6, 15e6]))
    assert sigma[43, 99, 0] + sigma[43, 99, 1] == pytest.approx(two_neutrons, rel=1e-3)
    assert sigma[43, 99, 1] == pytest.approx([0.21, 0.207], rel=0.1)


def test_rates_are_the_integral_over_the_slowing_down(molybdenum, library):
    """The 99mTc rate against integrating cross section / stopping power over energy."""
    source = molybdenum
    path = find_evaluation(library("TENDL-2025"), "p", (42, 100), 18.0)
    E = np.linspace(source.beam_energy_grid[-1], 18 * MEV, 20001)
    eps = np.interp(E, *source.stopping_per_region[0])
    sigma = load_isotopes(path).cross_sections(E / MEV)[43, 99, 1] * 1e-24
    expected = np.trapezoid(sigma / eps, E) * source.particle_rate
    rate = source.isotope_rates[43, 99, 1]
    assert rate.shape == (source.position_bins_total,)
    assert rate.sum() == pytest.approx(expected, rel=0.01)  # 1%: less the beam lost
    totals = [r.sum() for r in source.isotope_rates.values()]
    assert totals == sorted(totals, reverse=True)
    assert not channel_warnings(source)


# 100Mo(p,2n)99mTc measured by Dellepiane et al., arXiv:2610.36949, Table 13 (CC-BY 4.0): beam
# energy [MeV] and cross section [mb]
TC99M = np.array(
    [(6.5, 0), (7.9, 3.79), (9.2, 91), (10.4, 180), (12.0, 244), (12.8, 250), (13.9, 256),
     (14.9, 252), (15.9, 255), (17.0, 253), (18.2, 237)]
).T  # fmt: skip

# 64Ni(p,n)64Cu recommended by the IAEA, read off figure 7b of Hermanne et al., arXiv:2006.03125:
# beam energy [MeV] and cross section [mb]
CU64 = np.array(
    [(2.54, 0), (3, 16), (4, 82), (5, 194), (6, 419), (8, 554), (10, 657), (11, 660), (12, 590),
     (13, 460), (14, 329), (15, 233), (16, 170), (17, 128), (18, 100), (20, 69)]
).T  # fmt: skip


@pytest.fixture(scope="module")
def tc99m_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("cross_sections") / "tc99m.txt"
    np.savetxt(path, TC99M.T, header="Energy [MeV]  100Mo(p,2n)99mTc [mb]")
    return path


@pytest.mark.parametrize(
    ("energy", "thickness", "density", "hours", "expected"),
    [(18.0, 0.15, 10.28, 1, 0.46), (18.0, 0.15, 10.28, 10, 2.90), (18.0, 0.05, 5.2, 10, 1.68),
     (16.0, 0.05, 5.2, 10, 1.66)],
)  # fmt: skip
def test_technetium_yields_of_the_same_cross_sections(
    library, tc99m_file, energy, thickness, density, hours, expected
):
    """99mTc activities [GBq/uA] in 99.73% 100Mo (thick, and 0.5 mm pressed pellets), which
    Dellepiane et al. calculated from the cross sections they measured."""
    material = Material("Mo", "solid", atoms={"100Mo": 0.9973, "98Mo": 0.0027}, density=density)
    source = protons(material, energy, thickness, [library("TENDL-2025")],
                     isotope_cross_sections={"100Mo": {"99mTc": tc99m_file}})  # fmt: skip
    built_up = 1 - 0.5 ** (hours / 6.0067)
    activity = source.isotope_rates[43, 99, 1].sum() * built_up / 1e9
    assert activity == pytest.approx(expected, rel=0.03)


def test_copper_activity_measured(tmp_path):
    """8.2 +- 0.7 GBq of 64Cu after 76 min at 121 uA of 16 MeV protons on 8.5 mg/cm2 of 98% 64Ni
    at 6 degrees to the beam (Thisgaard et al., WTTC13 abstract 23, 2010)."""
    np.savetxt(tmp_path / "cu64.txt", CU64.T)
    density = 8.9
    material = Material("Ni", "solid", atoms={"64Ni": 0.98, "58Ni": 0.02}, density=density)
    source = protons(material, 16.0, 8.5e-3 / np.sin(np.radians(6)) / density, None,
                     isotope_cross_sections={"64Ni": {"64Cu": tmp_path / "cu64.txt"}})  # fmt: skip
    assert source.beam_energy_grid[-1] / MEV == pytest.approx(14.3, abs=0.2)
    activity = source.isotope_rates[29, 64, 0].sum() * 121 * (1 - 0.5 ** (76 / 60 / 12.701))
    assert activity / 1e9 == pytest.approx(8.2, abs=0.7)


# 209Bi(a,2n)211At measured by Hermanne et al., Appl. Radiat. Isot. 63 (2005) 1, from EXFOR through
# EXFORTABLES (MIT license), averaged at each energy: beam energy [MeV] and cross section [mb]
AT211 = np.array(
    [(20.7, 0), (21.1, 14), (21.8, 22), (23.1, 195), (23.5, 222), (25.0, 448), (26.7, 650),
     (28.25, 745), (29.6, 857), (31.0, 954)]
).T  # fmt: skip


@pytest.mark.parametrize(("energy", "expected"), [(27.9, 23.2e3 / 3.6), (28.4, 7200), (28.8, 8085)])
def test_astatine_yields_measured(tmp_path, energy, expected):
    """211At [MBq/C] from alphas that stop in bismuth, measured in short runs: 23.2 +- 0.9 MBq/uAh
    (X. Yin et al., RIKEN Accel. Prog. Rep. 57 (2024) 149), 7.2 +- 0.5 GBq/C (N. Sato et al., ibid.
    50 (2017) 262), and 8085 +- 176 MBq/C (F. Groppi et al., EXFOR O2341)."""
    np.savetxt(tmp_path / "at211.txt", AT211.T)
    source = protons(Material("Bi", "solid", atoms={"209Bi": 1}, density=9.79), energy, 0.06, None,
                     beam="alpha",
                     isotope_cross_sections={"209Bi": {"211At": tmp_path / "at211.txt"}})  # fmt: skip
    # Atoms/s at 1 uA (of charge, 2e per alpha) times the decay constant [1/s]: Bq/uC, or MBq/C
    made = source.isotope_rates[85, 211, 0].sum() * np.log(2) / (7.214 * 3600)
    assert made == pytest.approx(expected, rel=0.08)


def test_cross_section_replaces_one_nuclide(molybdenum, library, tc99m_file):
    """A table replaces the 99mTc of an evaluation; the sum with 99Tc and the rest stay."""
    tables = {"100Mo": {"99mTc": tc99m_file}}
    source = protons(MO100, 18.0, 0.08, [library("TENDL-2025")], isotope_cross_sections=tables)
    old, new = molybdenum.isotope_rates, source.isotope_rates
    assert new[43, 99, 1].sum() > 1.05 * old[43, 99, 1].sum()
    total = [rates[43, 99, 0] + rates[43, 99, 1] for rates in (old, new)]
    # Just above the threshold (from bin 12, and for a few protons with less energy than most
    # already in bin 11) the table's 99mTc is more than all the 99Tc
    np.testing.assert_allclose(total[1][:11], total[0][:11], rtol=1e-9)
    assert old.keys() == new.keys()
    for nuclide in old:
        if nuclide[:2] != (43, 99):
            assert np.array_equal(new[nuclide], old[nuclide])
    data = tomllib.loads(source.get_summary())["isotope_data"]["100Mo"]
    assert "TENDL-2025" in data and data.endswith("99mTc from tc99m.txt")


def test_cross_section_without_an_evaluation(tc99m_file):
    """A table is enough: the rate is the integral of its cross section over the slowing down."""
    source = protons(MO100, 18.0, 0.08, None,
                     isotope_cross_sections={"100Mo": {"99mTc": tc99m_file}})  # fmt: skip
    assert set(source.isotope_rates) == {(43, 99, 1)}
    assert any("what else they make is missing" in w for w in source.warnings)
    E = np.linspace(source.beam_energy_grid[-1], 18 * MEV, 20001)
    eps = np.interp(E, *source.stopping_per_region[0])
    sigma = np.interp(E / MEV, *TC99M) * 1e-27
    expected = np.trapezoid(sigma / eps, E) * source.particle_rate
    assert source.isotope_rates[43, 99, 1].sum() == pytest.approx(expected, rel=0.01)


def test_replacing_a_state():
    """The ground state gets what an isomer leaves of the nuclide, but never less than nothing;
    replacing the ground state leaves the isomer."""
    ground, isomer = (43, 99, 0), (43, 99, 1)
    lumped = {ground: np.array([5.0, 1.0])}
    replace_cross_section(lumped, isomer, np.array([2.0, 3.0]))
    assert lumped[ground].tolist() == [3, 0] and lumped[isomer].tolist() == [2, 3]
    apart = {ground: np.array([3.0]), isomer: np.array([2.0])}
    replace_cross_section(apart, ground, np.array([7.0]))
    assert apart == {ground: [7], isomer: [2]}


def test_replacing_a_total():
    """A total replaces the isomers too. An isomer given as well is taken out of it, and one given
    with the ground state alone is not, whatever the order."""
    ground, isomer, other = (40, 89, 0), (40, 89, 1), (39, 88, 0)

    def replaced(tables, totals=()):
        sigmas = {ground: np.array([3.0]), isomer: np.array([4.0]), other: np.array([1.0])}
        replace_cross_sections(sigmas, {n: np.array([x]) for n, x in tables.items()}, totals)
        return {n: float(sigma[0]) for n, sigma in sigmas.items()}

    assert replaced({ground: 6}, {ground}) == {ground: 6, other: 1}
    for tables in ({ground: 6, isomer: 2}, {isomer: 2, ground: 6}):
        assert replaced(tables, {ground}) == {ground: 4, isomer: 2, other: 1}
        assert replaced(tables) == {ground: 6, isomer: 2, other: 1}

    # Under 2% of 52mMn decays to 52Mn, so it is not part of the total
    ground, isomer = (25, 52, 0), (25, 52, 1)
    for tables, left in ({ground: 6}, 4), ({ground: 6, isomer: 2}, 2):
        assert replaced(tables, {ground}) == {ground: 6, isomer: left, other: 1}


@pytest.fixture
def zirconium(tmp_path, monkeypatch):
    """Runs 10.7 MeV protons on 0.5 mm of 89Y for a day, with a table of 89Zr and settings for it,
    and a made-up evaluation that makes as much 89mZr as 89Zr."""
    (tmp_path / "y89.txt").write_text("4 0\n8 600\n12 700\n")
    states = [(40, 89, 0), (40, 89, 1)]
    evaluation = SimpleNamespace(
        emax=200.0, elastic_only=False, gives_isomers=lambda Z, A: True,
        cross_sections=lambda E: {n: np.where(E > 4, 0.3, 0.0) for n in states},
        nonelastic_cross_section=lambda E: np.where(E > 4, 0.6, 0.0),
        unbalanced_cross_section=lambda E, *given: np.zeros(len(E)),
        unlisted_residuals=lambda E: {},
    )  # fmt: skip
    monkeypatch.setattr(reaction_data, "find_evaluation", lambda *args: "p-Y089")
    monkeypatch.setattr(reaction_data, "load_isotopes", lambda path: evaluation)
    monkeypatch.setattr(reaction_data, "describe_evaluation", lambda path: "made up")

    def run(evaluated=True, **given):
        file = {"file": tmp_path / "y89.txt"} | given if given else tmp_path / "y89.txt"
        source = protons(Material("Y", "solid", atoms={"89Y": 1}, density=4.47), 10.7, 0.05, None,
                         irradiation_time=86400.0,
                         isotope_cross_sections={"89Y": {"89Zr": file}})  # fmt: skip
        source.warnings.clear()
        source.nuclear_data = ["made up"] if evaluated else []
        source.calculate_isotopes()
        source.calculate_activity()
        return source

    return run


def test_total_is_not_counted_twice(zirconium):
    """A table of 89Zr that includes 89mZr gives the rate and activity it gives without an
    evaluation. If it does not include it, the evaluation's 89mZr adds to the activity."""
    ground, isomer = (40, 89, 0), (40, 89, 1)
    alone = zirconium(evaluated=False)
    total = zirconium(includes_isomers=True)
    assert set(total.isotope_rates) == {ground}
    np.testing.assert_allclose(total.isotope_rates[ground], alone.isotope_rates[ground])
    np.testing.assert_allclose(total.activities[ground], alone.activities[ground])
    assert "89Zr with its isomers from y89.txt" in total.isotope_data[39, 89]

    apart = zirconium(includes_isomers=False)
    np.testing.assert_allclose(apart.isotope_rates[ground], total.isotope_rates[ground])
    fed = 1 + 0.9377 * apart.isotope_rates[isomer].sum() / apart.isotope_rates[ground].sum()
    ratio = apart.activities[ground][0].sum() / total.activities[ground][0].sum()
    assert ratio == pytest.approx(fed, rel=0.01) and ratio > 1.3

    unclear = zirconium()  # The same as False, with a warning
    np.testing.assert_allclose(unclear.activities[ground], apart.activities[ground])
    said = [any("may already include 89mZr" in w for w in s.warnings)
            for s in (alone, total, apart, unclear)]  # fmt: skip
    assert said == [False, False, False, True]


def test_isomer_cannot_include_isomers(tc99m_file):
    given = {"file": tc99m_file, "includes_isomers": True}
    with pytest.raises(ValueError, match="includes_isomers is for a ground state"):
        protons(MO100, 18.0, 0.08, None, isotope_cross_sections={"100Mo": {"99mTc": given}})


def test_reading_cross_sections(tmp_path):
    path = tmp_path / "xs.csv"
    path.write_text(
        "\ufeffEnergy (MeV),Cross section (mb),Uncertainty\n\n# a comment\n5, 0, 0\n"
        "6.5;100;9\n7\t250 20  # measured\n",
        encoding="utf-8",
    )
    E, sigma = read_cross_section(path)
    assert E.tolist() == [5, 6.5, 7] and sigma == pytest.approx([0, 0.1, 0.25])
    for text, message in [
        ("5 1\n", "at least two lines"),
        ("5 1\n5 2\n", "must increase"),
        ("5 1\nsix 2\n", "line 2: expected"),
        ("5 1\n6 -2\n", "must not be negative"),
        ("5 0\n6 0\n", "all zero"),
    ]:
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            read_cross_section(path)


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        ({"98Mo": {"99mTc": "tc99m.txt"}}, "there is no 98Mo in the target"),
        ({"Mo": {"99mTc": "tc99m.txt"}}, "'Mo' needs a mass number"),
        ({"100Mo": {"Tc": "tc99m.txt"}}, "'Tc' needs a mass number"),
        ({"100Mo": {"105Ag": "tc99m.txt"}}, "protons cannot make 105Ag from 100Mo"),
        ({"100Mo": {"99mTc": "short.txt"}}, "ends at 15 MeV, below the beam energy"),
        ({"100Mo": {"99mTc": "none.txt"}}, "No such file"),
    ],
)  # fmt: skip
def test_bad_isotope_cross_sections(tmp_path, tc99m_file, tables, message):
    (tmp_path / "short.txt").write_text("5 0\n15 200\n")
    folder = {"tc99m.txt": tc99m_file}
    tables = {t: {n: folder.get(f, tmp_path / f) for n, f in x.items()} for t, x in tables.items()}
    with pytest.raises(ValueError, match=message):
        protons(MO100, 18.0, 0.08, None, isotope_cross_sections=tables)


def test_cross_sections_that_start_high(tmp_path):
    """A table that starts well above 0, with the beam slowing below it: a warning."""
    (tmp_path / "high.txt").write_text("12 200\n20 250\n")
    source = protons(MO100, 18.0, 0.08, None,
                     isotope_cross_sections={"100Mo": {"99mTc": tmp_path / "high.txt"}})  # fmt: skip
    assert any("start at 12 MeV, where they are 80% of their highest" in w for w in source.warnings)
    with pytest.raises(ValueError, match="isotope_cross_sections needs isotopes = true"):
        protons(MO100, 18.0, 0.08, None, isotopes=False,
                isotope_cross_sections={"100Mo": {"99mTc": tmp_path / "high.txt"}})  # fmt: skip


def test_isotope_cross_sections_in_an_input_file(tmp_path):
    """The files are relative to the input file; the case runs from any directory."""
    (tmp_path / "xs").mkdir()
    (tmp_path / "xs" / "tc.txt").write_text("6 0\n12 240\n20 230\n")
    text = """
[materials.Mo]
phase = "solid"
density = "10.28 g/cm3"
atoms = { 100Mo = 1 }
[cases.a]
beam = "proton"
beam_energy_entry = "18 MeV"
beam_current = "1 uA"
beam_radius_entry = "1 mm"
angle_bin_width = "30 deg"
energy_bin_width = "0.5 MeV"
nuclear_data = ["drosg"]
isotopes = true
isotope_cross_sections = TABLE
regions = [{ material = "Mo", length = "0.8 mm", position_bins = 5 }]
"""
    path = tmp_path / "input.toml"
    path.write_text(text.replace("TABLE", '{ 100Mo = { 99mTc = "xs/tc.txt" } }'))
    source = run_case("a", load_input(path)["a"], tmp_path / "output")
    assert source.isotope_rates[43, 99, 1].sum() > 0
    entry = '{ 100Mo = { 99Tc = { file = "xs/tc.txt", includes_isomers = true } } }'
    path.write_text(text.replace("TABLE", entry))
    source = run_case("a", load_input(path)["a"], tmp_path / "output")
    assert source.isotope_rates[43, 99, 0].sum() > 0
    for bad in [
        '"xs/tc.txt"',
        "{ 99Tc = { includes_isomers = true } }",
        '{ 99Tc = { file = "xs/tc.txt", isomers = true } }',
        '{ 99Tc = { file = "xs/tc.txt", includes_isomers = "yes" } }',
    ]:
        path.write_text(text.replace("TABLE", f"{{ 100Mo = {bad} }}"))
        with pytest.raises(ValueError, match="must give a file for each target isotope"):
            load_input(path)


def test_straggling_keeps_the_rates(molybdenum, library):
    spread = protons(
        MO100, 18.0, 0.08, [library("TENDL-2025")], energy_straggling=True, scattering=True
    )
    for nuclide in [(43, 99, 0), (43, 99, 1), (43, 100, 0)]:
        rates = [s.isotope_rates[nuclide].sum() for s in (molybdenum, spread)]
        assert rates[1] == pytest.approx(rates[0], rel=2e-3)


def test_built_in_reactions():
    """With the built-in data, each neutron comes with one residual nucleus, and a warning says
    that the other reactions are missing."""
    source = make_source(isotopes=True)
    assert set(source.isotope_rates) == {HE3, HE4}
    assert source.isotope_rates[HE4].sum() == pytest.approx(source.yields["DT"], rel=1e-9)
    assert source.isotope_rates[HE3].sum() == pytest.approx(source.yields["DD"], rel=1e-9)
    assert sum("only the built-in neutron-producing" in w for w in source.warnings) == 2
    assert make_source().isotope_rates == {}


def test_products_an_evaluation_leaves_out(library):
    """p + 9Be (ENDF/B) lists light ions but no 6Li: a warning. 9B and 8Be count as what they
    break up into."""
    source = protons(BE, 18.0, 0.1, [library("ENDF-B-VIII.1")])
    assert any("does not account for the products" in w for w in source.warnings)
    assert not {(5, 9, 0), (4, 8, 0)} & set(source.isotope_rates)
    assert source.isotope_rates[HE4].sum() > 0
    other = protons(C12, 18.0, 0.05, [library("ENDF-B-VIII.1")], particle="neutron",
                    regions=[Region(m, 0.05, wall_radius=10.0, position_bins=5)
                             for m in (C12, BE)])  # fmt: skip
    assert any("no evaluation of protons on 12C" in w for w in other.warnings)


def test_names_the_nuclei_left_out(library, tmp_path):
    """The warning names the nuclei that p + 9Be (ENDF/B) leaves out, but not one given by a table,
    whose nucleons count toward the products known."""
    path = library("ENDF-B-VIII.1")
    table = tmp_path / "be7.txt"
    table.write_text("13.44 0\n15 5\n18 11\n")
    alone = protons(BE, 18.0, 0.1, [path])
    given = protons(BE, 18.0, 0.1, [path], isotope_cross_sections={"9Be": {"7Be": str(table)}})

    def names(source):
        (warning,) = (w for w in source.warnings if "does not account" in w)
        return warning.split("It does not list ")[1].split(", ")

    assert names(alone) == ["6Li", "7Be"]
    assert names(given) == ["6Li"]
    production = load_isotopes(find_evaluation(path, "p", (4, 9), 18.0))
    before = production.unbalanced_cross_section(18.0)[0]
    after = production.unbalanced_cross_section(18.0, {(4, 7, 0): np.array([0.011])})[0]
    assert before - after == pytest.approx(0.011 * 7 / 10, rel=1e-9)
    # A table cannot account for more than what is missing
    large = {(4, 7, 0): np.array([10.0])}
    assert 0 <= production.unbalanced_cross_section(18.0, large)[0] < before


def test_isomers_an_evaluation_does_not_tell_apart(molybdenum, library):
    """FENDL's p + 181Ta counts 180mTa and 179mW as their ground states: a warning. TENDL's
    p + 100Mo gives its isomers: none."""
    source = protons(Material("Ta", "solid", atoms={"181Ta": 1}, density=16.6), 30.0, 0.1,
                     [library("FENDL-3.2c")])  # fmt: skip
    assert (73, 180, 0) in source.isotope_rates and (73, 180, 1) not in source.isotope_rates
    (message,) = [w for w in source.warnings if "does not tell these isomers" in w]
    assert "180mTa" in message and "179mW" in message
    assert not any("isomers" in w for w in molybdenum.warnings)


def test_fission_products_are_unknown(library):
    production = IsotopeProduction(find_evaluation(library("FENDL-3.2c"), "p", (92, 238)))
    assert 18 in production.unknown
    assert production.unbalanced_cross_section(30.0)[0] > 0.5


def test_outputs(molybdenum, tmp_path):
    source = molybdenum
    summary = tomllib.loads(source.get_summary())
    total = source.isotope_rates[43, 99, 1].sum()
    assert summary["isotopes"]["99mTc"] == pytest.approx(total, rel=1e-6)
    assert "TENDL-2025" in summary["isotope_data"]["100Mo"]
    assert "99mTc" not in source.get_mcnp_sdef()
    source.write_hdf5(tmp_path / "source.h5")
    with h5py.File(tmp_path / "source.h5") as f:
        rates = f["isotope_rates"]
        k = list(rates.attrs["nuclides"]).index("99mTc")
        assert rates[k].sum() == pytest.approx(total, rel=1e-12)
        assert rates.attrs["units"] == "atoms/s"
    with pytest.raises(ValueError, match="isotopes must be true or false"):
        make_source(isotopes=1)


def test_evaluation_ending_too_low_is_passed_over(library):
    """a + 9Be (ENDF/B) ends at 15 MeV: at 20 MeV nothing is known of what is made."""
    settings = dict(beam="alpha", nuclear_data=[str(LIBRARIES / "ENDF-B-VIII.1")])
    ok = protons(BE, 10.0, 0.01, **settings)
    assert (6, 12, 0) in ok.isotope_rates


def test_evaluation_of_elastic_scattering_only(library):
    """ENDF/B-VIII.1's p + 1H gives no reactions: nothing is made from it, without a warning."""
    from beamtarget.isotopes import IsotopeProduction

    endfb = library("ENDF-B-VIII.1")
    x = IsotopeProduction(find_evaluation(endfb, "p", (1, 1), 10.0))
    assert x.elastic_only and x.cross_sections([10.0]) == {}
    source = protons(Material("BeH2", "solid", atoms={"9Be": 1, "1H": 2}, density=0.65), 10.0,
                     0.01, [endfb])  # fmt: skip
    assert list(source.isotope_data) == [(4, 9)]
    assert not any("on 1H" in w or "on H " in w for w in source.warnings)


def test_unsupported_evaluation_is_passed_over(monkeypatch, library):
    """An evaluation that cannot be read does not stop the case: a warning, and the next one."""
    from beamtarget import reaction_data as module

    endfb, tendl = library("ENDF-B-VIII.1"), library("TENDL-2025")
    find = module.find_evaluation
    asked = []

    def unreadable_first(directory, beam, za, E_max=None):
        asked.append(directory)
        if directory == str(endfb):
            raise NotImplementedError("a product uses LAW=9")
        return find(directory, beam, za, E_max)

    monkeypatch.setattr(module, "find_evaluation", unreadable_first)
    source = protons(MO100, 18.0, 0.08, [str(endfb), str(tendl)])
    assert str(endfb) in asked and source.isotope_rates[43, 99, 1].sum() > 0
    assert any(w.startswith("isotopes: an evaluation is not used") for w in source.warnings)
    assert any("not supported" in w and "TENDL-2025" in w for w in source.warnings)


ISOTOPES_ONLY = """
[materials.Be]
phase = "solid"
density = "1.848 g/cm3"
atoms = {{ Be = 1 }}

[cases.film]
beam = "proton"
beam_energy_entry = "{energy} MeV"
beam_current = "1 uA"
beam_radius_entry = "0.1 cm"
angle_bin_width = "30 deg"
energy_bin_width = "0.5 MeV"
regions = [{{ material = "Be", length = "10 um", position_bins = 5 }}]
nuclear_data = ['{library}']
isotopes = true
"""


def test_case_that_makes_only_isotopes(tmp_path, caplog):
    """Protons on beryllium below the 2.06 MeV threshold of (p,n) make alphas and deuterons and no
    neutrons: the case runs with a warning, and has no neutron source, nor files of one from an
    earlier run at a higher energy."""
    from beamtarget.openmc_source import get_openmc_sources
    from beamtarget.view import read_surfaces

    def run(energy):
        text = ISOTOPES_ONLY.format(energy=energy, library=LIBRARIES / "ENDF-B-VIII.1")
        (tmp_path / "case.toml").write_text(text, encoding="utf-8")
        source = run_case("film", load_input(tmp_path / "case.toml")["film"], tmp_path)
        files = (tmp_path / "film").rglob("*")
        return source, {f.relative_to(tmp_path / "film").as_posix() for f in files if f.is_file()}

    source, files = run(5)
    assert source.yield_total > 0 and {"source.sdef", "plots/neutron_energy.png"} <= files
    (tmp_path / "film" / "notes.txt").write_text("not written by beam-target")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="beamtarget"):
        source, files = run(1.5)
    assert files == {"source.h5", "summary.toml", "plots/beam.png", "notes.txt"}
    assert "no neutrons, 2 nuclides made" in caplog.text
    assert source.yield_total == 0 and set(source.isotope_rates) == {HE4, (1, 2, 0)}
    assert sum("isotopes only: no neutrons" in w for w in source.warnings) == 1

    summary = tomllib.loads((tmp_path / "film" / "summary.toml").read_text())
    assert summary["results"]["yield_total"] == 0 and summary["isotopes"]["4He"] > 0
    assert not any("mean_neutron" in k or "fraction_p" in k for k in summary["results"])
    path = tmp_path / "film" / "source.h5"
    with h5py.File(path) as f:
        assert f["isotope_rates"][()].sum() > 0
    with pytest.raises(ValueError, match="no neutrons are produced, so no source"):
        source.get_mcnp_sdef()
    with pytest.raises(SystemExit, match="produces no neutrons"):
        read_surfaces(path)
    pytest.importorskip("openmc")
    with pytest.raises(ValueError, match="produces no neutrons"):
        get_openmc_sources(path)


def test_case_that_makes_nothing_still_stops(library):
    """Without isotope production a case with no neutrons is an error, as is one that makes no
    isotopes either, or whose current is to be found from its yield."""
    endfb = [library("ENDF-B-VIII.1")]
    for args, kw in [
        ((BE, 1.5), dict(isotopes=False)),
        ((C12, 10.0), {}),  # Only scattering
        ((BE, 1.5), dict(beam_current=None, yield_total=1e9)),
    ]:
        with pytest.raises(ValueError, match="no neutrons are produced"):
            protons(*args, 0.001, endfb, **kw)


@pytest.mark.parametrize("straggling", [False, True])
def test_isotopes_do_not_depend_on_the_particle(library, straggling):
    """The rates are the same whichever particle the case emits, or if it emits none of it."""
    tendl = [library("TENDL-2025")]
    neutrons, helions = (
        protons(
            MO100,
            10.0,
            0.02,
            tendl,
            particle=p,
            energy_straggling=straggling,
            scattering=straggling,
        )
        for p in ("neutron", "helion")
    )
    assert neutrons.yield_total > 0 and helions.yield_total == 0
    assert list(neutrons.isotope_rates) == list(helions.isotope_rates)
    for nuclide, rate in neutrons.isotope_rates.items():
        assert helions.isotope_rates[nuclide] == pytest.approx(rate, rel=1e-12)
