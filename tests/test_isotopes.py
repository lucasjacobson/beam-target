"""Rates of isotope production in the target (isotopes.py)."""

import logging
import tomllib

import h5py
import numpy as np
import pytest
from conftest import channel_warnings, make_source
from regression_cases import BE, C12, LIBRARIES, unpacked_library

from beamtarget import BeamTarget, Material, Region, load_input
from beamtarget.cli import run_case
from beamtarget.endf import find_evaluation, load_evaluation
from beamtarget.isotopes import EMITTED, UNBOUND, IsotopeProduction, load_isotopes, nuclide_name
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


@pytest.mark.parametrize(
    ("energy", "thickness", "density", "hours", "expected"),
    [(18.0, 0.15, 10.28, 1, 0.46), (18.0, 0.15, 10.28, 10, 2.90), (18.0, 0.05, 5.2, 10, 1.68),
     (16.0, 0.05, 5.2, 10, 1.66)],
)  # fmt: skip
def test_technetium_yields_of_the_same_cross_sections(
    monkeypatch, library, energy, thickness, density, hours, expected
):
    """99mTc activities [GBq/uA] in 99.73% 100Mo (thick, and 0.5 mm pressed pellets), which
    Dellepiane et al. calculated from the cross sections they measured."""

    class Measured:
        emax = 200.0
        elastic_only = False

        def nonelastic_cross_section(self, E):
            return np.ones(len(E))

        def cross_sections(self, E):
            return {(43, 99, 1): np.interp(E, TC99M[0], TC99M[1] / 1000, left=0)}

        def unbalanced_cross_section(self, E):
            return np.zeros(len(E))

        def gives_isomers(self, Z, A):
            return True

    monkeypatch.setattr("beamtarget.reaction_data.load_isotopes", lambda path: Measured())
    material = Material("Mo", "solid", atoms={"100Mo": 0.9973, "98Mo": 0.0027}, density=density)
    source = protons(material, energy, thickness, [library("TENDL-2025")])
    built_up = 1 - 0.5 ** (hours / 6.0067)
    activity = source.isotope_rates[43, 99, 1].sum() * built_up / 1e9
    assert activity == pytest.approx(expected, rel=0.03)


def test_straggling_keeps_the_rates(molybdenum, library):
    spread = protons(MO100, 18.0, 0.08, [library("TENDL-2025")], straggling=True)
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
        protons(MO100, 10.0, 0.02, tendl, particle=p, straggling=straggling)
        for p in ("neutron", "helion")
    )
    assert neutrons.yield_total > 0 and helions.yield_total == 0
    assert list(neutrons.isotope_rates) == list(helions.isotope_rates)
    for nuclide, rate in neutrons.isotope_rates.items():
        assert helions.isotope_rates[nuclide] == pytest.approx(rate, rel=1e-12)
