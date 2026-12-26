"""Evaluated nuclear data (endf.py) and reactions calculated from it."""

import os
import shutil
import tomllib
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import channel_warnings, local_library
from regression_cases import unpacked_library

from beamtarget import BeamTarget, Material, Region, endf, load_input
from beamtarget.endf import (
    ParticleProduction,
    Tabulated,
    _number,
    _parse_name,
    choose_variant,
    find_evaluation,
    separation_energy,
)
from beamtarget.nuclear import beam_key, parse_atom, two_body_energy_range
from beamtarget.units import KEV, MEV, MILLIAMPERE, MILLIRADIAN, TORR, ZERO_CELSIUS

DATA = Path(__file__).parent / "data" / "endf"
ENDFB = DATA / "ENDF-B-VIII.1"
TENDL25 = DATA / "TENDL-2025"
P_BE9 = ENDFB / "protons" / "p-004_Be_009.endf"
BE = Material("Be", "solid", atoms={"Be": 1}, density=1.848)

# MCNP: neutrons created by charged-particle reactions per beam particle in thick Be
# (MCNP 6.2 with ENDF/B-VII.0 protons, the same LANL evaluation as ENDF/B-VIII.1)
MCNP_PROTONS = {10: 3.3893e-03, 18: 1.2004e-02, 30: 2.9426e-02}


def thick_be(beam, energy_MeV, nuclear_data, length=1.0, position_bins=60, **kw):
    """A Be block thick enough to stop the beam."""
    return BeamTarget(
        name=f"{beam}{energy_MeV}",
        regions=[
            Region(
                BE,
                length=length,
                wall_radius=10.0,
                position_bins=position_bins,
            )
        ],  # fmt: skip
        beam_energy_entry=energy_MeV * MEV,
        beam_current=1 * MILLIAMPERE,
        beam_radius_entry=0.1,
        angle_bin_width=10.0,
        energy_bin_width=0.1 * MEV,
        beam=beam,
        nuclear_data=None if nuclear_data is None else [str(d) for d in nuclear_data],
        **kw,
    )


# --- Reading evaluations -------------------------------------------------------------------


def test_reads_proton_evaluation():
    x = ParticleProduction(P_BE9)
    assert (x.beam, x.target, x.emax) == ("p", (4, 9), 113.0)
    assert [(c.mt, c.law) for c in x.channels] == [(5, 1)] + [(mt, 2) for mt in range(50, 56)]
    # Below the (p,n) threshold of 2.06 MeV there are no neutrons
    assert x.production_cross_section(2.0) == 0
    assert x.production_cross_section(18.0) == pytest.approx(0.4607, abs=1e-4)
    assert x.missing_fraction(18.0) == 0


@pytest.fixture(scope="module")
def unpacked(tmp_path_factory):
    """The bundled libraries with their compressed (.xz) files unpacked: name -> directory."""
    directory = tmp_path_factory.mktemp("libraries")
    return lambda name: unpacked_library(name, directory)


def test_kalbach_slope_from_systematics(unpacked):
    """ENDF/B-VIII.1's p + 184W gives Kalbach-Mann distributions without the slope (taken from
    the systematics) and with histogram outgoing energies."""
    x = ParticleProduction(unpacked("ENDF-B-VIII.1") / "protons" / "p-074_W_184.endf")
    assert (x.beam, x.target, x.emax) == ("p", (74, 184), 150.0)
    dist = x.channels[0].distributions[5]
    assert dist.kind == "kalbach" and dist.params.shape[1] == 1 and dist.lep == 1


def test_reads_tendl_evaluation(unpacked):
    x = ParticleProduction(unpacked("TENDL-2025") / "h" / "h-Li007.tendl")
    assert (x.beam, x.target, x.emax) == ("h", (3, 7), 200.0)
    assert x.missing_fraction(30.0) == 0


@pytest.mark.parametrize(
    "path, energy",
    [(P_BE9, 18.0), (P_BE9, 70.0), ("ENDF-B-VIII.1/protons/p-074_W_184.endf", 40.0)],
)
def test_lab_spectrum_conserves_the_total(path, energy, unpacked):
    """Binned into lab angles and energies, the spectrum adds up to the production cross
    section exactly, and forward neutrons are faster than backward ones."""
    if isinstance(path, str):  # In a compressed library
        library, rest = path.split("/", 1)
        path = unpacked(library) / rest
    x = ParticleProduction(path)
    angles = np.arange(0, 181, 10.0)
    top = x.max_lab_energy(energy)
    edges = np.arange(0, np.ceil(top / 0.1) * 0.1 + 0.05, 0.1)
    spectrum, total = x.lab_spectrum(energy, angles, edges)
    assert spectrum.sum() == pytest.approx(x.production_cross_section(energy), rel=1e-10)
    assert total == pytest.approx(spectrum.sum(), rel=1e-12)
    mids = (edges[:-1] + edges[1:]) / 2
    mean = np.sum(spectrum * mids, axis=1) / spectrum.sum(axis=1)
    assert mean[0] > mean[-1]


@pytest.mark.parametrize(
    "field, value",
    [(" 1.234567+3", 1234.567), ("-2.500000-12", -2.5e-12), (" 6.01200+ 3", 6012.0),
     (" 1.00000- 5", 1e-5), ("  1.5e+2   ", 150.0), ("           ", 0.0)],
)  # fmt: skip
def test_endf_numbers(field, value):
    """ENDF numbers without the "e", including Fortran's blank after the exponent's sign."""
    assert _number(field) == pytest.approx(value, rel=1e-12)


def test_continuum_is_mixed_by_unit_base():
    """Between tabulated incident energies (16 and 18 MeV for p + 9Be), the continuum's upper
    edge moves with the beam energy. Mixed literally (INT=2), it jumped to near the 18 MeV
    edge just above 16 MeV: a stripe in a thick target, and neutrons above what the
    reaction can give."""
    x = ParticleProduction(P_BE9)
    assert all(c.unit_base for c in x.channels if c.law == 1)
    edges = np.arange(0, 20.0001, 0.05)

    def top(E):  # Highest forward (0-10 degree) neutron energy of the continuum
        spectrum, _ = x.lab_spectrum(E, [0.0, 10.0, 180.0], edges, two_body=False)
        return edges[np.flatnonzero(spectrum[0] > spectrum[0].max() * 1e-6)[-1] + 1]

    low, mid, high = top(16.0), top(17.0), top(18.0)
    assert low < mid < high
    assert mid == pytest.approx((low + high) / 2, abs=0.1)


def test_two_body_channels_at_each_beam_energy():
    """two_body_spectrum, at one beam energy, gives the two-body part of lab_spectrum."""
    x = ParticleProduction(P_BE9)
    angles = np.arange(0, 181, 10.0)
    edges = np.arange(0, 12.05, 0.1)
    full, total = x.lab_spectrum(12.0, angles, edges, num_cm_angles=360)
    rest, total_rest = x.lab_spectrum(12.0, angles, edges, num_cm_angles=360, two_body=False)
    two_body, sigma = x.two_body_spectrum([12.0, 12.0], [1.0, 0.0], [0, 1], 2, angles, edges)
    assert np.allclose(two_body[0], full - rest, rtol=1e-12, atol=1e-15)
    assert not two_body[1].any()  # Its weight is zero
    assert sigma[0] == pytest.approx(total - total_rest, rel=1e-12)
    assert sigma[0] == pytest.approx(
        sum(c.production(12.0) for c in x.channels if c.law == 2), rel=1e-12
    )


def test_kalbach_slope_systematics(unpacked):
    """The slope grows with the emitted energy; separation energies are sensible (a
    neutron is bound by roughly 6-8 MeV in 12C, the compound of alpha + 9Be)."""
    x = ParticleProduction(unpacked("ENDF-B-VIII.1") / "protons" / "p-074_W_184.endf")
    a = x.kalbach_slope(40.0, np.array([1.0, 10.0, 30.0]))
    assert np.all(np.diff(a) > 0) and np.all(a > 0)
    assert 3 < separation_energy(6, 13, 6, 12, (0, 1)) < 10


@pytest.mark.parametrize(
    "name, parsed",
    [
        ("p-Be009.tendl", ("p", "Be", 9, 0)),
        ("p-Be009-mt.tendl", ("p", "Be", 9, 1)),
        ("a-Be009-s0.tendl", ("a", "Be", 9, 4)),
        ("p-004_Be_009.endf", ("p", "Be", 9, 0)),
        ("d_0425_4-Be-9.endf", ("d", "Be", 9, 0)),
        ("n-004_Be_009.endf", None),  # Neutron data: not a beam
        ("p-Ac222m-mt.tendl", None),  # Isomer targets are not used
    ],
)
def test_library_file_names(name, parsed):
    assert _parse_name(name) == parsed


def test_find_evaluation(unpacked):
    assert Path(find_evaluation(ENDFB, "p", (4, 9))) == P_BE9
    tendl = unpacked("TENDL-2025")
    assert Path(find_evaluation(tendl, "h", (3, 7))) == tendl / "h" / "h-Li007.tendl"
    assert find_evaluation(ENDFB, "d", (4, 9)) is None
    assert find_evaluation(DATA / "missing", "p", (4, 9)) is None


class _Variant:
    """A stand-in evaluation whose explicit channels leave `share` of the non-elastic cross
    section uncovered (None: it cannot be read)."""

    def __init__(self, share):
        self.share = share

    def missing_share(self, E_max=None):
        if self.share is None:
            raise NotImplementedError("unsupported representation")
        return self.share


@pytest.mark.parametrize(
    "shares, chosen",
    [
        ({"": 0.0, "-mt": 0.0}, ""),  # Equally complete: the standard file
        ({"": 0.005, "-mt": 0.0}, ""),  # Within VARIANT_TIE
        ({"": 0.10, "-mt": 0.0}, "-mt"),  # The standard file misses channels (d + 9Be)
        ({"": 0.0, "-mt": 0.40, "-s60": 0.08}, ""),  # -mt misses channels (above 30 MeV)
        ({"": 0.05, "-s0": 0.0}, ""),  # The lumped -s0 is not compared, though complete
        ({"-s20": 0.0, "-s0": 0.0}, "-s20"),  # Lumped files only: the first
        ({"": None, "-mt": 0.30}, "-mt"),  # A variant that cannot be read is passed over
    ],
)
def test_most_complete_tendl_variant_is_chosen(tmp_path, monkeypatch, shares, chosen):
    variants = {}
    for suffix, share in shares.items():
        path = tmp_path / f"d-Be009{suffix}.tendl"
        path.write_text("")
        variants[str(path)] = _Variant(share)
    monkeypatch.setattr(endf, "load_evaluation", lambda path: variants[str(path)])
    assert Path(find_evaluation(tmp_path, "d", (4, 9), E_max=40)).name == f"d-Be009{chosen}.tendl"


def test_choose_variant_raises_if_no_variant_can_be_read(tmp_path, monkeypatch):
    paths = [str(tmp_path / f"p-Be009{s}.tendl") for s in ("", "-mt")]
    monkeypatch.setattr(endf, "load_evaluation", lambda path: _Variant(None))
    with pytest.raises(NotImplementedError):
        choose_variant(paths, 40)


# The TENDL-2025 variant files (standard, -mt, -s60, -s20, -s0) of p + 9Be and d + 9Be
TENDL25_VARIANTS = local_library("BEAM_TARGET_TENDL_VARIANTS_DIR")


@pytest.mark.skipif(
    not (TENDL25_VARIANTS and (TENDL25_VARIANTS / "p-Be009").is_dir()),
    reason="BEAM_TARGET_TENDL_VARIANTS_DIR (TENDL-2025 variant files) not set",
)
def test_tendl2025_variants():
    """In TENDL-2025, -mt misses most p + 9Be channels above 30 MeV and the standard file
    misses some d + 9Be channels below it, so the standard file is used for protons and -mt
    for deuterons; -s0 is complete but not compared."""
    p = find_evaluation(TENDL25_VARIANTS, "p", (4, 9), E_max=70)
    d = find_evaluation(TENDL25_VARIANTS, "d", (4, 9), E_max=70)
    assert Path(p).name == "p-Be009.tendl"
    assert Path(d).name == "d-Be009-mt.tendl"
    mt = ParticleProduction(TENDL25_VARIANTS / "p-Be009" / "p-Be009-mt.tendl")
    assert mt.missing_share(70) > 0.2 > ParticleProduction(p).missing_share(70)
    assert (
        ParticleProduction(TENDL25_VARIANTS / "p-Be009" / "p-Be009-s0.tendl").missing_share() == 0
    )


# --- Thick-target benchmarks against MCNP --------------------------------------------------


@pytest.mark.parametrize("energy", list(MCNP_PROTONS))
def test_protons_on_thick_be_match_mcnp(energy):
    s = thick_be("proton", energy, ["drosg", ENDFB], length=1.0)
    assert s.beam_energy_grid[-1] == 0  # The beam stops in the target
    assert s.yield_total / s.particle_rate == pytest.approx(MCNP_PROTONS[energy], rel=0.01)
    assert s.reaction_data["p9Be_xn"].startswith("ENDF/B-VIII.1")
    assert channel_warnings(s) == []


@pytest.mark.parametrize("energy, library", [(15, "ENDF/B-VIII.1"), (30, "TENDL-2025")])
def test_evaluation_ending_below_the_beam_energy_is_skipped(energy, library, unpacked):
    """ENDF/B-VIII.1's helion + 7Li ends at 20 MeV: above that the next library (TENDL-2025,
    the only one with helions above 20 MeV) is used."""
    li7 = Material("7Li", "solid", atoms={"7Li": 1}, density=0.534)
    s = BeamTarget(
        name=f"h{energy}", regions=[Region(li7, length=1e-3, wall_radius=1.0, position_bins=2)],
        beam_energy_entry=energy * MEV, beam_current=1e-3 * MILLIAMPERE, beam_radius_entry=0.1,
        angle_bin_width=10.0, energy_bin_width=0.1 * MEV, beam="helion",
        nuclear_data=["drosg", ENDFB, unpacked("TENDL-2025")],
    )  # fmt: skip
    assert s.reaction_data["h7Li_xn"].startswith(library)


def test_no_evaluation_reaching_the_beam_energy():
    """With only the 15 MeV evaluation there are no data for 30 MeV alphas on 9Be."""
    with pytest.raises(ValueError, match="no neutrons are produced"):
        thick_be("alpha", 30, ["drosg", ENDFB], length=0.1)


def test_attenuation_and_power_balance():
    """The beam loses some particles to nuclear reactions on its way; the power they carry is
    deposited in the target, and the power still adds up."""
    s = thick_be("proton", 30, ["drosg", ENDFB], length=0.5)
    assert 0.03 < 1 - s.survival_grid[-1] < 0.06  # About 4% at 30 MeV
    assert np.all(np.diff(s.survival_grid) <= 0)
    total = s.deposited_power + s.wall_power + s.backstop_power
    assert total == pytest.approx(s.beam_power_entry, rel=1e-12)
    assert 0 < s.nuclear_power < s.deposited_power


def test_drosg_first_keeps_its_reactions():
    """DROSG first: a D/T gas uses DROSG even with an evaluated library after it, so the
    results do not change; a Be atom in the gas uses the library."""
    gas = Material("DT + Be", "gas", molecules={"D2": 0.5, "T2": 0.5})
    regions = [Region(gas, length=50.0, pressure=5 * TORR, temperature=25 + ZERO_CELSIUS,
                      wall_radius=1.0, position_bins=10, position_substeps=4,
                      divergence=30 * MILLIRADIAN)]  # fmt: skip
    kw = dict(name="t", regions=regions, beam_energy_entry=280 * KEV,
              beam_current=10 * MILLIAMPERE, beam_radius_entry=0.2, angle_bin_width=10.0,
              energy_bin_width=0.01 * MEV)  # fmt: skip
    plain = BeamTarget(**kw)
    with_library = BeamTarget(**kw, nuclear_data=["drosg", str(ENDFB)])
    assert list(with_library.reactions) == ["DD", "DT"]
    assert with_library.yield_total == plain.yield_total
    assert np.all(with_library.survival_grid == 1)


# --- Outputs -------------------------------------------------------------------------------


def test_data_recorded_in_outputs(tmp_path):
    s = thick_be("proton", 18, ["drosg", ENDFB], length=0.5, position_bins=20)
    summary = tomllib.loads(s.get_summary())
    assert summary["inputs"]["nuclear_data"] == ["drosg", str(ENDFB)]
    assert summary["reactions"]["p9Be_xn"]["reaction"] == "9Be(p,xn)"
    data = summary["reactions"]["p9Be_xn"]["data"]
    assert "LANL" in data
    # The file relative to its library's directory, which nuclear_data_dirs lists in full
    assert data.endswith(" (protons/p-004_Be_009.endf)")
    assert str(ENDFB) not in data
    assert summary["results"]["beam_nuclear_loss"] > 0
    s.write_hdf5(tmp_path / "s.h5")
    with h5py.File(tmp_path / "s.h5") as f:
        assert f["neutrons_p9Be_xn"].attrs["data"] == s.reaction_data["p9Be_xn"]
    assert "p9Be_xn" in s.get_mcnp_sdef()  # Data recorded in the SDEF header too


INPUT = """
[materials.Be]
phase = "solid"
density = "1.848 g/cm3"
atoms = { Be = 1 }

[cases.p18]
beam = "proton"
beam_energy_entry = "18 MeV"
beam_current = "1 mA"
beam_radius_entry = "0.1 cm"
angle_bin_width = "10 deg"
energy_bin_width = "0.1 MeV"
nuclear_data = ["drosg", "LIBRARY"]
regions = [{ material = "Be", length = "0.5 cm", wall_radius = "10 cm", position_bins = 10, position_substeps = 10 }]
"""


def _same_dirs(entries, expected):
    """Whether nuclear_data entries are the expected ones, comparing directories as the
    operating system does (on Windows, "c:\\..." and "C:\\..." are the same directory)."""

    def norm(entry):
        return os.path.normcase(os.path.normpath(str(entry)))

    return [norm(e) for e in entries] == [norm(e) for e in expected]


def _library_copy(directory):
    """A copy of ENDFB's p + 9Be evaluation in directory/library, to point at with a relative
    path (the repository can be on another drive than the temporary files, as on Windows CI)."""
    library = directory / "library"
    (library / "protons").mkdir(parents=True)
    shutil.copy(ENDFB / "protons" / "p-004_Be_009.endf", library / "protons")
    return library


def test_input_file_nuclear_data(tmp_path):
    """nuclear_data in an input file: relative directories are taken from the input file's
    directory; a missing directory is an error; the default is DROSG alone."""
    library = _library_copy(tmp_path)
    path = tmp_path / "input" / "input.toml"
    path.parent.mkdir()
    path.write_text(INPUT.replace("LIBRARY", "../library"))
    case = load_input(path)["p18"]
    assert _same_dirs(case["source"]["nuclear_data"], ["drosg", library])
    s = BeamTarget(name="p18", **case["source"])
    assert s.yield_total / s.particle_rate == pytest.approx(MCNP_PROTONS[18], rel=0.02)

    path.write_text(INPUT.replace("LIBRARY", "nowhere"))
    with pytest.raises(ValueError, match="'nowhere' is not 'drosg', a library defined in"):
        load_input(path)
    # Not set: left to the configuration's default (none here), which is DROSG alone
    path.write_text(INPUT.replace('nuclear_data = ["drosg", "LIBRARY"]\n', ""))
    source = load_input(path)["p18"]["source"]
    assert source["nuclear_data"] is None
    with pytest.raises(ValueError, match="no neutrons are produced"):  # DROSG has no 9Be
        BeamTarget(name="p18", **source)


# --- The user's configuration file: named libraries ----------------------------------------


def write_config(tmp_path, monkeypatch, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    monkeypatch.setenv("BEAM_TARGET_CONFIG", str(path))
    return path


def test_named_libraries(tmp_path, monkeypatch):
    """Input files name libraries defined in the configuration (relative directories there
    are from the configuration file's directory); outputs record the names and directories;
    the configuration's default list is used where a case sets none."""
    library = _library_copy(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    write_config(
        data,
        monkeypatch,
        f'[libraries]\nendfb81 = "../library"\ntendl25 = "{TENDL25.as_posix()}"\n\n'
        '[defaults]\nnuclear_data = ["drosg", "endfb81", "tendl25"]\n',
    )
    path = tmp_path / "input.toml"
    path.write_text(INPUT.replace('"LIBRARY"', '"endfb81"'))
    source = load_input(path)["p18"]["source"]
    assert source["nuclear_data"] == ["drosg", "endfb81"]
    s = BeamTarget(name="p18", **source)
    assert _same_dirs(s.nuclear_data, ["drosg", library])
    summary = tomllib.loads(s.get_summary())["inputs"]
    assert summary["nuclear_data"] == ["drosg", "endfb81"]
    assert _same_dirs(summary["nuclear_data_dirs"], ["drosg", library])
    assert s.yield_total / s.particle_rate == pytest.approx(MCNP_PROTONS[18], rel=0.02)

    # No nuclear_data in the case: the configuration's default list
    path.write_text(INPUT.replace('nuclear_data = ["drosg", "LIBRARY"]\n', ""))
    s = BeamTarget(name="p18", **load_input(path)["p18"]["source"])
    assert s.nuclear_data_given == ["drosg", "endfb81", "tendl25"]
    assert "p9Be_xn" in s.reactions_present()


def test_unknown_library_name(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, f'[libraries]\nendfb81 = "{ENDFB.as_posix()}"\n')
    with pytest.raises(ValueError, match=r"'fendl' is not 'drosg'.*\(defined: endfb81\)"):
        thick_be("proton", 18, ["drosg", "fendl"])


@pytest.mark.parametrize(
    "text, message",
    [
        ("[library]\n", "unknown table"),
        ('[libraries]\ndrosg = "x"\n', "cannot define 'drosg'"),
        ("[libraries]\nendf = 3\n", "must be a directory"),
        ('[defaults]\nnuclear_data = "drosg"\n', "must be a list"),
        ('[defaults]\nbeam = "proton"\n', "unknown setting"),
    ],
)
def test_invalid_configuration(tmp_path, monkeypatch, text, message):
    write_config(tmp_path, monkeypatch, text)
    with pytest.raises(ValueError, match=message):
        thick_be("proton", 18, None)


# --- Lab-frame tables (LAW=7), from the bundled FENDL-3.2c files ---------------------------

# A full FENDL-3.2c library, for the few files not bundled (d + 238U)
FENDL_FULL = local_library("BEAM_TARGET_FENDL_DIR", "fendl32c")


@pytest.fixture(scope="module")
def fendl(unpacked):
    """The bundled FENDL-3.2c files (p + 7Li, 12C, 181Ta, 238U; d + 7Li, 9Be), unpacked."""
    return unpacked("FENDL-3.2c")


@pytest.mark.parametrize("path, energy", [(P_BE9, 18.0)])  # Smooth there in the data
def test_slow_lab_neutrons_bin_smoothly_in_angle(path, energy):
    """Neutrons that are slow in the lab come from CM energies near the CM's own speed,
    where the lab angle changes quickly with the CM energy. Pieces half an energy bin wide
    put them in separate angle bins (neighbors differing by tens of percent); the narrower
    pieces there keep the angular distribution smooth."""
    x = ParticleProduction(path)
    angles = np.arange(0, 180.5, 1.0)
    edges = np.arange(0, np.ceil(x.max_lab_energy(energy) / 0.1) * 0.1 + 0.05, 0.1)
    spectrum, _ = x.lab_spectrum(energy, angles, edges, num_cm_angles=1440, two_body=False)
    solid = 2 * np.pi * (np.cos(np.radians(angles[:-1])) - np.cos(np.radians(angles[1:])))
    mids = (edges[:-1] + edges[1:]) / 2
    for lo, hi in [(0, 0.5), (0.5, 1)]:
        a = spectrum[:, (mids > lo) & (mids < hi)].sum(axis=1) / solid
        ratio = a[1:-1] / ((a[:-2] + a[2:]) / 2)
        # Away from the edges of the angles these energies can reach
        inside = np.min([a[:-2], a[1:-1], a[2:]], axis=0) > 0.1 * a.max()
        assert np.all(np.abs(ratio[inside] - 1) < 0.05), (lo, hi, ratio[inside].min())


def test_energy_pieces_follow_the_requested_widths():
    """Pieces are equal and at most max_step wide without a width function, and as narrow as
    it asks where it asks for less; the probabilities are exact either way."""
    energies = np.array([0.0, 0.3, 1.0, 4.0])
    f0 = np.array([1.0, 2.0, 0.5, 0.0])
    plain, p_plain, _ = endf._energy_points(energies, f0, 2, 0.05)
    assert p_plain.sum() == pytest.approx(1.0, rel=1e-12)
    assert np.max(np.diff(plain)) <= 0.05 + 1e-12
    step = lambda e: np.where((e > 0.5) & (e < 0.7), 0.001, 1.0)  # noqa: E731
    fine, p_fine, _ = endf._energy_points(energies, f0, 2, 0.05, step)
    assert p_fine.sum() == pytest.approx(1.0, rel=1e-12)
    inside = (fine > 0.51) & (fine < 0.69)
    assert np.max(np.diff(fine[inside])) < 0.0011
    # The mean energy is about the same (each piece is placed at its middle)
    assert np.sum(fine * p_fine) == pytest.approx(np.sum(plain * p_plain), rel=1e-3)


@pytest.mark.parametrize("angle_bin_width", [2.0, 3.0, 5.0])
def test_lab_tables_bin_smoothly_at_any_angle_bin(angle_bin_width, fendl):
    """FENDL-3.2c's p + 181Ta is given as lab-frame tables every 10 degrees. Cells that ignored
    the output bin edges gave some bins one cell more than their neighbors: a regular stripe
    of up to 25% with 3-degree bins. Each bin must now be within 3% of its neighbors' mean."""
    ta = Material("Ta", "solid", atoms={"181Ta": 1}, density=16.654)
    s = BeamTarget(
        name="ta", regions=[Region(ta, wall_radius=10.0, position_bins=4, position_substeps=10)],
        beam_energy_entry=30 * MEV, beam_current=1e-3 * MILLIAMPERE, beam_energy_backstop=10 * KEV,
        beam_radius_entry=0.5, angle_bin_width=angle_bin_width,
        energy_bin_width=0.5 * MEV, beam="proton", nuclear_data=[str(fendl)],
    )  # fmt: skip
    assert s.reactions["p181Ta_xn"].production.channels[0].law == 7
    per_sr = np.sum(s.neutrons["p181Ta_xn"], axis=(0, 2)) / s.solid_angles_out
    neighbors = (per_sr[:-2] + per_sr[2:]) / 2
    assert np.all(np.abs(per_sr[1:-1] / neighbors - 1) < 0.03)


def test_deuterons_on_beryllium_against_meadows(fendl):
    """Neutrons at 0 degrees from 7 MeV deuterons on thick beryllium, per sr and uC (Meadows,
    ANL/NDM-124, 4% systematic uncertainty): FENDL-3.2c agrees above 2 MeV, and gives too few below
    (see the data README)."""
    be = Material("Be", "solid", atoms={"Be": 1}, density=1.848)
    s = BeamTarget(
        name="be", regions=[Region(be, 0.05, wall_radius=10.0, position_bins=10)],
        beam_energy_entry=7 * MEV, beam_current=1e-6, beam_radius_entry=0.1, angle_bin_width=3.0,
        energy_bin_width=20 * KEV, beam="deuteron", nuclear_data=[str(fendl)],
    )  # fmt: skip
    ahead = np.append(0, np.cumsum(s.neutrons["d9Be_xn"].sum(axis=0)[0])) / s.solid_angles_out[0]
    edges = np.array([0.0594, 0.4996, 1.0005, 1.9793, 3.1680, 20.0]) * MEV
    below = np.interp(edges, s.neutron_energy_grid["d9Be_xn"], ahead)
    measured = np.array([0.226, 0.387, 0.897, 1.107, 2.043]) * 1e9  # The five add up to 4.66e9
    assert np.diff(below) / measured == pytest.approx([0.77, 0.64, 0.73, 0.94, 1.07], abs=0.02)


def test_deuterons_with_lab_tables_match_mcnp(fendl):
    """FENDL-3.2c's d + 9Be (JENDL/DEU-2020) is given as lab-frame tables (LAW=7)."""
    s = thick_be("deuteron", 18, ["drosg", fendl], length=0.5)
    assert s.reactions["d9Be_xn"].production.channels[0].law == 7
    assert s.yield_total / s.particle_rate == pytest.approx(1.2896e-02, rel=0.01)


# MCNP 6.3: neutrons created by charged-particle reactions per 30 MeV beam particle in thick
# targets, from the same evaluations (statistical errors 0.6-1.7%): FENDL-3.2c, and TENDL-2021 for
# alphas. (beam, isotope, density [g/cm3], neutrons)
MCNP_THICK = [
    ("alpha", "9Be", 1.848, 3.0985e-03),
    ("deuteron", "27Al", 2.7, 1.5730e-02),
    ("deuteron", "181Ta", 16.654, 1.6660e-02),
    ("deuteron", "238U", 18.95, 9.6443e-03),
    ("proton", "27Al", 2.7, 6.0492e-03),
    ("proton", "181Ta", 16.654, 1.6745e-02),
    ("proton", "232Th", 11.7, 1.4900e-02),
    ("proton", "238U", 18.95, 2.7612e-02),
]


@pytest.mark.parametrize("beam, isotope, density, neutrons", MCNP_THICK)
def test_thick_targets_match_mcnp(beam, isotope, density, neutrons, unpacked, fendl):
    """This tests the calculation, not the data: MCNP has no fission neutrons either where the
    evaluation leaves them out. MCNP also follows the charged particles made in reactions, which
    can react again, and has its own stopping powers: about 2% more than ICRU 49's model in Ta, and
    2-3% less in U, which probably explains the largest differences."""
    target = parse_atom(isotope)
    library = unpacked("TENDL-2021") if beam == "alpha" else fendl
    if find_evaluation(library, beam_key(beam), target) is None:  # Not bundled
        library = FENDL_FULL
        if not library:
            pytest.skip("no full FENDL-3.2c library (fendl32c, or BEAM_TARGET_FENDL_DIR)")
    material = Material(isotope, "solid", atoms={isotope: 1}, density=density)
    s = BeamTarget(
        name="thick", regions=[Region(material, wall_radius=10.0, position_bins=60)],
        beam_energy_entry=30 * MEV, beam_energy_backstop=10 * KEV, beam=beam,
        beam_current=1 * MILLIAMPERE, beam_radius_entry=0.1, angle_bin_width=30.0,
        energy_bin_width=1 * MEV, nuclear_data=[str(library)],
    )  # fmt: skip
    assert s.yield_total / s.particle_rate == pytest.approx(neutrons, rel=0.03)


def thin_li7(energy_MeV, nuclear_data):
    """Protons through a thin 7Li film."""
    li = Material("7Li", "solid", atoms={"7Li": 1}, density=0.534)
    return BeamTarget(
        name=f"p{energy_MeV}",
        regions=[Region(li, length=2e-4, wall_radius=1.0, position_bins=1, position_substeps=4)],
        beam_energy_entry=energy_MeV * MEV, beam_current=1e-3 * MILLIAMPERE, beam_radius_entry=0.1,
        angle_bin_width=10.0, energy_bin_width=0.05 * MEV, beam="proton",
        nuclear_data=[str(d) for d in nuclear_data],
    )  # fmt: skip


def better_warnings(s):
    return [w for w in s.warnings if "that gives these channels' neutrons" in w]


def test_better_evaluation_named_for_open_channels(tmp_path, monkeypatch, fendl):
    """Above 7Li(p,n3He)4He (3.70 MeV) the built-in 7Li(p,n) lines miss neutrons; FENDL-3.2c's
    p + 7Li gives them, so a warning says to list it before "drosg", in the case's
    nuclear_data or (if not there) from the configuration file. Below the threshold, or with
    FENDL-3.2c first (so it is used), there is no such warning."""
    (better,) = better_warnings(thin_li7(5.0, ["drosg", fendl]))
    assert 'before "drosg" in nuclear_data' in better and "p_0328_3-Li-7.endf" in better
    assert better_warnings(thin_li7(3.0, ["drosg", fendl])) == []
    s = thin_li7(5.0, [fendl, "drosg"])
    assert better_warnings(s) == [] and "p7Li_xn" in s.reactions
    write_config(tmp_path, monkeypatch, f'[libraries]\nfendl = "{fendl.as_posix()}"\n')
    (better,) = better_warnings(thin_li7(5.0, ["drosg"]))
    assert 'add "fendl" (from your configuration file)' in better


# A full ENDF/B-VIII.1 library (the bundled one has no p + 7Li)
ENDFB_FULL = local_library("BEAM_TARGET_ENDFB_DIR", "endfb81")


@pytest.mark.skipif(
    not (ENDFB_FULL and find_evaluation(ENDFB_FULL, "p", (3, 7))),
    reason="no full ENDF/B-VIII.1 library (endfb81, or BEAM_TARGET_ENDFB_DIR)",
)
def test_no_better_evaluation_from_two_body_levels_only():
    """ENDF/B-VIII.1's p + 7Li gives only the two levels the built-in data have (MT=50, 51),
    so it is not suggested."""
    s = thin_li7(5.0, ["drosg", ENDFB_FULL])
    assert any("7Li(p,n3He)4He is open" in w for w in s.warnings)
    assert better_warnings(s) == []


def test_every_neutron_product_of_a_section_is_read(fendl):
    """FENDL-3.2c's p + 7Li (JENDL-5) lists the MT=5 neutrons twice, below and above 10 MeV;
    reading only the first lost every neutron above 10 MeV."""
    x = ParticleProduction(fendl / "proton" / "p_0328_3-Li-7.endf")
    assert [c.mt for c in x.channels].count(5) == 2
    assert x.production_cross_section(30.0) > 0.1  # b, all from the second product
    angles = np.arange(0, 181, 10.0)
    edges = np.arange(0, np.ceil(x.max_lab_energy(30.0) / 0.1) * 0.1 + 0.05, 0.1)
    spectrum, _ = x.lab_spectrum(30.0, angles, edges)
    assert spectrum.sum() == pytest.approx(x.production_cross_section(30.0), rel=1e-10)


def test_lab_tables_with_histogram_spectra(fendl):
    """FENDL-3.2c's p + 12C gives its lab-frame (LAW=7) spectra as histograms (INT=1), and
    writes some exponents with a blank after the sign ("6.01200+ 3")."""
    x = ParticleProduction(fendl / "proton" / "p_0625_6-C-12.endf")
    assert set(x.channels[0].distributions[0].spectra[0].codes) == {1}
    angles = np.arange(0, 181, 10.0)
    edges = np.arange(0, np.ceil(x.max_lab_energy(70.0) / 0.1) * 0.1 + 0.05, 0.1)
    spectrum, _ = x.lab_spectrum(70.0, angles, edges)
    assert spectrum.sum() == pytest.approx(x.production_cross_section(70.0), rel=1e-10)
    mids = (edges[:-1] + edges[1:]) / 2
    mean = np.sum(spectrum * mids, axis=1) / spectrum.sum(axis=1)
    assert mean[0] > mean[-1]  # Forward neutrons are faster


# --- Fission ---------------------------------------------------------------------------------


def uranium_source(beam, energy_MeV, atoms, nuclear_data, length=0.2):
    material = Material("U target", "solid", atoms=atoms, density=18.95)
    return BeamTarget(
        name=f"{beam}U",
        regions=[Region(material, length=length, wall_radius=10.0, position_bins=1,
                        position_substeps=100)],
        beam_energy_entry=energy_MeV * MEV, beam_current=1 * MILLIAMPERE, beam_radius_entry=0.1,
        angle_bin_width=10.0, energy_bin_width=0.1 * MEV, beam=beam,
        nuclear_data=[str(d) for d in nuclear_data],
    )  # fmt: skip


def fission_warnings(s):
    return [w for w in s.warnings if w.startswith("fission of")]


def test_fission_warning_without_an_evaluation():
    """Uranium with no evaluation: its fission neutrons are missing, and the case says so."""
    s = uranium_source("deuteron", 10.0, {"D": 1.5, "238U": 1}, ["drosg"], length=0.05)
    assert list(s.reactions) == ["DD"]
    [message] = fission_warnings(s)
    assert "238U" in message and "there is no evaluation" in message


def test_no_fission_warning_below_thorium():
    s = uranium_source("deuteron", 10.0, {"D": 1.5, "Ta": 1}, ["drosg"], length=0.05)
    assert fission_warnings(s) == []


def test_fission_neutrons_from_fendl_protons(fendl):
    """FENDL-3.2c's p + 238U gives fission (MT=18) neutrons explicitly: no warning."""
    s = uranium_source("proton", 30.0, {"238U": 1}, [fendl])
    assert 18 in [c.mt for c in s.reactions["p238U_xn"].production.channels]
    assert fission_warnings(s) == []


@pytest.mark.skipif(
    not (FENDL_FULL and (FENDL_FULL / "deuteron").is_dir()),
    reason="no full FENDL-3.2c library (fendl32c, or BEAM_TARGET_FENDL_DIR)",
)
def test_fission_warning_for_an_evaluation_without_fission():
    """FENDL-3.2c's d + 238U (TENDL-2011) has no fission channel: warned about."""
    s = uranium_source("deuteron", 30.0, {"238U": 1}, [FENDL_FULL])
    [message] = fission_warnings(s)
    assert "d_9237_92-U-238.endf" in message and "no fission (MT=18)" in message


@pytest.mark.parametrize("histogram", [True, False])
def test_spectra_integrated_exactly_over_bins(histogram):
    """A tabulated spectrum integrated over energy bins equals the limit of ever narrower
    pieces placed at their middles, and keeps the whole integral (the parts outside the
    bins going to the end bins)."""
    e = np.array([0.0, 0.3, 0.31, 1.7, 2.6, 4.0])
    f = np.array([0.0, 5.0, 0.2, 1.0, 3.0, 0.0])
    edges = np.arange(0.5, 3.6, 0.25)
    starts = np.array([0, len(e)])
    exact = endf._integrals_over_bins_all(e, f, starts, np.array([histogram]), 1.0, edges)[0]
    Eb, p, _ = endf._energy_points(e, f, 1 if histogram else 2, 1e-5)
    total = (
        np.sum(f[:-1] * np.diff(e)) if histogram else np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(e))
    )
    k = np.clip(np.floor((Eb - edges[0]) / 0.25).astype(int), 0, len(edges) - 2)
    pieces = np.bincount(k, p * total, minlength=len(edges) - 1)
    np.testing.assert_allclose(exact, pieces, rtol=1e-4, atol=1e-9)
    assert exact.sum() == pytest.approx(total, rel=1e-12)


# --- Phase space (LAW=6), isotropic two-body (LAW=3), and files that cannot be used -----------

P_D2 = ENDFB / "protons" / "p-001_H_002.endf"


@pytest.mark.parametrize("particle", ["neutron", "proton"])
def test_phase_space_matches_three_body_kinematics(particle):
    """D(p,np)H neutrons and protons (LAW=6) against breakup events sampled here from relativistic
    three-body phase space, which conserve energy and momentum: the same mean energy and
    distributions in lab angle and energy."""
    x = ParticleProduction(P_D2, particle)
    assert [(c.mt, c.law, c.frame) for c in x.channels] == [(28, 6, "cm")]
    E, n = 20.0, 1_000_000
    m_p, m_d, m_n = (endf.nuclear_mass(*za) for za in ((1, 1), (1, 2), (0, 1)))
    # The particle, and the two others
    m3, m_a, m_b = (m_n, m_p, m_p) if particle == "neutron" else (m_p, m_n, m_p)
    root_s = np.sqrt((m_p + m_d) ** 2 + 2 * m_d * E)

    def momentum(m, m1, m2):
        """CM momentum of a mass m decaying into m1 and m2."""
        return np.sqrt((m**2 - (m1 + m2) ** 2) * (m**2 - (m1 - m2) ** 2)) / (2 * m)

    rng = np.random.default_rng(1)
    m_ab = rng.uniform(m_a + m_b, root_s - m3, n)  # Mass of the two others together
    p = momentum(root_s, m3, m_ab)
    weight = p * momentum(m_ab, m_a, m_b)  # Three-body phase space per unit m_ab
    mu = rng.uniform(-1, 1, n)
    e = np.sqrt(p**2 + m3**2)
    beta = np.sqrt(E * (E + 2 * m_p)) / (E + m_p + m_d)
    gamma = 1 / np.sqrt(1 - beta**2)
    E_lab = gamma * (e + beta * p * mu) - m3
    angle = np.degrees(np.arctan2(p * np.sqrt(1 - mu**2), gamma * (p * mu + beta * e)))

    angles, edges = np.arange(0, 181, 20.0), np.arange(0, 19.0, 1.0)
    events = np.histogram2d(angle, E_lab, [angles, edges], weights=weight / weight.sum())[0]
    spectrum, total = x.lab_spectrum(E, angles, edges)
    assert total == pytest.approx(x.production_cross_section(E), rel=1e-12)
    np.testing.assert_allclose(spectrum / total, events, atol=1.5e-3)
    np.testing.assert_allclose(spectrum.sum(axis=1) / total, events.sum(axis=1), atol=2e-3)
    assert E_lab.max() <= x.max_lab_energy(E) < E_lab.max() * 1.01


def test_phase_space_at_the_threshold():
    """Where the cross section starts, the neutrons move with the center of mass."""
    x = ParticleProduction(P_D2)
    E = 3.3390  # Just below the threshold by the masses; the file's is 3.3371 MeV
    edges = np.arange(0, 1.01, 0.1)
    spectrum, total = x.lab_spectrum(E, np.arange(0, 181, 10.0), edges)
    assert total == pytest.approx(x.production_cross_section(E)) and total > 0
    # At the speed of the center of mass, a third of the proton's: a ninth of its energy
    assert spectrum[0, 3] == pytest.approx(total)


def test_isotropic_two_body_channels(unpacked):
    """ENDF/B-VIII.1's 18O(a,n) levels (LAW=3) are two-body lines, isotropic in the CM: even
    in lab energy between the kinematic limits."""
    x = ParticleProduction(unpacked("ENDF-B-VIII.1") / "alphas" / "a-008_O_018.endf")
    levels = [c for c in x.channels if 50 <= c.mt <= 54]
    assert len(levels) == 5 and all(c.law == 2 and c.frame == "cm" for c in levels)
    x.channels = levels[:1]
    E = 5.0
    m1, m2, m_n = (endf.nuclear_mass(*za) for za in ((2, 4), (8, 18), (0, 1)))
    low, high = two_body_energy_range([E], m1, m2, m_n, m1 + m2 - m_n - levels[0].q)
    edges = np.linspace(low[0], high[0], 11)
    spectrum, total = x.lab_spectrum(E, np.arange(0, 181, 10.0), edges)
    assert total == pytest.approx(levels[0].production(E), rel=1e-9)
    np.testing.assert_allclose(spectrum.sum(axis=0), total / 10, rtol=1e-6)


def test_partner_of_an_isotropic_two_body_product():
    """The recoil of an isotropic (LAW=3) product is isotropic, and so are the nuclei that emit
    the photons. No file of ENDF/B-VIII.1 has either."""
    x = ParticleProduction(ENDFB / "helium3s" / "h-003_Li_007.endf", "photon")
    incident, dists, _ = x._read_partner(None, 802, 3, 0)
    assert x._recoil_moments((incident, dists), 5.0) == pytest.approx([1.0])
    cosines = np.array([-1, -0.5, 0, 0.5, 1])
    assert endf._Recoil(dists[0]).cumulative(cosines) == pytest.approx((1 + cosines) / 2)


def test_total_production_is_not_a_reaction():
    """MT=201 (total neutron production) is the sum of the neutron channels; counted as one
    more reaction, it doubled the beam lost to them."""
    x = ParticleProduction(ENDFB / "alphas" / "a-004_Be_009.endf")
    channels = {c.mt: c.xs for c in x.channels}
    for E in (3.0, 6.0, 10.0):
        reactions = sum(xs(E * 1e6)[0] for xs in channels.values())
        assert x.nonelastic_cross_section(E)[0] == pytest.approx(reactions, rel=1e-6)


def thin_solid(atoms, energy_MeV, nuclear_data, beam="proton"):
    return BeamTarget(
        name="thin",
        regions=[Region(Material("thin", "solid", atoms=atoms, density=1.0), length=0.001,
                        wall_radius=10.0, position_bins=1)],
        beam_energy_entry=energy_MeV * MEV,
        beam_current=1 * MILLIAMPERE,
        beam_radius_entry=0.1,
        angle_bin_width=10.0,
        energy_bin_width=0.1 * MEV,
        beam=beam,
        nuclear_data=[str(d) for d in nuclear_data],
    )  # fmt: skip


def test_elastic_only_evaluation():
    """ENDF/B-VIII.1's p + 1H has only elastic scattering: read without error (it stopped the
    case), and hydrogen in the target changes nothing but the density of the rest."""
    x = ParticleProduction(ENDFB / "protons" / "p-001_H_001.endf")
    assert x.elastic_only and x.channels == []
    assert x.missing_fraction(3.0) == 0 and x.missing_share() == 0
    assert x.nonelastic_cross_section(3.0)[0] == 0
    s = thin_solid({"9Be": 1, "1H": 2}, 10.0, [ENDFB])
    assert list(s.reactions) == ["p9Be_xn"] and s.yield_total > 0
    assert s.warnings == []


def test_unsupported_evaluation_is_skipped_with_a_warning(tmp_path):
    """An evaluation in a format the code cannot read does not stop the case: the next library
    is used, with a warning, or without one, the isotope's open channels are warned about."""
    text = P_D2.read_text()
    broken = tmp_path / "broken" / P_D2.name
    broken.parent.mkdir()
    line = " 1.000000+0 1.000000+0          0          6          1          2 128 6 28"
    assert text.count(line) == 1
    broken.write_text(text.replace(line, line.replace("0          6", "0          5")))
    with pytest.raises(NotImplementedError, match="LAW=5"):
        ParticleProduction(broken)

    s = thin_solid({"D": 1}, 10.0, [broken.parent, ENDFB])
    [message] = s.warnings
    assert "not supported" in message and "ENDF/B-VIII.1" in message and "LAW=5" in message
    assert s.yield_total == thin_solid({"D": 1}, 10.0, [ENDFB]).yield_total

    s = thin_solid({"D": 1, "9Be": 1}, 10.0, [broken.parent, ENDFB / "protons"])
    assert set(s.reactions) == {"pD_xn", "p9Be_xn"}
    only_be = tmp_path / "be"
    only_be.mkdir()
    shutil.copy(P_BE9, only_be)
    s = thin_solid({"D": 1, "9Be": 1}, 10.0, [broken.parent, only_be])
    assert list(s.reactions) == ["p9Be_xn"]
    assert any("no data is used" in w for w in s.warnings)
    assert any("D(p,np)H is open but not modeled" in w for w in s.warnings)


def test_charged_particle_interpolation():
    """INT=6 is exact for a Coulomb penetrability, (A / E) exp(-B / sqrt(E)), where linear
    interpolation is far off, and is linear next to a point of zero."""
    E = np.array([1e4, 2e4, 5e4, 1e5])
    sigma = 3e5 / E * np.exp(-2000 / np.sqrt(E))
    x = np.array([1e4, 1.3e4, 2e4, 4e4, 7e4, 1e5])
    expected = 3e5 / x * np.exp(-2000 / np.sqrt(x))
    assert Tabulated(E, sigma, [4], [6])(x) == pytest.approx(expected, rel=1e-12)
    assert Tabulated(E, sigma, [4], [2])(x)[1] > 1.5 * expected[1]
    assert Tabulated([1e4, 2e4], [0, 1], [2], [6])(1.5e4) == pytest.approx(0.5)
    # Regions: INT=6 up to the third point, then linear
    mixed = Tabulated(E, sigma, [3, 4], [6, 2])(x)
    assert mixed[:4] == pytest.approx(expected[:4], rel=1e-12) and mixed[4] > 1.01 * expected[4]
