"""Combined sources: several cases added together and spread over a ring ([combined.<name>] tables)."""

import tomllib
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import make_ring, make_source
from test_cli import TWO_CASES, write_input

from beamtarget import CombinedSource, InputError, load_combined, load_input, main, run_combined
from beamtarget.openmc_source import get_openmc_sources, read_placement
from beamtarget.units import MEV
from beamtarget.view import read_surfaces

ENDF_DIR = Path(__file__).parent / "data" / "endf" / "ENDF-B-VIII.1"

RING = """
[combined.ring]
cases = ["mix", "pureD"]
center = ["0 cm", "0 cm", "1.12 m"]
inner_radius = "560 mm"
outer_radius = "57 cm"
height = "2.4 cm"
"""

# 18 MeV protons through two thin layers of beryllium, for neutrons and photons
BE_CASES = f"""
[materials.Be]
phase = "solid"
density = "1.848 g/cm3"
atoms = {{ Be = 1 }}

[defaults]
beam = "proton"
particle = ["neutron", "photon"]
nuclear_data = ['{ENDF_DIR}']
angle_bin_width = "30 deg"
energy_bin_width = "0.2 MeV"
beam_energy_entry = "18 MeV"
beam_current = "1 uA"
beam_radius_entry = "0.2 cm"

[cases.thin]
regions = [{{ material = "Be", length = "0.02 cm", position_bins = 1 }}]

[cases.thinner]
regions = [{{ material = "Be", length = "0.01 cm", position_bins = 1 }}]
"""


def test_adds_the_cases(tmp_path):
    """The spectrum is the sum of those of the cases, with their absolute rates."""
    ring, path = make_ring(tmp_path)
    sources = {"mix": make_source(T_frac=0.02), "pureD": make_source(T_frac=0.0)}
    mean = 0.0
    for name, s in sources.items():
        assert ring.yields[name] == pytest.approx(s.yield_total, rel=1e-12)
        assert ring.mean_energy(name) == pytest.approx(s.mean_neutron_energy(), rel=1e-9)
        mean += s.yield_total * s.mean_neutron_energy()
    assert ring.yield_total == pytest.approx(sum(ring.yields.values()), rel=1e-12)
    assert ring.mean_energy() == pytest.approx(mean / ring.yield_total, rel=1e-9)
    assert ring.spectrum[0] > 0 and ring.spectrum[-1] > 0  # No empty bins at the ends
    with h5py.File(path) as f:
        assert f["neutrons"][()].sum() == pytest.approx(ring.yield_total)
        assert list(f["neutrons"].attrs["cases"]) == ["mix", "pureD"]
        assert f["results/yield_total"][()] == ring.yield_total


def test_card(tmp_path):
    ring, _ = make_ring(tmp_path)
    text = ring.get_mcnp_sdef()
    for line in ("pos = 1 2 3", "axs = 0 0 1", "si1   56.0 57.0", "sp1   -21 1", "si2   -1.2 1.2"):
        assert f"  {line}\n" in text
    assert "dir =" not in text and text.isascii()  # Isotropic
    assert all(len(x) <= 80 for x in text.splitlines() if not x.startswith("c"))
    block = text.split("c " + "-" * 78 + "\n")[2]
    assert tomllib.loads("\n".join(x[2:] for x in block.splitlines())) == tomllib.loads(
        ring.get_summary()
    )
    down, _ = make_ring(tmp_path, axis="-z")  # The same ring: ADVANTG mishandles AXS = 0 0 -1
    assert down.axis == "+z"


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(inner_radius=57.0), "outer_radius must be larger"),
        (dict(height=0.0), "height must be greater than 0"),
        (dict(center=(1, 2)), "center must be three numbers"),
        (dict(axis="z"), "direction must be one of"),
    ],
)
def test_invalid_ring(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        make_ring(tmp_path, **changes)


def test_cases_that_do_not_fit(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    make_source().write_hdf5(a)
    make_source(energy_bin_width=0.02).write_hdf5(b)
    with pytest.raises(ValueError, match="same energy_bin_width"):
        CombinedSource("ring", {"a": a, "b": b}, 2.0, 1.0)


def test_main(tmp_path, capsys):
    """The command line runs the cases, then adds them; naming the source runs only its cases."""
    path = write_input(tmp_path, TWO_CASES + "\n[cases.other]\n" + RING)
    main([str(path), "--list"])
    assert capsys.readouterr().out.split() == ["mix", "pureD", "other", "ring"]
    out = tmp_path / "out"
    stale = out / "ring" / "photon" / "source.sdef"
    stale.parent.mkdir(parents=True)
    stale.write_text("of an earlier run")
    main([str(path), "-o", str(out), "-c", "ring", "-j", "2"])
    assert sorted(p.name for p in out.iterdir()) == ["mix", "pureD", "ring"]
    assert not stale.parent.exists()
    files = {p.relative_to(out / "ring").as_posix() for p in (out / "ring").rglob("*.*")}
    assert files == {
        "energy_spectrum.txt", "openmc_source.py", "plots/neutron_energy.png",
        "plots/neutron_energy_log.png", "source.h5", "source.sdef", "summary.toml",
    }  # fmt: skip
    summary = tomllib.loads((out / "ring" / "summary.toml").read_text())
    assert summary["inputs"]["center"] == [0.0, 0.0, 112.0]
    assert summary["inputs"]["inner_radius"] == 56.0
    total = 0.0
    for case in ("mix", "pureD"):
        own = tomllib.loads((out / case / "summary.toml").read_text())
        assert summary["cases"][case]["yield"] == own["results"]["yield_total"]
        assert summary["cases"][case]["beam_current"] == own["inputs"]["beam_current"]
        total += own["results"]["yield_total"]
    assert summary["results"]["yield_total"] == pytest.approx(total, rel=1e-6)
    table = np.loadtxt(out / "ring" / "energy_spectrum.txt")
    assert table[:, 2:4].sum() == pytest.approx(total, rel=1e-5)
    assert table[:, 4].sum() == pytest.approx(total, rel=1e-5)


def test_list_of_particles(tmp_path):
    """Cases with a list of particles: a source for each, in its own folder."""
    ring = RING.replace('"mix", "pureD"', '"thin", "thinner"')
    path = write_input(tmp_path, BE_CASES + ring)
    assert load_combined(path)["ring"]["particles"] == ["neutron", "photon"]
    out = tmp_path / "out"
    main([str(path), "-o", str(out), "-j", "1", "--no-plots"])
    for particle, mcnp in (("neutron", "n"), ("photon", "p")):
        rates = [
            tomllib.loads((out / case / particle / "summary.toml").read_text())["results"]
            for case in ("thin", "thinner", "ring")
        ]
        thin, thinner, total = (r["yield_total"] for r in rates)
        assert 0 < thinner < thin and total == pytest.approx(thin + thinner, rel=1e-6)
        assert f"par = {mcnp}\n" in (out / "ring" / particle / "source.sdef").read_text()


def test_nothing_emitted(tmp_path, caplog):
    """If no case emits the particle: a warning, no source, and no files of an earlier run."""
    path = write_input(tmp_path, TWO_CASES + RING)
    main([str(path), "-o", str(tmp_path), "-j", "1", "--no-plots"])
    for case in ("mix", "pureD"):
        with h5py.File(tmp_path / case / "source.h5", "a") as f:
            for key in [k for k in f if k.startswith("neutrons_")]:
                f[key][()] = 0.0
    assert run_combined("ring", load_combined(path)["ring"], tmp_path) is None
    assert "ring: warning: the cases produce no neutrons, so no source" in caplog.text
    assert not (tmp_path / "ring").exists()


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('["mix", "pureD"]', '["mix", "nope"]', r"no case\(s\) named nope"),
        ('["mix", "pureD"]', '["mix", "mix"]', "names a case twice"),
        ('["mix", "pureD"]', "[]", "must be a list of names of cases"),
        ("combined.ring", "combined.mix", "a case with this name too"),
        ('height = "2.4 cm"\n', "", "missing height"),
        ('height = "2.4 cm"', 'height = "0 cm"', "height must be greater than 0"),
        ('height = "2.4 cm"', "height = 2.4", "height needs a unit"),
        ('"57 cm"', '"55 cm"', "outer_radius must be larger"),
        ("height", "axis = [0, 0, 0]\nheight", "axis must be one of"),
        ("height", "thickness = 1\nheight", r"unknown setting\(s\) thickness"),
        ("[cases.pureD]", '[cases.pureD]\nenergy_bin_width = "0.02 MeV"', "the same particle and"),
    ],
)
def test_invalid_table(tmp_path, old, new, message):
    text = TWO_CASES + RING
    assert text.count(old) == 1
    path = write_input(tmp_path, text.replace(old, new))
    assert list(load_input(path)) == ["mix", "pureD"]
    with pytest.raises(InputError, match=message):
        load_combined(path)


def test_openmc_source(tmp_path):
    pytest.importorskip("openmc")
    ring, path = make_ring(tmp_path)
    (source,) = get_openmc_sources(path)
    assert source.strength == pytest.approx(ring.yield_total, rel=1e-12)
    assert (
        source.energy.x[0] == pytest.approx(ring.energy_grid[0]) and source.energy.x[-1] < 20 * MEV
    )
    with pytest.raises(ValueError, match="place it with center and axis"):
        get_openmc_sources(path, direction="+x")
    with pytest.raises(ValueError, match="not a combined source"):
        get_openmc_sources(tmp_path / "mix" / "source.h5", center=[0, 0, 0])


def test_direction_in_the_file(tmp_path):
    path = tmp_path / "source.h5"
    make_source().write_hdf5(path, direction=[3, 4, 0], entry_position=[1, 2, 3])
    direction, entry, backstop = read_placement(path)
    assert direction == pytest.approx((0.6, 0.8, 0.0))
    assert list(backstop) == pytest.approx([31, 42, 3])


def test_no_surface(tmp_path):
    _, path = make_ring(tmp_path)
    with pytest.raises(SystemExit, match="no energy-angle surface"):
        read_surfaces(path)
