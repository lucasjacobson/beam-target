"""The surface viewer (python -m beamtarget.view)."""

import numpy as np
import pytest
from conftest import make_source

from beamtarget import plots, view


@pytest.fixture(scope="module")
def source_h5(tmp_path_factory):
    path = tmp_path_factory.mktemp("view") / "source.h5"
    make_source(T_frac=0.5).write_hdf5(path)
    return path


def test_read_surfaces(source_h5):
    surfaces = view.read_surfaces(source_h5)
    assert [s[0].split(" neutron")[0] for s in surfaces] == [
        "D(d,n)$^{3}$He",
        "T(d,n)$^{4}$He",
        "All reactions",
    ]
    title, angles, energies, density, unit = view.read_surfaces(source_h5, ["DT"], (14.0, 15.0))[0]
    assert title.endswith("(test)") and unit == "MeV"
    assert density.shape == (len(angles), len(energies))
    assert 14.0 <= energies.min() and energies.max() <= 15.0


def test_energies_end_where_the_surface_does():
    """A weak tail does not stretch the energy axis: it ends one cell past the last height above
    SURFACE_TRIM."""
    angles, energies = np.linspace(0, 180, 5), np.linspace(0, 100, 1001)
    neutrons = np.full((1, 4, 1000), 1e-7)
    neutrons[0, :, 30:35] = 1.0
    neutrons[0, :, 40] = 1e-3  # Past a gap, but drawn
    _, kept, density = plots.surface_density(angles, energies, neutrons)
    assert kept == pytest.approx(np.arange(29, 42) / 10 + 0.05)
    assert density.shape == (4, 13) and np.all(density > 0)
    _, whole, _ = plots.surface_density(angles, energies, neutrons, trim=False)
    assert whole[0] < 0.5 and whole[-1] > 99.5
    # At the end of the mesh there is no cell more to keep
    _, kept, _ = plots.surface_density(angles, energies[:36], neutrons[:, :, :35])
    assert kept[-1] == pytest.approx(3.45)


def test_surface_keeps_every_bin():
    """No bins are averaged together, however fine they are: a peak one bin wide stays so."""
    angles, energies = np.linspace(0, 180, 5), np.linspace(0, 10, 2001)
    neutrons = np.ones((1, 4, 2000))
    neutrons[0, :, 700] = 50.0
    _, kept, density = plots.surface_density(angles, energies, neutrons)
    assert kept == pytest.approx((energies[:-1] + energies[1:]) / 2)
    assert density[:, 700] == pytest.approx(50 * density[:, 699])


def test_unknown_reaction_or_empty_range(source_h5):
    with pytest.raises(SystemExit, match="no reaction"):
        view.read_surfaces(source_h5, ["XX"])
    with pytest.raises(SystemExit, match="no neutrons between"):
        view.read_surfaces(source_h5, ["DT"], (0.0, 1.0))


def test_web_page(source_h5, tmp_path):
    """--html writes a self-contained page holding every reaction's surface and the colormaps."""
    import json
    import re

    from beamtarget.webview import COLORMAPS, DEFAULT_COLORMAP

    out = tmp_path / "page" / "surface.html"
    view.main([str(source_h5), "--html", str(out), "--no-open"])
    text = out.read_text(encoding="utf-8")
    data = json.loads(re.search(r'id="surface-data"[^>]*>(.*?)</script>', text, re.S).group(1))
    assert data["name"] == "test" and data["default_colormap"] == DEFAULT_COLORMAP
    assert [r["key"] for r in data["reactions"]] == ["D(d,n)3He", "T(d,n)4He", "all"]
    assert data["reactions"][1]["label_html"] == "T(d,n)<sup>4</sup>He"
    assert set(data["colormaps"]) == set(COLORMAPS)
    for r in data["reactions"]:
        assert len(r["heights"]) == len(r["angles"]) * len(r["energies"])
        assert max(r["heights"]) == 1.0 and r["unit"] == "MeV"


def test_web_page_draws_every_nonzero_bin(source_h5, monkeypatch):
    """However low a height is, the page does not round it to zero, which would not be drawn."""
    import json
    import re

    from beamtarget import webview

    density = np.array([[1.0, 1e-9], [3.3333333e-25, 0.0]])
    surface = ("DT neutron energy against emission angle (x)", [45, 135], [1, 2], density, "MeV")
    monkeypatch.setattr(webview, "read_surfaces", lambda *args: [surface])
    text = webview.surface_page(source_h5)
    data = json.loads(re.search(r'id="surface-data"[^>]*>(.*?)</script>', text, re.S).group(1))
    assert data["reactions"][0]["heights"] == [1.0, 1e-9, 3.3333e-25, 0.0]


def test_web_page_needs_no_internet(source_h5):
    """The page holds three.js: every module it imports is in its import map as a data: URL that
    decodes to the bundled file, and nothing is loaded from elsewhere."""
    import base64
    import json
    import re

    from beamtarget.webview import MODULES, THREE, surface_page

    page = surface_page(source_h5)
    imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', page, re.S)[1])
    imports = imports["imports"]
    script = page.split('<script type="module">')[1]
    assert set(re.findall(r'^import .* from "(.+)";', script, re.M)) == set(imports)
    for name, url in imports.items():
        head, code = url.split(",", 1)
        assert head == "data:text/javascript;base64"
        assert base64.b64decode(code) == (THREE / MODULES[name]).read_bytes()
    assert not re.search(r"""(src|href)=["']?(https?:)?//""", page)
    assert (THREE / "LICENSE").read_text(encoding="utf-8") in page


def test_web_page_by_default(source_h5, monkeypatch):
    """With no options the web page is written next to the source.h5 and opened."""
    import webbrowser

    opened = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    out = source_h5.with_name("surface.html")
    out.unlink(missing_ok=True)
    view.main([str(source_h5), "DT"])
    assert out.stat().st_size > 1000 and opened == [out.resolve().as_uri()]


def test_all_reactions_is_their_sum(source_h5):
    """The "all" surface holds every reaction's neutrons, on one energy mesh."""
    import h5py

    ((_, angles, energies, density, _),) = view.read_surfaces(source_h5, ["all"])
    with h5py.File(source_h5) as f:
        total = sum(f[f"neutrons_{r}"][()].sum() for r in ("DD", "DT"))
        cos = np.cos(np.radians(f["angle_grid"][()]))
    solid = 2 * np.pi * (cos[:-1] - cos[1:])
    width = energies[1] - energies[0]
    assert np.sum(density * solid[:, None]) * width == pytest.approx(total, rel=1e-9)
    with pytest.raises(SystemExit, match="it has DD, DT and all"):
        view.read_surfaces(source_h5, ["XX"])
