"""OpenMC sources from a source.h5 file written by beam-target (BeamTarget.write_hdf5).

    from beamtarget.openmc_source import get_openmc_sources

    settings.source = get_openmc_sources("output/DT90/source.h5")

Needs only numpy, h5py, and the openmc Python package, version 0.16 or later (for cylinders
along any axis); the rest of beamtarget runs without openmc. This module is self-contained:
beam-target writes a copy of it next to each case's source.h5, which can be used without
beam-target installed, by importing it from that folder (or loading the file by its path):

    import sys
    sys.path.insert(0, "output/DT90")
    from openmc_source import get_openmc_sources

Part of beam-target, https://github.com/lucasjacobson/beam-target, under the MIT License:

    Copyright (c) 2025-2026 SHINE Technologies, LLC and beam-target contributors

    Permission is hereby granted, free of charge, to any person obtaining a copy of this
    software and associated documentation files (the "Software"), to deal in the Software
    without restriction, including without limitation the rights to use, copy, modify, merge,
    publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
    to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or
    substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
    INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
    PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
    FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

Unlike the MCNP SDEF card, the OpenMC source keeps the full correlation between position,
emission angle, and particle energy: there is one source for each (position bin, angle bin)
of the output mesh, each with its own energy spectrum (all the reactions together).
"""

import os

import h5py
import numpy as np

# This module imports nothing from beamtarget, so that a copy of it works on its own. The tables
# below repeat what it needs from sdef.py, nuclear.py, and units.py; tests check they agree.

# Oldest source.h5 layout this module reads (it needs the placement attributes)
MIN_FORMAT_VERSION = 6

# The beam directions a case can be run with (sdef.SDEF_DIRECTIONS), as unit vectors
DIRECTIONS = {
    "-x": (-1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-z": (0.0, 0.0, -1.0),
    "+z": (0.0, 0.0, 1.0),
}

# Factors to cm and eV of the units the lengths, radii, and neutron energies in a source.h5
# can be in (as in units.UNITS)
TO_CM_OR_EV = {
    "m": 100.0, "cm": 1.0, "mm": 0.1, "um": 1e-4, "nm": 1e-7, "in": 2.54, "inch": 2.54,
    "ft": 30.48, "eV": 1.0, "keV": 1e3, "MeV": 1e6, "GeV": 1e9,
}  # fmt: skip

# OpenMC's names of the emitted particles a source.h5 can hold (nuclear.PARTICLES)
PARTICLES = {
    "neutron": "neutron", "photon": "photon", "proton": "H1", "deuteron": "H2", "triton": "H3",
    "helion": "He3", "alpha": "He4",
}  # fmt: skip

# A Gaussian beam's radial distribution is tabulated at this many intervals out to its edge
# (see gaussian_radial_table); the MCNP SDEF card (sdef.py) uses the same table
GAUSSIAN_RADIAL_INTERVALS = 100


def _i0e(x):
    """The modified Bessel function I0(x) times exp(-x), for x >= 0, without overflow (np.i0
    overflows above x = 700; the asymptotic series is used from 500 on, to 1e-9)."""
    x = np.asarray(x, dtype=float)
    small = x < 500
    out = np.empty_like(x)
    out[small] = np.i0(x[small]) * np.exp(-x[small])
    big = x[~small]
    out[~small] = (1 + 1 / (8 * big) + 9 / (128 * big**2)) / np.sqrt(2 * np.pi * big)
    return out


def gaussian_radial_density(r, sigma, wobble=0.0):
    """The radial probability density (not normalized) of a round Gaussian beam with standard
    deviation sigma in each direction across it, whose center is wobbled around a circle of
    radius wobble: r J(r), with the time-averaged current density
    J(r) = exp(-(r^2 + wobble^2) / (2 sigma^2)) I0(r wobble / sigma^2) / (2 pi sigma^2).
    With no wobble, r exp(-r^2 / (2 sigma^2))."""
    r = np.asarray(r, dtype=float)
    x = r * wobble / sigma**2
    return r * np.exp(-((r - wobble) ** 2) / (2 * sigma**2)) * _i0e(x)


def gaussian_radial_table(sigma, edge, wobble=0.0, intervals=GAUSSIAN_RADIAL_INTERVALS):
    """Return (radii, densities): gaussian_radial_density at evenly spaced radii from 0 to
    edge, the radius where the beam is cut off, to be interpolated linearly in between."""
    r = np.linspace(0.0, edge, intervals + 1)
    return r, gaussian_radial_density(r, sigma, wobble)


def _unit_vector(direction):
    """Return the beam direction as a unit vector: from one of DIRECTIONS ("-z", ...) or any
    three numbers (x, y, z)."""
    if isinstance(direction, str):
        if direction not in DIRECTIONS:
            raise ValueError(
                f"direction must be one of {', '.join(DIRECTIONS)} or a vector (x, y, z), "
                f"got {direction!r}"
            )
        return np.array(DIRECTIONS[direction])
    u = np.array(direction, dtype=float)
    if u.shape != (3,) or not np.all(np.isfinite(u)) or not np.any(u):
        raise ValueError(f"direction must be a non-zero vector (x, y, z), got {direction!r}")
    return u / np.linalg.norm(u)


def standard_direction(direction):
    """Return a direction, one of DIRECTIONS or any vector (x, y, z), in its standard form: the name
    if it is along an axis, or else the unit vector as a tuple."""
    u = _unit_vector(direction)
    for name, axis in DIRECTIONS.items():
        if np.allclose(u, axis, rtol=0, atol=1e-12):
            return name
    return tuple(float(v) for v in u)


def _perpendicular(u):
    """Return a unit vector perpendicular to the unit vector u."""
    a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = a - np.dot(a, u) * u
    return v / np.linalg.norm(v)


def _point(name, value):
    point = np.array(value, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must be three numbers (x, y, z), got {value!r}")
    return point


def read_placement(path):
    """Return (direction, entry, backstop) stored in a source.h5 file: the beam direction (one
    of DIRECTIONS, or a unit vector as a tuple) and the points [cm] where the beam enters the first region and where
    it reaches the backstop."""
    with h5py.File(path, "r") as hf:
        _check_format(path, hf)
        return (
            _read_direction(hf, "direction"),
            np.array(hf.attrs["entry_position"], dtype=float),
            np.array(hf.attrs["backstop_position"], dtype=float),
        )


def _read_direction(hf, key):
    """Return a direction stored in a source.h5: one of DIRECTIONS, or a unit vector (a tuple)."""
    value = hf.attrs[key]
    return value if isinstance(value, str) else tuple(float(v) for v in value)


def _check_format(path, hf):
    if hf.attrs.get("format") != "beam-target":
        raise ValueError(f"{path} is not a beam-target HDF5 file")
    version = int(hf.attrs.get("format_version", 0))
    if version < MIN_FORMAT_VERSION:
        raise ValueError(
            f"{path} has format_version {version}; get_openmc_sources needs "
            f"{MIN_FORMAT_VERSION} or later (rerun the case to write it again)"
        )


def _read(hf, key):
    """Return a dataset of a source.h5 in the units OpenMC uses (cm, eV), from the units it
    was written in (its units attribute)."""
    unit = str(hf[key].attrs["units"])  # Always written with "u" for micro
    if unit not in TO_CM_OR_EV:
        raise ValueError(f"{key}: unknown unit {unit!r} (expected one of {', '.join(TO_CM_OR_EV)})")
    return hf[key][()] * TO_CM_OR_EV[unit]


def _merged_spectrum(grids, spectra):
    """Return (edges, probabilities) of the sum of histograms, each given by its bin edges
    and the particles in each bin, or None if they are all empty. The sum is a histogram on
    the union of their edges (the density of each added over each piece), the same
    distribution as choosing a histogram by its total and then sampling it. Empty bins at
    either end are dropped, and each run of empty bins inside becomes one bin, which samples
    the same and keeps the source small."""
    pieces = []
    for edges, spectrum in zip(grids, spectra):
        filled = np.flatnonzero(spectrum)
        if len(filled):
            lo, hi = filled[0], filled[-1] + 1
            pieces.append((edges[lo : hi + 1], spectrum[lo:hi]))
    if not pieces:
        return None
    if len(pieces) == 1:  # Nothing to add: the histogram as it is
        edges, p = pieces[0]
    else:
        edges = np.unique(np.concatenate([e for e, _ in pieces]))
        # The same edge from two grids can differ in the last bits: keep one
        edges = edges[np.r_[True, np.diff(edges) > 1e-12 * np.max(np.abs(edges))]]
        widths = np.diff(edges)
        mids = edges[:-1] + widths / 2
        p = np.zeros(len(widths))
        for e, spectrum in pieces:
            k = np.searchsorted(e, mids, side="right") - 1
            inside = (k >= 0) & (k < len(spectrum))
            p[inside] += spectrum[k[inside]] / np.diff(e)[k[inside]] * widths[inside]
    # One bin for each run of empty bins
    keep = np.r_[True, ~((p[1:] == 0) & (p[:-1] == 0))]
    return np.r_[edges[:-1][keep], edges[-1]], p[keep]


def _combined_source(path, hf, center, axis):
    """The openmc.IndependentSource of a combined source's source.h5 (several cases spread over a
    ring, see get_openmc_sources)."""
    import openmc

    particle = str(hf.attrs["particle"])
    u = _unit_vector(_read_direction(hf, "axis") if axis is None else axis)
    grid = _read(hf, f"{particle}_energy_grid")
    edges, p = _merged_spectrum([grid], [hf[f"{particle}s"][()].sum(axis=0)])
    half = float(hf.attrs["height"]) / 2
    space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.PowerLaw(  # Uniform in area
            a=float(hf.attrs["inner_radius"]), b=float(hf.attrs["outer_radius"]), n=1
        ),
        phi=openmc.stats.Uniform(0.0, 2 * np.pi),
        z=openmc.stats.Uniform(-half, half),
        origin=tuple(_point("center", hf.attrs["center"] if center is None else center)),
        r_dir=tuple(_perpendicular(u)),
        z_dir=tuple(u),
    )
    return openmc.IndependentSource(
        space=space,
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Tabular(edges, np.append(p, 0.0), interpolation="histogram"),
        strength=float(np.sum(p)),
        particle=PARTICLES[particle],
    )


def get_openmc_sources(
    path, direction=None, entry_position=None, backstop_position=None, center=None, axis=None
):
    """Return a list of openmc.IndependentSource for the source in a source.h5 file, of the
    particle it was calculated for (neutrons, photons, ...). For a case with a list of
    particles, path can be the case's directory: the sources of all its particles are returned
    together, from the source.h5 in the folder of each. To combine other files, add their lists
    (each calculated with the same beam current).

    There is one source for each (position bin, emission-angle bin) of the output mesh that
    has particles:

    - space: a cylinder along the beam axis, from the start to the end of the position bin,
      out to the beam edge radius over the bin (radius_mids, as in the SDEF card): uniform in
      area for a uniform beam, or for a Gaussian beam (beam_profile "gaussian") the round
      Gaussian of standard deviation beam_sigma_mids, wobbled around a circle of radius
      beam_wobble_radius, cut off at that edge, tabulated by gaussian_radial_table.
    - angle: uniform in the cosine of the emission angle from the beam direction over the
      angle bin, and uniform in azimuth.
    - energy: the spectrum of that position and angle, all reactions together, as a
      histogram on the output energy bins (each run of empty bins merged into one).
    - strength: the particles it emits [1/s]. OpenMC samples the sources in proportion to
      their strengths and scales tallies by the total of the strengths (yield_total in the
      file's results), so tallies come out per second: absolute rates, with no further
      normalization.

    Adding the reactions' spectra gives the same distribution as a source for each reaction,
    with half the sources or fewer, so a smaller settings.xml.

    The source is placed as it was for the case (the direction, entry_position, and
    backstop_position the case was run with, stored in the file), unless moved here:

    Args:
        path: The source.h5 file, or the directory of a case with a list of particles.
        direction: Beam direction: one of DIRECTIONS ("-x", ..., "+z") or any vector
            (x, y, z). None keeps the case's.
        entry_position: Point where the beam enters the first region, (x, y, z) [cm].
        backstop_position: Point where the beam reaches the backstop, (x, y, z) [cm]. Give
            this or entry_position, not both. With neither, the source stays where it was for
            the case. A direction other than the case's needs one of them, since turning the
            source moves at least one of its ends.

    The source.h5 of a combined source (a [combined.<name>] table) gives one source: a ring,
    filled evenly, that emits equally in all directions. To move or turn it, give:

        center: The middle of the ring, (x, y, z) [cm].
        axis: Its axis, as for direction.

    Everything else (lengths, radii, the yield) comes from the calculation; to change it,
    rerun the case.
    """
    import openmc

    if entry_position is not None and backstop_position is not None:
        raise ValueError("give entry_position or backstop_position, not both")

    if os.path.isdir(path):
        files = [os.path.join(path, name, "source.h5") for name in PARTICLES]
        files = [file for file in files if os.path.isfile(file)]
        if not files:
            raise ValueError(f"{path}: no source.h5 in a folder named after a particle")
        return [
            source
            for file in files
            for source in get_openmc_sources(
                file, direction, entry_position, backstop_position, center, axis
            )
        ]

    with h5py.File(path, "r") as hf:
        _check_format(path, hf)
        beam = [direction, entry_position, backstop_position]
        if str(hf.attrs.get("kind", "case")) == "combined":
            if any(value is not None for value in beam):
                raise ValueError(f"{path} is a combined source: place it with center and axis")
            return [_combined_source(path, hf, center, axis)]
        if center is not None or axis is not None:
            raise ValueError(
                f"{path} is not a combined source: place it with direction and entry_position or "
                "backstop_position, not center and axis"
            )
        x_grid = _read(hf, "x_grid")  # cm, from the entry point along the beam
        radius = _read(hf, "radius_mids")  # cm
        # The beam profile across the beam (files before format_version 12: uniform)
        profile = str(hf.attrs.get("beam_profile", "uniform"))
        if profile == "gaussian":  # Its standard deviation and wobbling radius [cm]
            to_cm = TO_CM_OR_EV[str(hf.attrs["beam_sigma_units"])]  # Units of both
            if "beam_sigma_mids" in hf:  # In each position bin: scattering may widen the beam
                sigma = _read(hf, "beam_sigma_mids")
            else:  # Before format 17
                sigma = np.full(len(radius), hf.attrs["beam_sigma"] * to_cm)
            wobble = hf.attrs.get("beam_wobble_radius", 0.0) * to_cm  # Before format 13: 0
        cosines = np.cos(np.radians(hf["angle_grid"][()]))  # Decreasing
        particle = str(hf.attrs.get("particle", "neutron"))  # Before format 14: neutrons
        prefix = f"{particle}s_"
        reactions = sorted(key.removeprefix(prefix) for key in hf if key.startswith(prefix))
        energy_grids = {rxn: _read(hf, f"{particle}_energy_grid_{rxn}") for rxn in reactions}  # eV
        emitted = {rxn: hf[prefix + rxn].astype(float)[()] for rxn in reactions}  # 1/s
        case_direction = _read_direction(hf, "direction")
        case_entry = np.array(hf.attrs["entry_position"], dtype=float)

    case_u = _unit_vector(case_direction)
    u = case_u if direction is None else _unit_vector(direction)
    length = x_grid[-1]
    if entry_position is not None:
        entry = _point("entry_position", entry_position)
    elif backstop_position is not None:
        entry = _point("backstop_position", backstop_position) - length * u
    elif np.allclose(u, case_u, rtol=0, atol=1e-12):
        entry = case_entry
    else:
        raise ValueError(
            f"direction {direction!r} differs from the case's ({case_direction}): give "
            "entry_position or backstop_position too, to say where the source goes"
        )
    v = _perpendicular(u)

    phi = openmc.stats.Uniform(0.0, 2 * np.pi)
    grids = [energy_grids[rxn] for rxn in reactions]
    sources = []
    for i in range(len(x_grid) - 1):
        if profile == "gaussian":  # The Gaussian cut off at the beam edge (the wall)
            r_table, density = gaussian_radial_table(sigma[i], radius[i], wobble)
            r = openmc.stats.Tabular(r_table, density, interpolation="linear-linear")
        else:
            r = openmc.stats.PowerLaw(a=0.0, b=radius[i], n=1)  # Uniform in area
        space = openmc.stats.CylindricalIndependent(
            r=r,
            phi=phi,
            z=openmc.stats.Uniform(x_grid[i], x_grid[i + 1]),
            origin=tuple(entry),
            r_dir=tuple(v),
            z_dir=tuple(u),
        )
        for j in range(len(cosines) - 1):
            merged = _merged_spectrum(grids, [emitted[rxn][i, j, :] for rxn in reactions])
            if merged is None:
                continue
            edges, p = merged
            angle = openmc.stats.PolarAzimuthal(
                mu=openmc.stats.Uniform(cosines[j + 1], cosines[j]),
                phi=phi,
                reference_uvw=tuple(u),
                reference_vwu=tuple(v),
            )
            # Histogram: one probability per bin, plus a final 0 that is not used (the XML
            # holds energies and probabilities as one list of equal halves)
            energy = openmc.stats.Tabular(edges, np.append(p, 0.0), interpolation="histogram")
            sources.append(
                openmc.IndependentSource(
                    space=space,
                    angle=angle,
                    energy=energy,
                    strength=float(np.sum(p)),
                    particle=PARTICLES[particle],
                )
            )
    if not sources:  # OpenMC would use its default source instead of an empty list
        raise ValueError(f"{path}: the case produces no {particle}s, so it has no source")
    return sources
