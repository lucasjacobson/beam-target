"""The available stopping-power sets, SRIM's tables, and the slowing down of the beam (the ICRU 49
stopping powers are in stopping.py)."""

import functools

import h5py
import numba
import numpy as np

from .material import PHASES

# Stopping-power data files (in data/) and the available stopping-power sets
SRIM_STOPPING_FILE = "srim_stopping.h5"
STOPPING_POWERS = {
    "icru49": "ICRU Report 49 (NIST PSTAR/ASTAR, and its parameterizations and Bethe's formula "
    "for other elements) + ZBL nuclear stopping, per atom (see stopping.py)",
    "srim": "SRIM-2012.01, per atom (commercial use needs a license from SRIM.org)",
}


@functools.lru_cache(maxsize=4)
def read_srim_h5(fname, particle="d"):
    """Read the stopping of one beam particle in every target from SRIM_STOPPING_FILE.

    Returns (E [keV], masses, stopping): masses maps each target name (element symbols, plus
    D, T, and He3) to its atomic mass [u]; stopping maps each phase ("gas", "solid") to
    {target: (electronic, nuclear)} stopping per target atom [keV cm^2]. The arrays are shared
    between calls (the result is cached), so do not modify them.
    """
    to_per_atom = 1e-18  # eV/(1e15 atoms/cm^2) -> keV cm^2 per atom
    with h5py.File(fname, "r") as f:
        E = f["energy"][()]
        names = [n.decode() for n in f["targets"][()]]
        masses = dict(zip(names, f["target_mass"][()]))
        stopping = {}
        for phase in PHASES:
            elec = f[particle][phase]["electronic"][()] * to_per_atom
            nuc = f[particle][phase]["nuclear"][()] * to_per_atom
            stopping[phase] = {name: (elec[i], nuc[i]) for i, name in enumerate(names)}
    return E, masses, stopping


def slow_down(E0, stopping_E, stopping_eps, atom_density, dx):
    """Return the beam energy [keV] at each grid point as the beam slows down through bins.

    E0 is the starting energy [keV]; stopping_E [keV] and stopping_eps [keV cm^2 per atom] the
    stopping-power table; atom_density [1/cm^3] and dx [cm] are per bin. The energy loss in
    each bin uses the stopping power at the bin's average energy, found by fixed-point
    iteration. If the beam stops or leaves the stopping-power table, the remaining energies
    are zero. The result has len(dx) + 1 entries. (Compiled: solve_region calls it many
    times.)
    """
    as_array = lambda a: np.ascontiguousarray(a, dtype=float)  # noqa: E731
    return _slow_down(
        float(E0), as_array(stopping_E), as_array(stopping_eps), as_array(atom_density),
        as_array(dx),
    )  # fmt: skip


@numba.njit(cache=True)
def _interp_or_nan(x, xp, fp):
    """np.interp(x, xp, fp, left=nan, right=nan) for one x."""
    if not (xp[0] <= x <= xp[-1]):  # Also NaN
        return np.nan
    i = np.searchsorted(xp, x, "right") - 1
    if i >= len(xp) - 1:
        return fp[-1]
    return fp[i] + (x - xp[i]) * (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i])


@numba.njit(cache=True)
def _slow_down(E0, stopping_E, stopping_eps, atom_density, dx):
    grid = np.zeros(len(dx) + 1)
    grid[0] = E0
    for i in range(len(dx)):
        E_start = grid[i]
        E_avg = grid[i]
        E_end = np.nan
        for _ in range(5):
            eps = _interp_or_nan(E_avg, stopping_E, stopping_eps)
            E_end = E_start - eps * atom_density[i] * dx[i]
            E_avg = (E_start + E_end) / 2
        if np.isnan(E_end) or E_end < 0:
            break
        grid[i + 1] = E_end
    return grid
