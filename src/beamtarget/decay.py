"""Radioactive decay of what a beam makes: the atoms and activity of each nuclide after an
irradiation and a cooling time, with the feeding of each nuclide by the decay of others.

The half-lives and decay branches are those of the ENDF/B-VIII.1 decay library (data/decay.txt, see
the data README). With N the atoms of each nuclide, R the rates they are made at, and A the matrix of decay
constants (-lambda on the diagonal; lambda times the branching fraction from parent to
daughter), dN/dt = A N + R. For constant R from t = 0,

    N(t) = P(t) R,    P(t) = integral of exp(A s) ds from 0 to t,

and after it stops N(t + s) = exp(A s) N(t).

Decay constants in one chain differ by 20 orders of magnitude or more, for which the textbook solution
(Bateman's) loses all its digits to cancellation. Here both matrices are calculated for a time
tau so short that a series does (every lambda tau below SERIES_LIMIT), and tau is doubled:

    exp(2 tau A) = exp(tau A)^2,    P(2 tau) = P(tau) + exp(tau A) P(tau).

No term is negative, so nothing cancels, and the diagonals are known exactly, and set, at
every step (squared again and again, they would double their relative error each time).
"""

import functools
import os

import numpy as np

from .nuclear import DATA_DIR

DECAY_FILE = os.path.join(DATA_DIR, "decay.txt")
DECAY_SOURCE = "ENDF/B-VIII.1 decay library"
SERIES_LIMIT, SERIES_TERMS = 0.05, 8  # The error of the series is below 1e-15
# What each digit of a decay mode takes from the nucleus, (Z, A), and the particle it leaves as
# a nuclide in the target (None: a neutron, electron, or photon)
MODES = {
    "1": ((-1, 0), None), "2": ((1, 0), None), "3": ((0, 0), None),
    "4": ((2, 4), (2, 4, 0)), "5": ((0, 1), None), "7": ((1, 1), (1, 1, 0)),
}  # fmt: skip


@functools.cache
def decay_data():
    """The table: {(Z, A, isomer): (half-life [s], [(mode, daughter isomer, fraction)])}, with an
    infinite half-life for a stable nuclide (or one whose decay has not been seen)."""
    data = {}
    with open(DECAY_FILE, encoding="ascii") as f:
        for line in f:
            if line.startswith("#"):
                continue
            Z, A, isomer, half_life, *branches = line.split()
            key = int(Z), int(A), int(isomer)
            if half_life == "stable":
                data[key] = np.inf, []
                continue
            split = [branch.split("/") for branch in branches]
            data[key] = float(half_life), [(m, int(s), float(f)) for m, s, f in split]
    return data


def half_life(nuclide):
    """The half-life [s] of a nuclide (Z, A, isomer): infinite if stable, None if the table does not
    have it."""
    found = decay_data().get(tuple(nuclide))
    return None if found is None else found[0]


def long_lived_isomers(Z, A, shortest):
    """The isomers (Z, A, isomer) of a nuclide that live for at least a time [s]."""
    return [
        key for key, (half, _) in decay_data().items()
        if key[:2] == (Z, A) and key[2] > 0 and half >= shortest
    ]  # fmt: skip


def daughters(nuclide):
    """What a nuclide decays to, as [((Z, A, isomer), fraction)], with the alphas and protons
    set free. Fission products and those of an unknown mode are left out."""
    data = decay_data()
    out = []
    for mode, state, fraction in data.get(tuple(nuclide), (np.inf, []))[1]:
        if not all(digit in MODES for digit in mode):
            continue
        Z, A = nuclide[:2]
        for digit in mode:
            (dZ, dA), particle = MODES[digit]
            Z, A = Z - dZ, A - dA
            if particle:
                out.append((particle, fraction))
        if A > 0:
            out.append(((Z, A, state if (Z, A, state) in data else 0), fraction))
    return out


def ground_fraction(isomer):
    """The fraction of an isomer (Z, A, isomer) that decays to its ground state, directly or
    through lower isomers."""
    return sum(
        fraction * (1.0 if state == 0 else ground_fraction((Z, A, state)))
        for (Z, A, state), fraction in daughters(isomer)
        if (Z, A) == tuple(isomer[:2]) and state < isomer[2]
    )


class DecayChains:
    """The decay of a set of nuclides and of all they decay to.

    Attributes: nuclides (list of (Z, A, isomer): those given, then their descendants),
    decay_constants [1/s], and unknown (those not in the table, taken to be stable).
    """

    def __init__(self, nuclides):
        self.nuclides = list(dict.fromkeys(tuple(n) for n in nuclides))
        index = {n: i for i, n in enumerate(self.nuclides)}
        links = []
        for parent in self.nuclides:  # Grows as daughters are added
            for daughter, fraction in daughters(parent):
                if daughter not in index:
                    index[daughter] = len(self.nuclides)
                    self.nuclides.append(daughter)
                links.append((index[daughter], index[parent], fraction))
        lives = [half_life(n) for n in self.nuclides]
        self.unknown = [n for n, life in zip(self.nuclides, lives) if life is None]
        self.decay_constants = np.array(
            [0.0 if life is None else np.log(2) / life for life in lives]
        )
        self._matrix = np.diag(-self.decay_constants)
        for daughter, parent, fraction in links:
            self._matrix[daughter, parent] += fraction * self.decay_constants[parent]

    def _propagators(self, time):
        """exp(A time) and its integral P(time) (see the module docstring)."""
        lam = self.decay_constants
        doublings = 0
        if np.max(lam, initial=0) * time > SERIES_LIMIT:
            doublings = int(np.ceil(np.log2(np.max(lam) * time / SERIES_LIMIT)))
        tau = time * 0.5**doublings
        one = np.eye(len(lam))
        step = self._matrix * tau
        E, P, term = one.copy(), one * tau, one
        for k in range(1, SERIES_TERMS + 1):
            term = step @ term / k
            E += term
            P += term * tau / (k + 1)
        diagonal = np.diag_indices(len(lam))

        def set_diagonals():
            E[diagonal] = np.exp(-lam * tau)
            with np.errstate(invalid="ignore", divide="ignore"):
                P[diagonal] = np.where(lam > 0, -np.expm1(-lam * tau) / lam, tau)

        set_diagonals()
        for _ in range(doublings):
            P = P + E @ P
            E = E @ E
            tau *= 2
            set_diagonals()
        return E, P

    def irradiate(self, rates, time):
        """The atoms of each nuclide after making them at rates [atoms/s], an array (nuclides
        given, ...), for a time [s], starting with none."""
        rates = np.asarray(rates, dtype=float)
        made = np.zeros((len(self.nuclides), *rates.shape[1:]))
        made[: len(rates)] = rates
        return np.tensordot(self._propagators(time)[1], made, 1)

    def cool(self, atoms, time):
        """The atoms of each nuclide a time [s] later, from an array (nuclides, ...)."""
        return np.tensordot(self._propagators(time)[0], atoms, 1) if time > 0 else atoms

    def activity(self, atoms):
        """The activity [Bq] of each nuclide, from an array of atoms (nuclides, ...)."""
        return self.decay_constants.reshape(-1, *[1] * (np.ndim(atoms) - 1)) * atoms
