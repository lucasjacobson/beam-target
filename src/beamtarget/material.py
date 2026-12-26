"""What the beam passes through: materials (Material, dt_gas) and target regions (Region)."""

import re

from .nuclear import atom_name, isotope_fractions, mean_atomic_mass, parse_atom

PHASES = ("gas", "solid")
# Elements (by Z) whose gases are diatomic molecules: a gas Material rejects lone atoms of
# them: H, N, O, F, Cl, Br, I
DIATOMIC_ELEMENTS = (1, 7, 8, 9, 17, 35, 53)
# SRIM_STOPPING_FILE target names for single isotopes with their own tables; any other
# isotope uses its element's table (electronic stopping hardly depends on the isotope)
SRIM_ISOTOPE_TABLES = {(1, 2): "D", (1, 3): "T", (2, 3): "He3"}
# Internal position steps per output position bin, unless a region gives its own
POSITION_SUBSTEPS = 10
kB = 1.380649e-23  # Boltzmann constant [J/K]


def get_molecule_density(pressure, temperature):
    """Return the molecule density [1/cm^3] of an ideal gas.

    pressure is in Pa and temperature in K. Works element-wise on arrays.
    """
    return pressure / (kB * temperature) / 1e6


def get_atom_density(pressure, temperature):
    """Return the atom density [1/cm^3] of a diatomic ideal gas such as D2, DT, or T2.

    pressure is in Pa and temperature in K. Works element-wise on arrays.
    """
    return get_molecule_density(pressure, temperature) * 2


_FORMULA_TOKEN = re.compile(r"(\d*[A-Z][a-z]?)(\d+(?:\.\d*)?|\.\d+)?")


def parse_formula(formula):
    """Return {atom: count} for a chemical formula such as "D2", "TiD1.5", "CD4", "7Li" or "Ar".

    Atoms are element symbols (the natural element, such as "Li"), or one isotope with its
    mass number first (such as "7Li" or "3He", so that "He3" still means three helium atoms);
    D and T are the hydrogen isotopes. Counts may be decimal and default to 1. Atom names are
    returned in canonical form (see nuclear.atom_name). Raises ValueError for anything else.
    """
    counts = {}
    pos = 0
    while pos < len(formula):
        m = _FORMULA_TOKEN.match(formula, pos)
        if not m:
            raise ValueError(f"cannot read the chemical formula {formula!r}")
        symbol = atom_name(*parse_atom(m.group(1)))
        counts[symbol] = counts.get(symbol, 0.0) + float(m.group(2) or 1)
        pos = m.end()
    if not counts:
        raise ValueError("empty chemical formula")
    return counts


class Material:
    """A target material: its phase, composition, and (for a solid) density.

    A solid's composition is given as atoms and a gas's as molecules, so that the molecules a
    gas pressure counts are always stated: H2O vapor, a mixture of H2 and O2, and atomic H
    and O are different gases with the same atom ratios.

    Args:
        name: Name, used in messages and outputs.
        phase: "gas" or "solid", which selects SRIM's gas- or solid-phase stopping.
        atoms: For a solid, {atom: amount}: atom ratios, such as {"Ti": 1, "D": 1.5}. Atoms
            are element symbols (the natural element: "Li" is 7.59% 6Li and 92.41% 7Li) or
            single isotopes with the mass number first ("7Li"); D and T are 2H and 3H.
        molecules: For a gas, {formula: amount}: mole fractions of its molecules, such as
            {"D2": 0.5, "T2": 0.5} or {"H2O": 1} (see parse_formula). A single atom is a
            monatomic molecule (such as "Ar"); hydrogen isotopes, N, O, and the halogens are
            rejected on their own (write D2, not D).
        density: Mass density of a solid [g/cm^3]. A gas has none: its state (pressure and
            temperature, or density) belongs to the region it fills.
        Amounts are relative and need not sum to 1.

    Attributes: composition (the atoms or molecules given), atom_fractions ({atom: fraction
    of all atoms}, by the names used), isotope_fractions ({(Z, A): fraction of all atoms},
    natural elements split into their isotopes), mean_mass (mean atomic mass [u]) and
    atoms_per_unit (for a gas, the mean number of atoms per molecule, which converts a
    molecule density to an atom density; 1 for a solid).
    """

    def __init__(self, name, phase, *, atoms=None, molecules=None, density=None):
        self.name = str(name)
        self.phase = str(phase)
        self.density = None if density is None else float(density)
        where = f"material {self.name}"
        if self.phase not in PHASES:
            raise ValueError(f"{where}: phase must be one of {', '.join(PHASES)}")
        if self.phase == "solid":
            if molecules is not None or atoms is None:
                raise ValueError(f"{where}: give a solid's composition as atoms (atom ratios)")
            if not (self.density is not None and self.density > 0):
                raise ValueError(f"{where}: a solid needs a positive density (g/cm3)")
            given = atoms
        else:
            if atoms is not None or molecules is None:
                raise ValueError(
                    f"{where}: give a gas's composition as molecules (mole fractions of its "
                    "molecules, such as D2 = 0.5, T2 = 0.5)"
                )
            if self.density is not None:
                raise ValueError(
                    f"{where}: a gas's density belongs to the region it fills (with pressure "
                    "and temperature, or density), not to the material"
                )
            given = molecules
        self.composition = {str(k): float(v) for k, v in dict(given).items()}
        if not self.composition:
            raise ValueError(f"{where}: empty composition")
        if any(not (v >= 0) for v in self.composition.values()):
            raise ValueError(f"{where}: composition amounts must not be negative")
        total = sum(self.composition.values())
        if not total > 0:
            raise ValueError(f"{where}: composition amounts must not all be zero")

        counts = {}
        for formula, amount in self.composition.items():
            try:
                parsed = parse_formula(formula)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
            if self.phase == "solid" and (len(parsed) != 1 or list(parsed.values()) != [1.0]):
                raise ValueError(
                    f"{where}: atoms takes single atoms (such as Ti or D), not {formula!r}"
                )
            if self.phase == "gas" and len(parsed) == 1 and list(parsed.values()) == [1.0]:
                (atom,) = parsed
                if parse_atom(atom)[0] in DIATOMIC_ELEMENTS:
                    raise ValueError(
                        f"{where}: {formula} on its own is a lone atom; its gas is made of "
                        f"{formula}2 molecules, so write {formula}2"
                    )
            for atom, n in parsed.items():
                counts[atom] = counts.get(atom, 0.0) + amount * n
        atoms_total = sum(counts.values())
        self.atoms_per_unit = atoms_total / total
        self.atom_fractions = {atom: n / atoms_total for atom, n in counts.items() if n > 0}
        self.isotope_fractions = {}
        for atom, fraction in self.atom_fractions.items():
            try:
                isotopes = isotope_fractions(atom)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
            for za, f in isotopes.items():
                self.isotope_fractions[za] = self.isotope_fractions.get(za, 0.0) + fraction * f
        self.mean_mass = mean_atomic_mass(self.isotope_fractions)

    def stopping_fractions(self):
        """Return {SRIM_STOPPING_FILE target name: fraction of the atoms}: each isotope's
        element, except the isotopes with their own tables (D, T, 3He)."""
        fractions = {}
        for (Z, A), f in self.isotope_fractions.items():
            name = SRIM_ISOTOPE_TABLES.get((Z, A), atom_name(Z))
            fractions[name] = fractions.get(name, 0.0) + f
        return fractions

    @property
    def kind(self):
        """ "atoms" for a solid, "molecules" for a gas: how composition is given."""
        return "atoms" if self.phase == "solid" else "molecules"

    def __repr__(self):
        density = "" if self.density is None else f", density={self.density!r}"
        return f"Material({self.name!r}, {self.phase!r}, {self.kind}={self.composition!r}{density})"


def dt_gas(T_frac, name="D/T gas"):
    """Return a gas Material of D2 and T2 molecules with T_frac of its atoms tritium (DT
    molecules would give the same atoms). A convenience for D/T gas targets."""
    if not 0 <= T_frac <= 1:
        raise ValueError(f"T_frac must be between 0 and 1, got {T_frac}")
    return Material(name, "gas", molecules={"D2": 1 - T_frac, "T2": T_frac})


class Region:
    """One region the beam passes through: a length of one material, inside a wall.

    Args:
        material: The Material filling the region.
        length: Length along the beam [cm]; None to calculate it (see BeamTarget).
        pressure, temperature: For a gas given by pressure [Pa] and temperature [K].
            None for a solid, or for a gas given by density. A gas with a temperature but no
            pressure has its pressure calculated.
        density: For a gas given by density instead [g/cm^3]. A gas with neither pressure,
            temperature nor density has its density calculated.
        wall_radius: Radius of the wall around the region [cm]; the part of the beam outside
            it is scraped off. None (default): no wall, so the beam is not scraped here.
        divergence: Beam divergence in the region (growth in radius per unit length, or in the
            standard deviation for a Gaussian beam) [rad].
        position_bins: Number of position bins of the output mesh.
        position_substeps: Number of steps the beam is followed in across each output
            position bin (the internal mesh); default POSITION_SUBSTEPS.
        name: Optional name, used in messages and outputs.
    """

    def __init__(
        self,
        material,
        length=None,
        *,
        pressure=None,
        temperature=None,
        density=None,
        wall_radius=None,
        divergence=0.0,
        position_bins,
        position_substeps=None,
        name="",
    ):
        self.material = material
        self.length = length
        self.pressure = pressure
        self.temperature = temperature
        self.density = density
        self.wall_radius = wall_radius
        self.divergence = divergence
        self.position_bins = position_bins
        self.position_substeps = (
            POSITION_SUBSTEPS if position_substeps is None else position_substeps
        )
        self.name = str(name)

    def __repr__(self):
        fields = ", ".join(
            f"{key}={getattr(self, key)!r}"
            for key in (
                "length",
                "pressure",
                "temperature",
                "density",
                "wall_radius",
                "divergence",
                "position_bins",
                "position_substeps",
                "name",
            )
            if getattr(self, key) is not None and getattr(self, key) != ""
        )
        return f"Region({getattr(self.material, 'name', self.material)!r}, {fields})"
