"""The reactions of a case: which nuclear-data library gives each target isotope's, the DROSG-2000
cross-section files, warnings about what the data leave out, and the rates of isotope
production."""

import logging
import os
import re

import numpy as np

from .config import DROSG, ConfigError, load_config
from .decay import DecayChains, ground_fraction, long_lived_isomers
from .endf import EndfReaction, describe_evaluation, find_evaluation, load_evaluation
from .isotopes import (
    load_isotopes,
    nuclide_name,
    parse_nuclide,
    read_cross_section,
    replace_cross_sections,
)
from .nuclear import (
    BEAMS,
    REACTIONS,
    atom_name,
    cm_energy,
    coulomb_barrier,
    neutron_channels,
    parse_atom,
)
from .units import KEV, MEV

logger = logging.getLogger(__name__)

# Warn if the explicit channels of an evaluation cover less than this fraction of its
# non-elastic cross section at the beam energy (the neutrons of the rest are missing)
ENDF_MISSING_WARNING = 0.01
# Warn if the products of more than this fraction of an evaluation's reactions are not known (see
# calculate_isotopes)
ISOTOPE_MISSING_WARNING = 0.05
# In that warning, name the nuclei an evaluation leaves out if the particle they come with is made in
# more than this fraction of its reactions
UNLISTED_WARNING = 0.001
# Warn if an evaluation makes a nuclide that has an isomer living at least this long [s] and does not
# tell it from the ground state, and the nuclide is more than this fraction of what it makes (not
# counting p, d, t, 3He and alphas)
ISOMER_HALF_LIFE, ISOMER_MISSING_WARNING = 60.0, 0.01
# Warn if a table of isotope_cross_sections starts above this fraction of its highest cross section
# and the beam goes below its first energy: the rest is taken to be 0
TABLE_START_WARNING = 0.05
# Warn if a table for a ground state does not say whether it includes the isomers that decay to it,
# and such isomers from the evaluation add more than this fraction to the table's rate
ISOMER_FEED_WARNING = 0.01
# Warn if more than this fraction of the nuclides made (not counting p, d, t, 3He and alphas) are
# not in the decay data (see calculate_activity)
DECAY_MISSING_WARNING = 0.001
# Go on to the next library if more than this fraction of an evaluation's reactions at the beam
# energy at entry have only placeholders for photons (see endf.ParticleProduction)
PLACEHOLDER_MAX = 0.5
# Targets from thorium (Z = 90) up can fission: warn unless their evaluation gives fission
# (MT=18) neutrons explicitly
FISSION_MIN_Z = 90

# A neutron channel that is open but not modeled is warned about once the beam's
# center-of-mass energy reaches this fraction of the Coulomb barrier (see check_channels)
COULOMB_FRACTION = 0.1

_FORTRAN_EXPONENT = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$")


def _fortran_float(field):
    """Convert one Fortran F-format field read with BLANK='NULL' to a float.

    Spaces anywhere in the field are ignored, a blank field is 0, and an exponent may be
    written without the "e" (8.619-4 = 8.619e-4).
    """
    field = field.replace(" ", "")
    if not field:
        return 0.0
    m = _FORTRAN_EXPONENT.match(field)
    if m:
        return float(f"{m.group(1)}e{m.group(2)}")
    return float(field)


def read_drosg_koe(fname):
    """Read the Legendre table of a DROSG-2000 cross-section file (*.KOE).

    Follows how DROSG-2000 itself reads these files (FORMAT(10f8.0) with BLANK='NULL' in
    LEGINT.f95): every line is ten 8-character fields, spaces inside a field are ignored,
    and blank fields are zero. The first line holds EMIN, EMAX, EMINL, and EMAXL [MeV]; EMAXL is the
    highest energy of the Legendre table. Each record is then two lines (20 values): incident
    projectile energy [MeV], the center-of-mass differential cross section at 0 degrees [mb/sr]
    and 18 Legendre coefficients, normalized to sum to 1. Reading stops at the record at
    EMAXL; the records above it are single-angle data, not Legendre coefficients, and are not
    used (see data/README.md).

    Returns (E [MeV], total [mb/sr], coeffs) as arrays; coeffs has 18 columns. Raises
    ValueError if the energies do not increase, a record's coefficients do not sum to 1 within
    0.001 (the tolerance DROSG-2000 uses) or the file ends before EMAXL.
    """
    width, per_line = 8, 10
    with open(fname, "r", encoding="ascii") as f:
        lines = [line.rstrip("\r\n") for line in f]

    def fields(line):
        line = line.ljust(width * per_line)
        return [_fortran_float(line[i * width : (i + 1) * width]) for i in range(per_line)]

    E_maxl = fields(lines[0])[3]
    records = []
    for i in range(1, len(lines), 2):
        values = fields(lines[i]) + fields(lines[i + 1] if i + 1 < len(lines) else "")
        energy, total, coeffs = values[0], values[1], values[2:]
        if records and energy <= records[-1][0]:
            raise ValueError(f"{fname}: energy {energy} MeV (line {i + 1}) does not increase")
        if abs(sum(coeffs) - 1) > 1e-3:
            raise ValueError(
                f"{fname}: Legendre coefficients at {energy} MeV (line {i + 1}) sum to "
                f"{sum(coeffs):.5f}, not 1"
            )
        records.append([energy, total] + coeffs)
        if energy >= E_maxl:
            break
    else:
        raise ValueError(f"{fname}: no record at EMAXL = {E_maxl} MeV")

    data = np.array(records)
    return data[:, 0], data[:, 1], data[:, 2:]


def _energy_text(E):
    """An energy [internal units] for a message: "280 keV", or "18 MeV" from 1 MeV up."""
    return f"{E / MEV:.4g} MeV" if E >= MEV else f"{E / KEV:.4g} keV"


class ReactionData:
    """Chooses a case's reactions and reads their cross sections (part of BeamTarget)."""

    def select_reactions(self):
        """Choose the data for each target isotope: the first nuclear_data library with data
        for this beam on it (like MCNP's search of its xsdir).

        - "drosg": the DROSG two-body reactions with that target (nuclear.REACTIONS).
        - A directory: the evaluated file for this beam on that target (endf.find_evaluation;
          of several TENDL variants, the most complete up to the beam energy), as one
          EndfReaction with every neutron-producing channel merged.

        Only reactions whose target isotope is present are kept: a beam has no reaction (and
        no yield in the outputs) for an isotope the targets do not hold.

        For a particle other than neutrons, "drosg" gives nothing, and an evaluation without
        that particle is passed over too. If every evaluation of an isotope lacks it, the first
        is still used, for its non-elastic cross section (the loss of beam particles), and
        yields none; check_channels warns. An evaluation with only placeholders for the photons of
        over PLACEHOLDER_MAX of its reactions at the beam energy at entry is passed over in the same
        way, but used, for the photons it does give, if no other library has any
        (check_placeholders warns).

        An evaluation that ends below the beam energy at entry is skipped, and the search goes
        on to the next library (check_channels warns if no library then covers the isotope). So is
        one in a format the code does not support (check_channels warns, as the libraries
        listed first are preferred), and one with elastic scattering only, such as ENDF/B-VIII.1's
        p + 1H (which says nothing about reactions, so check_channels treats the isotope as
        one without an evaluation).

        Sets self.reactions ({key: Reaction or EndfReaction}, DROSG reactions first),
        self.reaction_data ({key: description of the data used}), self.skipped_data, and
        self.unsupported_data.
        """
        present = sorted(
            {za for m in self.unique_materials() for za, f in m.isotope_fractions.items() if f > 0}
        )
        neutrons = self.particle.name == "neutron"
        drosg = [r for r in REACTIONS.values() if r.beam == self.beam and neutrons]
        E_entry = self.beam_energy_entry / MEV
        claimed = {}  # (Z, A) -> DROSG or EndfReaction
        self.skipped_data = {}  # (Z, A) -> evaluations skipped for ending below the beam energy
        self.unread_data = {}  # (Z, A) -> evaluations passed over for not giving the particle
        self.placeholder_data = {}  # (Z, A) -> evaluations passed over for placeholder photons
        self.unsupported_data = {}  # (Z, A) -> why each evaluation that cannot be read was skipped
        for za in present:
            without = None  # The first evaluation that does not give the particle
            poor = None  # The first with placeholders for most of its photons
            for entry in self.nuclear_data:
                if entry == DROSG:
                    if any(r.target == za for r in drosg):
                        claimed[za] = DROSG
                        break
                else:
                    try:
                        path = find_evaluation(entry, self.beam, za, E_max=E_entry)
                        if not path:
                            continue
                        reaction = EndfReaction(path, entry, self.particle.name)
                    except NotImplementedError as e:
                        self.unsupported_data.setdefault(za, []).append(str(e))
                        continue
                    if reaction.production.elastic_only:
                        continue
                    if reaction.production.emax < E_entry:  # Ends too low: try the next library
                        self.skipped_data.setdefault(za, []).append(
                            f"{path} (ends at {reaction.production.emax * MEV / KEV:g} keV)"
                        )
                        continue
                    if not neutrons and not reaction.production.channels:
                        why = f"{path} gives no {self.particle.plural}"
                        self.unread_data.setdefault(za, []).append(why)
                        without = without or reaction
                        continue
                    if reaction.production.placeholder_fraction(E_entry) > PLACEHOLDER_MAX:
                        self.placeholder_data.setdefault(za, []).append(path)
                        poor = poor or reaction
                        continue
                    claimed[za] = reaction
                    break
            else:
                if poor is not None or without is not None:
                    claimed[za] = poor or without

        self.reactions = {}
        self.reaction_data = {}
        for r in drosg:
            if claimed.get(r.target) == DROSG:
                self.reactions[r.key] = r
                self.reaction_data[r.key] = f"DROSG-2000 v12.01, {r.data_file}"
        for za, source in claimed.items():
            if source == DROSG:
                continue
            self.reactions[source.key] = source
            # The file, relative to its library's directory (listed in nuclear_data_dirs)
            try:
                where = os.path.relpath(source.path, source.library).replace(os.sep, "/")
            except ValueError:  # On another drive
                where = source.path
            self.reaction_data[source.key] = f"{source.evaluation} ({where})"

    def data_for(self, za):
        """Return the description of the data used for a target isotope (Z, A), or None."""
        data = [self.reaction_data[k] for k, r in self.reactions.items() if r.target == za]
        return data[0] if data else None

    def _is_endf(self, rxn):
        return isinstance(self.reactions[rxn], EndfReaction)

    def read_cross_sections(self):
        """Read the cross sections of the beam's reactions from the DROSG-2000 files (see
        read_drosg_koe), and check that the beam energy is within their range.

        The center-of-mass differential cross section is

            dsigma/dOmega_cm(E, mu) = total(E) * sum_l coeffs[l](E) * P_l(mu)

        at the energy E the data are tabulated at (see nuclear.Reaction.data_energy). Stores
        self.xs_data[rxn] with "E" [keV], "total" [b/sr] and "coeffs".

        Raises ValueError if, for a reaction whose target isotope is in some region, the beam
        energy at entry is above the end of its Legendre data. (Other neutron channels opening
        below that only give warnings, see check_channels.)
        """
        self.xs_data = {}
        files = {}
        for rxn, reaction in self.reactions.items():
            if self._is_endf(rxn):
                continue  # Evaluated data: read by EndfReaction
            if reaction.data_file not in files:
                path = os.path.join(self.data_dir, reaction.data_file)
                files[reaction.data_file] = read_drosg_koe(path)
            E, total, coeffs = files[reaction.data_file]
            self.xs_data[rxn] = {
                "E": E * MEV,  # [eV]
                "total": total / 1000,  # mb/sr -> b/sr
                "coeffs": coeffs,
            }

            if not np.any(self._target_fractions(reaction) > 0):
                continue
            E_entry = self.beam_energy_entry
            E_data_max = self.xs_data[rxn]["E"][-1]
            if reaction.data_energy(E_entry) > E_data_max:
                raise ValueError(
                    f"{self.name}: the beam energy at entry ({E_entry / KEV:g} keV) is above "
                    f"the end of the {reaction.label} Legendre data "
                    f"({E_data_max / reaction.data_energy(1.0) / KEV:.6g} keV)"
                )

    def check_channels(self):
        """Warn about neutron-producing channels that are open but not modeled.

        For every isotope in the target, the channels are: for a reaction target, the
        reaction's competing channels (see nuclear.Reaction.competing_channels); for any
        other isotope, the generic (b,n), (b,2n) and (b,np) channels of the beam b (see
        nuclear.neutron_channels). A channel is warned about if the beam energy at entry is
        above its threshold and the center-of-mass energy is at least COULOMB_FRACTION of the
        Coulomb barrier (below that, tunneling makes it negligible). The case still runs;
        those neutrons are missing from the results.

        Sets self.warnings (list of messages, also logged as warnings and written to the
        summary). For a particle other than neutrons, see _check_other_particle.
        """
        self.warnings = []
        if self.particle.name != "neutron":
            self._check_other_particle()
            return
        E = self.beam_energy_entry / MEV
        beam = BEAMS[self.beam]
        where = {}  # (Z, A) -> names of the materials holding it
        for material in self.unique_materials():
            for za, fraction in material.isotope_fractions.items():
                if fraction > 0:
                    where.setdefault(za, []).append(material.name)
        targets = {}
        evaluated = {}
        for rxn, reaction in self.reactions.items():
            if self._is_endf(rxn):
                evaluated[reaction.target] = reaction
            else:
                targets.setdefault(reaction.target, []).extend(reaction.competing_channels())
        for za, reaction in sorted(evaluated.items()):
            # Every channel of an evaluation is used; warn only if some are missing from it
            missing = reaction.production.missing_fraction(E)
            if missing > ENDF_MISSING_WARNING:
                message = (
                    f"the {reaction.label} evaluation ({os.path.basename(reaction.path)}) gives "
                    f"channels for only {1 - missing:.0%} of its non-elastic cross section at "
                    f"{_energy_text(self.beam_energy_entry)}, so the neutrons of the rest are "
                    "missing"
                )
                self.warnings.append(message)
                logger.warning(f"{self.name}: warning: {message}")
        for message in self._unsupported_messages():
            self.warnings.append(message)
            logger.warning(f"{self.name}: warning: {message}")
        for za in sorted(where):
            # Fission: an actinide's evaluation must give fission (MT=18) neutrons explicitly;
            # many (TENDL's, for instance) leave fission out, losing most of the neutrons
            reaction = evaluated.get(za)
            has_fission = reaction is not None and any(
                c.mt == 18 for c in reaction.production.channels
            )
            above = cm_energy(self.beam, za, E) / coulomb_barrier(beam.Z, beam.A, *za)
            if za[0] >= FISSION_MIN_Z and not has_fission and above >= COULOMB_FRACTION:
                source = (
                    f"its evaluation ({os.path.basename(reaction.path)}) gives no fission (MT=18) "
                    "neutrons"
                    if reaction is not None
                    else "there is no evaluation for it"
                )
                message = (
                    f"fission of {atom_name(*za)} ({', '.join(where[za])}) is open but not "
                    f"modeled, so its neutrons, often most of them, are missing: {source} "
                    "(FENDL-3.2c gives fission for protons on 235U and 238U)"
                )
                self.warnings.append(message)
                logger.warning(f"{self.name}: warning: {message}")
            if za in evaluated:
                continue
            if za in self.skipped_data:
                message = (
                    f"no evaluation for {BEAMS[self.beam].description}s on {atom_name(*za)} "
                    f"reaches the beam energy ({_energy_text(self.beam_energy_entry)}); skipped: "
                    + "; ".join(self.skipped_data[za])
                )
                self.warnings.append(message)
                logger.warning(f"{self.name}: warning: {message}")
            channels = targets[za] if za in targets else neutron_channels(self.beam, za)
            barrier = coulomb_barrier(beam.Z, beam.A, *za)
            fraction = cm_energy(self.beam, za, E) / barrier
            seen = set()
            for threshold, label in sorted(channels):
                if label in seen or E <= threshold or fraction < COULOMB_FRACTION:
                    continue
                seen.add(label)
                why = (
                    f"its threshold is {_energy_text(threshold * MEV)}"
                    if threshold > 0
                    else "it has no threshold"
                )
                if fraction < 1:
                    why += f"; the beam is at {fraction:.0%} of the Coulomb barrier"
                message = (
                    f"{label} is open but not modeled, so its neutrons are missing ("
                    f"{atom_name(*za)} in {', '.join(where[za])}): the beam enters at "
                    f"{_energy_text(self.beam_energy_entry)} and {why}"
                )
                self.warnings.append(message)
                logger.warning(f"{self.name}: warning: {message}")
            if seen and za in targets:
                better = self.better_evaluation(za, E)
                if better:
                    self.warnings.append(better)
                    logger.warning(f"{self.name}: warning: {better}")

    def _unsupported_messages(self):
        """A warning for each isotope with evaluations skipped for their format."""
        return [
            f"an evaluation for {BEAMS[self.beam].description}s on {atom_name(*za)} is in a "
            f"format that is not supported, so {self.data_for(za) or 'no data'} is used instead: "
            + "; ".join(reasons)
            for za, reasons in sorted(self.unsupported_data.items())
        ]

    def check_placeholders(self):
        """Warn where photons are missing because an evaluation has only placeholders near 0 keV for
        them (see endf.ParticleProduction): more than ENDF_MISSING_WARNING of its reactions between
        the beam's energies at entry and at the end of the target, or an evaluation passed over
        for that (see select_reactions)."""
        E, E_end = self.beam_energy_entry / MEV, self.beam_energy_grid[-1] / MEV
        if self.beam_energy_distribution is not None:
            E_end = min(E_end, self.beam_energy_distribution.low / MEV)
        messages = []
        for reaction in self.reactions.values():
            if not isinstance(reaction, EndfReaction):
                continue
            passed_over = [
                path for path in self.placeholder_data.get(reaction.target, [])
                if path != reaction.path
            ]  # fmt: skip
            if passed_over:
                messages.append(
                    f"{', '.join(os.path.basename(path) for path in passed_over)} has only "
                    f"placeholders near 0 keV for most photons of {reaction.label} at "
                    f"{_energy_text(E * MEV)}, so {self.reaction_data[reaction.key]} is used instead"
                )
            share = reaction.production.placeholder_fraction(E, E_end)
            if share > ENDF_MISSING_WARNING:
                messages.append(
                    f"the {reaction.label} evaluation ({os.path.basename(reaction.path)}) has only "
                    f"placeholders near 0 keV for the photons of {share:.0%} of its reactions "
                    f"between {_energy_text(E_end * MEV)} and {_energy_text(E * MEV)}; they are left out, so photons "
                    "are missing: use another library if one has this target"
                )
        for message in messages:
            self.warnings.append(message)
            logger.warning(f"{self.name}: warning: {message}")

    def _check_other_particle(self):
        """Warn where the case's particle (not neutrons) is missing from the data: isotopes with
        no data for it (if the beam reaches COULOMB_FRACTION of the Coulomb barrier),
        evaluations whose channels do not cover the non-elastic cross section, and for photons
        those with channels that give none, or with no fission for an actinide."""
        E = self.beam_energy_entry / MEV
        energy = _energy_text(self.beam_energy_entry)
        beam, plural = BEAMS[self.beam], self.particle.plural
        evaluated = {r.target: r for r in self.reactions.values()}
        present = {za for m in self.materials for za, f in m.isotope_fractions.items() if f > 0}
        messages = self._unsupported_messages()
        for za in sorted(present):
            barrier = coulomb_barrier(beam.Z, beam.A, *za)
            if cm_energy(self.beam, za, E) < COULOMB_FRACTION * barrier:
                continue
            reaction = evaluated.get(za)
            if reaction is None or not reaction.production.channels:
                why = self.unread_data.get(za, []) + [
                    f"skipped {s}" for s in self.skipped_data.get(za, [])
                ]
                messages.append(
                    f"no {plural} from {atom_name(*za)}: the nuclear_data libraries give none that "
                    f"can be used for {beam.description}s on it at {energy}"
                    + (f" ({'; '.join(why)})" if why else "")
                )
                continue
            production = reaction.production
            name = f"the {reaction.label} evaluation ({os.path.basename(reaction.path)})"
            missing = production.missing_fraction(E)
            if missing > ENDF_MISSING_WARNING:
                messages.append(
                    f"{name} gives channels for only {1 - missing:.0%} of its non-elastic cross "
                    f"section at {energy}, so the {plural} of the rest are missing"
                )
            if self.particle.name != "photon":
                continue
            silent = production.silent_fraction(E)
            if silent > ENDF_MISSING_WARNING:
                messages.append(
                    f"{name} gives no photon data for channels making up {silent:.0%} of its "
                    f"non-elastic cross section at {energy}, so any photons of theirs are missing"
                )
            if za[0] >= FISSION_MIN_Z and 18 not in production.parts:
                messages.append(
                    f"{name} gives no fission (MT=18) channel, so the photons of fission may be "
                    "missing"
                )
        for message in messages:
            self.warnings.append(message)
            logger.warning(f"{self.name}: warning: {message}")

    def better_evaluation(self, za, E):
        """Return a message naming an evaluation that gives the neutrons of a built-in
        reaction's open competing channels, or None.

        For a target isotope za whose built-in (DROSG) reactions miss channels open at the
        entry energy E [MeV], look for an evaluation of this beam on it that reaches E, gives
        neutrons from more than two-body channels to discrete levels (MT=50-90) at E, and
        leaves at most ENDF_MISSING_WARNING of the non-elastic cross section uncovered: first
        in the case's nuclear_data libraries (which "drosg" comes before), then in the other
        libraries of the user's configuration file.
        """
        places = [
            (given, directory, True)
            for given, directory in zip(self.nuclear_data_given, self.nuclear_data)
            if directory != DROSG
        ]
        try:
            libraries = load_config()["libraries"]
        except ConfigError:
            libraries = {}
        listed = {os.path.normcase(os.path.abspath(d)) for _, d, _ in places}
        places += [
            (name, directory, False)
            for name, directory in libraries.items()
            if os.path.normcase(os.path.abspath(directory)) not in listed
        ]
        for name, directory, in_list in places:
            try:
                path = find_evaluation(directory, self.beam, za, E_max=E)
                if path is None:
                    continue
                production = load_evaluation(path)
            except (OSError, ValueError, NotImplementedError):
                continue
            beyond_levels = any(
                not 50 <= c.mt <= 90 and c.production(E) > 0 for c in production.channels
            )
            if (
                production.emax < E
                or not beyond_levels
                or production.missing_fraction(E) > ENDF_MISSING_WARNING
            ):
                continue
            where = (
                f'list "{name}" before "drosg" in nuclear_data'
                if in_list
                else f'add "{name}" (from your configuration file) to nuclear_data before "drosg"'
            )
            return (
                f"{name} has an evaluation of {production.label} ({os.path.basename(path)}, to "
                f"{production.emax:g} MeV) that gives these channels' neutrons: {where} to use "
                f"it for {atom_name(*za)}"
            )
        return None

    def _read_isotope_cross_sections(self, given):
        """Read the files of isotope_cross_sections ({target: {nuclide made: file}}, or None, where
        a file can also be {"file": file, "includes_isomers": bool}); return {(Z, A): {(Z, A,
        isomer): (file, energies [MeV], cross sections [b], includes_isomers or None)}}."""
        tables = {}
        for target, files in (given or {}).items():
            for product, path in files.items():
                includes = None
                if isinstance(path, dict):
                    path, includes = path["file"], path.get("includes_isomers")
                try:
                    za = parse_atom(target)
                    if za[1] is None:
                        raise ValueError(f"the target {target!r} needs a mass number")
                    nuclide = parse_nuclide(product)
                    if includes and nuclide[2]:
                        raise ValueError(
                            f"includes_isomers is for a ground state, and {product} is an isomer"
                        )
                    table = (str(path), *read_cross_section(path), includes)
                except (OSError, ValueError) as e:
                    raise ValueError(f"{self.name}: isotope_cross_sections: {e}") from None
                tables.setdefault(za, {})[nuclide] = table
        return tables

    def calculate_isotopes(self):
        """Calculate the rate at which the beam makes each nuclide in the target, if isotopes is
        on.

        For each target isotope the cross sections come from the first evaluated library in
        nuclear_data that has it and reaches the beam energy (see isotopes.py). The built-in
        DROSG reactions are used only for isotopes with none, because they are just the
        neutron-producing ones: D(d,n)3He without D(d,p)T, for example. A warning says so, and
        one says where an evaluation does not give all its products. The tables of
        isotope_cross_sections replace the cross sections of their nuclides, linear between
        points and 0 below the first.

        Sets self.isotope_rates ({(Z, A, isomer): atoms/s in each output position bin}, the
        largest total first) and self.isotope_data ({(Z, A) of the target isotope: description
        of the data used}). The rates are of nuclides made directly by the beam, with no decay
        (or feeding by the decay of others) and no reactions of the neutrons and other
        particles set free.
        """
        self.isotope_rates, self.isotope_data = {}, {}
        if not self.isotopes:
            return
        E_entry = self.beam_energy_entry / MEV
        E = (self.beam_energy_mids if self.occupancy is None else self.occupancy.energy) / MEV
        rows = self._output_position_index()
        beam = BEAMS[self.beam]

        def per_bin(sigma, density):  # Reactions/s in each output position bin
            sigma = np.where(E > 0, sigma, 0.0)
            if self.occupancy is None:
                path_sigma = sigma * self.dx
            else:
                path_sigma = self.occupancy.per_step(sigma, len(self.dx))
            rate = path_sigma * density * 1e-24 * self.beam_fraction_mids * self.particle_rate
            return np.bincount(rows, rate, minlength=self.position_bins_total)

        rates, messages = {}, []
        targets = sorted(
            {za for m in self.unique_materials() for za, f in m.isotope_fractions.items() if f > 0}
        )
        for za in targets:
            density = np.repeat(
                self.atom_density_per_region
                * np.array([m.isotope_fractions.get(za, 0.0) for m in self.materials]),
                self.position_bins_internal,
            )
            tables = self.isotope_cross_sections.get(za, {})
            measured = {n: np.interp(E, x, y, left=0.0) for n, (_, x, y, _) in tables.items()}
            totals = {n for n, (*_, includes) in tables.items() if includes}
            sigmas = {}
            production = None
            for entry in self.nuclear_data:
                if entry == DROSG:
                    continue
                try:
                    path = find_evaluation(entry, self.beam, za, E_entry)
                    found = load_isotopes(path) if path else None
                except NotImplementedError as e:
                    messages.append(f"isotopes: an evaluation is not used: {e}")
                    continue
                if found and not found.elastic_only and found.emax >= E_entry:
                    production = found
                    break
            if production is not None:
                self.isotope_data[za] = f"{describe_evaluation(path)} ({os.path.basename(path)})"
                sigmas = production.cross_sections(E)
                unbalanced = production.unbalanced_cross_section(E, measured, totals)
                unknown = np.sum(per_bin(unbalanced, density))
                reacting = np.sum(per_bin(production.nonelastic_cross_section(E), density))
                if unknown > ISOTOPE_MISSING_WARNING * reacting:
                    lost = {
                        n: np.sum(per_bin(sigma, density))
                        for n, sigma in production.unlisted_residuals(E).items()
                        if not any(given[:2] == n for given in tables)
                    }
                    names = [
                        nuclide_name(*n) for n in sorted(lost, key=lambda n: -lost[n])
                        if lost[n] > UNLISTED_WARNING * reacting
                    ]  # fmt: skip
                    unlisted = f". It does not list {', '.join(names)}" if names else ""
                    messages.append(
                        f"isotopes: the evaluation of {beam.description}s on {atom_name(*za)} "
                        f"({os.path.basename(path)}) does not account for the products of "
                        f"{unknown / reacting:.0%} of its reactions, so some of its isotope rates "
                        f"are missing or wrong{unlisted}"
                    )
                made = {n: np.sum(per_bin(s, density)) for n, s in sigmas.items() if n[1] > 4}
                lumped = [
                    n for n, rate in sorted(made.items(), key=lambda item: -item[1])
                    if rate > ISOMER_MISSING_WARNING * sum(made.values())
                    and not production.gives_isomers(*n[:2])
                    and not any(
                        given[:2] == n[:2] and (given[2] or given in totals) for given in tables
                    )
                    and long_lived_isomers(*n[:2], ISOMER_HALF_LIFE)
                ]  # fmt: skip
                if lumped:
                    names = [
                        nuclide_name(*isomer)
                        for n in lumped
                        for isomer in long_lived_isomers(*n[:2], ISOMER_HALF_LIFE)
                    ]
                    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
                    messages.append(
                        f"isotopes: the evaluation of {beam.description}s on {atom_name(*za)} "
                        f"({os.path.basename(path)}) does not tell these isomers from their ground "
                        f"states, whose rates include them: {', '.join(names[:5])}{more}"
                    )
            else:
                reactions = [
                    (key, r) for key, r in REACTIONS.items()
                    if r.beam == self.beam and r.target == za and key in self.reactions
                ]  # fmt: skip
                scattering_only = (self.beam, za) == ("p", (1, 1))  # Below 280 MeV
                if not reactions and not scattering_only:
                    if cm_energy(self.beam, za, E_entry) >= COULOMB_FRACTION * coulomb_barrier(
                        beam.Z, beam.A, *za
                    ):
                        messages.append(
                            f"isotopes: no evaluation of {beam.description}s on "
                            f"{atom_name(*za)} in nuclear_data, so what "
                            f"{'else they make' if tables else 'they make'} is missing"
                        )
                if reactions:
                    self.isotope_data[za] = "DROSG-2000 v12.01 (neutron-producing reactions only)"
                    messages.append(
                        f"isotopes: no evaluation of {beam.description}s on {atom_name(*za)} in "
                        "nuclear_data, so only the built-in neutron-producing reactions are "
                        f"counted ({', '.join(r.label for _, r in reactions)})"
                    )
                for key, r in reactions:
                    nuclide = (*r.residual, 0)
                    sigmas[nuclide] = sigmas.get(nuclide, 0) + self._production_at(key, E * MEV)[0]
            for nuclide, (path, energies, values, includes) in tables.items():
                name = nuclide_name(*nuclide)
                feeding = [
                    n for n in sigmas
                    if n[:2] == nuclide[:2] and n[2] and n not in tables
                    and ground_fraction(n) > 0.5
                ]  # fmt: skip
                if includes is None and nuclide[2] == 0 and feeding:
                    fed = sum(
                        ground_fraction(n) * np.sum(per_bin(sigmas[n], density)) for n in feeding
                    )
                    if fed > ISOMER_FEED_WARNING * np.sum(per_bin(measured[nuclide], density)):
                        states = " and ".join(nuclide_name(*n) for n in feeding)
                        messages.append(
                            f"isotopes: the cross sections of {name} from {atom_name(*za)} "
                            f"({os.path.basename(path)}) may already include {states}, which "
                            f"decays to it and is also counted from the evaluation. Say which with "
                            f'{name} = {{ file = "{os.path.basename(path)}", includes_isomers = '
                            "true }, or false, in isotope_cross_sections"
                        )
                text = f"{name}{' with its isomers' if includes else ''} from "
                text += os.path.basename(path)
                known = self.isotope_data.get(za)
                self.isotope_data[za] = f"{known}; {text}" if known else text
                below = np.where(E < energies[0], 1.0, 0.0)
                if values[0] > TABLE_START_WARNING * values.max() and np.any(
                    per_bin(below, density) > 0
                ):
                    messages.append(
                        f"isotopes: the cross sections of {name} from {atom_name(*za)} "
                        f"({os.path.basename(path)}) start at {energies[0]:g} MeV, where they are "
                        f"{values[0] / values.max():.0%} of their highest; none is made below that"
                    )
            replace_cross_sections(sigmas, measured, totals)
            for nuclide, sigma in sigmas.items():
                rates[nuclide] = rates.get(nuclide, 0) + per_bin(sigma, density)
        for message in messages:
            self.warnings.append(message)
            logger.warning(f"{self.name}: warning: {message}")
        self.isotope_rates = {
            nuclide: rate
            for nuclide, rate in sorted(rates.items(), key=lambda item: -np.sum(item[1]))
            if np.any(rate > 0)
        }

    def calculate_activity(self):
        """Calculate the activity of the target at the end of the irradiation and after each cooling
        time, if irradiation_time is given (see decay.py).

        The beam is constant over the irradiation, and what it makes stays where it is made. The nuclides
        made decay, and so do their daughters; none are used up by the beam. The target's own
        radioactivity (tritium, for example) is not included.

        Sets self.activity_times (after the irradiation [s], starting with 0) and
        self.activities ({(Z, A, isomer): Bq at each time in each output position bin}, for
        the radioactive nuclides, the largest total at any time first).
        """
        self.activity_times = np.array([])
        self.activities = {}
        if self.irradiation_time is None:
            return
        self.activity_times = np.union1d([0.0], self.cooling_times)
        if not self.isotope_rates:
            return
        chains = DecayChains(self.isotope_rates)
        rates = np.array(list(self.isotope_rates.values()))
        atoms = chains.irradiate(rates, self.irradiation_time)
        activity = np.stack(
            [chains.activity(chains.cool(atoms, t)) for t in self.activity_times], axis=1
        )
        heavy = {n: np.sum(rate) for n, rate in self.isotope_rates.items() if n[1] > 4}
        unknown = {n: heavy[n] for n in chains.unknown if n in heavy}
        if sum(unknown.values()) > DECAY_MISSING_WARNING * sum(heavy.values()):
            names = [nuclide_name(*n) for n in sorted(unknown, key=lambda n: -unknown[n])[:5]]
            message = (
                "activity: there are no decay data for some of the nuclides made, which are taken to be "
                f"stable: {', '.join(names)}"
            )
            self.warnings.append(message)
            logger.warning(f"{self.name}: warning: {message}")
        largest = activity.sum(axis=2).max(axis=1)
        self.activities = {
            chains.nuclides[i]: activity[i]
            for i in np.argsort(-largest, kind="stable")
            if largest[i] > 0
        }
