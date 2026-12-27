# Nuclear data

The files in this directory are read by `BeamTarget` (see `read_drosg_koe` and
`read_cross_sections` in `reaction_data.py`, `read_srim_h5` in `slowing.py`,
`read_stopping_power` in `source.py`, `load` in `stopping.py`, and `mass_table` and
`natural_abundances` in `nuclear.py`). The DROSG files and the mass table are kept exactly as
distributed, the DROSG files including their Windows (CRLF) line endings (see
`.gitattributes`).

| File | Contents | Source |
|---|---|---|
| `d2hags.koe` | D(d,n)³He cross sections | DROSG-2000 v12.01 |
| `d3hags.koe` | T(d,n)⁴He cross sections (also used for D(t,n)⁴He) | DROSG-2000 v12.01 |
| `p3hags.koe` | T(p,n)³He cross sections (also used for H(t,n)³He) | DROSG-2000 v12.01 |
| `p7ligs.koe` | ⁷Li(p,n₀)⁷Be cross sections (⁷Be ground state) | DROSG-2000 v12.01 |
| `p7lies.koe` | ⁷Li(p,n₁)⁷Be* cross sections (⁷Be first excited state, 0.429 MeV) | DROSG-2000 v12.01 |
| `srim_stopping.h5` | Stopping powers of p, d, t, ³He, and α in every element, solid and gas | SRIM-2012.01 |
| `SRIM_LEGAL.txt` | SRIM's legal notice, which applies to `srim_stopping.h5` | SRIM-2013 |
| `icru49_stopping.h5` | Stopping powers of protons and α in 25 elements, and coefficients for every element | ICRU Report 49 (NIST PSTAR, ASTAR), Geant4 v11.3.2 |
| `NOTICE_GEANT4.txt` | Geant4's license, which applies to the Geant4 numbers in `icru49_stopping.h5` | Geant4 |
| `nist_isotopic_compositions.txt` | Natural isotopic compositions of the elements | NIST SRD 144 |
| `mass_1.mas20.txt` | Atomic masses of 3558 nuclides, and the element symbols | AME2020 |
| `decay.txt` | Half-lives and decay branches of 3821 nuclides and isomers | ENDF/B-VIII.1 |

## Cross sections: the `.koe` files

Unmodified data files from DROSG-2000 version 12.01 (March 2017), taken from
`DROSG2000-v12.01.zip` (`pentiumpro/2017/`). DROSG-2000 is a collection of codes and evaluated
data for accelerator-based neutron source reactions by M. Drosg, distributed by the IAEA
Nuclear Data Section at <https://www-nds.iaea.org/public/libraries/drosg2000/>. The
`d2hags.koe` file notes that up to 40 MeV it is identical to the ENDF/B-VII evaluation by Hale
and Drosg. Each file ends with the evaluator's comments on sources and changes (lines starting
with `!`).

### Format

The code reads the files the same way DROSG-2000 does (`FORMAT(10f8.0)` with `BLANK='NULL'`
in `LEGINT.f95`):

- Every line is ten 8-character fields. Spaces inside a field are ignored, blank fields are
  zero, and an exponent may be written without `e` (`8.619-4` means 8.619 × 10⁻⁴). Adjacent
  fields can therefore run together, as in `0.05115-0.04275`.
- The first line holds EMIN, EMAX, EMINL, and EMAXL [MeV]. EMAXL is the highest energy of the
  Legendre table.
- Each record is then two lines (20 fields):

  | Field | Meaning | Units |
  |---|---|---|
  | 1 | Incident projectile energy (lab frame) | MeV |
  | 2 | Center-of-mass differential cross section at 0° | mb/sr |
  | 3–20 | Legendre coefficients C₀ … C₁₇ of the angular distribution, normalized to sum to 1 | — |

The center-of-mass differential cross section at projectile energy E and cosine μ of the
center-of-mass emission angle is

    dσ/dΩ(E, μ) = σ₀(E) × Σ C_l(E) P_l(μ),   l = 0, 1, …, 17

where σ₀ is field 2. While reading, the code checks that the energies increase and that each
record's coefficients sum to 1 within 0.001 (the tolerance DROSG-2000 uses), so a damaged or
misaligned file is rejected rather than silently misread.

This code interpolates linearly between tabulated energies; the DROSG-2000 codes themselves use
spline interpolation, so values between table points can differ slightly.

**Inverse reactions.** A triton beam uses the data of the reaction with the roles swapped:
D(t,n)⁴He from `d3hags.koe` and H(t,n)³He from `p3hags.koe`. The center-of-mass cross section
is the same at the same center-of-mass energy, which a triton of energy E_t has when the
tabulated projectile has E_t × m_target / m_triton. The center-of-mass angle is measured from
the other particle, so μ changes sign.

**Valid range.** The Legendre tables cover:

| File | Legendre data [MeV] | Reaction(s) | Complete up to [MeV] | Where |
|---|---|---|---|---|
| `d2hags.koe` | 0.0018–40 | D(d,n)³He | 4.4505 | D(d,np)D opens |
| `d3hags.koe` | 0.01–40 | T(d,n)⁴He; D(t,n)⁴He | 3.7109; 5.5574 | T(d,np)T / D(t,np)T open |
| `p3hags.koe` | 1.019–32.8 | T(p,n)³He; H(t,n)³He | 8.3543; 25.0105 | T(p,np)D / H(t,np)D open |
| `p7ligs.koe` | 1.8807–23 | ⁷Li(p,n₀)⁷Be | 3.6961 | ⁷Li(p,n³He)⁴He opens |
| `p7lies.koe` | 2.372–23 | ⁷Li(p,n₁)⁷Be* | 3.6961 | ⁷Li(p,n³He)⁴He opens |

"Complete up to" is the lab beam energy at which another neutron-producing channel of the same
beam and target opens (relativistic threshold from the masses in `nuclear.py`); above it the
two-body reaction no longer gives all the neutrons. The case still runs, with a warning naming
the channel whose neutrons are missing (see `check_channels` in `reaction_data.py`, which also warns
about open (b,n), (b,2n) and (b,np) channels of any other isotope in the target, once the beam
reaches a tenth of the Coulomb barrier). (For ⁷Li, the 4.57 MeV ⁷Be state opens a little
higher, at about 7.11 MeV.) Below the first tabulated energy the code takes the cross section to
be zero, and below an endothermic reaction's threshold there are no neutrons. The records above
EMAXL are single-angle data rather than Legendre coefficients (the DROSG documentation states
there is no angular-distribution information outside the Legendre table), so the code stops
reading at EMAXL and refuses beam energies above it.

### Total cross sections

Integrating over solid angle leaves only the l = 0 Legendre term, so the total cross section
is σ(E) = 4π σ₀(E) C₀(E). Over the deuteron energies shown (up to 500 keV), the DT cross
section peaks at 5.0 b at 108 keV, while the DD cross section rises steadily; its maximum,
about 0.1 b, lies at 2–3 MeV.

![DD and DT total cross sections from DROSG-2000](../../../docs/figures/total_cross_sections.png)

The figure is made by [`docs/figures/plot_total_cross_sections.py`](../../../docs/figures/plot_total_cross_sections.py)
from the data files in this directory.

## Stopping powers

Two stopping-power sets are available, chosen with the `stopping_power` setting (in an input
file, or the `stopping_power` argument of `BeamTarget`):

| `stopping_power` | Electronic stopping | Nuclear stopping |
|---|---|---|
| `"icru49"` (default) | ICRU Report 49 (`icru49_stopping.h5`), every element | ZBL universal formula |
| `"srim"` | SRIM-2012.01 (`srim_stopping.h5`), every element | SRIM-2012.01 |

`"icru49"` uses only open data; `"srim"` needs a license from SRIM.org for commercial use
(see below). The code uses the beam particle's stopping per atom of each element (or, for
nuclear stopping with `"icru49"`, each isotope) in a region's material, with `"srim"` in the
material's phase (gas or solid), and combines them per atom (Bragg additivity): the stopping
per atom of the material is the sum over its atoms of each atom fraction times that element's
stopping, and the energy loss per unit length is that times the region's atom density. For
a D/T gas with a fraction f of its atoms tritium this is (1 − f) × the value in deuterium +
f × the value in tritium.
Electronic stopping, which dominates, is the same for D and T (one electron each). Nuclear
stopping of deuterons per atom is about 45% higher in deuterium than in tritium, but it is
below 1.5% of the total above 10 keV and below 0.1% above 100 keV.

Per-atom mixing of D and T was checked against SRIM runs for D/T mixtures from 5% to 95%
tritium, which SRIM models as a single hydrogen target with the average mass: total stopping
agrees within 0.35% from 2 to 400 keV. The nuclear parts differ by up to 4%, because nuclear
stopping is not linear in the target mass; per-atom mixing describes a real mixture of D and T
atoms.

### SRIM for every element: `srim_stopping.h5`

Stopping powers from SRIM-2012.01 (SRIM-2006 calculation method) for five beam particles in
every single-element target, generated with SRIM's batch program (SR Module) by
[`scripts/make_srim_tables.py`](../../../scripts/make_srim_tables.py), which documents every
setting. SRIM is needed only to regenerate the file, not to use it. The code reads the
deuteron (`d`) tables with `read_srim_h5`.

**Terms of use.** These tables are SRIM output, and SRIM's terms apply to them, not this
project's MIT License: SRIM "may be copied and distributed freely", and its output may be used
"for any non-commercial research purpose", but "no commercial use may be made of the code, the
associated files, or of its results ... without a written license from SRIM.org". So **using
these tables commercially, by running beam-target with `stopping_power = "srim"`, needs a
license from SRIM.org.** The default, `"icru49"`, uses no SRIM data. SRIM's full legal notice,
copyright, disclaimer, and user agreement are in [`SRIM_LEGAL.txt`](SRIM_LEGAL.txt).

- **Beam particles:** proton, deuteron, triton, helion (³He) and alpha, with CODATA 2022
  nuclear masses.
- **Targets:** elements Z = 1–92 at SRIM's natural atomic masses, plus the isotopes D, T,
  and ³He (95 targets).
- **Phases:** solid and gas, each with SRIM's own phase treatment. SRIM's gas-phase stopping
  differs from its solid-phase stopping by up to about 9% at low energies (1–5% for the
  noble gases), so a hydride target should use the solid-phase hydrogen values and a gas
  target the gas-phase ones.
- **Energies:** 253 values from 1.1 eV to 5 GeV, the same for every table: the widest range SR
  Module gives (it starts at 1.1 eV whatever lower energy is asked for, and above about 5 GeV
  it stops with an overflow error, though it accepts up to 10 GeV/u).

Stopping is stored per target atom, in eV/(10¹⁵ atoms/cm²), exactly as SRIM printed it (4
significant figures), so it does not depend on the target density. Stopping in a compound or
mixture is the sum over its atoms (Bragg additivity). SRIM's compound corrections do not cover
metal hydrides, so for those SRIM itself would also use Bragg additivity.

Layout (each dataset has a `units` attribute; stopping datasets also have `dimensions`):

| Path | Contents |
|---|---|
| `energy` | beam energy [keV], shape (253,) |
| `targets`, `target_Z`, `target_mass` | target names (`H` … `U`, then `D`, `T`, `He3`), atomic numbers and masses [u] |
| `<particle>/<phase>/electronic` | electronic stopping, shape (95 targets, 253 energies) |
| `<particle>/<phase>/nuclear` | nuclear stopping, same shape |

`<particle>` is `p`, `d`, `t`, `h` or `a` (each group has `Z`, `mass` and `description`
attributes) and `<phase>` is `solid` or `gas`. File attributes record the SRIM version,
creation date, and generating script. The script checks that the file holds exactly the values
in SRIM's output files.

Until version 0.1.0 the code used two SRIM text tables instead, for deuterons in D and in T gas
(generated 6 June 2024 with the same SRIM version, in MeV/(mg/cm²)). This file's deuteron tables
for D and T gas reproduce them within 0.06%, the rounding of SRIM's printed values in the two
unit systems; switching to it changed neutron yields by about 3 × 10⁻⁵.

### ICRU Report 49 for every element: `icru49_stopping.h5`

The default stopping, `"icru49"`, follows ICRU Report 49 for every element and beam particle,
from open data only; [`stopping.py`](../stopping.py) implements it.

- **Electronic stopping, 25 elements** (H, He, Be, C, N, O, Ne, Al, Si, Ar, Ti, Fe, Cu, Ge,
  Kr, Mo, Ag, Sn, Xe, Gd, W, Pt, Au, Pb, and U): ICRU 49 itself, as tabulated by NIST PSTAR
  (protons) and ASTAR (alpha particles), interpolated log-log. Deuterons and tritons use the
  proton values, and ³He ions the alpha values, at the same velocity: electronic stopping
  depends on the particle's velocity and charge, not its mass.
- **Electronic stopping, every other element:** the model ICRU 49 itself uses where it has no
  data, as Geant4 implements it. Up to 2 MeV for a proton (at the same velocity for the
  others), the ICRU 49 / Ziegler parameterizations of proton and He-ion stopping; above
  that, Bethe's formula with the shell, Barkas, Bloch, and Mott corrections and the element's
  ICRU 37 mean excitation energy, scaled to meet the parameterization at 2 MeV, with the scale
  fading as 2 MeV / energy. Tested against the 25 NIST elements from 10 keV/u to 100 MeV/u,
  the model's largest difference from ICRU 49 has a median of 2.1% over the elements for
  protons and 3.4% for alphas (SRIM's: 6.4% and 5.4%), and is up to about 10% for a few
  heavy elements near 2–5 MeV/u and 26% for carbon below 30 keV (NIST's carbon is graphite).
- **Nuclear stopping:** the universal formula of Ziegler, Biersack, and Littmark (ZBL), with
  each isotope's own mass. It is within 2% of SRIM's (which is also ZBL) from 1 keV to 1 MeV.
- **Phase:** the same stopping for gas and solid targets. ICRU 49 tabulates hydrogen only as a
  gas, so metal hydrides use gas-phase hydrogen; SRIM's solid-phase hydrogen stops up to about
  9% more at low energies.

The tables start at 1 keV for a proton or an alpha (2 keV for a deuteron, 3 keV for a triton,
and about 0.75 keV for ³He); below that the beam is treated as stopped.

The file holds the numbers exactly as printed by their sources, written by
[`scripts/make_icru49_tables.py`](../../../scripts/make_icru49_tables.py):

| Path | Contents |
|---|---|
| `pstar/<Z>`, `astar/<Z>` | NIST PSTAR and ASTAR on NIST's default energies: columns energy [MeV] and electronic stopping [MeV cm²/g]; attributes `material` and `nist_material_number` |
| `geant4/proton_fit`, `geant4/helium_fit` | coefficients of the ICRU 49 / Ziegler parameterizations for Z = 1–92, shape (92, 5) (`G4BraggModel`, `G4BraggIonModel`) |
| `geant4/mean_excitation_energy` | ICRU 37 mean excitation energies of Z = 1–92 [eV] (`G4NistMaterialBuilder`) |
| `geant4/barkas` | the Ashley–Ritchie–Brandt Barkas correction function, (W, value) pairs (`G4EmCorrections`) |

NIST PSTAR and ASTAR were retrieved on 22 November 2026 from
<https://physics.nist.gov/PhysRefData/Star/Text/> (carbon: graphite, material 906), and the
Geant4 numbers taken from release v11.3.2 (<https://github.com/Geant4/geant4>). Each group
records its source in a `source` attribute. Stopping per gram is converted to stopping per atom
with the atomic weights NIST used.

### How the two compare

Electronic stopping per atom, deuterons in hydrogen gas:

| Deuteron energy | SRIM / ICRU 49 |
|---|---|
| 2–10 keV | 0.99–1.01 |
| 20–100 keV | 0.97–1.00 |
| 150–400 keV | 0.965–0.985 |

MCNP 6.3's stopping power (print table 85) for deuterons in D/T gas is much lower than both, so
its beams go deeper and make more neutrons:

| Deuteron energy | MCNP / ICRU 49 | MCNP / SRIM |
|---|---|---|
| 5–20 keV | 0.99–1.00 | 1.00–1.02 |
| 50 keV | 0.90 | 0.90 |
| 100 keV | 0.80 | 0.80 |
| 150–300 keV | 0.76–0.78 | 0.78–0.81 |
| 500 keV | 0.85 | 0.88 |
| 1 MeV | 0.94 | 0.94 |

ICRU 49 and SRIM both rest on measurements in hydrogen and agree with each other, so MCNP's is
probably the one in error.

SRIM is 2–3.5% lower than ICRU 49 where the beam enters a D/T gas target. Neutron yields of
the cases in `examples/generic.toml` with `"icru49"`, relative to `"srim"`:

| Case | `"icru49"` / `"srim"` | Beam energy at the end, `"icru49"` / `"srim"` |
|---|---|---|
| DD, DT, and DT50 (300 keV deuterons into D/T gas) | 0.978–0.988 | 10.3–10.4 keV / 13.3–13.4 keV |
| DT50_argon (with 5% argon) | 0.988 | 6.0 keV / 8.3 keV |
| t_D2 (tritons into D₂ gas) | 0.989 | 9.7 keV / 11.4 keV |
| TiD_thick (deuterons stopping in TiD₁.₅) | 0.969 | stopped |
| p_Li_thin (2.5 MeV protons, thin lithium) | 1.001 | 2436 keV / 2437 keV |
| p_Be_thick (protons stopping in beryllium) | 1.003 | stopped |

Other regression cases (protons, deuterons, and alphas on Li, Be, C, Ta, W, and U) differ
by −2.0% to +2.2%. The choice of stopping powers is therefore a systematic uncertainty of
about 2–3% on the yields.

![Stopping power of deuterons in tritium gas, SRIM vs ICRU 49](../../../docs/figures/stopping_power.png)

The figure shows the total stopping per tritium atom as the code uses it for each setting, and
their ratio; the kinks in the ratio come from the spacing of the two tables. It is made by
[`docs/figures/plot_stopping_power.py`](../../../docs/figures/plot_stopping_power.py).

## Radioactive decay: `decay.txt`

The half-life of each nuclide and isomer, and its decay branches with the state each leaves its
daughter in: the numbers of the ENDF/B-VIII.1 decay library (MF=8, MT=457), which come mostly from
ENSDF. `scripts/make_decay_table.py` made the file from the library, and its header describes the
columns. Nuclides whose decay has not been seen (half-life 0 in the library, such as ⁴⁶Ca) are
marked stable. Cite D. A. Brown et al., Nuclear Data Sheets 148 (2018) 1 and the ENDF/B-VIII.1
release.

The activity after an irradiation and cooling comes from solving all the decay chains together
(see `decay.py`). It agrees with the exact solution of each chain, calculated with 120 digits, within
3×10⁻¹⁴ for twelve chains with half-lives from 4 µs (²¹³Po) to 2×10¹⁹ years (²⁰⁹Bi), and with OpenMC's depletion solver
(CRAM48) within 3×10⁻¹² for 400 random nuclides and their daughters.

## Natural isotopic compositions: `nist_isotopic_compositions.txt`

The atom fraction of each isotope in each natural element, used when a material names an
element ("Li") rather than an isotope ("7Li"). The file is the NIST *Atomic Weights and
Isotopic Compositions with Relative Atomic Masses* database (NIST Standard Reference Database
144), retrieved on 2026-11-10 from
<https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=&all=all&ascii=ascii2&isotype=all>
("Linearized ASCII Output", all isotopes). The records are kept exactly as served; only the
HTML page around them (header, navigation links, and scripts) was removed. Each record is a set
of `key = value` lines; the code reads `Atomic Number`, `Mass Number` and `Isotopic
Composition` (dropping the uncertainty in brackets), for the 288 isotopes of the 84 elements
that have a representative composition (H to Bi, Th, Pa, and U). ¹⁸⁰ᵐTa, the only natural
isomer, is listed as mass number 180; only its mass matters here. The relative atomic masses in
the file are not used (see `mass_1.mas20.txt`).

Natural compositions vary between samples, and some are often altered on purpose: commercial
lithium is frequently depleted in ⁶Li (the representative value here is 7.59%). If the
composition of a target is known, give its isotopes explicitly, for example
`atoms = { 6Li = 0.05, 7Li = 0.95 }`.

## Atomic masses: `mass_1.mas20.txt`

The atomic mass table of the 2020 Atomic Mass Evaluation (AME2020), unmodified, as distributed
by the IAEA Atomic Mass Data Center at <https://www-nds.iaea.org/amdc/> (file `mass.mas20`, the
unrounded values). The code reads each nuclide's Z, A, element symbol, and atomic mass (in
micro-u) from the fixed-width columns described in the file's header; values marked `#`
(estimated rather than measured) are read like the others. Nuclear masses are the atomic
masses less the electrons' rest mass, plus their binding energy (see `nuclear_mass`); they
agree with the CODATA 2022 masses of the neutron, proton, deuteron, triton, helion, and alpha
particle to within 0.2 eV (the neutron differs most: AME2020 predates CODATA 2022).

## Evaluated nuclear data libraries (`nuclear_data`)

Beyond the DROSG two-body reactions, the code reads evaluated data files (ENDF-6 format) for
any beam particle (p, d, t, ³He, α) on any target isotope, from libraries the user downloads:
not shipped here, because they are large (TENDL alone is tens of GB). The `nuclear_data`
setting lists the libraries to search, in order: `"drosg"` for the built-in reactions, and
directories of evaluated files. For each target isotope, the first library with data for the
beam on it is used, as MCNP searches its xsdir; an evaluation that ends below the beam energy
is skipped, as is one with only elastic scattering (ENDF/B-VIII.1's p + ¹H, p + ³He, and
α + ⁴He), or, with a warning, one in a format the code does not support. A recommended order,
which keeps the DROSG results for D, T, and ⁷Li and prefers evaluations based on measurements to
model calculations:

    nuclear_data = ["drosg", ".../ENDF-B-VIII.1", ".../FENDL-3.2c", ".../TENDL-2025"]

Where the libraries are belongs to the machine, not to a case, so define them once, by name,
in your configuration file, `~/.beam-target.toml` (or the file named by the
`BEAM_TARGET_CONFIG` environment variable), and name them in input files, which then
work on any machine that defines the same names:

    [libraries]
    endfb81   = "C:/data/ENDF-B-VIII.1"
    fendl32c  = "C:/data/FENDL-3.2c"
    tendl2025 = "C:/data/TENDL-2025"

    [defaults]
    nuclear_data = ["drosg", "endfb81", "fendl32c", "tendl2025"]  # When a case sets none

A relative directory in `[libraries]` is taken from the configuration file's directory. A
`nuclear_data` entry is `"drosg"`, a name from `[libraries]`, or a directory (relative to
the input file). Cases that do not set `nuclear_data` use the configuration's default, or
`["drosg"]` without one. The summary records both the entries as given (`nuclear_data`) and
the directories they resolved to (`nuclear_data_dirs`).

Each library is recognized by its file names: ENDF/B (`p-004_Be_009.endf`), FENDL
(`p_0409_4-Be-9.endf`) and TENDL (`p-Be009.tendl`, and its variants `-mt`, `-s60`, `-s20`,
and `-s0`). The evaluation used for each
reaction, from the file's header, and the file (relative to its library's directory in
`nuclear_data_dirs`) are recorded in the summary (`[reactions.<rxn>]`), the HDF5 file (the
`data` attribute of `neutrons_<rxn>`) and the SDEF header.

**What is calculated.** Every neutron-producing channel of the evaluation is merged into one
reaction (`p9Be_xn` for p + ⁹Be). At each beam energy, each channel's cross section times its
neutron yield gives the neutron production, and its energy-angle distribution, converted from
the center-of-mass frame to the lab with relativistic kinematics where needed, gives the
spectrum on the output (angle, energy) mesh, exactly conserving the total. Supported
representations (ENDF-102): LAW=1 (continuum: Kalbach-Mann, with the slope from the
systematics or given; Legendre; isotropic), LAW=2 (two-body reactions to one level, Legendre or
tabulated), LAW=3 (the same, isotropic), LAW=6 (N-body phase space, such as D(p,np)H) and
LAW=7 (lab-frame tables), with linear or unit-base interpolation between
incident energies. The beam also loses particles to nuclear reactions (the non-elastic cross
section) on its way; their power is deposited in the target.

Two choices keep thick-target spectra free of artificial stripes. Two-body channels make a
sharp line in lab energy and angle at each beam energy, so they are calculated at the beam
energy of every internal position bin, with its own kinematics. Continuum (LAW=1) spectra are
always mixed between tabulated incident energies by unit base (stretched to the outgoing-energy
range at the beam energy), even where the evaluation says linear (INT=2), as MCNP does: mixed
literally, each peak and edge of a tabulated spectrum stays at a fixed outgoing energy over the
1-2 MeV between tabulated incident energies, which leaves a stripe for each one and puts
neutrons above the highest energy the reaction can give. Neither choice changes the yields.

**TENDL variants.** TENDL publishes each evaluation in five variants of the same TALYS
calculation: the standard file gives the channels separately up to 30 MeV and lumps them into
one (MT=5) above, `-s20` and `-s60` switch at 20 and 60 MeV, `-mt` never lumps them, and
`-s0` always does. In TENDL-2025 they are not equally complete. Above about 30 MeV the
separate channels of `-mt` cover only part of the non-elastic cross section for proton,
triton, ³He, and alpha beams, so neutron production from p + ⁹Be, ⁶³Cu, and ¹⁸¹Ta at 70 MeV is
50-65% low; `-s60` has the same gap from 30 to 60 MeV. Below 30 MeV, the standard file misses
up to 22% of the non-elastic cross section for d + ⁹Be, where `-mt` is complete. The lumped
`-s0` is always complete, but its spectrum can be wrong for light targets: for 10 MeV
protons on ⁹Be it gives every neutron the (p,n) shape, putting 1% of the neutrons below 2 MeV
instead of the separate channels' 39% (from the breakup (p,np)). So where a library holds
several variants of one file, the code takes the most complete of the standard, `-mt`, and
`-s60` files up to the beam energy at entry, preferring them in that order when they are
equally complete (within 1%), and uses `-s20` or `-s0` only when none of those three is there.
For TENDL-2025 this gives the standard file for protons and alphas, and `-mt` for d + ⁹Be and
for the actinides. The file used is recorded with the reaction, as above.

Even the complete variants differ in their spectra for light targets (for d + ⁹Be at 25 MeV,
the neutrons below 2 MeV differ by more than a factor of two between the standard file and
`-mt`), so for beryllium and lithium the evaluated libraries (ENDF/B, FENDL) are preferable to
TENDL wherever they cover the beam.

A survey of all of TENDL-2025 (11,507 beam-target pairs, standard and `-mt` files, all read
without error) bears this out. For the 284 isotopes found in nature, the variant chosen leaves
out at most 1% of the non-elastic cross section up to 70 MeV for 90% of them, for every beam;
`-mt` alone leaves out a median 15-48% for p, t, ³He, and alpha beams, but is complete for
deuterons. The largest gaps that remain are on light targets: below 30 MeV, 58-73% for
p + ⁶Li and ⁷Li, 27-42% for t + ⁶Li and ⁷Li, 15-21% for ³He + ⁶Li and ⁷Li, 14% for t + ¹⁰B,
and about 10% for p, t, ³He, and alpha beams on ⁹Be. Not all of a gap emits neutrons, but some
does, and the code warns when more than 1% is missing at the beam energy.

**Validation against MCNP.** For beams stopping in thick targets, the neutrons per beam
particle agree with MCNP's neutrons created by charged-particle reactions, using the same data:
on beryllium, within 1% for protons at 10-70 MeV (ENDF/B) and deuterons at 18-70 MeV
(FENDL-3.2c, lab-frame tables), and within 1.5% for alphas at 18-70 MeV (TENDL-2021); on
aluminum and tantalum, within 3% for protons and deuterons at 18-70 MeV (ENDF/B-VII.0 and
FENDL-3.2c); on natural uranium, within 3% for protons at 18-70 MeV and 5% for deuterons at
30-70 MeV (FENDL-3.2c); and on thorium, within 2% for protons at 30 MeV (FENDL-3.2c). Only the
proton uranium files give fission a channel of its own. FENDL-3.2c's d + U files (from
TENDL-2011) give about a third as many neutrons per reaction as its proton files, so most of
the fission neutrons are probably missing, and its p + ²³²Th file lumps every reaction into
one channel, so whether it includes fission cannot be told (see Fission, below); for these,
the agreement shows only that the data are read as MCNP reads them. MCNP's tally of neutrons
escaping the target is higher, as it includes the target's own (n,2n) multiplication: a source
term must not, because the transport code models the target. The spectra agree too: for 18 MeV
protons on thick beryllium (ENDF/B-VII.0), MCNP 6.2's escaping neutrons (10¹⁰ histories, 5° cones,
0.1 MeV bins) follow the calculated spectra, fine structure and upper edges included. These
comparisons test the calculation, not the data, which MCNP shares. The tests repeat them at 30 MeV
with MCNP 6.3 (`test_thick_targets_match_mcnp`). The largest differences there, +2.7% for protons
on tantalum and −2.6% on ²³⁸U, are probably due to the stopping powers: at 15–25 MeV, MCNP's are about 2%
higher than `"icru49"` in tantalum and 2–3% lower in uranium, but the same within 0.1% in aluminum.

MCNP cannot test the spectrum of D(p,np)H, which the evaluations give as three-body phase space
(LAW=6). For 20 MeV protons on thick deuterium with FENDL-3.2c, the yields agree within 0.5%,
but MCNP 6.3 emits the neutrons evenly in all lab directions and up to about 9 MeV, as if the
center of mass stood still and breaking up the deuteron cost no energy (its spectra are
reproduced within statistics by assuming both). This code's agree with breakup events sampled
from three-body kinematics (tested in `tests/test_endf.py`): mostly forward, and up to 17.7 MeV.

**Compared with measurements.** These test the data. For 40 MeV deuterons on thick natural
lithium (Hagiwara et al., 2005), FENDL-3.2c (JENDL/DEU-2020) gives the total yield and the 0°
yield within 3%, and yields 5-37% high at 10-110°, while TENDL-2025 gives only 7% of the 0°
yield. For thick ⁷Li at 8-23 MeV (Lone et al., 1977), FENDL-3.2c is within 0-13% at 0°
above 8 MeV; for thick beryllium at 14.8-23 MeV, it gives 77-78% of Lone's 0° yields.
Nearly all of that shortfall is in neutrons below 2.3 MeV, which are 30%, 25%, and 20% of Lone's
above 0.3 MeV at 14.8, 18, and 23 MeV (figure 9 of [Lone's report](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nbsir77-1279.pdf)),
but 13%, 10%, and 8% of FENDL's: FENDL gives about 0.3 of the measured yield below 2.3 MeV and
0.97, 0.93, and 0.90 above it, where Lone's systematic uncertainty is up to 15%. Below 2 MeV it is larger, as
the detector's efficiency there depends on its threshold.
A second measurement, down to 0.06 MeV and with a systematic uncertainty of 4%, also puts FENDL-3.2c
low there ([Meadows, 1991](https://www.osti.gov/biblio/5796157)). At 0° from thick beryllium it gives 1.08,
0.92, and 0.92 of the total yield at 3, 5, and 7 MeV, and at 7 MeV:

| Neutron energy [MeV] | FENDL-3.2c / measured |
|---|--:|
| 0.06-0.5 | 0.77 |
| 0.5-1 | 0.64 |
| 1-2 | 0.73 |
| 2-3.2 | 0.94 |
| above 3.2 | 1.07 |

So FENDL-3.2c lacks neutrons below about 2 MeV from deuterons on beryllium. (Meadows did not correct for
neutrons scattered into the beam by the target assembly, which add some at low energies.) Measurements of thick beryllium disagree by 25-40% among themselves
([Morrell et al., 2023](https://arxiv.org/abs/2212.00218)). TENDL-2025 gives only 0.15-0.17 of FENDL's 0° yield.
The p + ⁹Be evaluation that ENDF/B, FENDL-3.2c, and TENDL-2021 share gives 65-73%
of the total yields measured at 62-65 MeV, and 64-81% of Lone's 0° yields at 14.8-23 MeV, but
113% of a 0° yield at 16 MeV derived from Brede et al. (1989): the measurements of p + ⁹Be
disagree among themselves too. For ⁷Li(p,n) at 1.97-2.18 MeV (Bikchurina et al., 2021), DROSG
and ENDF/B-VIII.1 agree with each other within 2%, and give 0-25% more neutrons than measured.

For D/T gas, the one absolute yield found is that of a windowless tritium target at 7.5 torr, about
50 cm long, with (3.6 ± 0.3) mA of 210 keV deuterons (Chenevert et al., 1977): (1.8 ± 0.3) × 10¹² n/s.
This code gives 2.1 × 10¹² n/s in pure tritium at 20 °C and 1.8 × 10¹² n/s at 77 °C, so they agree
within the measurement's 17%. The abstract gives neither the gas temperature nor its purity. A later
abstract from the same group (DeLuca et al., 1978) gives (1.7 ± 0.4) × 10¹² n/s with a 10 mA beam at
the same energy and pressure, less than a third of the 5.8 × 10¹² n/s calculated for 50 cm at 20 °C.
It does not say how much of the current reached the target, or how much the beam heated and thinned
the gas, so this is unexplained. Radel et al. (2016) report 3 × 10¹¹ n/s from a deuterium gas target
with a 300 kV accelerator, but the abstract does not give the beam current and gas pressure needed to
calculate it.

**Not modeled.** Neutrons made by secondary charged particles (protons, deuterons, and alphas
emitted in reactions, which can react again), a few percent at most at 70 MeV in the cases
above; and charged-particle elastic scattering, which deflects the beam slightly.

**Fission.** For thorium and heavier targets, fission often gives most of the neutrons. They are
included only if the evaluation gives fission (MT=18) neutrons explicitly, as FENDL-3.2c does for
protons on ²³⁵U and ²³⁸U (agreeing with MCNP within 3%). FENDL-3.2c's p + ²³²Th file puts every
reaction into one lumped channel (MT=5), so whether its neutrons include fission cannot be told
from the file; it is treated as having no fission. Many evaluations leave fission out: no
charged-particle file of TENDL-2025 (any beam, any variant) has a fission channel, nor do
FENDL-3.2c's deuteron files (which come from TENDL-2011) or ENDF/B-VIII.1's. The code warns when
an actinide's evaluation has no fission channel, or when it has no evaluation at all.

For deuterons on ²³⁸U, the missing neutrons can be estimated. Bate et al. (1963) measured the fission
cross section from 8 to 21 MeV (1.3 b at 20 MeV), and Jungerman (1950) up to about 190 MeV; their values
differ by up to nearly a factor of two at 14-17 MeV. The neutrons per fission were found only for
protons on ²³⁸U: 4.9 at 12.7 MeV to 6.4 at 25.6 MeV (Strecker et al., 1990). Assuming 5 to 6 for deuterons
too, and Bate's cross sections, for deuterons that stop in ²³⁸U:

| Deuteron energy | This code, FENDL-3.2c (n/µC) | Missing fission neutrons (n/µC) |
|---|--:|--:|
| 15 MeV | 4.3 × 10⁹ | 6.9-8.3 × 10⁹ |
| 20 MeV | 1.6 × 10¹⁰ | 2.8-3.4 × 10¹⁰ |

So the code gives only about a third of the neutrons. No measured total yield was found to check this.

### Photons and light ions

With `particle` set to another particle than `"neutron"`, the same evaluations give its
production: every channel of the beam's reactions that lists it, merged into one reaction
(`p9Be_xg` for photons). Everything above about libraries and interpolation applies, and:

- **Photons** are read from MF=6 (LAW=1, continuum and discrete lines, and LAW=2), and shifted
  from the center-of-mass frame to the lab exactly within each angle bin. They are mixed between
  incident energies as the evaluation says, since a photon line stays at its energy.
- **The older photon format** (MF=12-15) is read in the forms its only two charged-particle files
  use, both in ENDF/B-VIII.1 (³He + ⁷Li, a 3.562 MeV line, and p + T, the capture photon of about
  20 MeV); others are refused, with a warning. The T(p,γ)⁴He photon gets its energy from the
  kinematics and Q value, as the file's spectrum is 1.2 MeV too high for 20 MeV protons. It is
  isotropic in the center of mass, as the file gives it; the real one is not.
- **Doppler broadening.** The evaluations give photon lines as if the nucleus that emits them stood
  still in the center of mass. Its recoil is added where the reaction is known: in channels that
  emit one particle, from (b,n) to (b,α), and for the 3.56 MeV line of ⁶Li in p + ⁹Be, which is in
  a lumped channel but can only come from ⁹Be(p,α). That line spreads over ±0.16 MeV for 18 MeV
  protons. The nucleus's direction follows the angular distribution of the other particle if the
  evaluation gives the level its own two-body channel, and is isotropic otherwise. In a channel
  that sums the levels, the nucleus is taken to be in the lowest level that can emit the line,
  which makes it slightly too fast in a cascade. Yields do not change. Other lines (from lumped
  channels and from reactions that emit several particles, such as (p,np)) are only shifted, by
  the motion of the center of mass.
- **Decay in flight** is assumed for the shift and the broadening. It holds for the levels of light
  nuclei that live much less than about 1 ps (such as 3.56 MeV in ⁶Li and 4.44 MeV in ¹²C). The
  exception is ¹⁶O at 6.13 MeV, which lives 26.6 ps on average
  ([Tilley et al., 1993](https://nucldata.tunl.duke.edu/nucldata/HTML/A=16/16_13_1993.pdf)): in a
  solid it stops first, so its line, wherever the evaluation gives it as a line, is emitted at rest.
  Lines of other long-lived levels in solids are really narrower and less shifted than given here.
- **Light ions** include the undetected partner of a two-body channel (LAW=4), going the
  opposite way, and all the particles of a phase-space breakup (LAW=6), such as the protons of
  D(p,np)H.
- **Only prompt particles** of the beam's nuclear reactions are given: no decay photons, no
  bremsstrahlung or atomic x-rays, and no elastic scattering.
- **DROSG has neutrons only**, so it is skipped, and so is an evaluation that does not give the
  particle, in favor of the next library's. If none gives it, the first evaluation still
  sets the beam's nuclear losses, and a warning says that the particle is missing.
- **Many evaluations give no photons:** none of ENDF/B-VIII.1's for alphas, and few of its files
  for light targets. Some files give photons for only part of their channels: the warning gives
  the share of the non-elastic cross section without them (7% for 18 MeV p + ⁹Be).
- **Evaluated line energies** can be coarse or wrong. FENDL-3.2c's p + ¹²C puts the 4.44 MeV line
  of ¹²C in a 4.625-4.875 MeV bin at higher beam energies; ENDF/B's bin, 4.375-4.625 MeV, is right.

Particles created per proton stopping in a thick target, against MCNP 6.3 with the same data
(MCNP's statistical error is one standard deviation):

| Target, beam, data | Particle | This code | MCNP | Ratio |
|---|---|--:|--:|--:|
| ¹⁸⁴W, 30 MeV, ENDF/B-VII.0 | photon | 3.296 × 10⁻² | 3.237 × 10⁻² ± 1.4% | 1.02 |
| ¹²C, 30 MeV, FENDL-3.2c | photon | 5.466 × 10⁻³ | 5.408 × 10⁻³ ± 1.3% | 1.01 |
| ¹²C, 30 MeV, ENDF/B-VII.0 | photon | 5.567 × 10⁻³ | 5.527 × 10⁻³ ± 1.3% | 1.01 |
| | proton | 1.825 × 10⁻² | 1.811 × 10⁻² ± 1.2% | 1.01 |
| | deuteron | 6.158 × 10⁻⁴ | 6.189 × 10⁻⁴ ± 6.6% | 0.99 |
| | alpha | 3.726 × 10⁻² | 3.706 × 10⁻² ± 0.8% | 1.01 |
| ⁹Be, 18 MeV, ENDF/B-VII.0 | photon | 2.625 × 10⁻⁴ | 2.654 × 10⁻⁴ ± 4.8% | 0.99 |
| | proton | 7.778 × 10⁻³ | 8.579 × 10⁻³ ± 0.9% | **0.91** |
| | deuteron | 4.191 × 10⁻³ | 4.131 × 10⁻³ ± 2.1% | 1.01 |
| | triton | 6.09 × 10⁻⁵ | 6.06 × 10⁻⁵ ± 1.4% | 1.00 |
| | alpha | 2.667 × 10⁻² | 2.669 × 10⁻² ± 0.8% | 1.00 |
| ⁷Li, 7 MeV, FENDL-3.2c | neutron | 1.613 × 10⁻³ | 1.585 × 10⁻³ ± 1.8% | 1.02 |
| | proton | 8.17 × 10⁻⁴ | 8.03 × 10⁻⁴ ± 2.5% | 1.02 |
| | alpha | 5.50 × 10⁻⁴ | 5.62 × 10⁻⁴ ± 3.0% | 0.98 |
| ¹⁴N (0.8 g/cm³), 30 MeV, FENDL-3.2c | helion | 1.482 × 10⁻⁴ | 1.520 × 10⁻⁴ ± 2.5% | 0.98 |
| ⁶Li, 2.4 MeV, ENDF/B-VII.0 | helion | 1.441 × 10⁻⁴ | 1.492 × 10⁻⁴ ± 0.6% | 0.97 |

The proton difference for ⁹Be comes from how MCNP 6.3 samples reactions, not from the data or
this code: MCNP's own data table, folded with the beam's slowing down, gives 7.778 × 10⁻³. The
evaluation has one lumped channel that emits protons (MT=5) and six that emit only a neutron
(MT=50-55). In thin foils MCNP never samples the six as reactions of their own; it samples MT=5 in
their place, with the cross section σ_non-elastic (1 − σ_absorption / σ_total), where the
absorption is the sum of the six, instead of σ_MT5 (0.546 b instead of 0.503 b at 18 MeV). That
rule, inferred from the runs and not from MCNP's source, gives MCNP's protons within its errors in
foils at nine energies from 3 to 18 MeV, and 8.545 × 10⁻³ in the thick target. It holds only for the
protons, the beam's own kind of particle: the deuterons, tritons, and alphas of the same MT=5
agree with this code, so MCNP must take their numbers from the production cross sections instead.
Nor is it general. ¹²C has only MT=5, and agrees; p + ⁷Li in FENDL-3.2c mixes MT=5 with a neutron-only
level (MT=50) as ⁹Be does, and its protons agree too, where the rule would give about twice as many.
Only these two mix the channels at one energy in MCNP's tables for protons, deuterons, and alphas:
all of ENDF/B-VII.0's and FENDL-3.2c's were checked, and 60 of TENDL-2021's for each beam. (Some
TENDL-2025 files do too.)

The helions of ⁶Li differ because of the stopping power: MCNP's for protons in lithium is 4% lower at
1.5-2.4 MeV, and with it this code gives 1.494 × 10⁻⁴, within 0.2% of MCNP. So does MCNP's own proton
flux in the target, folded with the cross section. (The MCNP result is from 190 million protons in
three sets of runs, which give 1.568, 1.460, and 1.506 × 10⁻⁴: more scatter than their errors
of 1.9%, 0.9%, and 0.9% suggest, so the error of the mean may be somewhat above 0.6%.)

MCNP cannot check two of the sources: its tables for p + T hold no photons, and there is none for
³He + ⁷Li. No light-ion result has been compared with measurements.

**Photons against measurements.** The first table is the photon yield of elements that stop 4 MeV
protons, in photons/(sr µC) at 90° (Savidou et al., [NIM B 152 (1999)
12](https://doi.org/10.1016/S0168-583X(98)00962-8), who give two digits and no uncertainties).
"All" is the sum of the lines they list, which is less than all the photons.

| Target | Photons | Measured | FENDL-3.2c | Ratio | ENDF/B-VIII.1 | Ratio |
|---|---|--:|--:|--:|--:|--:|
| Li | 478 keV, ⁷Li(p,p′) | 8.1 × 10⁷ | 9.6 × 10⁷ | 1.18 | none | |
| | 429 keV, ⁷Li(p,n) | 2.6 × 10⁷ | 2.85 × 10⁷ | 1.10 | none | |
| Na | 1.63 MeV, ²³Na(p,α) and (p,p′) | 2.6 × 10⁷ | 2.6 × 10⁷ | 1.00 | none | |
| | all | 6.6 × 10⁷ | 5.6 × 10⁷ | 0.86 | none | |
| Si | all | 1.2 × 10⁷ | 1.1 × 10⁷ | 0.95 | 1.6 × 10⁷ | 1.35 |
| P | all | 1.0 × 10⁷ | 1.8 × 10⁷ | 1.8 | 1.8 × 10⁷ | 1.8 |
| Al | all | 3.0 × 10⁷ | 0.84 × 10⁷ | 0.28 | 4.0 × 10⁷ | 1.3 |
| F | all | 13 × 10⁷ | 4.1 × 10⁷ | 0.31 | none | |
| Mg | all | 1.1 × 10⁷ | 0.22 × 10⁷ | 0.20 | none | |
| B | all | 2.5 × 10⁷ | 8 × 10² | 0.00 | none | |

At 1.77 MeV, FENDL-3.2c gives 1.4 times the measured 478 keV yield of lithium. The lines can also
be missing where the sum is about right: FENDL-3.2c has no 440 keV line of ²³Na or 197 keV line of
¹⁹F, and for ²⁷Al it gives about a tenth of the 844 and 1014 keV lines, and ENDF/B-VIII.1 almost none.

**Elements from sulfur up have no lines.** For S, Cl, Ti, Mn, Fe, Co, Ni, Cu, and Zn at 4 MeV,
FENDL-3.2c and ENDF/B-VIII.1 spread the photons over a few dozen broad steps in energy, so no line
stands out, however fine the energy bins. The lines Savidou et al. measured for them can only be
compared with the sum over all energies, in photons/(sr µC) at 90°:

| Target | Measured line | Yield | All photons: FENDL-3.2c | ENDF/B-VIII.1 |
|---|---|--:|--:|--:|
| S | 2.13 MeV, ³⁴S(p,p′) | 3.4 × 10⁴ | 61 | none |
| Cl | 1.61 MeV, ³⁷Cl(p,n), and 2.13 MeV, ³⁷Cl(p,α) | 8.0 × 10⁵ | 5.6 × 10⁶ | none |
| Ti | 1.36 MeV, ⁴⁸Ti(p,γ) | 3.0 × 10⁴ | 6.9 × 10⁶ | none |
| Mn | 477 keV, ⁵⁵Mn(p,n) | 1.2 × 10⁶ | 1.4 × 10⁷ | none |
| Fe | 847 keV, ⁵⁶Fe(p,p′) | 1.7 × 10⁶ | 2.0 × 10⁶ | 4.4 × 10⁶ |
| Co | 847 keV, ⁵⁹Co(p,α) | 1.6 × 10⁵ | 1.2 × 10⁷ | none |
| Ni | 478 keV, ⁶⁰Ni(p,γ) | 8.4 × 10³ | 3.5 × 10⁵ | 1.1 × 10⁶ |
| Cu | 992 keV, ⁶³Cu(p,γ) | 1.6 × 10⁵ | 5.1 × 10⁶ | 4.9 × 10⁶ |
| Zn | 992 keV, ⁶⁴Zn(p,p′) | 1.9 × 10⁵ | 1.6 × 10⁶ | none |

The sums are larger than the one or two lines measured, as they should be, except for sulfur, whose
photons FENDL-3.2c all but leaves out. That is no test of the sums themselves.

For the 4.44 MeV line of thick carbon, in 10⁹ photons/(sr µC):

| Proton energy | ENDF/B-VIII.1 | FENDL-3.2c | From measured cross sections | Measured, 0° and 90° |
|---|--:|--:|--:|--:|
| 10 MeV | 0.49 | 0.49 | 0.44 | |
| 14 MeV | 1.01 | 1.02 | 1.23 | |
| 19.5 MeV | 1.53 | 1.55 | 2.16 | 2.4 ± 0.6, 2.1 ± 0.9 |
| 30 MeV | 2.5 | 2.4 | 3.5 | (17 ± 4, 18 ± 8) |

The third column has this code's slowing-down and the cross sections adopted by Kiener et al.
([astro-ph/0105277](https://arxiv.org/abs/astro-ph/0105277), table II, mostly measured by Dyer et
al. and Lang et al.). It agrees with the yields measured at 19.5 MeV
([arXiv:1911.05458](https://arxiv.org/abs/1911.05458)), so the calculation is right and the
evaluations are about 30% low: their cross sections are about half to two thirds of the measured
ones from 12 to 20 MeV. The yields that experiment gives at 25 and 30 MeV cannot be the 4.44 MeV
line alone: their rise from 25 to 30 MeV needs a cross section of 1.6 b, four times the whole
non-elastic one of ¹²C (0.40 b).

For the 3.56 MeV line of ⁹Be(p,α)⁶Li\*, ENDF/B-VIII.1 lacks most of the photons below about 4 MeV.
Generalov and Selyankina (2020) give the measured cross section from 1.96 to 5.24 MeV. It peaks at
about 87 mb at 2.57 MeV, where ENDF/B-VIII.1 has 0.1 mb, and is about twice ENDF/B-VIII.1's at 5 MeV.
The thick-target yields of Kiss et al. (1985), measured separately at 55° and multiplied by 4π here,
support it (photons per µC):

| Proton energy | ENDF/B-VIII.1 | Generalov cross sections | Kiss et al. |
|---|--:|--:|--:|
| 3.1 MeV | 6.0 × 10⁵ | 3.2 × 10⁷ | 3.1 × 10⁷ |
| 3.8 MeV | 6.7 × 10⁶ | 7.1 × 10⁷ | 6.4 × 10⁷ |
| 4.2 MeV | 1.5 × 10⁷ | 1.0 × 10⁸ | 7.8 × 10⁷ |

(Kiss et al. scaled their yields to an earlier paper's, and give no uncertainties.) With the measured
cross sections, 18 MeV protons that stop in beryllium would make 9% more photons, but only 2% more in
0.21 cm of beryllium, which they leave at about 4.7 MeV. The code does not use them. Nothing reliable was
found to check ENDF/B-VIII.1 above 5.24 MeV: the yields of Räisänen et al. (1987) at 7 and 9 MeV are 4.9 and
2.6 times the calculated ones, but they fall between the two energies, which a thick-target yield
cannot do.

So the photon yields are as good as the evaluation: within about 20% at best, and off by several times,
or missing, for some light targets. Compare the libraries, and check the lines that matter.

**TENDL-2025 has no usable photons for many light targets below about 20 MeV.** Its files give the
lines of ¹²C(p,p′), among others, no intensity, and put all the photons in a placeholder bin from
0 to about 1.5 keV instead of at 4.44 MeV. The code leaves these placeholders out (a spectrum of one
bin up to at most 2 keV, with no lines), so those photons are missing instead of being near 0 keV:

- Next to a real spectrum, the placeholder is replaced by that one: many files have one at a reaction's
  threshold only.
- If over half of an evaluation's reactions at the beam energy at entry have only placeholders, the next
  library in `nuclear_data` with photons for the target is used, and a warning says so.
- Otherwise a warning gives the share of the reactions, over the energies the beam has in the target,
  whose photons are left out.

With TENDL-2025 alone, protons on thick ¹²C then give almost no photons up to 20 MeV; list
FENDL-3.2c or ENDF/B-VIII.1 before or after it to get the 4.44 MeV line. For protons, over 90% of the photons are such placeholders
for ⁹Be, ¹⁹F, and ²⁷Al at 4 MeV and ¹²C and ¹⁶O at 10 MeV; for alphas at 4 MeV, for about half of
60 files sampled. In FENDL-3.2c, d + ¹⁹⁷Au has the same.

### ⁹⁹ᵐTc from ¹⁰⁰Mo(p,2n)

The libraries' cross sections over those measured by Dellepiane et al.
([arXiv:2610.36949](https://arxiv.org/abs/2610.36949), table 13), and the evaluations' sum of ⁹⁹ᵐTc and
⁹⁹Tc:

| Proton energy | Measured ⁹⁹ᵐTc [mb] | TENDL-2025 | JENDL-5 | ⁹⁹Tc + ⁹⁹ᵐTc [mb]: TENDL-2025, JENDL-5, FENDL-3.2c |
|---|--:|--:|--:|--:|
| 9.2 MeV | 91 | 1.27 | 1.63 | 329, 370, 90 |
| 10.4 MeV | 180 | 1.01 | 1.17 | 569, 629, 190 |
| 12.0 MeV | 244 | 0.85 | 0.95 | 765, 837, 271 |
| 14.9 MeV | 252 | 0.82 | 0.91 | 932, 1017, 327 |
| 18.2 MeV | 237 | 0.72 | 0.80 | 907, 997, 342 |

JENDL-5 is closer from 12 MeV up, and TENDL-2025 below. FENDL-3.2c does not tell the isomer apart: all of
it counts as ⁹⁹Tc, with no ⁹⁹ᵐTc (a warning says so, as for any isomer that lives for a minute or more
and whose nuclide is over 1% of what the evaluation makes), and its total is about a third of the others'. ENDF/B-VIII.1 has no
protons on ¹⁰⁰Mo.

`isotope_cross_sections` puts measured or recommended cross sections, such as these, in place of
an evaluation's, for one target isotope and one nuclide made from it. The table is linear
between its points and 0 below the first, and must reach the beam energy at entry. For an isomer,
the evaluation's sum with the ground state is kept, so that an evaluation that counts the isomer
as the ground state does not count it twice: the ground state gets what is left. Everything else
the beam makes still comes from the evaluation. The particles emitted do not change.

### ¹⁸F from ¹⁸O(p,n) and ⁶⁴Cu from ⁶⁴Ni(p,n)

The libraries' cross sections against the ones the IAEA recommends (Hermanne et al.,
[arXiv:2006.03125](https://arxiv.org/abs/2006.03125), read off the fitted curves of its figures 5b
and 7b, not from tables), in mb. The authors give an uncertainty of about 5-20% for ¹⁸F and 8-10%
for ⁶⁴Cu above 5 MeV:

| Proton energy | ¹⁸F: recommended | TENDL-2025 | FENDL-3.2c | ⁶⁴Cu: recommended | TENDL-2025 | FENDL-3.2c | JENDL-5 | ENDF/B-VIII.1 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 5 MeV | 522 | 265 | 283 | 194 | 321 | 237 | 295 | 267 |
| 6 MeV | 377 | 290 | 300 | 419 | 470 | 377 | 449 | 282 |
| 8 MeV | 263 | 322 | 318 | 554 | 647 | 615 | 675 | 204 |
| 10 MeV | 203 | 283 | 179 | 657 | 753 | 764 | 817 | 414 |
| 12 MeV | 162 | 200 | 100 | 590 | 557 | 590 | 626 | 446 |
| 14 MeV | 122 | 109 | 59 | 329 | 259 | 301 | 307 | 289 |
| 16 MeV | 80 | 63 | 35 | 170 | 133 | 185 | 162 | 173 |
| 18 MeV | 51 | 43 | 22 | 100 | 83 | 133 | 103 | 113 |

This code's saturation yields with each, for protons that stop in H₂¹⁸O and in ⁶⁴Ni, in GBq/µA:

| Proton energy | ¹⁸F: recommended | TENDL-2025 | FENDL-3.2c | ⁶⁴Cu: recommended | TENDL-2025 | FENDL-3.2c | JENDL-5 | ENDF/B-VIII.1 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 8 MeV | 3.89 | 3.71 | 3.90 | 2.22 | 2.97 | 2.42 | 2.92 | 1.49 |
| 11 MeV | 6.54 | 7.55 | 6.62 | 6.33 | 7.66 | 7.01 | 8.01 | 3.88 |
| 14 MeV | 8.88 | 10.4 | 8.06 | 10.4 | 11.4 | 11.0 | 12.3 | 7.06 |
| 18 MeV | 11.1 | 12.1 | 9.01 | 12.7 | 13.2 | 13.5 | 14.4 | 9.37 |

ENDF/B-VIII.1 is too low for ⁶⁴Cu. It has no protons on ¹⁸O, and JENDL-5's file for them does not
list ¹⁸F at all (a warning says its products do not add up). No evaluation follows the resonances of
¹⁸O(p,n) below about 7 MeV. `isotope_cross_sections` can use the recommended cross sections instead.

Against measured activities:

- **⁶⁴Cu:** 8.2 ± 0.7 GBq after 76 min at 121 µA of 16 MeV protons on 8.5 mg/cm² of 98% ⁶⁴Ni at 6° to the
  beam (Thisgaard et al., [WTTC13 abstract 23](https://wttc.triumf.ca/pdf/2010/023_WTTC13%20-%20Thisgaard.pdf)),
  or 1.02 ± 0.09 GBq/µA at saturation. This code gives 1.03 with the recommended cross sections,
  1.02 with ENDF/B-VIII.1, 0.98 with JENDL-5, 1.08 with FENDL-3.2c, and 0.81 with TENDL-2025. The
  target is thin, and covers only 16 to 14.4 MeV.
- **¹⁸F:** 8.3-8.7 GBq/µA in water targets with over 92% ¹⁸O and 18 MeV protons (Devillet et al.,
  [Cyclotrons 2013, WEPSH043](https://accelconf.web.cern.ch/CYCLOTRONS2013/papers/wepsh043.pdf)).
  With the recommended cross sections this code gives 10.0-10.7, for 92-98% ¹⁸O and with or without a
  35 µm Havar window. That is the most a target could make: it leaves out ¹⁸F that is not
  recovered and beam that passes through boiling water.

### Other medical isotopes

**The calculation** agrees with measured thick-target yields when it uses measured or recommended
cross sections:

| Isotope and target | Measured | This code | Cross sections used |
|---|--:|--:|---|
| ²¹¹At, Bi, 27.9 MeV alphas ([Yin et al.](https://www.nishina.riken.jp/researcher/APR/APR057/pdf/149.pdf)) | 6.44 ± 0.25 GBq/C | 6.38 | Hermanne et al. (2005) |
| ²¹¹At, Bi, 28.4 MeV alphas ([Sato et al.](https://www.nishina.riken.jp/researcher/APR/APR050/pdf/262.pdf)) | 7.2 ± 0.5 GBq/C | 7.38 | Hermanne et al. (2005) |
| ²¹¹At, Bi, 28.8 MeV alphas ([EXFOR O2341](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/O23/O2341.x4)) | 8.09 ± 0.18 GBq/C | 8.24 | Hermanne et al. (2005) |
| ⁸⁹Zr, Y foil at 24°, 10.7 MeV protons ([Link et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5575845)) | 24.3 ± 0.6 MBq/µAh | 25.6 | Omara et al. (2009) |
| ¹²⁴I, TeO₂, 12.2 MeV protons ([Koehler et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6257279/)) | 13 MBq/µAh | 12.1 | Scholten et al. (1995) |

Other measurements agree less well, and most are below the calculation:

- **²¹¹At at 32.8 MeV:** 13.0 GBq/C (EXFOR O2341) against 18.2. Another measurement
  ([EXFOR D0413](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/D04/D0413.x4)) has 111 MBq/µAh
  at 32.55 MeV, and the calculation 127 if that is per µA of alpha particles rather than of charge, as its
  values at 24-31 MeV, which then agree within 17%, suggest.
- **⁴⁴Sc in natural calcium, 16 MeV protons:** 213 ± 9 MBq/µA at saturation
  ([Severin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3393840)), against 314 with the cross sections of
  Carzaniga et al. (2017), 322 with TENDL-2025, and 224 with those of Levkovskij (1991), which the IAEA's
  evaluators multiply by 0.8. So the measured cross sections themselves disagree.
- **⁶⁸Ga in ⁶⁸Zn, 13-14.5 MeV protons:** 1.3-8.7 GBq/µA in production targets
  ([Ashhar et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9867404/)), against 8-12. Small targets that miss part of
  the beam can explain low values, but this was not checked.
- **¹²⁴I in thinner TeO₂ targets:** 5.8-21 MBq/µAh (Koehler et al.), against 7.4-18.

**The libraries** are often less accurate than that. This is each library's thick-target yield of the
pure isotope over the yield with the recommended or measured cross sections. A range covers several
measurements, which often disagree with each other:

| Reaction | Energy | TENDL-2025 | FENDL-3.2c | ENDF/B-VIII.1 | Compared with |
|---|--:|--:|--:|--:|---|
| ¹⁴N(p,α)¹¹C | 16 MeV | 1.42 | 1.02 | 1.07 | IAEA |
| ¹⁶O(p,α)¹³N | 16 MeV | **6.4** | 1.41 | 1.05 | IAEA |
| ⁴⁴Ca(p,n)⁴⁴Sc | 16 MeV | 1.03-1.10 | 1.01-1.08 | | 2 measurements |
| ⁶⁸Zn(p,n)⁶⁸Ga | 14 MeV | 1.07 | 0.95 | | 1 measurement |
| ⁶⁸Zn(p,2n)⁶⁷Ga | 26 MeV | 0.76-1.57 | 0.84-1.74 | | 5 measurements |
| ⁶⁹Ga(p,2n)⁶⁸Ge | 30 MeV | 0.67 | 1.06 | | 1 measurement |
| ⁸⁹Y(p,n)⁸⁹Zr | 13 MeV | 1.19-1.25 | 1.18-1.24 | | 3 measurements |
| ¹⁰³Rh(p,n)¹⁰³Pd | 18 MeV | 0.64-1.09 | 0.63-1.06 | | 3 measurements |
| ¹¹²Cd(p,2n)¹¹¹In | 25 MeV | 0.81-1.04 | 0.87-1.12 | | 3 measurements |
| ¹²³Te(p,n)¹²³I | 14 MeV | 1.16 | | | IAEA |
| ¹²⁴Te(p,2n)¹²³I | 25 MeV | 0.84 | | | IAEA |
| ¹²⁴Te(p,n)¹²⁴I | 14 MeV | 1.15 | | | IAEA |
| ⁸⁵Rb(p,4n)⁸²Sr | 70 MeV | 0.53-0.73 | | | 2 measurements |
| ¹⁷⁶Yb(d,p)¹⁷⁷Yb, which decays to ¹⁷⁷Lu | 20 MeV | **0.43** | | | 1 measurement |
| ¹⁸⁶W(p,n)¹⁸⁶Re | 16 MeV | 0.72-3.3 | 0.89-4.1 | 0.99-4.6 | 4 measurements |
| ²⁰³Tl(p,3n)²⁰¹Pb | 30 MeV | 1.06-1.76 | | | 4 measurements |
| ²⁰⁹Bi(α,2n)²¹¹At | 29 MeV | 1.10-1.19 | | | 4 measurements |
| ²⁰⁹Bi(α,3n)²¹⁰At, an impurity | 35 MeV | 1.09-1.58 | | | 6 measurements |
| ²²⁶Ra(p,2n)²²⁵Ac | 20 MeV | 0.90 | | | 1 measurement |
| ²³²Th(p,x)²²⁵Ac | 160 MeV | **3.0-3.6** | 3.2-3.8 | | 2 measurements |

A blank means that the library has no data for that beam and target. FENDL-3.2c does not separate
⁴⁴ᵐSc. The IAEA's curves (arXiv:2006.03125) were read off its figures, not from tables; ¹¹C then comes
to 7.5 GBq/µA at 16 MeV, in line with the IAEA's own 7.89 at 16.6 MeV
([quoted here](https://ejnmmipharmchem.springeropen.com/articles/10.1186/s41181-024-00255-1)). The measured
cross sections are from EXFOR, through
[EXFORTABLES](https://github.com/arjankoning1/exfortables); Levkovskij's are left out.

**²²⁵Ac from ²²⁶Ra** rests on one published set of cross sections with numbers that could be read
(Apostolidis et al., [EXFOR O1236](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/O12/O1236.x4)), of five
points with a 10-50% uncertainty. No measured thick-target yield was found. ²²⁵Ac after one day at 100 µA on
thick radium metal, in GBq:

| Proton energy | TENDL-2025 | Apostolidis et al. | Ratio |
|---|--:|--:|--:|
| 14 MeV | 9.0 | 6.8 | 1.32 |
| 16 MeV | 19.2 | 15.6 | 1.23 |
| 18 MeV | 27.9 | 27.9 | 1.00 |
| 20 MeV | 33.2 | 36.7 | 0.90 |

- **A real target:** 2.43 MBq after 5 h at 20 µA of 15.6 MeV protons on 1.0 mg of ²²⁶Ra (Nagatsu et al.,
  [run 3](https://d-nb.info/1243068353/34)). TENDL-2025 gives 2.8 MBq for each mg/cm² of ²²⁶Ra in the beam.
  The two agree if there was 0.86 mg/cm² of it; the paper does not say, and the authors' [patent](https://patents.google.com/patent/US11752223B2/en) gives 1.0-1.5 mg/cm²
  that covered the beam only partly. So this supports the calculation, but does not test it closely.
- **Impurities:** TENDL-2025 also gives ²²⁴Ac, mostly above 16 MeV, and ²²⁶Ac. Neither was checked.
- **Newer cross sections:** Horn et al. (2024) and Lebeda et al. (2025) measured the reaction near its peak, but
  their numbers were not available here. The journal has published an
  [expression of concern](https://pubmed.ncbi.nlm.nih.gov/41786389/) about the second.
- **From thorium:** both libraries give about three times too much, and TENDL-2025's two files for it disagree
  by up to a factor of 1.9 (40 against 22 mb at 150 MeV). Use measured cross sections.

**Isomers that decay to the ground state.** Published cross sections of ⁸⁹Zr usually include the ⁸⁹ᵐZr (4.2 min)
that has decayed to it. Give them as `89Zr = { file = "y89.txt", includes_isomers = true }` in
`isotope_cross_sections`, and they replace the evaluation's ⁸⁹ᵐZr too. Only isomers
that decay mostly to the ground state are replaced: ⁵²ᵐMn, which seldom does, stays. With `includes_isomers = false` they
replace only the ground state, and the evaluation's ⁸⁹ᵐZr is still made and feeds it. If it isn't given, that is
what happens too, with a warning: for a total, the activity of ⁸⁹Zr comes out about 70% too high at 10.7 MeV.
Without a table, add the rates of the two: 94% of ⁸⁹ᵐZr decays to ⁸⁹Zr.

### Choosing data

The libraries can differ a lot for light targets. For p + ⁹Be, ENDF/B-VIII.1,
FENDL-3.2c and TENDL-2021 hold the same evaluation (LANL, 1988; TENDL-2021 adopted it), but
TENDL-2025's model calculation gives only 44-62% of its neutrons between 10 and 70 MeV. TENDL
is the only library for most targets and for tritons, ³He, and alphas, so it is a fallback: check
its header (the `data` recorded with each reaction) to see whether a file is an adopted
evaluation or a model calculation. TENDL's files with every channel explicit can also lack
channels (the code warns when they cover less than 99% of the non-elastic cross section).
For D(d,n), T(d,n), T(p,n) and ⁷Li(p,n), DROSG and ENDF/B-VIII.1 agree for T(d,n), differ by
up to 2% in the D(d,n) cross section and by up to a factor of several in the ⁷Li(p,n)
angular distributions near threshold.

## Licensing

The MIT License in the repository's `LICENSE` file covers this project's code and
documentation, not the data files in this directory, which remain subject to their sources'
terms. Please cite those sources when using the data.

- **SRIM** (`srim_stopping.h5`, SRIM output): free to copy and distribute, and to use for
  non-commercial research, but **commercial use of SRIM's results needs a written license
  from SRIM.org** (see "Terms of use" above, and SRIM's full notice in
  [`SRIM_LEGAL.txt`](SRIM_LEGAL.txt), which SRIM requires copies to carry).
- **Geant4** (the `geant4` group of `icru49_stopping.h5`, and the formulas in `stopping.py`
  that use it): the Geant4 Software License, reproduced with the required acknowledgment in
  [`NOTICE_GEANT4.txt`](NOTICE_GEANT4.txt): "This product includes software developed by
  Members of the Geant4 Collaboration ( http://cern.ch/geant4 )."
- **DROSG-2000** (the `.koe` files), **NIST PSTAR and ASTAR / ICRU Report 49** (the `pstar`
  and `astar` groups of `icru49_stopping.h5`; US government data, not subject to copyright in
  the United States), **NIST SRD 144** (`nist_isotopic_compositions.txt`), and **AME2020**
  (`mass_1.mas20.txt`): freely available, and redistributed unmodified or with values copied
  exactly.

## References

- M. Drosg, DROSG-2000, Codes and database for 60 neutron source reactions, documented in the
  IAEA report IAEA-NDS-87 Rev. 10 (January 2016), downloaded from the homepage of IAEA Nuclear
  Data Section. (Citation as recommended by the DROSG-2000 documentation; the version used here,
  12.01, is documented in IAEA-NDS-87 Rev. 10, March 2017:
  <https://www-nds.iaea.org/public/libraries/drosg2000/iaeands-v12.01.pdf>.)
- J. F. Ziegler, M. D. Ziegler, and J. P. Biersack, "SRIM – The stopping and range of ions in
  matter (2010)", Nucl. Instrum. Methods Phys. Res. B 268 (2010) 1818–1823.
- J. S. Coursey, D. J. Schwab, J. J. Tsai, and R. A. Dragoset, *Atomic Weights and Isotopic
  Compositions with Relative Atomic Masses*, NIST Standard Reference Database 144,
  <https://www.nist.gov/pml/atomic-weights-and-isotopic-compositions-relative-atomic-masses>.
- W. J. Huang, M. Wang, F. G. Kondev, G. Audi, and S. Naimi, "The AME 2020 atomic mass
  evaluation (I)", Chin. Phys. C 45 (2021) 030002.
- M. Wang, W. J. Huang, F. G. Kondev, G. Audi, and S. Naimi, "The AME 2020 atomic mass
  evaluation (II)", Chin. Phys. C 45 (2021) 030003.
- ICRU Report 49, *Stopping Powers and Ranges for Protons and Alpha Particles*, International
  Commission on Radiation Units and Measurements (1993).
- M. J. Berger, J. S. Coursey, M. A. Zucker, and J. Chang, *ESTAR, PSTAR, and ASTAR: Computer
  Programs for Calculating Stopping-Power and Range Tables for Electrons, Protons, and Helium
  Ions*, NIST Standard Reference Database 124.
- ICRU Report 37, *Stopping Powers for Electrons and Positrons*, International Commission on
  Radiation Units and Measurements (1984).
- J. F. Ziegler, J. P. Biersack, and U. Littmark, *The Stopping and Range of Ions in Solids*,
  Pergamon Press (1985).
- S. Agostinelli et al., "Geant4—a simulation toolkit", Nucl. Instrum. Methods Phys. Res. A 506
  (2003) 250–303; J. Allison et al., "Recent developments in Geant4", Nucl. Instrum. Methods
  Phys. Res. A 835 (2016) 186–225.

Measurements compared with above:

- M. Hagiwara et al., "Measurement of neutron emission spectra in Li(d,xn) reaction with thick
  and thin targets for 40-MeV deuterons", Fusion Sci. Technol. 48 (2005) 1320–1328 (EXFOR
  E1986).
- M. A. Lone et al., "Thick target neutron yields and spectral distributions from the
  ⁷Li(d,n) and ⁹Be(d,n) reactions", Nucl. Instrum. Methods 143 (1977) 331–344 (EXFOR C1837).
- J. W. Meadows, "The thick-target ⁹Be(d,n) neutron spectra for deuteron energies between 2.6 and
  7.0-MeV", ANL/NDM-124, Argonne National Laboratory (1991).
- R. Alba et al., "Measurement of neutron yield by 62 MeV proton beam on a thick beryllium
  target", arXiv:1208.1713 (2012).
- A. Hermanne et al., "Upgrade of IAEA recommended data of selected nuclear reactions for
  production of PET and SPECT isotopes", arXiv:2006.03125 (2020).
- H. Thisgaard et al., "Production of therapeutic quantities of ⁶⁴Cu and ¹¹⁹Sb for radionuclide
  therapy using a small PET cyclotron", WTTC13 abstract 23 (2010).
- C. Apostolidis et al., "Cyclotron production of Ac-225 for targeted alpha therapy", Appl. Radiat. Isot.
  62 (2005) 383 (EXFOR O1236).
- K. Nagatsu et al., "Cyclotron production of ²²⁵Ac from an electroplated ²²⁶Ra target", Eur. J. Nucl. Med.
  Mol. Imaging 49 (2021) 279.
- A. Koning, EXFORTABLES, an experimental nuclear reaction database based on EXFOR (MIT license),
  <https://github.com/arjankoning1/exfortables>.
- F. Devillet et al., "Performance of IBA new conical shaped niobium [¹⁸O] water targets",
  Cyclotrons 2013, WEPSH043.
- I. Tilquin et al., Nucl. Instrum. Methods Phys. Res. A 545 (2005) 339.
- H. J. Brede et al., "Neutron yields from thick Be targets bombarded with deuterons or
  protons", Nucl. Instrum. Methods Phys. Res. A 274 (1989) 332–344, as used by A. Fenyvesi,
  arXiv:1504.07399.
- T. Bikchurina et al., "The measurement of the neutron yield of the ⁷Li(p,n)⁷Be reaction in
  lithium targets", Biology 10 (2021) 824.
- G. M. Chenevert et al., "A tritium gas target as an intense source of 14 MeV neutrons", Nucl.
  Instrum. Methods 145 (1977) 149–155 (abstract only).
- P. M. DeLuca et al., "Performance of a gas target neutron source for radiotherapy", Phys. Med.
  Biol. 23 (1978) 876 (abstract only).
- R. Radel, E. Sengbusch, and G. Piefer, "Recent progress on the PNL accelerator-based intense fusion
  neutron source", Trans. Am. Nucl. Soc. 114 (2016) (abstract only,
  <https://www.osti.gov/biblio/22991811>).
- G. L. Bate, R. Chaudhry, and J. R. Huizenga, "Fission fragment angular distributions and cross
  sections for deuteron-induced fission", Phys. Rev. 131 (1963) 722 ([EXFOR C2860](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/C28/C2860.x4)).
- J. Jungerman, "Fission excitation functions for charged particles", Phys. Rev. 79 (1950) 632
  ([EXFOR C2444](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/C24/C2444.x4)).
- M. Strecker et al., "Prescission and postscission neutrons from the reactions p + ²³⁵,²³⁶,²³⁸U with
  E(p) ≤ 25.6 MeV", Phys. Rev. C 41 (1990) 2172 ([EXFOR O0809](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/O08/O0809.x4)).
- L. N. Generalov and S. M. Selyankina, "R-matrix analysis of reactions with excitation of the ¹⁰B
  compound nucleus at energies of 6.5-19.5 MeV", Bull. Russ. Acad. Sci. Phys. 84 (2020) 1224
  ([EXFOR F1457](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/F14/F1457.x4)).
- A. Z. Kiss et al., "Measurements of relative thick target yields for PIGE analysis on light elements
  in the proton energy interval 2.4-4.2 MeV", J. Radioanal. Nucl. Chem. 89 (1985) 123
  ([EXFOR D4424](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/D44/D4424.x4)).
- J. Räisänen, T. Witting, and J. Keinonen, "Absolute thick-target gamma-ray yields for elemental
  analysis by 7 and 9 MeV protons", Nucl. Instrum. Methods Phys. Res. B 28 (1987) 199
  ([EXFOR O0901](https://github.com/IAEA-NDS/exfor_master/blob/main/exforall/O09/O0901.x4)).
