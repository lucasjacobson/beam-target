"""Neutron source terms for beam-target neutron generators, for MCNP and OpenMC (see README.md).

- BeamTarget (in source.py) calculates the source for one case and writes it as HDF5, an
  MCNP SDEF card, and plots.
- load_input and run_case (in cli.py) read cases from a TOML input file and run them; the
  beam-target command (or python -m beamtarget) does this from the
  command line.
- load_combined and run_combined do the same for its combined sources: several cases added
  together and spread over a ring (CombinedSource, in combined.py).
- openmc_source.get_openmc_sources turns a case's source.h5 into OpenMC sources (a copy of
  the module is written with each case, to use without beamtarget installed; it needs the
  openmc package, which is not imported otherwise).

Progress and results are logged to the "beamtarget" logger, which is silent unless
logging is configured (the command line shows it; see setup_logging).
"""

import logging

from .cli import (
    InputError,
    load_combined,
    load_input,
    main,
    run_case,
    run_combined,
    setup_logging,
)
from .combined import CombinedSource
from .material import Material, Region, dt_gas, get_atom_density, parse_formula
from .parallel import set_parallel
from .source import BeamTarget
from .version import get_code_version, get_package_version

__version__ = get_package_version()

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "InputError",
    "Material",
    "Region",
    "BeamTarget",
    "CombinedSource",
    "__version__",
    "dt_gas",
    "get_atom_density",
    "get_code_version",
    "load_combined",
    "load_input",
    "main",
    "parse_formula",
    "run_case",
    "run_combined",
    "set_parallel",
    "setup_logging",
]
