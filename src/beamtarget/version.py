"""The version of this code, recorded in every output file."""

import functools
import importlib.metadata
import os
import subprocess

PACKAGE_NAME = "beam-target"
# Where the code lives, recorded in the outputs with its version (also in pyproject.toml)
CODE_URL = "https://github.com/lucasjacobson/beam-target"
CODE_DIR = os.path.dirname(os.path.realpath(__file__))

# Repository root when running from a source checkout (src/beamtarget/ -> root)
REPO_DIR = os.path.normcase(os.path.dirname(os.path.dirname(CODE_DIR)))


def get_package_version():
    """Return the installed package version, or "unknown" if the package is not installed."""
    try:
        return importlib.metadata.version(PACKAGE_NAME)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


@functools.cache
def get_code_version():
    """Return the version of this code, for recording in output files (looked up once per
    process: it runs git).

    When the code runs from a git checkout of this repository (including an editable
    install), this is the git commit, with "-dirty" appended if tracked files (code or data)
    have uncommitted changes. Otherwise it is the installed package version, which
    setuptools-scm derives from the git tags, such as "0.1.0" or "0.1.1.dev5+g1234abc".
    """

    def git(*args):
        return subprocess.run(
            ["git", "-C", CODE_DIR, *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        # Only trust git if this file is in this repository, not in some other repository
        # that happens to contain the installed package (such as a project's virtual env)
        toplevel = git("rev-parse", "--show-toplevel")
        if os.path.normcase(os.path.realpath(toplevel)) == os.path.normcase(REPO_DIR):
            changes = git("status", "--porcelain", "--untracked-files=no")
            return git("rev-parse", "HEAD") + ("-dirty" if changes else "")
    except (OSError, subprocess.CalledProcessError):
        pass
    return get_package_version()
