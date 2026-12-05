"""Chromosight's version, read from the installed package's metadata.

The version is written once, in pyproject.toml (CONVENTIONS.md § 2), and
bump-my-version updates it. This module stays importable, as it was when
setup.py rewrote it at every build.
"""

from importlib.metadata import version as _version

__version__ = _version("chromosight")
