"""Resolve an optional run name to a separate results folder."""

import re
from dataclasses import replace


def named_setup(setup, setup_name, run_name):
    if run_name is None:
        return setup
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        raise ValueError("run name must contain only letters, numbers, underscores, and hyphens")
    return replace(setup, output=setup.output / f"{setup_name}_{run_name}")
