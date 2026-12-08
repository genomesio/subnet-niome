"""Task components: one folder per task, each implementing ``base.TaskComponent`` (protocol: SKILL.md).

    from niome import components
    comp = components.get("sv")                 # or components.from_config(cfg)
    params = comp.params({"task": {"n_windows": 6}})
"""
from __future__ import annotations

import importlib

from .base import ComponentError, EvalResult, TaskComponent, paired_bootstrap  # noqa: F401

REGISTRY = {
    "sv": "niome.components.sv.component:SVComponent",
    "rd": "niome.components.rd.component:RDComponent",
}


def names() -> list[str]:
    return sorted(REGISTRY)


def get(name: str, paths=None) -> TaskComponent:
    """The component called ``name``. ``paths``: host resource locations (config.Paths), default from env."""
    if name not in REGISTRY:
        raise ComponentError(f"unknown task component {name!r} (known: {', '.join(names())})")
    mod, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(mod), cls)(paths=paths)


def from_config(cfg) -> tuple[TaskComponent, dict]:
    """(component, resolved params) named by ``cfg.component``."""
    comp = get(cfg.component.name, cfg.paths)
    return comp, comp.params(cfg.component.params)
