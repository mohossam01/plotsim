"""plotsim — generate realistic multi-table datasets from behavioral archetypes.

Quick start:

    import plotsim

    cfg = plotsim.create(...)
    plotsim.run(cfg, "./out")

The CLI offers the same flow against a YAML file:

    plotsim template saas -o config.yaml
    plotsim run config.yaml -o ./output
"""

__version__ = "0.7.0"

import datetime as _dt
import importlib.resources as _resources
from pathlib import Path as _Path

import numpy as _np

from plotsim.builder import create, create_from_yaml
from plotsim.manifest import build_manifest as _build_manifest
from plotsim.output import (
    write_config_copy,
    write_single_table,
    write_tables,
    write_validation_report,
)
from plotsim.tables import (
    generate_tables,
    generate_tables_with_state as _generate_tables_with_state,
)
from plotsim.types import PlotsimConfig as _PlotsimConfig
from plotsim.validation import validate_tables as validate

_TEMPLATE_PACKAGE = "plotsim.configs.templates"


def list_templates() -> list[str]:
    """Return bundled builder template names, sorted alphabetically.

    Names round-trip through ``load_template(name)``: ``bare_minimum``
    keeps its full stem; the domain templates strip the ``_template``
    suffix (so ``saas_template.yaml`` becomes ``saas``).
    """
    out: list[str] = []
    for entry in _resources.files(_TEMPLATE_PACKAGE).iterdir():
        name = entry.name
        if not name.endswith(".yaml"):
            continue
        stem = name[:-5]
        if stem.endswith("_template"):
            stem = stem[: -len("_template")]
        out.append(stem)
    out.sort()
    return out


def load_template(name: str) -> "_PlotsimConfig":
    """Load a bundled template by name and return a ``PlotsimConfig``.

    ``name`` is one of ``list_templates()``. Equivalent to calling
    ``create_from_yaml`` on the template's bundled path. Raises
    ``ValueError`` if the name is not a bundled template.
    """
    root = _resources.files(_TEMPLATE_PACKAGE)
    for candidate in (f"{name}.yaml", f"{name}_template.yaml"):
        entry = root / candidate
        if entry.is_file():
            return create_from_yaml(_Path(str(entry)))
    raise ValueError(f"Unknown template {name!r}. Available: {list_templates()}")


def _generate_and_validate(
    config: "_PlotsimConfig",
    *,
    seed: "int | None",
):
    """Pipeline phase 1 — RNG → generate → validate. Shared by ``run`` + CLI."""
    effective_seed = seed if seed is not None else config.seed
    rng = _np.random.default_rng(effective_seed)
    tables, gen_state = _generate_tables_with_state(config, rng)
    report = validate(config, tables)
    return tables, gen_state, report


def _build_manifest_and_write(
    config: "_PlotsimConfig",
    tables,
    gen_state,
    report,
    output_dir: "str | _Path | None",
    *,
    generated_at: "_dt.datetime | None",
) -> _Path:
    """Pipeline phase 2 — manifest build + write. Shared by ``run`` + CLI."""
    manifest = None
    if config.manifest.include:
        manifest = _build_manifest(
            config,
            gen_state.trajectories,
            tables,
            scd_state=gen_state.scd,
            bridge_state=gen_state.bridges,
            entity_metrics=gen_state.entity_metrics,
        )
    target_dir = _Path(output_dir) if output_dir is not None else None
    return write_tables(
        tables,
        config,
        report,
        output_dir=target_dir,
        generated_at=generated_at,
        manifest=manifest,
    )


def run(
    config: "_PlotsimConfig",
    output_dir: "str | _Path | None" = None,
    *,
    seed: "int | None" = None,
    strict: bool = False,
) -> _Path:
    """Generate, validate, build manifest, and write — single-call pipeline.

    Mirrors the ``plotsim run`` CLI exactly. Returns the resolved output
    directory path. Raises ``ValueError`` when ``strict=True`` and the
    validation report has errors.
    """
    tables, gen_state, report = _generate_and_validate(config, seed=seed)
    if strict and not report.ok:
        raise ValueError(
            f"--strict: validation has {len(report.errors)} error(s); " "aborting before write."
        )
    return _build_manifest_and_write(
        config,
        tables,
        gen_state,
        report,
        output_dir,
        generated_at=_dt.datetime.now(),
    )


__all__ = [
    # Builder (one-call public API)
    "create",
    "create_from_yaml",
    "list_templates",
    "load_template",
    # End-to-end pipeline
    "run",
    # Generation
    "generate_tables",
    # Validation
    "validate",
    # Output
    "write_tables",
    "write_single_table",
    "write_config_copy",
    "write_validation_report",
    # Version
    "__version__",
]
