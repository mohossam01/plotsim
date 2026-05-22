"""Public API workflow tests — the 12-name surface advertised by ``plotsim.__all__``.

Locks in the 0.7.0 layered API contract:

* ``plotsim.__all__`` lists exactly the public-surface entry points and
  the version constant.
* ``plotsim.run`` runs the full generate -> validate -> manifest -> write
  pipeline and returns the output directory.
* ``plotsim.run`` honors ``strict=True`` (raise on validation errors).
* ``plotsim.run`` honors ``ManifestConfig.include=False`` (no manifest.json).
* ``plotsim.run`` honors the explicit ``seed`` override.
* ``plotsim.list_templates`` + ``plotsim.load_template`` round-trip every
  bundled builder template.
* ``plotsim.types`` exposes the typed engine objects callers may need at
  hand (``PlotsimConfig``, ``NoiseConfig``, the source / column / table
  classes, the noise presets, ``SurrogateKeyWarning``).
* ``plotsim.debug`` exposes ``trace_metric_cell`` and its companion
  exception types.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

import plotsim
from plotsim import create, run


REPO_ROOT = Path(__file__).resolve().parent.parent


def _minimal_user_input() -> dict:
    return {
        "about": "public api workflow demo",
        "unit": "company",
        "window": ("2024-01", "2024-04", "monthly"),
        "metrics": [
            {"name": "engagement", "type": "score", "polarity": "positive"},
        ],
        "segments": [
            {"name": "alpha", "count": 3, "archetype": "growth"},
        ],
    }


# ── __all__ contract ────────────────────────────────────────────────────────


def test_plotsim_all_lists_exactly_the_public_surface():
    """``plotsim.__all__`` is the documented public contract — exactly 12
    entries covering the builder, the pipeline, the template helpers, the
    writer surface, and the version constant."""
    expected = {
        "create",
        "create_from_yaml",
        "list_templates",
        "load_template",
        "run",
        "generate_tables",
        "validate",
        "write_tables",
        "write_single_table",
        "write_config_copy",
        "write_validation_report",
        "__version__",
    }
    assert set(plotsim.__all__) == expected


def test_plotsim_version_string_is_a_pep440_tuple():
    """The version string is parseable as a PEP 440 tuple."""
    parts = plotsim.__version__.split(".")
    assert len(parts) >= 2
    assert all(p.isdigit() or "-" in p or "rc" in p for p in parts)


# ── plotsim.run end-to-end ──────────────────────────────────────────────────


def test_plotsim_run_returns_output_dir_and_writes_csvs(tmp_path):
    cfg = create(**_minimal_user_input())
    out_dir = run(cfg, output_dir=tmp_path)
    assert out_dir.exists()
    csvs = list(out_dir.glob("*.csv"))
    assert csvs, "expected at least one CSV file written"


def test_plotsim_run_writes_manifest_by_default(tmp_path):
    cfg = create(**_minimal_user_input())
    out_dir = run(cfg, output_dir=tmp_path)
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "schema_version" in payload


def test_plotsim_run_respects_manifest_include_false(tmp_path):
    cfg = create(manifest={"include": False}, **_minimal_user_input())
    out_dir = run(cfg, output_dir=tmp_path)
    assert not (out_dir / "manifest.json").exists()


def test_plotsim_run_seed_override_changes_output(tmp_path):
    cfg = create(seed=1, **_minimal_user_input())
    out_a = run(cfg, output_dir=tmp_path / "a", seed=1)
    out_b = run(cfg, output_dir=tmp_path / "b", seed=2)
    fct_glob = "fct_*.csv"
    fa = next(out_a.glob(fct_glob)).read_bytes()
    fb = next(out_b.glob(fct_glob)).read_bytes()
    assert fa != fb, "different seeds should produce different content"


def test_plotsim_run_strict_raises_on_validation_errors(tmp_path, monkeypatch):
    """In strict mode, validation errors raise ValueError before writing.

    We simulate a validation error by monkeypatching ``plotsim.validate``
    to return a report with a synthetic error.
    """
    import plotsim as _plotsim
    from plotsim.validation import ValidationIssue, ValidationReport

    def _fake_validate(cfg, tables):
        return ValidationReport(
            issues=(
                ValidationIssue(
                    check="public_api_workflow_test",
                    severity="error",
                    table=None,
                    message="synthetic failure",
                    details={},
                ),
            ),
        )

    monkeypatch.setattr(_plotsim, "validate", _fake_validate)
    cfg = create(**_minimal_user_input())
    with pytest.raises(ValueError, match="--strict"):
        run(cfg, output_dir=tmp_path, strict=True)


# ── Template helpers ────────────────────────────────────────────────────────


def test_list_templates_returns_sorted_names():
    names = plotsim.list_templates()
    assert names
    assert names == sorted(names)


def test_load_template_round_trips_every_listed_name():
    for name in plotsim.list_templates():
        cfg = plotsim.load_template(name)
        assert cfg.metrics, f"{name}: loaded template has no metrics"


# ── plotsim.types surface ───────────────────────────────────────────────────


def test_plotsim_types_exposes_root_config_class():
    from plotsim.types import PlotsimConfig

    assert PlotsimConfig.__name__ == "PlotsimConfig"


def test_plotsim_types_exposes_noise_presets():
    from plotsim.types import DIRTY, PERFECTLY_CLEAN, REALISTIC, SLIGHTLY_MESSY, NOISE_PRESETS

    assert set(NOISE_PRESETS) == {"Perfectly clean", "Slightly messy", "Realistic", "Dirty"}
    assert PERFECTLY_CLEAN is NOISE_PRESETS["Perfectly clean"]
    assert SLIGHTLY_MESSY is NOISE_PRESETS["Slightly messy"]
    assert REALISTIC is NOISE_PRESETS["Realistic"]
    assert DIRTY is NOISE_PRESETS["Dirty"]


def test_plotsim_types_exposes_source_and_table_models():
    """The typed objects callers need to introspect configs at hand."""
    import plotsim.types as t

    expected = {
        "PlotsimConfig",
        "Domain",
        "TimeWindow",
        "Metric",
        "Archetype",
        "Entity",
        "Table",
        "Column",
        "NoiseConfig",
        "OutputConfig",
        "ManifestConfig",
        "BridgeTableConfig",
        "SurrogateKeyWarning",
        "PoolSource",
        "FKSource",
    }
    missing = expected - set(t.__all__)
    assert not missing, f"plotsim.types missing names: {sorted(missing)}"


# ── plotsim.debug surface ───────────────────────────────────────────────────


def test_plotsim_debug_exposes_trace_metric_cell_and_exceptions():
    from plotsim.debug import (
        EntityNotFound,
        MetricNotFound,
        PeriodOutOfRange,
        TraceResult,
        trace_metric_cell,
    )

    assert callable(trace_metric_cell)
    assert issubclass(EntityNotFound, Exception)
    assert issubclass(MetricNotFound, Exception)
    assert issubclass(PeriodOutOfRange, Exception)
    assert TraceResult.__name__ == "TraceResult"


# ── plotsim.inspect deprecation shim ────────────────────────────────────────


def test_plotsim_inspect_still_imports_but_warns():
    """``plotsim.inspect`` re-exports ``plotsim.debug`` for one cycle of
    backward compatibility and emits a DeprecationWarning."""
    import importlib
    import sys

    sys.modules.pop("plotsim.inspect", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        importlib.import_module("plotsim.inspect")
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecations, "expected a DeprecationWarning on importing plotsim.inspect"
    msg = str(deprecations[0].message)
    assert "plotsim.debug" in msg
