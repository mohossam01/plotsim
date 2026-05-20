"""Builder vocab: ``lag.<metric>:periods:<N>`` column type.

Mirrors the ``metric.<name>`` precedent — a builder-side dotted vocab
form that the interpreter translates into the engine's colon-prefixed
``lag:<metric>:periods:<N>`` source string.

Coverage:

* Happy-path translation onto a per_entity_per_period fact column.
* dtype inference matches the lag target's distribution (``poisson`` →
  ``int``, otherwise ``float``).
* Grammar rejections: missing metric name, missing ``periods`` segment,
  non-integer ``N``, empty body.
"""

from __future__ import annotations

from typing import Any

import pytest

from plotsim.builder.input import UserInput
from plotsim.builder.interpreter import interpret


def _minimal_input(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "about": "lag dsl test",
        "unit": "company",
        "window": {"start": "2024-01", "end": "2024-06", "every": "monthly"},
        "metrics": [
            {"name": "engagement", "type": "score", "polarity": "positive"},
            {"name": "tickets", "type": "count", "polarity": "negative"},
        ],
        "segments": [
            {"name": "alpha", "count": 5, "archetype": "growth"},
        ],
        "dimensions": [
            {
                "name": "dim_date",
                "per": "period",
                "columns": [
                    {"name": "date_key", "type": "id"},
                    {"name": "date", "type": "date"},
                ],
            },
            {
                "name": "dim_company",
                "per": "unit",
                "columns": [{"name": "company_id", "type": "id"}],
            },
        ],
        "facts": [
            {
                "name": "fct_engagement",
                "columns": [
                    {"name": "date_key", "type": "ref.dim_date"},
                    {"name": "company_id", "type": "ref.dim_company"},
                    {"name": "engagement_score", "type": "metric.engagement"},
                ],
            },
        ],
    }
    base.update(overrides)
    return base


def _fct_with_lag_col(lag_type: str) -> dict[str, Any]:
    cfg = _minimal_input()
    cfg["facts"][0]["columns"].append({"name": "prev_engagement", "type": lag_type})
    return cfg


def _column_named(cfg, fact_name: str, col_name: str):
    fct = next(t for t in cfg.tables if t.name == fact_name)
    return next(c for c in fct.columns if c.name == col_name)


def test_lag_dsl_translates_to_engine_source_string():
    """``lag.engagement:periods:1`` → ``source="lag:engagement:periods:1"``."""
    ui = UserInput(**_fct_with_lag_col("lag.engagement:periods:1"))
    cfg = interpret(ui)
    col = _column_named(cfg, "fct_engagement", "prev_engagement")
    assert col.source == "lag:engagement:periods:1"


def test_lag_dsl_dtype_is_float_for_score_metric():
    """Non-poisson metrics (score, amount, ...) infer ``dtype="float"``."""
    ui = UserInput(**_fct_with_lag_col("lag.engagement:periods:1"))
    cfg = interpret(ui)
    col = _column_named(cfg, "fct_engagement", "prev_engagement")
    assert col.dtype == "float"


def test_lag_dsl_dtype_is_int_for_poisson_metric():
    """Poisson-distributed metrics (count type) infer ``dtype="int"``."""
    cfg_dict = _fct_with_lag_col("lag.tickets:periods:2")
    cfg_dict["facts"][0]["columns"][-1]["name"] = "prev_tickets"
    ui = UserInput(**cfg_dict)
    cfg = interpret(ui)
    col = _column_named(cfg, "fct_engagement", "prev_tickets")
    assert col.dtype == "int"


def test_lag_dsl_rejects_missing_periods_segment():
    ui = UserInput(**_fct_with_lag_col("lag.engagement:1"))
    with pytest.raises(ValueError, match="lag.<metric>:periods:<N>"):
        interpret(ui)


def test_lag_dsl_rejects_empty_metric_name():
    ui = UserInput(**_fct_with_lag_col("lag.:periods:1"))
    with pytest.raises(ValueError, match="requires a metric name"):
        interpret(ui)


def test_lag_dsl_rejects_non_integer_periods():
    ui = UserInput(**_fct_with_lag_col("lag.engagement:periods:abc"))
    with pytest.raises(ValueError, match="non-integer periods"):
        interpret(ui)
