# Changelog

All notable changes to plotsim are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [SemVer](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.0] — 2026-05-22

A reshaped public API around four named namespaces, a single-call
pipeline function, six pre-release bug fixes, and a refreshed
bundled-template catalog.

### Added

- **`plotsim.run(config, output_dir, *, seed=None, strict=False)`.**
  Single-call pipeline that mirrors the `plotsim run` CLI: generate,
  validate, build the ground-truth manifest, and write everything to
  disk. Returns the resolved output directory. Most users now reach
  for this instead of chaining `generate_tables` → `build_manifest` →
  `write_tables` by hand.
- **Layered public API.** plotsim's public surface is partitioned into
  four named namespaces. `plotsim` carries workflow functions
  (`create`, `create_from_yaml`, `list_templates`, `load_template`,
  `run`, `generate_tables`, `validate`, `write_tables`,
  `write_single_table`, `write_config_copy`,
  `write_validation_report`). `plotsim.types` carries typed objects
  for annotations and `model_copy` mutations (`PlotsimConfig`,
  `NoiseConfig`, `HoldoutConfig`, `EntityFeaturesConfig`,
  `OutputConfig`, `EntityOverrides`, `ManifestSchema`,
  `ValidationReport`). `plotsim.debug` carries cell-lineage tracing
  tools (`trace_metric_cell`, `TraceResult`, `EntityNotFound`,
  `PeriodOutOfRange`, `MetricNotFound`). `plotsim.manifest` carries
  the typed manifest sub-fields for strict-typed consumers
  (`build_manifest`, `write_manifest`, plus the per-section record
  classes). Anything outside the four namespaces is internal
  implementation detail.
- **`PlotsimConfig.from_yaml(path)` classmethod.** Round-trip loader
  for the engine-direct config shape; complements
  `plotsim.create_from_yaml` (builder shape). Used internally by
  `write_config_copy` so the dumped `config.yaml` re-loads to a
  model-dump-equal config.
- **`UserInput.manifest` builder toggle.** New `manifest: {include: …}`
  block on the builder surface. Set `manifest: {include: false}` to
  suppress `manifest.json` for microbenchmarks or sandboxed CI runs
  that don't need the ground-truth payload. Default `true` preserves
  prior behavior.
- **Builder `lag.<metric>:periods:<N>` column type.** Builder-friendly
  spelling for the engine's `lag:<metric>:periods:<N>` source. Mirrors
  the existing `metric.<name>`, `pool.<attr>`, `faker.<kind>`
  precedent. Both forms produce the same engine column; the dotted
  form is the recommended user-facing syntax.
- **`PoolSource` trajectory mode.** New optional `:trajectory` suffix
  on pool sources (`pool:<name>:trajectory` engine grammar,
  `pool.<attr>:trajectory` builder grammar) drives the per-row pool
  draw from the entity's trajectory position instead of a uniform
  random choice. Useful for tier columns that should track lifecycle
  shifts. Default `:uniform` mode is byte-identical to prior
  behavior.
- **Per-metric noise overrides.** New `MetricInput.noise` field on the
  builder (mirrored as `Metric.noise_override` on the engine).
  Accepts the same dict / preset shorthand as the top-level `noise`
  block. Lets one fact ship heavy-tail noise (e.g. student-t on
  transaction amounts) while another ships heteroscedastic gaussian
  on the same run. Manifest's `NoiseConfigInfo` gains a
  `per_metric_overrides` child dict so the per-metric realized noise
  is recoverable.
- **Bridge self-join support + `directed` flag.** Bridges can now
  reference the same dim on both endpoints (manager hierarchies,
  referral graphs). The two FK columns are suffixed `_a` / `_b` so
  the DataFrame stays well-formed; the sampler excludes each entity
  from its own candidate pool. New `BridgeInput.directed: bool = True`
  (and `Bridge.directed` on the engine) controls whether `(A, B)` and
  `(B, A)` collapse to one row. Under `directed: false` the sampler
  dedupes via `tuple(sorted([a, b]))`; the per-entity `cardinality.min`
  floor is best-effort because dedup can drop pairs (the
  `cardinality.max` ceiling is still enforced).
- **`BridgeInfo` manifest record.** New `bridges: list[BridgeInfo]`
  field on `ManifestSchema`, populated from `config.bridges`. Each
  record carries the bridge name, the `directed` flag, the two dim
  names, and the realized on-disk association count.
- **Reference-dim `count` row floor.** `(type=dim, grain=per_reference)`
  tables now accept `count > 1`. Row count resolves to
  `max(count, longest_static, 1)`; multi-value static columns cycle
  via `values[i % len(values)]` to extend cleanly when `count`
  exceeds the longest configured static.
- **Manifest schema 1.10 → 1.11.** Picks up the new per-metric noise
  records, the `BridgeInfo` list, and assorted additive fields.

### Changed

- **Holdout and quality combine cleanly.** Configuring both `holdout`
  and `quality` on the same config no longer raises at load. The
  engine slices the corrupted fact tables by `date_key`, so both
  `<fact>_train.<ext>` and `<fact>_holdout.<ext>` carry their
  proportional share of injected issues. Quality-injection
  `row_indices` in the manifest are keyed against the unsplit
  corrupted table (no schema bump).
- **`plotsim list-templates` returns the six bundled domain
  templates.** `plotsim.list_templates()` and `plotsim.load_template`
  cover `banking`, `health`, `hr`, `marketing`, `retail`, `saas`.
  The previous fourteen-template catalog (`ab_trial`, `bare_minimum`,
  `cdc_demo`, `crm_billing_overlap`, `education`, `geo_retail`,
  `lakehouse`, `latency_skew`, `narrative_reviews`, `orders`) is
  demoted to test fixtures under `tests/configs/` and continues to
  power the feature-coverage test files unchanged.
- **`generation_mode` default flipped from `"serial"` to `"auto"`.**
  Configs that don't pin `generation_mode` resolve to vectorized when
  the largest single-archetype entity group reaches the threshold (50),
  serial below. Same `(config, seed)` produces statistically
  equivalent but **byte-different** output vs. the previous serial
  default — pin `generation_mode: "serial"` explicitly to preserve
  pre-flip bytes. (Carried forward.)
- **Engine submodule docstrings stamped "Internal."** Every module
  outside the four public namespaces carries an `Internal — not part
  of the public API` paragraph at the top of its docstring,
  reinforcing the layering doctrine.

### Fixed

- **`trace_metric_cell` is treatment-aware.** Cell traces for treated
  entities now match the fact table value when per-metric treatment
  shifts the target metric — replay threads the treatment kwargs
  through the prior-entity, target-entity-pre-target, and target-period
  replay passes so the target-period `_compute_effective_position`
  sees the same shift the engine sees.
- **`write_config_copy` round-trips.** The dumped `config.yaml` now
  re-loads via `PlotsimConfig.from_yaml` to a model-dump-equal
  config. Restored as part of the layered-API surface.
- **`trace_metric_cell` resolves per-metric noise.** Noise replay
  honors the per-metric `noise_override` resolution so traces stay
  equality-clean under mixed-family noise configs.

### Removed

- **Engine-direct top-level `plotsim` exports.** `from plotsim import
  PlotsimConfig` (and the prior engine-direct re-exports: `load_config`,
  `dump_config`, `generate_tables_with_state`, `build_manifest`,
  `ValidationReport`, the noise presets, `SurrogateKeyWarning`, etc.)
  raises `ImportError`. Import the types from `plotsim.types`, the
  manifest helpers from `plotsim.manifest`, and the trace tools from
  `plotsim.debug`. The supporting engine submodules are unchanged but
  are documented as internal.
- **`plotsim.inspect` deprecated.** The module is renamed to
  `plotsim.debug`. `plotsim.inspect` ships through 0.7.x as a
  re-exporting shim that emits a `DeprecationWarning` on import. The
  shim is removed in 0.8.0.
- **Absolute-path sandbox.** The `--allow-absolute-output` CLI flag,
  the `allow_absolute_output` parameter on `plotsim.run`, and the
  `base_dir` parameter on `write_tables` are all gone. The library
  and the CLI now accept any caller-supplied output path directly;
  multi-tenant or hosted deployments gate the path choice in the
  surrounding application. Wrapper scripts that pass
  `--allow-absolute-output` or `allow_absolute_output=True` need to
  drop the argument before upgrading.
- **Engine-direct YAML accepted again.** The CLI accepts both
  builder-shape and engine-direct YAML; engine-direct configs route
  through `PlotsimConfig.from_yaml`. The 0.6.x-era rejection was
  reversed in this release.

### Documentation

- **User-facing docs overhauled.** The mkdocs site is restructured
  around user decisions instead of engine modules. The User guide is
  nine decision-oriented pages — getting started, how plotsim works,
  shaping metrics, connecting metrics, designing tables, filling
  columns, adding realism, running experiments, and output and
  scaling — each self-contained with both Python (`create()` kwargs)
  and YAML (`create_from_yaml` shape) code examples in tabbed blocks.
  A new Templates section ships one page per bundled domain template
  (banking, health, HR, marketing, retail, SaaS) describing what each
  template produces, which features it exercises, and three common
  customizations. The Cookbook pages for data engineering and data
  science are rewritten as curated markdown recipes covering pipeline
  fixtures, output formats, quality injection, holdout splits,
  treatment cohorts, and ground-truth recovery against the manifest.
  A new `llms.txt` at the site root carries the public API surface,
  builder YAML schema, CLI subcommands, template summaries,
  column-type validity matrix, manifest sections, and determinism
  contract in one structured plain-text file for LLM ingestion.
- **End-to-end tutorial notebooks.** The docs site gains a Tutorials
  section with three notebooks under `docs/site/tutorials/`.
  `your-first-dataset.ipynb` walks a brand-new user from a
  from-scratch `create(...)` call to seeing a metric column track its
  trajectory position in a single chart, plus three single-cell
  tweaks (correlated metrics, custom archetype, holdout split) that
  link out to the User guide for depth.
  `credit-risk-modeling.ipynb` starts from the banking template,
  narrows the treatment to a single target metric for clean causal
  inference, turns on entity features with leakage protection,
  generates, and points at the manifest's `treatment_cohorts`,
  `regression_pairs_by_archetype`, and `variance_partitions` payloads
  as the downstream oracle. `retail-analytics-warehouse.ipynb` starts
  from the retail template, scales it to roughly five million cells,
  lifts the cell-budget soft cap via `output.cell_budget`, expands
  the quality block to cover all six engine-supported issue types,
  and points at the manifest's `quality_injections`, `scd_events`,
  and `parent_child_relations` payloads as the DQ-framework
  validation oracle. Every notebook calls the single-step
  `plotsim.run(...)` pipeline against the released package and carries
  Binder + Colab launch badges in the first cell.

## [0.6.1] — 2026-05-08

### Added

- **Contributor release automation.** A new `release.yml`
  `workflow_dispatch` runs the full release end-to-end: validates
  source-file versions and the dated `CHANGELOG.md` entry, runs the
  test matrix on Python 3.10–3.13, builds the wheel + sdist, creates
  the annotated tag and GitHub Release, and uploads to PyPI via OIDC
  Trusted Publishing (paused at the `pypi` environment for
  required-reviewer approval). Full process in `RELEASE.md`.
- **Configurable cell-count budget with tiered messaging.** The
  load-time cell-count gate now reads two environment variables:
  `PLOTSIM_CELL_BUDGET=N` raises (or `0` disables) the soft cap that
  defaults to 2,000,000; `PLOTSIM_ALLOW_LARGE_DATASET=1` opts a single
  run into above-soft-budget generation. The `plotsim run`,
  `plotsim validate`, and `plotsim info` commands gain a matching
  `--allow-large-dataset` flag. Output above 500,000 cells now prints
  a stderr advisory recommending `output.format: parquet` and
  `generation_mode: auto`. A new non-configurable hard ceiling at
  50,000,000 cells rejects unreachably-large configs regardless of
  opt-in. The "Limits and performance gates" docs section covers the
  full ladder.
- **Binder and Colab one-click run for tutorial notebooks.** Each of
  the ten tutorial notebooks under `docs/site/tutorial-notebooks/` now
  opens directly in Binder or Colab via badges in the first markdown
  cell. A new `binder/requirements.txt` pre-installs plotsim plus the
  visualization deps the notebooks use (matplotlib, scikit-learn) so
  users can run cells without local setup.

### Changed

- **`generation_mode` default flipped from `"serial"` to `"auto"`.** Configs
  that don't pin `generation_mode` now resolve to vectorized when the
  entity count crosses the auto threshold, serial below. Same `(config,
  seed)` produces statistically equivalent but **byte-different** output
  vs. the previous serial default — the two modes consume RNG in
  different orders. Integration reference fixtures regenerated under the new
  default. Pin `generation_mode: "serial"` explicitly to preserve
  pre-flip bytes.
- **Auto-mode threshold keys on archetype batch size, not total entity
  count.** `_resolve_generation_mode` now selects vectorized when the
  largest single-archetype entity group reaches the threshold (50),
  rather than when total entities reach it. Catches the thin-archetype
  case (e.g. 60 entities × 12 archetypes, avg group size 5) where the
  old heuristic flipped to vectorized and paid setup overhead with no
  per-batch amortization win. Among the bundled templates, retail and
  marketing now resolve to serial under auto (largest groups of 30);
  saas / hr / education stay vectorized.
- **Tutorial notebooks render as static pages on the docs site.** The
  ten notebooks moved from `docs/tutorial-notebooks/` to
  `docs/site/tutorial-notebooks/` and now render via `mkdocs-jupyter`
  with download-source buttons. The `Tutorials` nav was reorganized
  into Getting started / Feature surfaces / Workflows / Use cases.
  The previous standalone `tutorials.md` index page has been removed;
  cross-links from user-guide pages now point at the relevant specific
  notebook.
- **README adds a "See it" output sample plus two diagrams.** A
  trajectory-first plot at the top of "See it"
  (`docs/site/assets/trajectory-first.png`, regenerable from
  `examples/render_trajectory_plot.py`) shows one customer's
  trajectory and the four metrics derived from it, with positive-
  polarity metrics rising and negative-polarity metrics falling as
  the trajectory rises. A Mermaid pipeline diagram at the top of
  "How it works" maps config → validation → trajectory engine →
  per-metric derivation → schema assembly → output. The README
  also gains the side-by-side Faker-style vs. trajectory-correlated
  comparison tables and the full output-folder file inventory so
  readers can see what `plotsim run` produces without leaving the
  README.

### Security

- **`schema` and `template` CLI subcommands sandbox `--output` to the
  cwd by default.** Absolute paths and `..` traversal are rejected
  unless `--allow-absolute-output` is passed explicitly, matching the
  behavior `run` already had. Closes a CWE-22 path-traversal exposure
  on those subcommands surfaced by the post-0.6.0 free-text field
  audit.

## [0.6.0] — 2026-05-04

A reworked public API around a new builder, plus correctness and quality
improvements throughout.

### Added

- **Builder API.** `plotsim.create()` and `plotsim.create_from_yaml()`
  are the new way to author a config. Pass a high-level shape (about,
  unit, time window, metrics, segments, plus optional connections,
  lifecycle, dimensions, facts, events) and get back a fully validated
  config.
- **Template discovery.** `plotsim.list_templates()` returns the names
  of bundled templates; `plotsim.load_template(name)` loads one and
  returns a config you can edit before generating.
- **Two new bundled templates** — `retail` and `marketing`, alongside
  `bare_minimum`, `saas`, `hr`, and `education`.
- **`plotsim.inspect`.** Read each entity's archetype assignment and
  trajectory position from a generated dataset, without re-deriving
  them from the tables.
- **Cross-dimension attribute pools.** `pool:<dim_table>.<column>`
  draws an entity attribute from another dimension table.
- **Per-archetype `value_range` overrides.** Re-scale a metric's
  bounded distribution within a single archetype.
- **Automatic correlation-matrix repair.** Non-positive-definite
  correlation matrices are projected to the nearest valid matrix at
  load instead of being rejected. The original matrix and the
  adjustment are recorded in the manifest for audit.
- **Global seasonality.** A `seasonality` block lets one periodic
  signal modulate every metric (holiday lift, fiscal cycles) without
  declaring oscillation per-metric.
- **Correlation pre-compensation.** When a configured correlation
  conflicts with the trajectory shape an archetype already imposes,
  the engine compensates before sampling. Negative correlations on
  growth-and-decline mixes now recover their target sign instead of
  clamping toward zero.
- **20–35 % faster generation** on the bundled templates.
- **Streaming Parquet writer.** `output.format: parquet` with
  `streaming: true` writes one row group at a time, keeping memory
  bounded on large outputs. Requires `pip install plotsim[parquet]`.
- **Tutorial notebooks.** Eight walkthroughs at
  `docs/tutorial-notebooks/` — one per feature surface.
- **Builder documentation** at
  `docs/builder-{quickstart,reference,errors}.md` covering the full
  vocabulary and a catalog of validation errors.
- **Documentation site** at
  [mohossam01.github.io/plotsim](https://mohossam01.github.io/plotsim/).

### Changed

- **The builder is the documented entry point.** README and
  getting-started docs lead with `create()` / `create_from_yaml()`.
- **Bundled templates now ship inside the installed wheel.**
  `pip install plotsim` followed by `plotsim list-templates` returns
  the full list. Earlier wheels were silently missing templates.
- **`StageSequence.enforce_order` now defaults to `False`.** Stages
  are free-mode by default; set `enforce_order: true` to keep the
  strict-monotonic stage walk.
- **Configured correlations now match observed values within ±0.10**
  for most distribution pairings, ±0.15 for `lognorm × lognorm` at
  high magnitudes. Output values shift for any config that declares
  correlations; same `(config, seed)` is byte-identical within this
  release.
- **Causal lags compose across chains.** A chain like
  `A → B (lag 2) → C (lag 3)` produces a `C` series that reads
  `A`'s trajectory from 5 periods ago.
- **GitHub repository moved to `mohossam01/plotsim`.** Project URLs,
  issue tracker, and docs site updated.

### Fixed

- **`write_tables()` no longer mutates the caller's DataFrame.** Your
  in-memory tables are untouched after writing to disk; column
  references survive the call.
- **In-memory tables and on-disk CSVs now report the same dtype** for
  `dtype: int` and `dtype: boolean` columns. Previously the in-memory
  tables saw float values where the on-disk file had been corrected.
- **`validation_report.txt` is byte-identical across runs** with the
  same config and seed. The wall-clock stamp that previously broke
  byte equality was removed from the library default; the CLI still
  emits one for operators.
- **Threshold events on a sub-entity dimension now distribute their
  FKs across candidate sub-entities** instead of always picking the
  first one.
- **Bridge tables are auto-resolved.** When a config references a
  bridge into a `dim_{unit}` or `dim_date` table that wasn't declared
  explicitly, the builder adds it automatically.
- **Duplicate `correlations` entries raise** with a clear error
  instead of silently keeping whichever entry happened to land last.
  The pair is treated as unordered, so `(a, b)` and `(b, a)` collide.
- **`StageSequence.threshold_exit` is wired in.** When
  `threshold_exit ≤ threshold_enter`, the value acts as a hysteresis
  lower bound for demoting back to the previous stage. Previously
  the field was accepted but had no effect.
- **Malformed dates in `static:` sources reject at config load** with
  a clear error, instead of silently leaving a string in a date-typed
  column.
- **`Entity.overrides` only accepts known keys.** A typo of
  `inflection_month`, for example, now raises at load instead of
  loading silently and being ignored.
- **`dtype: boolean` paired with a `metric:` or `lag:` source rejects
  at load.** The resulting column was effectively always-True for
  any distribution producing positive values. Use `threshold:` if a
  boolean indicator was intended.
- **`causal_lag.lag_periods` cap is now granularity-aware** — 120
  for monthly, 520 for weekly, 3650 for daily (each ≈ 10 years).
  Daily configs that wanted a multi-month lag previously hit the
  monthly-scaled cap.
- **Bridge cardinality validator no longer warns spuriously** on
  bridges into per-entity dimensions when entities have `size > 1`.

### Removed

- **`ecommerce` and `healthcare` templates** are gone. Use `retail`
  in place of `ecommerce`; a healthcare template is planned for a
  future release.

### Migration

- **Configs with `stages` that relied on the old strict-monotonic
  default** must add `enforce_order: true` explicitly.
- **`dtype: boolean` on a `metric:` or `lag:` column** now rejects.
  Switch to `dtype: float` (continuous) or `dtype: int` (count), or
  use `threshold:` if a boolean indicator was intended.
- **Unknown keys in `Entity.overrides`** now raise at load. Remove
  any typos or non-supported keys; only `inflection_month` is
  accepted.

## [0.4.0] — 2026-04-23

- Configured correlations and causal lags now match observed values
  in generated output.
- New per-lag `CausalLag.blend_weight` controls how a lag blends the
  current trajectory with the driver's past (default `1.0` = pure
  shift).
- 35–46× faster stage assignment; faster fact generation overall.
- Configs above new resource caps (entities, metrics, time-window
  span, total cells) now reject at load with a clear error.
- CLI default writes to the current working directory; absolute
  output paths require `--allow-absolute-output`.

## [0.3.0] — 2026-04-22

- Parameterized Faker grammar — e.g.,
  `generated:faker.date_between:start:2022-01-01:end:2024-12-31`.
- `PlotsimConfig.locale` for non-English Faker output.
- Cross-dimension FKs draw per-entity from a parent dim with explicit
  uniform / weighted / fixed distributions instead of always
  collapsing to row 0.
- `StageSequence.downgrade_delay` relaxes strict-monotonic stage
  progression after N consecutive lower-stage periods.
- `write_tables(base_dir=...)` rejects absolute paths and `..`
  traversal.

## [0.2.0] — 2026-04-22

- `archetypes[].metric_overrides` now actually affects sampling
  (the field was previously accepted but silently ignored).
- `py.typed` marker — mypy / pyright now recognize plotsim as typed.
- Several dead schema fields removed; configs setting them now
  reject at load.

## [0.1.0] — 2026-04

Initial public release on PyPI.

- Trajectory-first multi-table generator driven by behavioral
  archetypes.
- Five bundled templates (saas, hr, ecommerce, education,
  healthcare).
- Six distributions (`lognorm`, `gamma`, `poisson`, `beta`,
  `normal`, `weibull`) and eight curve shapes.
- CLI: `run`, `validate`, `info`, `list-templates`, `template`.
