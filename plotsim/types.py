"""plotsim.types — curated public re-export of typed engine objects.

The 0.7.0 contract splits the package surface into four supported namespaces:

* ``plotsim`` — workflow entry points: ``create``, ``create_from_yaml``,
  ``run``, ``list_templates``, ``load_template``, ``generate_tables``,
  ``validate``, ``write_tables``, plus the small writer + version surface.
* ``plotsim.types`` — typed objects callers may need at hand: the root
  ``PlotsimConfig``, the noise presets, the source / column / table /
  archetype / metric models, and the supporting enums.
* ``plotsim.debug`` — lineage tracing helpers.
* ``plotsim.manifest`` — manifest sub-types.

Everything else (``plotsim.tables``, ``plotsim.metrics``, ``plotsim.cli``,
``plotsim.builder.*``, etc.) is internal and may change between releases.

This module is a thin re-export shim; the implementations live on
``plotsim.config``. Importing through ``plotsim.types`` keeps the public
type contract decoupled from internal engine modules.
"""

from __future__ import annotations

from plotsim.config import (
    DIRTY,
    NOISE_PRESETS,
    PERFECTLY_CLEAN,
    REALISTIC,
    SLIGHTLY_MESSY,
    Archetype,
    BridgeCardinality,
    BridgeMetric,
    BridgeTableConfig,
    CausalLag,
    Column,
    CorrelationPair,
    CorrelationPhase,
    CurveSegment,
    DerivedSource,
    Distribution,
    Domain,
    Dtype,
    Entity,
    EntityFeaturesConfig,
    EntityOverrides,
    FKDistribution,
    FKSource,
    FakerSource,
    GeneratedSource,
    Grain,
    HoldoutConfig,
    LagSource,
    ManifestConfig,
    Metric,
    MetricOverride,
    MetricSource,
    MultiSourceConfig,
    NarrativeConfig,
    NarrativeSource,
    NestedSource,
    NoiseConfig,
    OutputConfig,
    PKSource,
    PlotsimConfig,
    Polarity,
    PoolSource,
    ProportionalSource,
    QualityConfig,
    QualityIssue,
    RangeSource,
    SCDType2Config,
    SCDType2Source,
    SeasonalEffect,
    SourceDeclaration,
    StageDefinition,
    StageSequence,
    StaticSource,
    SurrogateKeyWarning,
    Table,
    TextBucketSource,
    ThresholdSource,
    TimeWindow,
    ValueRange,
    dump_config,
    load_config,
    parse_source,
)


__all__ = [
    # Root config
    "PlotsimConfig",
    "load_config",
    "dump_config",
    # Domain / window / metrics
    "Domain",
    "TimeWindow",
    "Metric",
    "MetricOverride",
    "ValueRange",
    "CausalLag",
    "Distribution",
    "Polarity",
    # Archetypes / curves / entities
    "Archetype",
    "CurveSegment",
    "Entity",
    "EntityOverrides",
    # Tables / columns
    "Table",
    "Column",
    "Grain",
    "Dtype",
    "FKDistribution",
    # Column sources
    "PKSource",
    "FKSource",
    "MetricSource",
    "GeneratedSource",
    "FakerSource",
    "StaticSource",
    "DerivedSource",
    "ThresholdSource",
    "ProportionalSource",
    "LagSource",
    "SCDType2Source",
    "SCDType2Config",
    "TextBucketSource",
    "PoolSource",
    "RangeSource",
    "NarrativeSource",
    "NarrativeConfig",
    "NestedSource",
    "parse_source",
    # Bridges
    "BridgeTableConfig",
    "BridgeCardinality",
    "BridgeMetric",
    # Correlations
    "CorrelationPair",
    "CorrelationPhase",
    # Stages / lifecycle
    "StageDefinition",
    "StageSequence",
    # Seasonality
    "SeasonalEffect",
    # Noise
    "NoiseConfig",
    "NOISE_PRESETS",
    "PERFECTLY_CLEAN",
    "SLIGHTLY_MESSY",
    "REALISTIC",
    "DIRTY",
    # Quality
    "QualityConfig",
    "QualityIssue",
    # Holdout / features
    "HoldoutConfig",
    "EntityFeaturesConfig",
    # Output / manifest
    "OutputConfig",
    "ManifestConfig",
    # Multi-source
    "MultiSourceConfig",
    "SourceDeclaration",
    # Warnings
    "SurrogateKeyWarning",
]
