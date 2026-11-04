# ADR-0006: Plain Python training pipeline instead of Kedro (for now)

**Status:** Accepted · **Date:** 2026-11-04

## Context
The v0 roadmap listed Kedro. Kedro brings a data catalog, a node/pipeline DAG and
Kedro-Viz. The current training job is one linear sequence (load → split → prepare → fit ×4
→ evaluate → save), with one dataset and one config file.

## Decision
Keep a typed, plain-Python trainer (`training/trainer.py`) driven by a validated YAML
config (`TrainConfig`). Steps are pure functions with explicit inputs and outputs, so they
map one-to-one onto Kedro nodes if needed. Experiment tracking is available through MLflow.

## Consequences
* ✅ Fewer concepts and files for contributors; the whole run is debuggable with a breakpoint.
* Revisit when there are several datasets with independent refresh cycles, feature stores,
  or scheduled retraining that needs DAG-level caching and lineage.
