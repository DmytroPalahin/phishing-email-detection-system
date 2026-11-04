"""Optional MLflow experiment tracking (``uv sync --extra tracking``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from phishguard.errors import OptionalDependencyError

if TYPE_CHECKING:
    from phishguard.training.config import TrainConfig
    from phishguard.training.trainer import TrainingResult


def _flatten(prefix: str, data: dict[str, Any], out: dict[str, float]) -> dict[str, float]:
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            _flatten(name, value, out)
        elif isinstance(value, int | float) and not isinstance(value, bool):
            out[name.replace("@", "at_")] = float(value)
    return out


def log_to_mlflow(config: TrainConfig, result: TrainingResult) -> str:
    """Log params, per-candidate metrics and artifacts; return the run id."""
    try:
        import mlflow  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise OptionalDependencyError("mlflow", "tracking") from exc

    if config.tracking.tracking_uri:
        mlflow.set_tracking_uri(config.tracking.tracking_uri)
    mlflow.set_experiment(config.tracking.experiment)
    with mlflow.start_run(run_name=f"phishguard-{result.champion}") as run:
        mlflow.log_params(
            {
                "seed": config.seed,
                "candidates": ",".join(config.candidates),
                "selection_metric": config.selection_metric,
                "phishing_max_fpr": config.thresholds.phishing_max_fpr,
                "suspicious_max_fpr": config.thresholds.suspicious_max_fpr,
                "champion": result.champion,
            }
        )
        for cand in result.leaderboard:
            mlflow.log_metrics(_flatten(f"{cand.name}.test", cand.test, {}))
        mlflow.log_artifacts(str(config.reports_dir), artifact_path="reports")
        mlflow.log_artifacts(result.artifact_dir, artifact_path="model")
        return str(run.info.run_id)
