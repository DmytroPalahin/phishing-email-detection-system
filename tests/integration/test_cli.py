from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from phishguard.cli import app
from phishguard.training import TrainConfig, TrainingResult
from tests.helpers import SAMPLES

runner = CliRunner()


@pytest.fixture
def artifacts(training_run: tuple[TrainingResult, TrainConfig]) -> tuple[str, str, Path]:
    result, config = training_run
    assert result.index_dir
    return result.artifact_dir, result.index_dir, config.reports_dir


def test_version() -> None:
    r = runner.invoke(app, ["version"])
    assert r.exit_code == 0 and "phishguard" in r.stdout


def test_predict_eml_and_json(artifacts: tuple[str, str, Path]) -> None:
    model, index, _ = artifacts
    r = runner.invoke(
        app, ["predict", str(SAMPLES / "phishing_paypal.eml"), "--model", model, "--index", index]
    )
    assert r.exit_code == 0, r.stdout
    assert "PhishGuard verdict" in r.stdout and "LINK_TEXT_MISMATCH" in r.stdout
    r = runner.invoke(
        app,
        ["predict", "--text", "Team lunch Friday", "--model", model, "--index", index, "--json"],
    )
    assert r.exit_code == 0
    assert json.loads(r.stdout)["verdict"] in {"legitimate", "suspicious", "phishing"}


def test_predict_requires_input(artifacts: tuple[str, str, Path]) -> None:
    model, index, _ = artifacts
    assert runner.invoke(app, ["predict", "--model", model, "--index", index]).exit_code != 0


def test_predict_missing_model(tmp_path: Path) -> None:
    r = runner.invoke(app, ["predict", "--text", "hi", "--model", str(tmp_path)])
    assert r.exit_code == 1 and "phishguard demo" in r.stdout


def test_search_and_campaigns(artifacts: tuple[str, str, Path]) -> None:
    model, index, reports = artifacts
    r = runner.invoke(
        app,
        ["search", "verify your account password", "-k", "2", "--model", model, "--index", index],
    )
    assert r.exit_code == 0 and "similarity" in r.stdout
    r = runner.invoke(app, ["campaigns", "--report", str(reports / "metrics.json")])
    assert r.exit_code == 0 and "campaigns" in r.stdout


def test_data_commands(tmp_path: Path) -> None:
    out = tmp_path / "s.parquet"
    assert (
        runner.invoke(app, ["data", "synthetic", "--output", str(out), "--n", "20"]).exit_code == 0
    )
    assert out.exists()
    r = runner.invoke(
        app, ["data", "build", "--raw-dir", str(tmp_path), "--output", str(tmp_path / "x.parquet")]
    )
    assert r.exit_code != 0 and isinstance(r.exception, FileNotFoundError)


@pytest.mark.slow
def test_demo_and_train_commands(tmp_path: Path) -> None:
    r = runner.invoke(app, ["demo", "--output-dir", str(tmp_path / "demo")])
    assert r.exit_code == 0, r.stdout
    assert "PhishGuard verdict" in r.stdout

    data = tmp_path / "s.parquet"
    runner.invoke(app, ["data", "synthetic", "--output", str(data), "--n", "200"])
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"reports_dir: {tmp_path / 'reports'}\nn_jobs: 1\ncandidates: [naive_bayes]\n"
        "models: {naive_bayes: {min_df: 1}}\ncross_corpus: {enabled: false}\nsemantic: {enabled: false}\n"
    )
    r = runner.invoke(
        app, ["train", "-c", str(cfg), "--dataset", str(data), "--output-dir", str(tmp_path / "m")]
    )
    assert r.exit_code == 0, r.stdout
    assert (tmp_path / "m" / "champion" / "model.joblib").exists()
