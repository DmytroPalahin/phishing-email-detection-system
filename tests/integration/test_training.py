from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from phishguard.domain import Email, Verdict
from phishguard.models import (
    ArtifactIntegrityError,
    PhishingDetector,
    PrefitSoftVoting,
    build_model,
)
from phishguard.models.explain import pretty_name
from phishguard.models.specs import ModelSpecs
from phishguard.training import TrainConfig, TrainingResult
from phishguard.training.tracking import log_to_mlflow

PHISH = Email(
    subject="Urgent: verify your PayPal account",
    body="Your account will be suspended within 24 hours. Log in at http://198.51.100.7/login",
    sender="PayPal <security@gmail.com>",
)
LEGIT = Email(
    subject="Meeting notes - search",
    body="Hi Emma, thanks for joining the search sync. Action items: finalize the roadmap.",
    sender="Bob <bob@acme.com>",
)


def test_training_outputs(training_run: tuple[TrainingResult, TrainConfig]) -> None:
    result, config = training_run
    names = {c.name for c in result.leaderboard}
    assert names == {"logreg", "lightgbm", "naive_bayes", "ensemble"}
    assert result.champion == result.leaderboard[0].name
    assert (config.reports_dir / "leaderboard.md").read_text().startswith("# Leaderboard")
    metrics = json.loads((config.reports_dir / "metrics.json").read_text())
    assert metrics["champion"] == result.champion
    scores = pd.read_parquet(config.reports_dir / "test_scores.parquet")
    assert {"score_logreg", "score_ensemble", "label", "source"} <= set(scores.columns)
    assert result.cross_corpus is not None and "synthetic_mixed" in result.cross_corpus["folds"]
    legit_fold = result.cross_corpus["folds"]["synthetic_legit"]
    assert legit_fold["positives"] == 0 and legit_fold["roc_auc"] is None
    assert legit_fold["at_phishing"]["fpr"] is not None
    assert result.campaigns and result.latency_ms["p50"] > 0


def test_cross_corpus_skips_single_class_training_sets(tmp_path: Path) -> None:
    from phishguard.datasets import generate_synthetic_corpus
    from phishguard.features import EmailPreprocessor
    from phishguard.training.trainer import run_cross_corpus
    from tests.helpers import small_config

    df = generate_synthetic_corpus(60).assign(html="")
    folds = run_cross_corpus(small_config(tmp_path), df, EmailPreprocessor().transform(df))["folds"]
    assert set(folds) == {"synthetic_legit", "synthetic_phish"}
    assert all("skipped" in fold for fold in folds.values())


def test_detector_predicts_and_explains(detector: PhishingDetector) -> None:
    phish, legit = detector.predict(PHISH), detector.predict(LEGIT)
    assert phish.score > legit.score
    assert phish.verdict is Verdict.PHISHING
    assert legit.verdict is Verdict.LEGITIMATE
    assert phish.contributions and all(":" in c.feature for c in phish.contributions)
    assert {i.code for i in phish.indicators} >= {"IP_ADDRESS_URL", "URGENT_LANGUAGE"}
    batch = detector.predict_many([PHISH, LEGIT])
    assert [p.verdict for p in batch] == [phish.verdict, legit.verdict]
    assert batch[0].contributions == []


def test_rules_escalate_but_never_downgrade(detector: PhishingDetector) -> None:
    email = LEGIT.model_copy(
        update={"auth_results": "spf=fail dmarc=fail", "body": LEGIT.body + " http://203.0.113.5/x"}
    )
    p = detector.predict(email)
    assert p.model_verdict is Verdict.LEGITIMATE
    assert p.verdict is Verdict.SUSPICIOUS


def test_card_contents(detector: PhishingDetector) -> None:
    card = detector.card
    assert card.artifact_sha256 and len(card.artifact_sha256) == 64
    assert card.thresholds.suspicious <= card.thresholds.phishing
    assert card.dataset["rows"] == 400 and card.environment["scikit-learn"]
    assert card.metrics["roc_auc"] is not None


def test_integrity_check(training_run: tuple[TrainingResult, TrainConfig], tmp_path: Path) -> None:
    result, _ = training_run
    copy = tmp_path / "art"
    shutil.copytree(result.artifact_dir, copy)
    with pytest.raises(ArtifactIntegrityError):
        PhishingDetector.load(copy, expected_sha256="0" * 64)
    assert PhishingDetector.load(copy, expected_sha256="0" * 64, verify=False)
    # Tampered bytes are rejected *before* unpickling (never load them: pickle executes code).
    (copy / "model.joblib").write_bytes((copy / "model.joblib").read_bytes() + b"x")
    with pytest.raises(ArtifactIntegrityError):
        PhishingDetector.load(copy)
    with pytest.raises(FileNotFoundError, match="phishguard train"):
        PhishingDetector.load(tmp_path / "nothing")


@pytest.mark.parametrize("name", ["logreg", "lightgbm", "naive_bayes"])
def test_each_family_explains(
    detector: PhishingDetector, synthetic_df: pd.DataFrame, name: str
) -> None:
    from phishguard.features import EmailPreprocessor
    from phishguard.models.explain import explain_prepared

    specs = ModelSpecs.model_validate(
        {
            "logreg": {"min_df": 1},
            "lightgbm": {"n_estimators": 10, "min_df": 1, "min_child_samples": 5},
            "naive_bayes": {"min_df": 1},
        }
    )
    prepared = EmailPreprocessor().transform(synthetic_df.assign(html=""))
    model = build_model(name, specs).fit(prepared, synthetic_df["label"])
    contributions = explain_prepared(model, prepared.head(1), top_k=5)
    assert 0 < len(contributions) <= 5
    ens = PrefitSoftVoting({name: model}, {name: 1.0}).fit(None, None)
    assert explain_prepared(ens, prepared.head(1), top_k=3)
    assert ens.predict(prepared.head(4)).shape == (4,)
    assert detector  # keep fixture ordering stable


def test_unknown_model_and_pretty_names() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("svm", ModelSpecs())
    assert pretty_name("word__verify account") == "word: verify account"
    assert pretty_name("char__ pay") == "chars: ' pay'"
    assert pretty_name("meta__url_ip_count") == "signal: url_ip_count"


def test_mlflow_tracking_with_fake_module(
    training_run: tuple[TrainingResult, TrainConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, list[object]] = {"params": [], "metrics": [], "artifacts": []}

    class Run:
        info = types.SimpleNamespace(run_id="run-123")

        def __enter__(self) -> Run:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    fake = types.SimpleNamespace(
        set_tracking_uri=lambda uri: calls.setdefault("uri", [uri]),
        set_experiment=lambda name: None,
        start_run=lambda run_name: Run(),
        log_params=lambda p: calls["params"].append(p),
        log_metrics=lambda m: calls["metrics"].append(m),
        log_artifacts=lambda path, artifact_path: calls["artifacts"].append(artifact_path),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    result, config = training_run
    config = config.model_copy(
        update={"tracking": config.tracking.model_copy(update={"tracking_uri": "file:///tmp/x"})}
    )
    assert log_to_mlflow(config, result) == "run-123"
    assert calls["params"][0]["champion"] == result.champion
    assert any("logreg.test.roc_auc" in m for m in calls["metrics"])
    assert calls["artifacts"] == ["reports", "model"]
