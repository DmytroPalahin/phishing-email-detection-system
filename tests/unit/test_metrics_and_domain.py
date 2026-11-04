from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from phishguard.domain import Email, Thresholds, Verdict
from phishguard.training.config import SplitConfig, ThresholdConfig, TrainConfig
from phishguard.training.metrics import (
    evaluate_scores,
    expected_calibration_error,
    operating_point,
    select_thresholds,
    selection_value,
    threshold_at_fpr,
)
from phishguard.training.splits import leave_one_source_out, stratified_split


class TestThresholds:
    @settings(max_examples=60, deadline=None)
    @given(
        st.lists(st.floats(0, 1), min_size=5, max_size=300),
        st.lists(st.floats(0, 1), min_size=1, max_size=300),
        st.floats(0.0, 0.5),
    )
    def test_fpr_budget_is_respected(
        self, neg: list[float], pos: list[float], budget: float
    ) -> None:
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        s = np.r_[neg, pos]
        t = threshold_at_fpr(y, s, budget)
        fpr = float((np.asarray(neg) > t).mean())
        assert fpr <= budget + 1e-12

    def test_no_negatives(self) -> None:
        assert threshold_at_fpr(np.ones(3), np.array([0.1, 0.2, 0.3]), 0.01) == 0.5

    def test_select_thresholds_is_ordered(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 1_000)
        s = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 1_000), 0, 1)
        th = select_thresholds(y, s, 0.005, 0.05)
        assert th.suspicious <= th.phishing

    def test_threshold_config_validation(self) -> None:
        with pytest.raises(ValidationError):
            ThresholdConfig(phishing_max_fpr=0.1, suspicious_max_fpr=0.01)


class TestMetrics:
    def test_operating_point(self) -> None:
        op = operating_point(np.array([0, 0, 1, 1]), np.array([0.1, 0.9, 0.8, 0.2]), 0.5)
        assert (op["tp"], op["fp"], op["tn"], op["fn"]) == (1, 1, 1, 1)
        assert op["precision"] == op["recall"] == op["fpr"] == 0.5

    def test_single_class_metrics_are_none(self) -> None:
        m = evaluate_scores(
            np.ones(4), np.array([0.9, 0.8, 0.2, 0.7]), Thresholds(suspicious=0.5, phishing=0.75)
        )
        assert m["roc_auc"] is None
        assert m["at_phishing"]["recall"] == 0.5
        assert m["at_phishing"]["fpr"] is None

    def test_ece_perfect_and_bad(self) -> None:
        y = np.array([0, 0, 1, 1])
        assert expected_calibration_error(y, y.astype(float)) == 0.0
        assert expected_calibration_error(y, 1 - y.astype(float)) == pytest.approx(1.0)

    def test_selection_value(self) -> None:
        m = {"at_phishing": {"recall": 0.9}, "roc_auc": 0.99, "average_precision": None}
        assert selection_value(m, "recall_at_phishing") == 0.9
        assert selection_value(m, "roc_auc") == 0.99
        assert selection_value(m, "average_precision") == float("-inf")


class TestSplits:
    def test_stratified_split_sizes_and_disjoint(self, synthetic_df: pd.DataFrame) -> None:
        tr, va, te = stratified_split(
            synthetic_df, SplitConfig(test_size=0.2, val_size=0.1), seed=0
        )
        assert len(tr) + len(va) + len(te) == len(synthetic_df)
        assert not (set(tr.index) & set(te.index)) and not (set(va.index) & set(te.index))
        assert set(te["source"]) == set(synthetic_df["source"])

    def test_leave_one_source_out(self, synthetic_df: pd.DataFrame) -> None:
        folds = list(leave_one_source_out(synthetic_df))
        assert [f[0] for f in folds] == sorted(synthetic_df["source"].unique())
        for source, train_idx, test_idx in folds:
            assert (synthetic_df.loc[test_idx, "source"] == source).all()
            assert not (synthetic_df.loc[train_idx, "source"] == source).any()


class TestDomain:
    def test_email_header_views(self) -> None:
        e = Email(
            sender='"Bob B." <Bob@Example.COM>',
            reply_to="x@other.org",
            recipients=["A <a@a.com>, b@b.com"],
        )
        assert e.sender_address == "bob@example.com"
        assert e.sender_domain == "example.com"
        assert e.sender_display_name == "Bob B."
        assert e.reply_to_domain == "other.org"
        assert e.recipient_addresses == ["a@a.com", "b@b.com"]
        assert Email().sender_domain is None

    def test_verdict_ordering(self) -> None:
        assert (
            Verdict.most_severe(Verdict.LEGITIMATE, Verdict.PHISHING, Verdict.SUSPICIOUS)
            is Verdict.PHISHING
        )
        th = Thresholds(suspicious=0.3, phishing=0.8)
        assert [th.verdict(s) for s in (0.1, 0.5, 0.9)] == [
            Verdict.LEGITIMATE,
            Verdict.SUSPICIOUS,
            Verdict.PHISHING,
        ]
        assert th.verdict(0.8) is Verdict.SUSPICIOUS  # strictly above flags

    def test_train_config_from_yaml(self, tmp_path) -> None:
        path = tmp_path / "c.yaml"
        path.write_text("seed: 7\ncandidates: [logreg]\nmodels:\n  logreg: {C: 2.0}\n")
        cfg = TrainConfig.from_yaml(path)
        assert cfg.seed == 7 and cfg.models.logreg.C == 2.0 and cfg.candidates == ["logreg"]
