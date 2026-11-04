"""Generate the figures of the technical report (and README) from training reports.

Usage:
    uv run --group report python scripts/make_figures.py [--reports DIR] [--out DIR]

Inputs: ``reports/metrics.json``, ``reports/test_scores.parquet``,
``data/processed/emails.report.json``. Outputs: one PDF per figure (LaTeX) plus PNG
copies in ``docs/assets`` for the README.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

# Reference palette (light mode, fixed categorical order). See the dataviz guidance.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MODEL_ORDER = ["ensemble", "logreg", "lightgbm", "naive_bayes"]
MODEL_LABEL = {
    "ensemble": "Ensemble",
    "logreg": "Logistic regression",
    "lightgbm": "LightGBM",
    "naive_bayes": "Complement NB",
}
CLASS_COLOR = {"legitimate": SERIES[0], "malicious": SERIES[1]}

mpl.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
    }
)


def save(fig: plt.Figure, out: Path, name: str, assets: Path) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(assets / f"{name}.png", dpi=180)
    plt.close(fig)
    print(f"  ✓ {name}")


def fig_dataset(dataset_report: dict, out: Path, assets: Path) -> None:
    sources = dataset_report["sources"]
    names = list(sources)[::-1]
    legit = np.array([sources[n]["legitimate"] for n in names])
    mal = np.array([sources[n]["malicious"] for n in names])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.barh(
        names,
        legit,
        color=CLASS_COLOR["legitimate"],
        height=0.6,
        label="legitimate",
        edgecolor=SURFACE,
        linewidth=2,
    )
    ax.barh(
        names,
        mal,
        left=legit,
        color=CLASS_COLOR["malicious"],
        height=0.6,
        label="malicious",
        edgecolor=SURFACE,
        linewidth=2,
    )
    for i, (lg, ml) in enumerate(zip(legit, mal, strict=True)):
        ax.text(lg + ml + 400, i, f"{lg + ml:,}", va="center", fontsize=8, color=INK_2)
    ax.set_xlabel("emails after deduplication")
    ax.set_xlim(0, max(legit + mal) * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_title("Dataset composition by corpus", loc="left")
    ax.legend(loc="lower right", ncols=2)
    save(fig, out, "fig_dataset", assets)


def fig_roc_pr(scores: pd.DataFrame, metrics: dict, out: Path, assets: Path) -> None:
    y = scores["label"].to_numpy()
    champion = metrics["champion"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for color, name in zip(SERIES, MODEL_ORDER, strict=True):
        col = f"score_{name}"
        if col not in scores:
            continue
        s = scores[col].to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        lw = 2.4 if name == champion else 1.6
        label = MODEL_LABEL[name] + (" (champion)" if name == champion else "")
        ax1.plot(np.maximum(fpr, 1e-4), tpr, color=color, lw=lw, label=label)
        ax2.plot(rec, prec, color=color, lw=lw, label=label)
    for budget, text in ((0.005, "0.5 % FPR\nquarantine"), (0.03, "3 % FPR\nwarn")):
        ax1.axvline(budget, color=INK_2, lw=0.8, ls="--")
        ax1.text(budget * 1.1, 0.62, text, fontsize=7, color=INK_2)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-4, 1)
    ax1.set_ylim(0.6, 1.005)
    ax1.set_xlabel("false-positive rate (log scale)")
    ax1.set_ylabel("true-positive rate (recall)")
    ax1.set_title("ROC, focused on the low-FPR region", loc="left")
    ax1.legend(loc="center right")  # empty region: every curve is near 1.0 there
    ax2.set_xlim(0.6, 1.0)
    ax2.set_ylim(0.9, 1.002)
    ax2.set_xlabel("recall")
    ax2.set_ylabel("precision")
    ax2.set_title("Precision-recall (zoomed)", loc="left")
    save(fig, out, "fig_roc_pr", assets)


def fig_scores(scores: pd.DataFrame, metrics: dict, out: Path, assets: Path) -> None:
    champion = metrics["champion"]
    th = next(c for c in metrics["leaderboard"] if c["name"] == champion)["thresholds"]
    s, y = scores[f"score_{champion}"].to_numpy(), scores["label"].to_numpy()
    bins = np.linspace(0, 1, 51)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hist(
        s[y == 0],
        bins=bins,
        color=CLASS_COLOR["legitimate"],
        alpha=0.85,
        label="legitimate",
        edgecolor=SURFACE,
        linewidth=1,
    )
    ax.hist(
        s[y == 1],
        bins=bins,
        color=CLASS_COLOR["malicious"],
        alpha=0.85,
        label="malicious",
        edgecolor=SURFACE,
        linewidth=1,
    )
    ax.set_yscale("log")
    for key, label in (("suspicious", "suspicious >"), ("phishing", "phishing >")):
        ax.axvline(th[key], color=INK, lw=1, ls="--")
        ax.text(
            th[key] + 0.01, ax.get_ylim()[1] * 0.4, f"{label} {th[key]:.2f}", fontsize=7, color=INK
        )
    ax.set_xlabel(f"phishing score ({MODEL_LABEL[champion]})")
    ax.set_ylabel("emails (log scale)")
    ax.set_title("Test-set score distribution and operating thresholds", loc="left")
    ax.legend(loc="upper center")
    save(fig, out, "fig_scores", assets)


def fig_calibration(scores: pd.DataFrame, out: Path, assets: Path) -> None:
    y = scores["label"].to_numpy()
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=0.8, ls="--", label="perfect calibration")
    for color, name in zip(SERIES, MODEL_ORDER, strict=True):
        col = f"score_{name}"
        if col not in scores:
            continue
        frac, mean = calibration_curve(y, scores[col], n_bins=12, strategy="quantile")
        ax.plot(mean, frac, color=color, marker="o", ms=4, lw=1.6, label=MODEL_LABEL[name])
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed share of malicious")
    ax.set_title("Reliability diagram (test)", loc="left")
    ax.legend(loc="upper left")
    save(fig, out, "fig_calibration", assets)


def fig_cross_corpus(metrics: dict, out: Path, assets: Path) -> None:
    folds = {
        k: v
        for k, v in (metrics.get("cross_corpus") or {}).get("folds", {}).items()
        if "skipped" not in v
    }
    if not folds:
        return
    model = metrics["cross_corpus"]["model"]
    in_dist = next(c for c in metrics["leaderboard"] if c["name"] == model)["test_by_source"]
    names = list(folds)
    x = np.arange(len(names))
    w = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for ax, key, title in (
        (ax1, "recall", "Detection rate (recall) at the quarantine threshold"),
        (ax2, "fpr", "False-positive rate at the quarantine threshold"),
    ):
        ind = [in_dist.get(n, {}).get("at_phishing", {}).get(key) for n in names]
        cross = [folds[n]["at_phishing"][key] for n in names]
        for offset, vals, color, label in (
            (-w / 2, ind, SERIES[0], "in-distribution (stratified test)"),
            (w / 2, cross, SERIES[1], "cross-corpus (corpus held out)"),
        ):
            heights = [np.nan if v is None else v for v in vals]
            bars = ax.bar(
                x + offset, heights, w, color=color, label=label, edgecolor=SURFACE, linewidth=2
            )
            for bar, v in zip(bars, vals, strict=True):
                text = "n/a" if v is None else f"{v:.0%}" if key == "recall" else f"{v:.1%}"
                y = 0 if v is None else v
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y,
                    text,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color=INK_2,
                )
        ax.set_xticks(x, names, rotation=15)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=10)
    ax1.set_ylim(0, 1.12)
    handles, labels = ax1.get_legend_handles_labels()
    ax2.legend(handles, labels, loc="upper right")  # the FPR panel has free space top-right
    ax2.set_ylabel("share of legitimate mail flagged")
    save(fig, out, "fig_cross_corpus", assets)


# ── LaTeX tables and number macros (keep the report in sync with metrics.json) ──
def _pct(v: float | None, digits: int = 2) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}\\,\\%"


def _num(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


_TEX = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\^{}",
    }
)


def _tex(s: str) -> str:
    """Escape LaTeX specials in one pass; drop exotic symbols the PDF font lacks."""
    return "".join(c if ord(c) < 0x2000 else " " for c in s.translate(_TEX))


def write_latex(metrics: dict, dataset_report: dict | None, out: Path) -> None:
    gen = out.parent / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    champion = metrics["champion"]
    champ = next(c for c in metrics["leaderboard"] if c["name"] == champion)
    t, th = champ["test"], champ["thresholds"]
    macros = {
        "ChampionName": MODEL_LABEL[champion],
        "TestN": f"{t['n']:,}",
        "TestRocAuc": _num(t["roc_auc"]),
        "TestPrAuc": _num(t["average_precision"]),
        "TestBrier": _num(t["brier"]),
        "TestEce": _num(t["ece"]),
        "RecallAtPhish": _pct(t["at_phishing"]["recall"]),
        "FprAtPhish": _pct(t["at_phishing"]["fpr"]),
        "PrecisionAtPhish": _pct(t["at_phishing"]["precision"]),
        "RecallAtSusp": _pct(t["at_suspicious"]["recall"]),
        "FprAtSusp": _pct(t["at_suspicious"]["fpr"]),
        "ThrPhish": f"{th['phishing']:.3f}",
        "ThrSusp": f"{th['suspicious']:.3f}",
        "LatencyPFifty": f"{metrics['latency_ms']['p50']:.1f}",
        "LatencyPNinetyFive": f"{metrics['latency_ms']['p95']:.1f}",
        "TrainRows": f"{metrics['dataset_rows']['train']:,}",
        "ValRows": f"{metrics['dataset_rows']['val']:,}",
        "TestRows": f"{metrics['dataset_rows']['test']:,}",
    }
    if dataset_report:
        macros |= {
            "RawRows": f"{dataset_report['rows_raw']:,}",
            "FinalRows": f"{dataset_report['rows_final']:,}",
            "DuplicatesRemoved": f"{dataset_report['duplicates_removed']:,}",
            "ConflictsRemoved": f"{dataset_report['label_conflicts_removed']:,}",
        }
    # Thousands separators need {,} in math mode; leave the \\, thin space untouched.
    lines = [
        f"\\newcommand{{\\{k}}}{{{re.sub(r'(?<=[0-9]),(?=[0-9]{3})', '{,}', v)}}}"
        for k, v in macros.items()
    ]
    (gen / "numbers.tex").write_text(
        "% Generated by scripts/make_figures.py. Do not edit.\n" + "\n".join(lines) + "\n"
    )

    rows = []
    for c in metrics["leaderboard"]:
        m = c["test"]
        name = MODEL_LABEL[c["name"]] + (r" $\star$" if c["name"] == champion else "")
        rows.append(
            f"{name} & {_num(m['roc_auc'])} & {_num(m['average_precision'])} & "
            f"{_pct(m['at_phishing']['recall'])} & {_pct(m['at_phishing']['fpr'])} & "
            f"{_pct(m['at_suspicious']['recall'])} & {_pct(m['at_suspicious']['fpr'])} & "
            f"{_num(m['brier'])} & {c['fit_seconds']:.0f} \\\\"
        )
    (gen / "leaderboard.tex").write_text("\n".join(rows) + "\n")

    rows = []
    for src, m in champ["test_by_source"].items():
        rows.append(
            f"\\texttt{{{_tex(src)}}} & {m['n']:,} & {m['positives']:,} & {_num(m['roc_auc'])} & "
            f"{_pct(m['at_phishing']['recall'])} & {_pct(m['at_phishing']['fpr'])} \\\\"
        )
    (gen / "persource.tex").write_text("\n".join(rows) + "\n")

    rows = []
    for src, m in (metrics.get("cross_corpus") or {}).get("folds", {}).items():
        if "skipped" in m:
            continue
        rows.append(
            f"\\texttt{{{_tex(src)}}} & {m['n']:,} & {m['positives']:,} & {_num(m['roc_auc'])} & "
            f"{_pct(m['at_phishing']['recall'])} & {_pct(m['at_phishing']['fpr'])} & "
            f"{_pct(m['at_suspicious']['recall'])} & {_pct(m['at_suspicious']['fpr'])} \\\\"
        )
    (gen / "crosscorpus.tex").write_text("\n".join(rows) + "\n")

    rows = []
    for c in (metrics.get("campaigns") or [])[:12]:
        example = _tex(c["example_subjects"][0][:55]) if c["example_subjects"] else ""
        rows.append(
            f"{c['size']:,} & {_tex(', '.join(c['top_terms'][:6]))} & \\emph{{{example}}} \\\\"
        )
    (gen / "campaigns.tex").write_text("\n".join(rows) + "\n")
    print(f"  ✓ LaTeX tables and macros → {gen}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument(
        "--dataset-report", type=Path, default=Path("data/processed/emails.report.json")
    )
    parser.add_argument("--out", type=Path, default=Path("docs/report/figures"))
    parser.add_argument("--assets", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.assets.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((args.reports / "metrics.json").read_text())
    scores = pd.read_parquet(args.reports / "test_scores.parquet")
    print(f"Figures → {args.out}")
    dataset_report = None
    if args.dataset_report.exists():
        dataset_report = json.loads(args.dataset_report.read_text())
        fig_dataset(dataset_report, args.out, args.assets)
    write_latex(metrics, dataset_report, args.out)
    fig_roc_pr(scores, metrics, args.out, args.assets)
    fig_scores(scores, metrics, args.out, args.assets)
    fig_calibration(scores, args.out, args.assets)
    fig_cross_corpus(metrics, args.out, args.assets)


if __name__ == "__main__":
    main()
