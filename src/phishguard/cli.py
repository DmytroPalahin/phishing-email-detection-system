"""``phishguard`` command-line interface.

Run ``phishguard --help`` (or ``uv run phishguard --help``) for the command tree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from phishguard import __version__
from phishguard.observability import configure_logging

if TYPE_CHECKING:
    from phishguard.domain import Prediction, SimilarEmail
    from phishguard.service import AnalysisService

app = typer.Typer(
    name="phishguard",
    help="🛡️  PhishGuard: explainable phishing detection for email and voice.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
)
data_app = typer.Typer(help="Build and inspect datasets.", no_args_is_help=True)
app.add_typer(data_app, name="data")
console = Console()

_VERDICT_STYLE = {"legitimate": "bold green", "suspicious": "bold yellow", "phishing": "bold red"}
_SEVERITY_STYLE = {"high": "red", "medium": "yellow", "low": "cyan"}

ModelDir = Annotated[Path, typer.Option("--model", "-m", help="Model artifact directory.")]
IndexDir = Annotated[Path, typer.Option("--index", help="Semantic index directory.")]


@app.callback()
def main(
    log_level: Annotated[
        str, typer.Option(help="Logging level.", envvar="PHISHGUARD_LOG_LEVEL")
    ] = "WARNING",
) -> None:
    """Global options."""
    configure_logging(log_level)


@app.command()
def version() -> None:
    """Print the version."""
    console.print(f"phishguard {__version__}")


# ── Data ───────────────────────────────────────────────────────────────────────
@data_app.command("build")
def data_build(
    raw_dir: Annotated[Path, typer.Option(help="Directory with the raw CSV corpora.")] = Path(
        "data/raw"
    ),
    output: Annotated[Path, typer.Option(help="Output Parquet file.")] = Path(
        "data/processed/emails.parquet"
    ),
) -> None:
    """Harmonise, de-duplicate and save the public corpora as Parquet."""
    from phishguard.datasets import build_dataset  # noqa: PLC0415

    with console.status("Building dataset..."):
        report = build_dataset(raw_dir, output)
    table = Table(title=f"Dataset → {report.output}", show_lines=False)
    for col in ("source", "raw", "clean", "legitimate", "malicious"):
        table.add_column(col, justify="right" if col != "source" else "left")
    for name, s in report.sources.items():
        table.add_row(
            name, f"{s.rows_raw:,}", f"{s.rows_clean:,}", f"{s.legitimate:,}", f"{s.malicious:,}"
        )
    table.add_row(
        "[bold]total",
        f"{report.rows_raw:,}",
        f"{report.rows_final:,}",
        f"{report.legitimate:,}",
        f"{report.malicious:,}",
    )
    console.print(table)
    console.print(
        f"Removed: {report.duplicates_removed:,} duplicates, "
        f"{report.label_conflicts_removed:,} label conflicts, {report.empty_removed:,} empty."
    )


@data_app.command("synthetic")
def data_synthetic(
    output: Annotated[Path, typer.Option(help="Output Parquet file.")] = Path(
        "data/processed/synthetic.parquet"
    ),
    n: Annotated[int, typer.Option(help="Number of emails.")] = 600,
    seed: int = 0,
) -> None:
    """Generate a synthetic dataset (for demos and CI, never for metrics)."""
    from phishguard.datasets import generate_synthetic_corpus  # noqa: PLC0415

    output.parent.mkdir(parents=True, exist_ok=True)
    generate_synthetic_corpus(n, seed=seed).to_parquet(output, index=False)
    console.print(f"✅ {n} synthetic emails → {output}")


# ── Training ───────────────────────────────────────────────────────────────────
@app.command()
def train(
    config: Annotated[Path, typer.Option("--config", "-c", help="Training YAML.")] = Path(
        "configs/train.yaml"
    ),
    dataset: Annotated[Path | None, typer.Option(help="Override the dataset path.")] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Override the artifacts directory.")
    ] = None,
) -> None:
    """Train candidates, select a champion, evaluate and save the artifact."""
    from phishguard.training import TrainConfig  # noqa: PLC0415
    from phishguard.training import train as run_training  # noqa: PLC0415

    cfg = TrainConfig.from_yaml(config)
    updates = {k: v for k, v in {"dataset": dataset, "output_dir": output_dir}.items() if v}
    cfg = cfg.model_copy(update=updates)
    configure_logging("INFO")
    result = run_training(cfg)
    console.print(Panel.fit(
        f"🏆 champion: [bold]{result.champion}[/]\n"
        f"📦 artifact: {result.artifact_dir}\n"
        f"⚡ latency p50/p95: {result.latency_ms['p50']} / {result.latency_ms['p95']} ms\n"
        f"📊 reports:  {cfg.reports_dir}/leaderboard.md",
        title="Training complete",
    ))  # fmt: skip


@app.command()
def demo(
    output_dir: Annotated[Path, typer.Option(help="Where to put the demo model.")] = Path(
        "models/demo"
    ),
) -> None:
    """60-second demo: train on synthetic data and analyse a sample email."""
    from phishguard.datasets import generate_synthetic_corpus  # noqa: PLC0415
    from phishguard.domain import Email  # noqa: PLC0415
    from phishguard.models.detector import PhishingDetector  # noqa: PLC0415
    from phishguard.training import TrainConfig  # noqa: PLC0415
    from phishguard.training import train as run_training  # noqa: PLC0415

    cfg = TrainConfig.model_validate({
        "output_dir": output_dir,
        "reports_dir": output_dir / "reports",
        "n_jobs": 1,
        "candidates": ["logreg", "naive_bayes", "ensemble"],
        "models": {
            "logreg": {"min_df": 1, "word_max_features": 20000, "char_max_features": 20000},
            "naive_bayes": {"min_df": 1},
            "ensemble": {"members": {"logreg": 0.8, "naive_bayes": 0.2}},
        },
        "cross_corpus": {"enabled": False},
        "semantic": {"n_components": 32, "n_campaigns": 4},
    })  # fmt: skip
    with console.status("Training a demo model on synthetic emails..."):
        run_training(cfg, generate_synthetic_corpus(600))
    detector = PhishingDetector.load(output_dir / "champion")
    from phishguard.semantic.index import SemanticIndex  # noqa: PLC0415
    from phishguard.service import AnalysisService  # noqa: PLC0415

    service = AnalysisService(detector, SemanticIndex.load(output_dir / "index"))
    email = Email(
        subject="Action required: your Microsoft 365 password expires today",
        sender="Microsoft 365 <it-support@gmail.com>",
        body="Your password expires today. Log in within 24 hours at "
        "http://198.51.100.23/owa/reset to keep your account, or it will be suspended.",
    )
    _render(service.analyze(email))
    console.print(
        "\n[dim]Synthetic data is trivially separable: this demonstrates the system, not its "
        "accuracy. Serve it with:[/]\n"
        f"  PHISHGUARD_MODEL_DIR={output_dir}/champion "
        f"PHISHGUARD_INDEX_DIR={output_dir}/index phishguard serve"
    )


# ── Inference ──────────────────────────────────────────────────────────────────
@app.command()
def predict(
    path: Annotated[
        Path | None, typer.Argument(help=".eml file ('-' for stdin).", show_default=False)
    ] = None,
    text: Annotated[
        str | None, typer.Option("--text", "-t", help="Analyse this body text instead.")
    ] = None,
    subject: Annotated[str, typer.Option(help="Subject (with --text).")] = "",
    sender: Annotated[str | None, typer.Option(help="From header (with --text).")] = None,
    model: ModelDir = Path("models/champion"),
    index: IndexDir = Path("models/index"),
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Analyse an email and explain the verdict."""
    from phishguard.domain import Email  # noqa: PLC0415
    from phishguard.ingestion.mime import parse_email  # noqa: PLC0415

    if text is not None:
        email = Email(subject=subject, body=text, sender=sender)
    elif path is not None:
        raw = sys.stdin.buffer.read() if str(path) == "-" else path.read_bytes()
        email = parse_email(raw)
    else:
        raise typer.BadParameter("Give an .eml path or --text.")
    prediction = _service(model, index).analyze(email)
    if as_json:
        typer.echo(prediction.model_dump_json(indent=2))
    else:
        _render(prediction)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Free text to search for.")],
    k: Annotated[int, typer.Option("-k", help="Number of results.")] = 5,
    model: ModelDir = Path("models/champion"),
    index: IndexDir = Path("models/index"),
) -> None:
    """Semantic search: find labelled emails similar to a text."""
    _render_similar(
        _service(model, index).search(query, k=k), title=f"Most similar to: {query[:60]!r}"
    )


@app.command()
def campaigns(
    report: Annotated[Path, typer.Option(help="Training metrics JSON.")] = Path(
        "reports/metrics.json"
    ),
) -> None:
    """Show phishing campaigns discovered by semantic clustering during training."""
    data = json.loads(report.read_text())
    table = Table(title="Discovered phishing campaigns (k-means on LSA embeddings)")
    table.add_column("#", justify="right")
    table.add_column("size", justify="right")
    table.add_column("top terms (c-TF-IDF)")
    table.add_column("example subjects")
    for c in data.get("campaigns") or []:
        table.add_row(
            str(c["cluster"]),
            f"{c['size']:,}",
            ", ".join(c["top_terms"]),
            "\n".join(c["example_subjects"]),
        )
    console.print(table)


@app.command()
def transcribe(
    audio: Annotated[Path, typer.Argument(help="Audio file (wav, mp3, m4a, ogg...).")],
    classify: Annotated[bool, typer.Option(help="Also run vishing detection.")] = True,
    stt_model: Annotated[str, typer.Option(help="faster-whisper model size.")] = "base",
    model: ModelDir = Path("models/champion"),
) -> None:
    """Speech-to-Text a voice message, then analyse the transcript for vishing."""
    from phishguard.speech import load_transcriber  # noqa: PLC0415

    transcriber = load_transcriber(stt_model)
    if not classify:
        console.print(transcriber.transcribe(audio).model_dump_json(indent=2))
        return
    from phishguard.models.detector import PhishingDetector  # noqa: PLC0415
    from phishguard.service import AnalysisService  # noqa: PLC0415

    service = AnalysisService(PhishingDetector.load(model), transcriber=transcriber)
    result = service.analyze_audio(audio.read_bytes())
    lang = result.transcript.language or "?"
    console.print(
        Panel(
            result.transcript.text, title=f"🎙️ Transcript ({lang}, {result.transcript.duration_s}s)"
        )
    )
    _render(result.prediction)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Auto-reload (development).")] = False,
    workers: Annotated[int, typer.Option(help="Worker processes.")] = 1,
) -> None:
    """Run the REST API (OpenAPI docs at /docs)."""
    import uvicorn  # noqa: PLC0415

    uvicorn.run(
        "phishguard.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        workers=workers,
    )


@app.command()
def ui(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8501,
) -> None:  # pragma: no cover - needs the 'ui' extra and a browser
    """Launch the Streamlit analyst console (needs the 'ui' extra and a running API)."""
    import subprocess  # noqa: PLC0415

    from phishguard.errors import OptionalDependencyError  # noqa: PLC0415

    try:
        import streamlit  # noqa: F401, PLC0415  # pyright: ignore[reportMissingImports, reportUnusedImport]
    except ImportError as exc:
        raise OptionalDependencyError("streamlit", "ui") from exc
    script = Path(__file__).parent / "ui" / "streamlit_app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(script)]
    cmd += ["--server.address", host, "--server.port", str(port), "--server.headless", "true"]
    raise typer.Exit(subprocess.call(cmd))  # noqa: S603


# ── Rendering helpers ──────────────────────────────────────────────────────────
def _service(model: Path, index: Path) -> AnalysisService:
    from phishguard.models.detector import PhishingDetector  # noqa: PLC0415
    from phishguard.semantic.index import SemanticIndex  # noqa: PLC0415
    from phishguard.service import AnalysisService  # noqa: PLC0415

    try:
        detector = PhishingDetector.load(model)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/]\nTip: `phishguard demo` trains a model in under a minute.")
        raise typer.Exit(1) from exc
    idx = SemanticIndex.load(index) if (index / "index.json").exists() else None
    return AnalysisService(detector, idx)


def _render(p: Prediction) -> None:
    style = _VERDICT_STYLE[p.verdict.value]
    semantic = f"   semantic kNN: {p.semantic_score:.2f}" if p.semantic_score is not None else ""
    console.print(Panel.fit(
        f"[{style}]{p.verdict.value.upper()}[/]   score: [bold]{p.score:.3f}[/]   "
        f"(suspicious > {p.thresholds.suspicious:.3f}, "
        f"phishing > {p.thresholds.phishing:.3f}){semantic}\n"
        f"[dim]model: {p.model_name} {p.model_version} · model verdict: {p.model_verdict.value}[/]",
        title="🛡️ PhishGuard verdict",
    ))  # fmt: skip
    if p.indicators:
        table = Table(title="Indicators (rule engine)", title_justify="left")
        table.add_column("severity")
        table.add_column("code")
        table.add_column("description")
        table.add_column("evidence")
        for ind in p.indicators:
            sev = _SEVERITY_STYLE[ind.severity.value]
            table.add_row(
                f"[{sev}]{ind.severity.value}[/]",
                ind.code,
                ind.description,
                "; ".join(ind.evidence)[:120],
            )
        console.print(table)
    if p.contributions:
        table = Table(title="Top model features (log-odds contribution)", title_justify="left")
        table.add_column("feature")
        table.add_column("weight", justify="right")
        for c in p.contributions:
            color = "red" if c.weight > 0 else "green"
            table.add_row(c.feature, f"[{color}]{c.weight:+.3f}[/]")
        console.print(table)
    if p.similar:
        _render_similar(p.similar, title="Nearest labelled emails (semantic search)")


def _render_similar(results: list[SimilarEmail], *, title: str) -> None:
    table = Table(title=title, title_justify="left")
    table.add_column("similarity", justify="right")
    table.add_column("label")
    table.add_column("source")
    table.add_column("subject")
    for r in results:
        label = "[red]malicious[/]" if r.label else "[green]legitimate[/]"
        table.add_row(f"{r.score:.3f}", label, r.source, r.subject[:80])
    console.print(table)
