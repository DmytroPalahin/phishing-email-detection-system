# 🤝 Contributing

Thanks for helping make inboxes safer! This guide gets you from zero to a merged pull request.

## Ground rules

* Be kind. See the [Code of Conduct](CODE_OF_CONDUCT.md).
* **Never commit real emails or personal data.** Use the hand-written samples in
  `data/samples/` or the synthetic generator (`phishguard data synthetic`).
* Security issues go through [SECURITY.md](SECURITY.md), not public issues.

## Setup

```bash
git clone https://github.com/DmytroPalahin/phishing-email-detection-system.git
cd phishing-email-detection-system
uv sync --all-groups      # dev + report tooling
make hooks                # ruff on commit; basedpyright + fast tests on push
make check                # the same checks CI runs
```

## Workflow

1. Open (or pick) an issue and say you are working on it.
2. Branch from `main`: `feat/<topic>`, `fix/<topic>`, `docs/<topic>`.
3. Make small, focused commits using [Conventional Commits](https://www.conventionalcommits.org/):
   `feat(rules): detect QR-code phishing`, `fix(mime): tolerate unknown charsets`.
4. Add or adjust **tests**. Coverage must stay ≥ 85 % (CI enforces it).
5. Update **docs** (`README.md`, `docs/`) and add an entry under **Unreleased** in
   [CHANGELOG.md](CHANGELOG.md).
6. Open a PR using the template. CI must be green.

## Code standards

| Tool | Command | Rule |
|---|---|---|
| Ruff | `make format` / `make lint` | formatting + lint (pycodestyle, bugbear, bandit, pydocstyle Google, ...) |
| basedpyright | `make typecheck` | `standard` mode, 0 errors |
| pytest | `make test` / `make cov` | fast by default; `@pytest.mark.slow` for end-to-end training |
| Hypothesis | in tests | property tests for parsers and threshold maths |

Conventions:

* Public functions and classes have **type hints** and **Google-style docstrings**.
* New input formats go to `ingestion/` and must produce a `domain.Email`.
* New learned features go into `EmailPreprocessor` (so they are serialised with the model).
  New heuristics that need headers or attachments go into the **rule engine**.
* Optional heavy dependencies are imported lazily and raise `OptionalDependencyError` with
  the install hint.

## Adding a rule (example)

1. Write a function `def my_rule(email, text, urls) -> Indicator | None` in
   `src/phishguard/detection/indicators.py` and append it to `RULES`.
2. Add a positive *and* a negative case to `tests/unit/test_indicators.py`.
3. Document it in the indicator table in `README.md`.

## Changing the model

Changing features, thresholds or hyper-parameters means retraining. Run
`phishguard train -c configs/train.yaml`, commit the regenerated `reports/leaderboard.md`
and `reports/metrics.json`, and explain the metric deltas in the PR.

## Releasing (maintainers)

See [docs/deployment.md](docs/deployment.md#release-checklist).
