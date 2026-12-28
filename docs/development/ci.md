# CI

HyperTorch uses GitHub Actions for continuous integration (CI).

This page documents the CI checks that **build, test, and validate** the codebase.
Check [Troubleshooting](../development/ci.md#troubleshooting) for common failure modes and how to fix them locally.

## Checks

| Check | Workflow | When it runs | Platforms | What it does | Local equivalent |
|---|---|---|---|---|---|
| Lint (Ruff) | `.github/workflows/ci.yaml` | PRs; pushes to `main` | Ubuntu, macOS, Windows; Python 3.10–3.14 | `ruff check --output-format=github` | `make lint` |
| Format (Ruff) | `.github/workflows/ci.yaml` | PRs; pushes to `main` | Ubuntu, macOS, Windows; Python 3.10–3.14 | `ruff format` | `make format` |
| Unit tests (+ coverage in console) | `.github/workflows/ci.yaml` | PRs; pushes to `main` | Ubuntu, macOS, Windows; Python 3.10–3.14 | `pytest -n auto --cov=hypertorch --cov-report=term-missing -m "not integration"` | `make test` |
| Integration tests | `.github/workflows/ci.yaml`; `.github/workflows/daily_ci.yaml` | PRs; pushes to `main`; daily schedule; manual dispatch | CI: Ubuntu, Python 3.10 and 3.14; Daily CI: Ubuntu, macOS, Windows, Python 3.10–3.14 | `pytest -n auto -m "integration"` | `make i-test` |
| Coverage upload (Codecov) | `.github/workflows/coverage.yaml` | pushes to `main` | Ubuntu; Python 3.14 | Generates `coverage.xml` and uploads coverage + JUnit test results to Codecov | `uv run pytest --cov --cov-branch --cov-report=xml` |
| Docs build (deploy) | `.github/workflows/docs.yaml` | pushes to `main`; manual dispatch | Ubuntu; Python 3.14 | Installs docs deps and runs `zensical build --clean`, then deploys `docs/site` to GitHub Pages | `make docs-build` |
| Release test | `.github/workflows/weekly_ci.yaml` | Weekly and manual runs | Ubuntu, macOS, Windows, Python 3.10–3.14 | Install the published package and run the latest tag's examples | `bash scripts/weekly_run.sh <tag>` in a clean environment with the published package installed |
| Security scan (dependabot) | `.github/dependabot.yaml` | cron job every week | Ubuntu; Python 3.14 | Check if new versions of dependencies exist | - |
| Security scan (zizmor) | `.github/workflows/security.yaml` | PR; pushes to `main`| Ubuntu; Python 3.14 | Check for known vulnerabilities in dependencies | - |

## Management

| Check | Workflow | When it runs | Platforms | What it does | Local equivalent |
|---|---|---|---|---|---|
| Issues | `.github/workflows/issues.yaml` | Issue | Ubuntu; Python 3.14 | Check that issues are properly labeled | - |
| Pull Request | `.github/workflows/pull-request.yaml` `.github/workflows/labeler.yaml` | PRs | Ubuntu; Python 3.14 | Automatically label PRs based on their content and set Assignee | - |


## Notes

- A new CI run for a pull request cancels the previous CI run for that PR.
  Pushes to `main` run independently.

- The dataset loading and enrichment tests use datasets with at most 10,000 nodes
  and at most 10,000 hyperedges, with an additional exclusion for `citeseer`.
  The Hugging Face fallback test uses the same filtered dataset list.

- CI uses `uv` to create/manage environments.

- The recommended local “all-in-one” pre-PR run is:

	```bash
	make check
	make test
	```

- Optionally, you can also run integration tests locally before pushing (they will always run in CI):

    ```bash
    make i-test
    ```

## macOS test results

Each CI run for a PR or a push to `main` uses one macOS runner for Python 3.10–3.14.
Daily CI does the same for unit and integration tests. Each Python version
uses a fresh virtual environment. A failed build skips tests for that version.
Daily integration tests still run after a unit test failure. Later versions
continue, and any failure fails the job.

Weekly CI runs the miscellaneous examples for all five versions on one runner.
Node classification and hyperlink prediction can each take nearly six hours
per version, so each suite and version gets a separate job. The 11 weekly
macOS jobs run one at a time.

Open the macOS job in GitHub Actions to follow the named Python steps and
expand the logs for each phase. When the job finishes, the run summary shows
the results and elapsed time per version, with up to 20 failing test or example
identifiers per phase. A dash means the phase did not run. If GitHub cannot
allocate a runner, check the job annotations instead.

## Troubleshooting

- If a CI failure is in Ruff formatting, run:

	```bash
	make format
	```

- If a CI failure is in Ruff linting, run:

	```bash
	make lint
	```

- If you want to fix lint error, you can try:

	```bash
	make lint-fix
	```

- If you have any issue with type checking, run:

	```bash
	make typecheck
	```

- If a CI failure is in unit tests, run:

	```bash
	make test
	```

- If you want to run a specific unit test file or folder, run:

	```bash
	make stest T=<path>
	```

- If a CI failure is in integration tests, run:

	```bash
	make i-test
	```

- To run a single integration test file or folder, run:

	```bash
	make si-test T=<path>
	```

- To run all checks and tests, run:

    ```bash
    make release
    ```
