# Contributing to TrustCheck

Thanks for taking the time to help. Bug reports, detector ideas, benchmark results and
pull requests are all welcome.

## Before you start

- For a bug, open an issue with the steps to reproduce, what you expected, what happened,
  and the `X-Request-ID` from the response if there is one. Leave API keys and private
  media out of issues.
- For a larger change (a new detector, a new axis, a change to the fusion weights), open
  an issue first so the approach can be agreed before you write the code.
- For a security problem, do not open a public issue; follow [SECURITY.md](SECURITY.md).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
make install-dev      # full product + test, lint and audit tools + pre-commit hooks
cp .env.example .env  # every key is optional
make frontend         # only if you touch or want the UI
make dev
```

Windows setup is in [README_RUN.md](README_RUN.md). For UI work, `make frontend-dev`
starts the Next.js dev server on port 3000; set `NEXT_PUBLIC_API_BASE_URL` as described
in `frontend/.env.example`.

## Checks to run before you push

```bash
make lint
make test
cd frontend && npm run typecheck && npm run lint && npm run build
```

CI runs the same checks, plus a Docker build and the security scans (`make audit` runs
the local equivalent). The pre-commit hooks installed by `make install-dev` run ruff,
gitleaks and basic file hygiene on each commit.

## Guidelines

- **Tests stay offline.** Unit tests must not need network access or API keys. Tests
  that do are marked `integration` or `network` and are skipped by `make test`.
- **Missing evidence is not neutral.** A detector that cannot answer returns nothing
  rather than 0.5, and the scoring code must keep treating it that way.
- **Measure before tuning.** A change to a threshold or weight should come with the data
  or the benchmark run that justifies it (see `scripts/calibrate_thresholds.py` and
  [docs/ROADMAP.md](docs/ROADMAP.md)).
- **Treat all external text as data.** Claims, captions, fetched pages and model replies
  go through `llm_guard.py`; outbound URLs go through the helpers in `security.py`.
- **New settings** go in `config.py` or the module that owns them, and are documented in
  `.env.example`.
- **Keep diagrams current.** When you change something a diagram in `docs/diagrams/`
  shows, edit its `.excalidraw` source and export a new SVG in the same pull request;
  [docs/diagrams/README.md](docs/diagrams/README.md) explains how.

## Pull requests

Keep each pull request focused on one change, describe what it does and how you tested
it, and use short imperative commit messages in the existing style (`feat(api): ...`,
`fix: ...`, `docs: ...`, `ci: ...`).
