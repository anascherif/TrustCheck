<p align="center">
  <img src="docs/assets/banner.svg" alt="TrustCheck: is it real, and does its story hold up? Image, voice and video forensics fused into one verdict, a trust score and a PDF certificate." width="100%">
</p>

<p align="center">
  <strong>Media forensics for images, voice and video: is it real, and does its story hold up?</strong>
</p>

<p align="center">
  <a href="https://github.com/anascherif/TrustCheck/actions/workflows/ci.yml"><img src="https://github.com/anascherif/TrustCheck/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/anascherif/TrustCheck/actions/workflows/codeql.yml"><img src="https://github.com/anascherif/TrustCheck/actions/workflows/codeql.yml/badge.svg" alt="CodeQL"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white" alt="Next.js 16">
  <img src="https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>

## What it is

A picture goes viral with a caption, a place and a source attached. TrustCheck answers
two questions about it: was the media generated or edited, and does the story around it
hold up? It is built for journalists, fact-checkers, OSINT researchers, trust and safety
teams, and anyone who wants a second opinion before sharing something.

Upload an image, a voice clip or a video. For images you get one verdict, a 0 to 100
trust score, a confidence, the evidence behind each axis (an Error Level Analysis
heatmap, detector signals, EXIF findings, fact-check matches) and a PDF certificate tied
to the file's SHA-256. Voice clips get their own score with the acoustic measures behind it, and videos a
per-frame timeline.

TrustCheck reports evidence, not proof. Detectors can be fooled, and *inconclusive* is a
legitimate answer.

## Highlights

- **Five independent axes**: visual forensics, voice forensics, context and claims,
  digital footprint, and source credibility, each with its own evidence.
- **Principled fusion**: detectors are pooled in log-odds space, missing evidence drops
  out instead of counting as 0.5, and no single heuristic can outvote the rest.
- **Training-free reconstruction test** in the style of AEROBLADE, at native resolution
  on textured tiles, next to a Hugging Face classifier and a vision LLM.
- **Runs on a laptop CPU**. Every provider key is optional; a missing provider shows up
  as missing evidence, never as a failed request.
- **Built to face the internet**: upload sniffing and size caps, an SSRF-safe fetcher,
  per-IP rate limiting, an optional API key, a strict CSP and prompt-injection handling.
- **One process, one container**: FastAPI serves the API and the Next.js UI, with a
  read-only, non-root Docker image and a health check.
- **Tested and scanned**: a network-free pytest suite, ruff, a Docker smoke test,
  pip-audit, npm audit, bandit, gitleaks and CodeQL on every push.

## How it works

![System architecture: clients, FastAPI middleware, routers, pipeline runtime, analysis axes, scoring engine and external services](docs/diagrams/architecture.svg)

| Axis | Question | Method |
| --- | --- | --- |
| **1. Visual** | Is the image AI-generated or locally edited? | Vision LLM with a forensic checklist, Hugging Face real-vs-AI classifier, VAE reconstruction test; Error Level Analysis with robust block statistics for edits |
| **2. Voice** | Is the voice synthetic? | pYIN pitch, jitter and shimmer (Praat definitions), HNR, spectral flatness and entropy, fed into a bounded logistic score |
| **3. Context** | Does the image match its caption? Has the claim been checked? | Vision LLM image-vs-claim comparison; Google Fact Check Tools, with LLM plausibility as a fallback |
| **4. Footprint** | What does the file say about itself? | EXIF camera and software tags, stripped GPS, timestamp anomalies, Nominatim reverse geocoding, distance to the claimed place |
| **5. Source** | Can the publisher be trusted? | Domain signals (known outlets, look-alikes, suspicious TLDs, manipulative wording) blended with an LLM reputation check |

Video samples keyframes plus the first frame after each scene cut, scores every frame
with the math detectors, smooths the series with a running median and pools it in
log-odds, so a clip that is only partly synthetic can still be flagged.

**Fusion.** Each detector reports a probability or nothing. Those that answer are
combined as

```
fused = sigmoid( Σ w_i · logit(p_i) / Σ w_i )
```

so a confident detector outweighs a lukewarm one and the weights renormalise when one is
down. The vision LLM's self-reported probability is clipped to [0.10, 0.90] before it
enters. AI generation and local editing combine with a noisy-OR,
`visual = 1 - (1 - P(AI)) · (1 - P(edit))`, so a clean ELA never lowers an AI verdict.
The visual, context and source axes are then pooled with weights 0.60, 0.25 and 0.15,
and a decisive axis (0.80 or more) sets a floor on the final risk: a respectable source
does not make a synthetic image real.

| Output | Rule |
| --- | --- |
| Risk level | CRITICAL from 0.75, HIGH from 0.55, MEDIUM from 0.30, LOW below |
| Trust score | `round(100 · (1 - risk))` |
| Confidence | `(0.4 + 0.6 · abs(2·risk - 1)) · sqrt(coverage)`, times 0.6 when detectors disagree |
| Verdict | *likely AI-generated*, *likely manipulated*, *likely authentic* (only when a non-LLM detector agrees) or *inconclusive* |

![Detection math: four detectors, log-odds fusion, noisy-OR visual axis, axis pooling and the outputs](docs/diagrams/detection-math.svg)

Every axis runs concurrently with its own timeout; a failed axis is listed in
`task_errors` and treated as missing evidence. The full request flow, with fallbacks and
caching, is in the [image pipeline diagram](docs/diagrams/image-pipeline.svg).

The thresholds are priors from the literature, not values fitted on a labelled corpus.
Fit the reconstruction test on your own traffic with
`python scripts/calibrate_thresholds.py --real data/real --ai data/ai`.

Every diagram has an editable Excalidraw source next to its SVG in
[`docs/diagrams/`](docs/diagrams/).

## Quick start

**Docker** (API and UI):

```bash
cp .env.example .env      # optional: add provider keys
docker compose up --build
```

Open <http://localhost:8000/ui/>; the API docs are at <http://localhost:8000/docs>. With
no keys at all, the reconstruction test, ELA, EXIF, voice and video analysis still run.
Model weights are cached in the `hf-cache` volume. For an API-only image without
PyTorch: `docker build --build-arg INSTALL_ML=false -t trustcheck:slim .`

**Local development** (Python 3.11 or 3.12, Node.js 20+ for the UI):

```bash
python3 -m venv .venv && source .venv/bin/activate
make install        # CPU-only PyTorch + requirements.txt
cp .env.example .env
make frontend       # builds frontend/out, served at /ui
make dev            # http://127.0.0.1:8000 with auto-reload
```

`make check-env` shows which keys are set without printing them, and `make smoke` runs
an end-to-end check against the running server. `make help` lists every target.
Windows (PowerShell), GPU builds and troubleshooting are in [README_RUN.md](README_RUN.md).

## Configuration

Settings come from the environment or `.env`; real environment variables win. Every key
is optional. The most common ones:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | empty | Vision LLM for the visual and context axes |
| `GROQ_API_KEY`, `DEEPSEEK_API_KEY` | empty | Text LLMs for claims, credibility and the narrative |
| `HF_API_KEY` | empty | Hugging Face Inference API for the image classifier |
| `GOOGLE_API_KEY` | empty | Google Fact Check Tools API |
| `SUPABASE_URL`, `SUPABASE_KEY` | empty | Analysis history and stored PDFs; empty disables storage |
| `TRUSTCHECK_API_KEY` | empty | Require `X-API-Key` or `Authorization: Bearer` on analysis routes |
| `ALLOWED_ORIGINS` | localhost:3000, :8000 | CORS allow-list |
| `TRUST_PROXY_HEADERS` | `false` | Rate-limit on `X-Forwarded-For`; only behind a proxy you control |
| `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_BURST` | `30`, `10` | Per-IP token bucket on `/analyze*` and `/report*` |
| `MAX_IMAGE_MB`, `MAX_AUDIO_MB`, `MAX_VIDEO_MB` | `15`, `25`, `100` | Upload limits |
| `AXIS_TIMEOUT_SECONDS`, `MAX_CONCURRENT_ANALYSES` | `90`, `4` | Per-axis timeout and analyses running at once |
| `TRUSTCHECK_VAE_PSNR_CENTER`, `TRUSTCHECK_VAE_PSNR_SCALE` | `27.0`, `1.5` | Reconstruction-test thresholds |

[`.env.example`](.env.example) documents the rest: model choices, cache size, detector
tuning, source fetching and the per-frame LLM for video.

## API

Interactive docs are served at `/docs`, the schema at `/openapi.json`.

| Endpoint | Purpose |
| --- | --- |
| `POST /analyze/image` | Full image analysis. Fields: `image`, optional `claim`, `source_name`, `source_url`, `claimed_location`, `fast` |
| `POST /report/certificate` | The same analysis as a PDF certificate |
| `POST /analyze/voice` | Synthetic-voice detection (`audio`) |
| `POST /analyze/video` | Frame-by-frame video analysis (`video`, `interval_sec`) |
| `POST /analyze/batch` | Several `images` at once |
| `POST /analyze/{authenticity,context,fact-check,geolocation,credibility,heatmap}` | One axis on its own |
| `GET /history`, `GET /analysis/{sha256}` | Stored analyses (needs Supabase) |
| `GET /health`, `GET /status` | Liveness, and configured providers, limits and cache stats |

```bash
curl -s http://127.0.0.1:8000/analyze/image \
  -F "image=@photo.jpg" \
  -F "claim=Flooded street in Tunis, March 2026" \
  -F "source_url=https://example.com/post/123"
```

Trimmed response:

```json
{
  "sha256": "9f2c41e7d03a58b16c2e0f94...",
  "verdict": "likely_ai_generated",
  "risk_level": "CRITICAL",
  "risk_score": 0.85,
  "trust_score": 15,
  "confidence": 0.82,
  "synthesis": {
    "axis_scores": { "visual": 0.834, "context": 0.85, "source": 0.65 },
    "decisive_factor": "AI generation fingerprints in pixel analysis"
  },
  "authenticity": {
    "ai_probability": 0.834,
    "signals": [
      { "name": "vision_llm", "probability": 0.9, "weight": 0.3 },
      { "name": "hf_classifier", "probability": 0.86, "weight": 0.455 },
      { "name": "vae_reconstruction", "probability": 0.63, "weight": 0.245 }
    ]
  },
  "task_errors": {},
  "cached": false
}
```

Errors share one shape, `{"error": {"code", "message", "request_id"}}`, and the request
id matches the `X-Request-ID` header and the server logs.

## Security

**In place:**

- **Uploads**: body-size cap, per-file size caps, type detection by magic bytes, a pixel
  limit against decompression bombs, length caps on text fields, server-chosen file names.
- **SSRF guard**: `source_url` must be public `http(s)`; when fetching is enabled, every
  resolved address must be public, the connection is pinned to the validated address,
  and each redirect is checked again.
- **Abuse limits**: per-IP rate limiting (`429` with `Retry-After`), a bound on
  concurrent analyses (`503` when full) and per-axis timeouts.
- **Access**: optional shared API key, compared in constant time, also required for
  stored analyses unless `API_KEY_PROTECT_READS=false`.
- **Headers**: `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a
  restrictive `Permissions-Policy`, an explicit CORS allow-list, and a hash-based CSP on
  the UI with no `'unsafe-inline'` scripts.
- **Prompt injection**: user text and fetched pages are wrapped as data with per-call
  markers, every model reply is validated field by field, and the LLM alone can never
  produce a *likely authentic* verdict.
- **Storage**: Supabase Row Level Security is enabled and forced with no `anon` access,
  and PDFs go to a private bucket.
- **Container**: non-root, read-only root filesystem, all capabilities dropped,
  `no-new-privileges`.

**Not yet:**

- No per-user accounts: anyone with the shared key can read every stored analysis.
- PDF certificates are not signed, so a third party cannot verify them offline.
- The rate limiter is in memory and per process; TLS termination is left to a reverse
  proxy.
- Configured providers receive the media and claims you send them; leave them unset for
  material you cannot share.

See [SECURITY.md](SECURITY.md) to report a vulnerability.

## Testing and CI

```bash
make install-dev
make test        # pytest, skipping integration and network tests, with coverage
make lint        # ruff check + ruff format --check
make audit       # pip-audit, npm audit, bandit
cd frontend && npm run typecheck && npm run lint
```

The suite covers the API contract and error shapes, input limits, the SSRF guard, the
scoring engine and the numerical core of every detector, with no network access.

![Build, deployment and CI: multi-stage Docker build, compose hardening, GitHub Actions jobs, CodeQL and Dependabot](docs/diagrams/deployment.svg)

`ci.yml` runs on pushes and pull requests: ruff, pytest on Python 3.11 and 3.12 with CPU
PyTorch, the frontend typecheck, lint and static build, a Docker build that must answer
`/health` as a non-root user on a read-only filesystem, and security scans (pip-audit,
npm audit, bandit, gitleaks over the full history). `codeql.yml` runs the
security-extended queries for Python and TypeScript on every push, pull request and
weekly, and
Dependabot opens grouped weekly updates.

## Project structure

```
app.py                       FastAPI app: middleware, routes, errors, UI mount
pipeline.py                  runtime (thread pool, slots, cache) and the image pipeline
scoring.py                   axis fusion, risk, trust score, confidence, verdict, narrative
forensics_math.py            log-odds fusion, robust statistics, image decoding
authenticity.py              visual axis: vision LLM + math detectors
latent_manifold_detector.py  VAE reconstruction test and Hugging Face classifier
heatmap.py                   Error Level Analysis and the heatmap
voice_analyzer.py            synthetic-voice detection
video_analyzer.py            keyframe sampling and temporal pooling
context.py, fact_check.py    image vs. claim, published fact-checks
geolocation.py               EXIF forensics and claimed-location check
credibility.py               source credibility and domain signals
llm_router.py, llm_guard.py  provider routing and fallbacks, untrusted-text handling
security.py, ratelimit.py    SSRF guard and upload checks, token bucket
database.py, certificate.py  Supabase persistence, PDF certificate
frontend/                    Next.js UI, exported to frontend/out
scripts/                     check_env, smoke_api, calibrate_thresholds
tests/                       pytest suite
docs/                        banner, diagrams, roadmap
```

## Roadmap

The next steps, in order (details, sources and effort in [docs/ROADMAP.md](docs/ROADMAP.md)):

- **Per-user accounts** with owner-scoped history and per-user API keys.
- **Signed certificates**: Ed25519 receipts that anyone can verify offline.
- **An evaluation harness** with normalised inputs, calibrated thresholds and a
  direction-aware stacker in place of fixed weights.
- **Refreshed image detectors** (Community Forensics, SPAI, a CLIP middle-layer score)
  that run locally without hosted APIs.
- **Provenance first**: C2PA manifests and open watermarks checked before any model.
- **TrustCheck Lens**, a Chrome extension that checks media while you scroll, on the
  device, and sends nothing unless you ask for a full analysis.

![TrustCheck Lens: content script, service worker, offscreen model and escalation to the TrustCheck API](docs/diagrams/lens-extension.svg)

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the
setup, the checks to run before you push, and how to update the diagrams.

## Acknowledgements

TrustCheck started at the MenaCraft Hackathon 2026 as the project of the
[menacraft-team-trustcheck](https://github.com/menacraft-team-trustcheck) team,
mohamedazizabbes and Cherif Anes Abd El Malek, and is maintained by
[anascherif](https://github.com/anascherif).

The reconstruction test follows Ricker, Lukovnikov and Fischer, *AEROBLADE:
Training-Free Detection of Latent Diffusion Images Using Autoencoder Reconstruction
Error* (CVPR 2024). The voice measures follow the Praat definitions of jitter and
shimmer and Boersma's (1993) autocorrelation method for HNR. Reverse geocoding uses
OpenStreetMap Nominatim.

## License

No license has been chosen yet, so all rights are reserved by default. The authors
should add a `LICENSE` file before others reuse the code.
