<p align="center">
  <img src="docs/assets/banner.svg" alt="TrustCheck: is it real, and does its story hold up? Image, voice and video forensics fused into one verdict, a trust score and a PDF certificate." width="100%">
</p>

<p align="center">
  <a href="https://github.com/anascherif/TrustCheck/actions/workflows/ci.yml"><img src="https://github.com/anascherif/TrustCheck/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/anascherif/TrustCheck/actions/workflows/codeql.yml"><img src="https://github.com/anascherif/TrustCheck/actions/workflows/codeql.yml/badge.svg" alt="CodeQL"></a>
</p>

# TrustCheck

TrustCheck is an open-source media-forensics bench. Give it an image, a voice clip or a
video and it checks two things: whether the media itself is AI-generated or edited, and
whether the story around it holds up (the caption, where it was posted, where it was
supposedly taken). Every check produces its own evidence, and the image checks are fused
into one verdict with a 0 to 100 trust score, a risk level, a confidence and a
downloadable PDF certificate tied to the file's SHA-256.

It is meant for fact-checkers, newsroom and OSINT researchers, trust and safety teams,
and anyone who has to decide whether a viral picture deserves a second look. It runs on
a laptop CPU, every external provider is optional, and a missing provider shows up as a
missing piece of evidence rather than a failed request.

The backend is FastAPI; the interface is a Next.js static export served by the same
process at `/ui`.

**Contents:** [What it checks](#what-it-checks) ·
[How it decides](#how-it-decides) · [Architecture](#architecture) ·
[Quick start](#quick-start) · [Configuration](#configuration) · [API](#api) ·
[Security model](#security-model) · [Testing and CI](#testing-and-ci) ·
[Project layout](#project-layout) · [Roadmap](#roadmap) · [Credits](#credits)

## What it checks

The project keeps the five forensic axes its authors started with. The code labels the
image checks A, B.1 to B.3 and C; the table maps one onto the other.

| Axis | Question | How |
| --- | --- | --- |
| **1. Visual forensics** (A + ELA) | Is the image AI-generated, or edited in places? | A vision LLM with a forensic checklist, a Hugging Face real-vs-AI classifier and an autoencoder reconstruction test in the style of AEROBLADE (CVPR 2024), fused in log-odds space. Error Level Analysis with detail-compensated, robust block statistics finds locally edited regions and draws a heatmap. |
| **2. Acoustic forensics** (`/analyze/voice`) | Is the voice synthetic? | pYIN pitch tracking, pitch-synchronous jitter and shimmer (Praat definitions), HNR, spectral flatness and entropy, fed into a bounded logistic evidence score. Too little speech gives *inconclusive*, never *AI*. |
| **3. Context and claims** (B.1, B.2) | Does the image show what the caption says? Has the claim been fact-checked? | A vision LLM compares the image with the claim. The Google Fact Check Tools API looks for published fact-checks; when there are none, an LLM rates plausibility. |
| **4. Digital footprint** (B.3) | What does the file say about itself? | EXIF camera, lens and software tags, editing software, GPS stripped from GPS-capable phones, timestamp anomalies, reverse geocoding with OpenStreetMap Nominatim, and the great-circle distance between the GPS fix and the claimed place. |
| **5. Source credibility** (C) | Can the publisher be trusted? | Deterministic domain signals (known outlets matched by registrable domain, look-alike domains, suspicious TLDs, anonymous handles, manipulative wording) blended 40/60 with an LLM reputation assessment. Optionally fetches the source page through an SSRF-guarded client. |

Video (`/analyze/video`) samples keyframes across the whole clip, adds the first frame
of each detected scene cut, scores each frame with the math detectors (a vision LLM call
per frame is opt-in), smooths the scores with a running median and pools them in
log-odds space. A run of suspicious frames can flag a clip that is only partly
synthetic.

The web UI has image, audio, video and batch modes, shows each axis with its evidence
(the ELA heatmap, the frame timeline, the detector signals), keeps a case history when
Supabase is configured, and downloads the PDF certificate.

## How it decides

The image verdict comes from `scoring.py`. Each detector reports a probability that the
media is AI-generated or misleading, or reports nothing. Missing evidence drops out of
every average; it is never filled in as a neutral 0.5.

**Fusion in log-odds.** Detectors are combined as

```
fused = sigmoid( Σ w_i · logit(p_i) / Σ w_i )      over the detectors that answered
```

so a confident detector (0.98) outweighs a lukewarm one (0.45) instead of meeting it
halfway, and the weights renormalise when a detector is down.

**Axis A, P(AI).** The vision LLM gets 30% of the weight and the math detectors 70%,
split 0.65 : 0.35 between the HF classifier and the reconstruction test. A general LLM's
self-reported confidence is not a calibrated probability, so it is clipped to
[0.10, 0.90]; the classifier is clipped to [0.01, 0.99].

**The reconstruction test.** Latent diffusion images come out of a VAE decoder, so the
round trip `D(E(x))` reproduces them closely, while camera photos lose detail. TrustCheck
takes up to four 256 px tiles at native resolution (resizing would wipe out the high
frequencies the test relies on), encodes them with the Stable Diffusion VAE, decodes the
posterior mode, and computes a robust PSNR from the median error of the textured 32 px
patches. `P(AI) = sigmoid((PSNR - 27) / 1.5)`, clipped to [0.42, 0.85]. The test is
one-sided: a poor reconstruction is not evidence of a real photo, because GAN images and
other generators reconstruct poorly too. Low-quality JPEGs and mostly flat images halve
its weight.

**Visual axis.** AI generation and local editing are different questions, and either
one makes an image inauthentic, so they combine with a noisy-OR:
`visual = 1 - (1 - P(AI)) · (1 - P(edit))`. A clean ELA can never lower an AI verdict.

**Context and source axes.** The context axis is the log-odds mean of the context check
(consistent 0.15, inconsistent 0.85) and the fact check (true 0.10, false 0.90, mixed
0.60). The source axis is `1 - credibility`. Uncertain or unknown results are left out.

**Final risk.** The three axes are pooled with weights 0.60 visual, 0.25 context and
0.15 source, each clipped to [0.02, 0.98] so no single heuristic gets an unbounded vote.
If the visual or context axis is decisive on its own (0.80 or more), the risk is at
least that value: a respectable source does not make a synthetic image real.

| Output | Rule |
| --- | --- |
| Risk level | CRITICAL from 0.75, HIGH from 0.55, MEDIUM from 0.30, LOW below |
| Trust score | `round(100 · (1 - risk))` |
| Confidence | `(0.4 + 0.6 · abs(2·risk - 1)) · sqrt(coverage)`, times 0.6 when the image detectors contradict each other |
| Verdict | *likely AI-generated* when P(AI) ≥ 0.60; *likely manipulated* when risk ≥ 0.55; *likely authentic* only when risk ≤ 0.30, confidence ≥ 0.3 and a detector other than the LLM (the classifier or the reconstruction test) puts P(AI) below 0.5; otherwise *inconclusive* |

A short narrative is written by an LLM when one is available (it is told not to change
the verdict or the numbers) and by a deterministic template otherwise. The EXIF and
geolocation report is shown next to the verdict but is not part of the fused score.

Two things to keep in mind when reading a result:

- **The thresholds are priors, not fitted values.** The PSNR centre and scale, the
  feature centres of the voice model and the axis weights come from published
  benchmarks and the literature, not from a labelled corpus. Fit the reconstruction
  thresholds on images that look like your traffic with
  `python scripts/calibrate_thresholds.py --real data/real --ai data/ai`, which reports
  the AUC and the `TRUSTCHECK_VAE_PSNR_CENTER` and `TRUSTCHECK_VAE_PSNR_SCALE` values to
  set.
- **A verdict is evidence, not proof.** Detectors can be fooled by re-compression,
  screenshots, resizing, new generators or deliberate attacks, and an LLM can be wrong
  with confidence. Read the per-axis evidence, and treat *inconclusive* as an answer.

![Detection math: four detectors, log-odds fusion, noisy-OR visual axis, axis pooling and the outputs](docs/diagrams/detection-math.svg)

## Architecture

![System architecture: clients, FastAPI middleware, routers, pipeline runtime, analysis axes, scoring engine and external services](docs/diagrams/architecture.svg)

A request passes through CORS, a request-id and security-header layer, a body-size cap
and a per-IP rate limit before it reaches a router; the API key, when one is configured,
is checked per route. Routers hand work to `pipeline.Runtime`, which owns a thread pool,
a semaphore that bounds concurrent analyses, a TTL + LRU result cache keyed by the file
hash and inputs, and the background tasks that save results to Supabase. Blocking
analyzers run in the pool with the caller's request id, so log lines stay traceable.

The image flow, including the timeouts and what happens when an axis fails:

![Image analysis flow with per-axis timeouts, fallbacks, scoring and caching](docs/diagrams/image-pipeline.svg)

Every axis runs concurrently with its own timeout (90 s by default). An axis that times
out or fails returns a fallback and is listed in `task_errors`, and scoring treats it as
missing evidence. If scoring itself times out, it is retried without the narrative LLM,
and failing that a deterministic fallback is used. `/report/certificate` runs the same
pipeline, reusing cached axis results, and renders the PDF from it.

The diagram sources are editable Excalidraw scenes in [`docs/diagrams/`](docs/diagrams/).

## Quick start

**Docker** (the full product, UI included):

```bash
docker compose up --build
```

Then open <http://localhost:8000/ui/>; the API docs are at <http://localhost:8000/docs>.
Copy `.env.example` to `.env` first to add provider keys. Without any key the local
detectors (reconstruction test, ELA, EXIF, voice and video analysis) still run, and the
provider-backed checks report themselves as unavailable. Model weights are downloaded
on first use and kept in the `hf-cache` volume. For an API-only image without PyTorch:
`docker build --build-arg INSTALL_ML=false -t trustcheck:slim .`

**Local development** (Python 3.11 or 3.12, Node.js 20+ for the UI):

```bash
python3 -m venv .venv && source .venv/bin/activate
make install        # CPU-only PyTorch + requirements.txt (make install-dev adds test and lint tools)
cp .env.example .env
make frontend       # builds frontend/out, served at /ui
make dev            # http://127.0.0.1:8000 with auto-reload
```

`make help` lists every target. Windows (PowerShell), GPU builds and troubleshooting
are covered in [README_RUN.md](README_RUN.md).

To see which keys are set (values are never printed) and smoke-test a running server:

```bash
python scripts/check_env.py
python scripts/smoke_api.py --base-url http://127.0.0.1:8000
```

## Configuration

Every setting is an environment variable or a line in `.env`; real environment
variables win over `.env`. These are the ones most deployments touch. `.env.example`
lists the rest with their defaults.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` | empty | LLM providers: Groq for fast text, DeepSeek for reasoning, OpenRouter for vision |
| `HF_API_KEY` (or `HF_TOKEN`) | empty | Hugging Face Inference API for the image classifiers |
| `GOOGLE_API_KEY` | empty | Google Fact Check Tools API |
| `SUPABASE_URL`, `SUPABASE_KEY` | empty | Analysis history and stored PDFs; empty disables storage |
| `TRUSTCHECK_API_KEY` | empty | Require `X-API-Key` or `Authorization: Bearer` on analysis routes |
| `API_KEY_PROTECT_READS` | `true` | Also require the key for `/history` and `/analysis/{sha256}` |
| `ALLOWED_ORIGINS` | localhost:3000 and :8000 | CORS allow-list, comma-separated |
| `TRUST_PROXY_HEADERS` | `false` | Use `X-Forwarded-For` for rate limiting; only behind a proxy you control |
| `PUBLIC_BASE_URL` | empty | Base URL for the certificate's QR code (`/analysis/{sha256}`) |
| `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_BURST` | `30`, `10` | Token bucket per client IP on `POST /analyze*` and `/report*`; `0` disables it |
| `MAX_IMAGE_MB`, `MAX_AUDIO_MB`, `MAX_VIDEO_MB` | `15`, `25`, `100` | Upload size limits |
| `AXIS_TIMEOUT_SECONDS` | `90` | Per-axis timeout, and the longest wait for an analysis slot |
| `MAX_CONCURRENT_ANALYSES` | `4` | Analyses running at once; extra requests wait, then get `503` |
| `CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES` | `600`, `128` | In-memory result cache |
| `SOURCE_FETCH_ENABLED` | `false` | Fetch the source URL for the credibility check (SSRF-guarded) |
| `PRELOAD_MODELS` | `true` | Warm the VAE and audio models in the background at startup |
| `TRUSTCHECK_VAE_PSNR_CENTER`, `TRUSTCHECK_VAE_PSNR_SCALE` | `27.0`, `1.5` | Reconstruction-test thresholds; set them from `scripts/calibrate_thresholds.py` |
| `TRUSTCHECK_W_LLM`, `TRUSTCHECK_W_MATH` | `0.30`, `0.70` | Weight of the vision LLM against the math detectors in axis A |

Other `TRUSTCHECK_*` variables tune the detectors (tile and patch sizes, ELA cut-offs,
model ids, the per-frame LLM for video); each module's docstring lists its own.

## API

Interactive documentation is served at `/docs`, the schema at `/openapi.json`.

| Method and path | What it does |
| --- | --- |
| `POST /analyze/image` | Full image analysis with the fused verdict. Fields: `image`, optional `claim`, `source_name`, `source_url`, `claimed_location`, `fast` |
| `POST /report/certificate` | The same analysis as a PDF certificate |
| `POST /analyze/voice` | Synthetic-voice detection. Field: `audio` |
| `POST /analyze/video` | Frame-by-frame video analysis. Fields: `video`, `interval_sec` (0.25 to 60) |
| `POST /analyze/batch` | Authenticity (and context, when `claim` is given) for several `images` |
| `POST /analyze/authenticity`, `/context`, `/fact-check`, `/geolocation`, `/credibility`, `/heatmap` | One axis on its own |
| `GET /history` | Recent analyses (needs Supabase) |
| `GET /analysis/{sha256}` | A stored analysis by file hash |
| `GET /health` | Liveness, no external calls |
| `GET /status` | Configured providers, storage, limits and cache statistics |

`fast=true` runs only the authenticity detectors and ELA.

```bash
curl -s http://127.0.0.1:8000/analyze/image \
  -F "image=@photo.jpg" \
  -F "claim=Flooded street in Tunis, March 2026" \
  -F "source_url=https://example.com/post/123"
```

A trimmed response (the full axis reports, the timings and the heatmap are left out):

```json
{
  "filename": "photo.jpg",
  "sha256": "9f2c41e7d03a58b16c2e0f94...",
  "verdict": "likely_ai_generated",
  "risk_level": "CRITICAL",
  "risk_score": 0.85,
  "trust_score": 15,
  "confidence": 0.82,
  "reasoning": "Risk level CRITICAL (85%, trust score 15/100): the image is likely AI-generated, with the decisive signal being AI generation fingerprints in pixel analysis. ...",
  "synthesis": {
    "axis_scores": { "visual": 0.834, "context": 0.85, "source": 0.65 },
    "axis_weights_used": { "visual": 0.6, "context": 0.25, "source": 0.15 },
    "decisive_factor": "AI generation fingerprints in pixel analysis",
    "visual_conflict": false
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

Here the pooled risk is about 0.82, and the decisive-evidence floor lifts it to the
context axis' 0.85, because the claim does not match the picture.

Errors share one shape and carry the request id that also appears in the logs and in
the `X-Request-ID` header:

```json
{ "error": { "code": "payload_too_large", "message": "'image' exceeds the 15 MB limit for image files.", "request_id": "..." } }
```

## Security model

What the server does:

- **Input limits.** A body-size cap rejects oversized requests by `Content-Length` and
  again while streaming. Each upload is read with its own size cap and identified by its
  magic bytes, not by its file name or content type, and images are checked against a
  pixel limit to stop decompression bombs. Text fields have length caps and reject NUL
  bytes. Analyzers only ever see a server-chosen file name.
- **SSRF guard.** `source_url` must be public `http(s)` without credentials, internal
  host names or unusual numeric host forms. When source fetching is enabled, every
  resolved address must be publicly routable, the connection goes to the exact address
  that was validated (so DNS rebinding cannot swap it), each redirect is validated again
  (three at most), and time and size are capped. Nominatim is called at a fixed base URL
  with a one request per second throttle.
- **Abuse limits.** A per-IP token bucket on the compute endpoints (`429` with
  `Retry-After`; a batch is charged per image), a semaphore on concurrent analyses
  (`503` when the queue is full), and per-axis timeouts so a slow provider cannot pin a
  worker.
- **Optional API key.** With `TRUSTCHECK_API_KEY` set, analysis routes need the key,
  compared in constant time; reads of stored analyses need it too unless
  `API_KEY_PROTECT_READS=false`.
- **Headers and CSP.** Responses carry `X-Content-Type-Options: nosniff`,
  `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`,
  `Cross-Origin-Opener-Policy`, a restrictive `Permissions-Policy` and a request id;
  API responses are `Cache-Control: no-store`. CORS is an explicit allow-list without
  credentials. The static UI ships a strict Content-Security-Policy whose inline scripts
  are allowed by SHA-256 hash, not by `'unsafe-inline'`.
- **Prompt injection.** Claims, source names, locations and fetched page snippets are
  wrapped in random per-call markers, with a fixed policy telling the model to treat
  them as data. Every field of a model reply is parsed and coerced to the expected type,
  range and vocabulary, so a manipulated reply cannot add keys, oversized strings or
  out-of-range scores. The LLM's probability is capped before fusion, so it cannot
  outvote the specialist detectors, and since text inside an image can steer a vision
  model, the LLM alone can never produce a *likely authentic* verdict.
- **Storage.** Supabase tables have Row Level Security enabled and forced, with no
  policies for the `anon` and `authenticated` roles and their privileges revoked, so a
  leaked anon key reads nothing. The server uses the service-role key, which must stay
  on the server. PDFs go to a private bucket. Certificate text is normalised and
  length-capped before rendering.
- **Container.** Non-root user, read-only root filesystem, all capabilities dropped,
  `no-new-privileges`, proxy headers trusted only from `FORWARDED_ALLOW_IPS`.

What it does not do (yet):

- There are no user accounts. The API key is one shared secret, and anyone who holds it
  can read every stored analysis. `/health` and `/status` are always open; `/status`
  shows which providers are configured and recent provider fallback messages.
- The rate limiter lives in memory, per process. With several workers each one has its
  own budget, and behind a reverse proxy you must set `TRUST_PROXY_HEADERS=true`, and
  only then, or every client shares the proxy's address.
- The app does not terminate TLS. Put it behind a reverse proxy for anything public.
- Uploaded images and claims are sent to the providers you configure (OpenRouter,
  Hugging Face, Groq, DeepSeek, Google), and GPS coordinates to Nominatim. Leave
  providers unconfigured for media you are not allowed to share with them.
- Uploads are validated, not scanned for malware, and the forensic results can be
  attacked like any detector (see [How it decides](#how-it-decides)).
- A timed-out analysis thread cannot be killed in Python. It finishes in the background,
  and the semaphore stops such work from piling up.

## Testing and CI

```bash
make install-dev
make test        # pytest without the integration and network tests, with coverage
make lint        # ruff check + ruff format --check
make audit       # pip-audit, npm audit (production deps), bandit
cd frontend && npm run typecheck && npm run lint
```

The tests cover the API contract and error shapes, input limits, the SSRF guard and the
other security helpers, the scoring engine, and the numerical core of every detector
(log-odds fusion, ELA block statistics, VAE reconstruction statistics, voice
perturbation measures, video aggregation). Tests that need a running server or outbound
network are marked `integration` and `network` and skipped by default.
`pre-commit install` adds ruff, gitleaks and file hygiene checks before each commit.

![Build, deployment and CI: multi-stage Docker build, compose hardening, GitHub Actions jobs, CodeQL and Dependabot](docs/diagrams/deployment.svg)

On GitHub, `ci.yml` runs on pushes to `main` or `master`, on pull requests and on
demand: ruff; pytest on Python 3.11 and 3.12 with CPU PyTorch; the frontend typecheck,
lint and static build; a Docker build that is started read-only and must answer
`/health` as a non-root user; and security scans (pip-audit on the resolved dependency
tree, npm audit, bandit, gitleaks over the full history). `codeql.yml` runs CodeQL with
the security-extended queries for Python and JavaScript/TypeScript on every push and
pull request and once a week. Dependabot opens grouped weekly updates for pip, npm,
GitHub Actions and the Docker base images.

## Project layout

```
app.py                       FastAPI app: middleware, routes, error handling, UI mount
pipeline.py                  Runtime (thread pool, slots, cache, background tasks), image pipeline
scoring.py                   fusion of the axes into risk, trust score, confidence, verdict, narrative
forensics_math.py            log-odds fusion, robust statistics, image decoding, JPEG quality estimate
authenticity.py              axis A: vision LLM + math detectors
latent_manifold_detector.py  VAE reconstruction test and Hugging Face classifier
heatmap.py                   Error Level Analysis and the heatmap figure
voice_analyzer.py            synthetic-voice detection
video_analyzer.py            keyframe sampling and temporal aggregation
context.py                   B.1 image vs. claim
fact_check.py                B.2 Google Fact Check + LLM plausibility
geolocation.py               B.3 EXIF forensics, Nominatim, distance to the claimed place
credibility.py               C source credibility and domain forensics
llm_router.py                provider routing, fallbacks, retries, deadlines
llm_guard.py                 untrusted-text wrapping and model-output validation
security.py                  SSRF-safe URL handling, upload sniffing, safe file names
ratelimit.py, cache.py       token bucket, TTL + LRU cache
config.py, schemas.py        settings from the environment, API models
database.py                  Supabase persistence (schema in supabase_schema.sql)
certificate.py               PDF certificate with QR code
frontend/                    Next.js UI (app/, components/, hooks/, lib/), exported to frontend/out
scripts/                     check_env, smoke_api, calibrate_thresholds
tests/                       pytest suite
docs/                        banner and Excalidraw diagrams
Dockerfile, docker-compose.yml, Makefile, run.ps1, .github/
```

## Roadmap

Roadmap: see [docs/ROADMAP.md](docs/ROADMAP.md).

## Credits

TrustCheck started at the MenaCraft Hackathon 2026 as the project of the
menacraft-team-trustcheck team, and has been developed further since.

The reconstruction test follows Ricker, Lukovnikov and Fischer, *AEROBLADE:
Training-Free Detection of Latent Diffusion Images Using Autoencoder Reconstruction
Error* (CVPR 2024). The voice measures follow the Praat definitions of jitter and
shimmer and Boersma's (1993) autocorrelation HNR.
