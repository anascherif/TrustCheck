# Security policy

## Supported versions

Only the latest commit on `main` receives security fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through GitHub: open the repository's **Security** tab and choose
**Report a vulnerability**. If that option is not available, open an issue that only asks
the maintainer for a private contact, without any details of the problem.

Include what you can of the following:

- the affected endpoint, module or file;
- steps or a minimal request that reproduces the problem;
- the impact you expect (data exposure, SSRF, denial of service, verdict manipulation);
- the commit you tested against.

You should get an acknowledgement within a week. Please give the maintainer a reasonable
time to release a fix before you disclose the issue publicly.

## Scope

In scope: the FastAPI backend, the Next.js UI, the Docker image and compose file, the
Supabase schema and the CI workflows in this repository.

Out of scope:

- vulnerabilities in third-party providers (OpenRouter, Groq, DeepSeek, Hugging Face,
  Google, Supabase, Nominatim) themselves;
- detector evasion on its own, such as an image that fools a detector. Forensic
  detectors can be attacked by design, and results are evidence, not proof. A systematic bypass
  of the fusion logic or of the prompt-injection handling is in scope, though.

## Known limitations

These are documented and planned (see [docs/ROADMAP.md](docs/ROADMAP.md)), not
vulnerabilities:

- There are no per-user accounts; anyone holding the shared `TRUSTCHECK_API_KEY` can read
  every stored analysis, and the API is open when the key is unset.
- PDF certificates are not cryptographically signed.
- Rate limits are kept in memory per process.
- The application does not terminate TLS; run it behind a reverse proxy.

## Deployment checklist

- Set `TRUSTCHECK_API_KEY` for any deployment reachable by others.
- Keep the Supabase service-role key on the server and apply `supabase_schema.sql` so
  Row Level Security is enforced.
- Set `TRUST_PROXY_HEADERS=true` only behind a reverse proxy you control.
- Leave providers unconfigured for media you are not allowed to share with them.
