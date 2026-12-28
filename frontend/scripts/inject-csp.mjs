// Adds a strict Content-Security-Policy <meta> tag to every exported HTML file.
//
// A static export cannot use per-request nonces, so each inline bootstrap
// script Next.js emits is allowed by its SHA-256 hash instead of
// 'unsafe-inline'. Run after `next build` (the npm build script does this).
import { createHash } from "node:crypto"
import { readdir, readFile, writeFile } from "node:fs/promises"
import path from "node:path"
import { fileURLToPath } from "node:url"

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..")
const outDir = path.join(root, "out")

function apiOrigin() {
  const raw = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").trim()
  if (!raw) return null
  try {
    const url = new URL(raw)
    if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error("bad protocol")
    return url.origin
  } catch {
    console.error(`inject-csp: NEXT_PUBLIC_API_BASE_URL is not a valid http(s) URL: ${raw}`)
    process.exit(1)
  }
}

async function htmlFiles(dir) {
  const entries = await readdir(dir, { withFileTypes: true })
  const nested = await Promise.all(
    entries.map((e) => {
      const p = path.join(dir, e.name)
      if (e.isDirectory()) return htmlFiles(p)
      return e.name.endsWith(".html") ? [p] : []
    }),
  )
  return nested.flat()
}

const INLINE_SCRIPT = /<script(?![^>]*\bsrc=)([^>]*)>([\s\S]*?)<\/script>/gi

function policy(hashes, origin) {
  const connect = ["'self'", origin].filter(Boolean).join(" ")
  return [
    "default-src 'self'",
    `script-src 'self' ${hashes.map((h) => `'sha256-${h}'`).join(" ")}`.trim(),
    // React writes style attributes for meters and the timeline; no inline <style> blocks are allowed to load code.
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "media-src 'self' blob:",
    "font-src 'self'",
    `connect-src ${connect}`,
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "worker-src 'none'",
    "manifest-src 'self'",
  ].join("; ")
}

const files = await htmlFiles(outDir).catch(() => [])
if (files.length === 0) {
  console.error("inject-csp: no HTML found in out/. Run `next build` first.")
  process.exit(1)
}

const origin = apiOrigin()
for (const file of files) {
  let html = await readFile(file, "utf8")
  html = html.replace(/<meta http-equiv="Content-Security-Policy"[^>]*>/i, "")
  const hashes = new Set()
  for (const m of html.matchAll(INLINE_SCRIPT)) {
    const attrs = m[1]
    if (/type="application\/(ld\+)?json"/i.test(attrs)) continue
    hashes.add(createHash("sha256").update(m[2], "utf8").digest("base64"))
  }
  const csp = policy([...hashes], origin)
  const tag = `<meta http-equiv="Content-Security-Policy" content="${csp.replace(/"/g, "&quot;")}"/>`
  // Must precede every script and stylesheet, so place it right after <meta charset>.
  const charset = /<meta charset="[^"]*"\s*\/?>/i
  html = charset.test(html) ? html.replace(charset, (m) => `${m}${tag}`) : html.replace(/<head[^>]*>/i, (m) => `${m}${tag}`)
  await writeFile(file, html)
  console.log(`inject-csp: ${path.relative(root, file)} (${hashes.size} inline scripts hashed)`)
}
