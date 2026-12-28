/**
 * Guards for server-provided values that end up in attributes. Text from the
 * backend (and from the LLMs behind it) is only ever rendered as React text
 * nodes; these helpers cover the two places where it becomes a URL.
 */

const BASE64_RE = /^[A-Za-z0-9+/]+={0,2}$/
/** ~15 MB of decoded image data is far beyond any legitimate overlay. */
const MAX_BASE64_LENGTH = 20 * 1024 * 1024

export type SafeImageMime = "image/png" | "image/jpeg"

/**
 * Turns a raw base64 payload into a data: URL, or returns null when it is not
 * well-formed base64 for one of the allowed image types. A full data: URL is
 * also accepted if its declared type is allowed.
 */
export function safeDataImage(raw: unknown, allowed: readonly SafeImageMime[] = ["image/png"]): string | null {
  if (typeof raw !== "string" || raw.length === 0) return null
  let mime: string = allowed[0]
  let payload = raw.trim()

  const prefixed = /^data:(image\/(?:png|jpeg));base64,/i.exec(payload)
  if (prefixed) {
    mime = prefixed[1].toLowerCase()
    payload = payload.slice(prefixed[0].length)
  } else if (payload.startsWith("data:")) {
    return null
  }
  if (!allowed.includes(mime as SafeImageMime)) return null

  payload = payload.replace(/\s+/g, "")
  if (payload.length < 16 || payload.length > MAX_BASE64_LENGTH || payload.length % 4 !== 0) return null
  if (!BASE64_RE.test(payload)) return null

  // Check the magic bytes so a mislabeled blob never reaches the decoder.
  const head = payload.slice(0, 12)
  const looksPng = head.startsWith("iVBORw0KGgo")
  const looksJpeg = head.startsWith("/9j/")
  if (looksPng && allowed.includes("image/png")) return `data:image/png;base64,${payload}`
  if (looksJpeg && allowed.includes("image/jpeg")) return `data:image/jpeg;base64,${payload}`
  return null
}

/** Only absolute http(s) URLs survive; anything else (javascript:, data:, relative) is dropped. */
export function safeHttpUrl(raw: unknown): string | null {
  if (typeof raw !== "string") return null
  const value = raw.trim()
  if (!value || value.length > 2048) return null
  try {
    const url = new URL(value)
    if (url.protocol !== "http:" && url.protocol !== "https:") return null
    if (url.username || url.password) return null
    return url.toString()
  } catch {
    return null
  }
}

export function hostnameOf(raw: string): string {
  const safe = safeHttpUrl(raw)
  if (!safe) return ""
  return new URL(safe).hostname.replace(/^www\./, "")
}
