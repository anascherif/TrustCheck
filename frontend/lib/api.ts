import type {
  BatchAnalysis,
  HistoryResponse,
  ImageAnalysis,
  StatusResponse,
  StoredAnalysis,
  VideoAnalysis,
  VoiceAnalysis,
} from "./types"

/**
 * API origin. Empty by default so requests go to the same origin that served
 * the UI (FastAPI mounts the export at /ui). NEXT_PUBLIC_API_BASE_URL is
 * inlined at build time and overrides it, e.g. for `next dev`.
 */
export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").trim().replace(/\/+$/, "")

export function apiUrl(path: string): string {
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`
}

export type ApiErrorKind =
  | "network"
  | "aborted"
  | "timeout"
  | "too_large"
  | "unsupported_type"
  | "rate_limited"
  | "not_found"
  | "bad_request"
  | "server"
  | "bad_response"

export class ApiError extends Error {
  readonly kind: ApiErrorKind
  readonly status?: number
  readonly code?: string
  readonly retryAfterSec?: number

  constructor(
    kind: ApiErrorKind,
    message: string,
    opts: { status?: number; code?: string; retryAfterSec?: number } = {},
  ) {
    super(message)
    this.name = "ApiError"
    this.kind = kind
    this.status = opts.status
    this.code = opts.code
    this.retryAfterSec = opts.retryAfterSec
  }
}

export function isAbort(err: unknown): boolean {
  return err instanceof ApiError && err.kind === "aborted"
}

const MAX_SERVER_MESSAGE = 300

/** Pulls a human-readable message out of either error shape the API uses. */
function extractServerMessage(body: unknown): { message?: string; code?: string } {
  if (!body || typeof body !== "object") return {}
  const b = body as Record<string, unknown>
  const err = b.error ?? b.detail
  if (typeof err === "string") return { message: err }
  if (err && typeof err === "object" && !Array.isArray(err)) {
    const e = err as Record<string, unknown>
    return {
      message: typeof e.message === "string" ? e.message : undefined,
      code: typeof e.code === "string" ? e.code : undefined,
    }
  }
  // FastAPI validation errors: {"detail": [{"msg": "..."}]}
  if (Array.isArray(err) && err.length > 0) {
    const first = err[0] as Record<string, unknown>
    if (typeof first?.msg === "string") return { message: first.msg }
  }
  return {}
}

function clip(text: string): string {
  const t = text.trim()
  return t.length > MAX_SERVER_MESSAGE ? `${t.slice(0, MAX_SERVER_MESSAGE)}…` : t
}

function parseRetryAfter(value: string | null): number | undefined {
  if (!value) return undefined
  const seconds = Number(value)
  if (Number.isFinite(seconds) && seconds >= 0) return Math.ceil(seconds)
  const date = Date.parse(value)
  if (!Number.isNaN(date)) return Math.max(0, Math.ceil((date - Date.now()) / 1000))
  return undefined
}

async function errorFromResponse(res: Response): Promise<ApiError> {
  let body: unknown = undefined
  try {
    const text = await res.text()
    try {
      body = JSON.parse(text)
    } catch {
      body = text ? { error: text } : undefined
    }
  } catch {
    /* body unreadable: fall through to the status-based message */
  }
  const { message: serverMsg, code } = extractServerMessage(body)
  const detail = serverMsg ? clip(serverMsg) : undefined
  const status = res.status

  if (status === 413) {
    return new ApiError("too_large", "The file is larger than the server accepts. Try a smaller or compressed copy.", { status, code })
  }
  if (status === 415) {
    return new ApiError("unsupported_type", detail ?? "The server does not accept this file type.", { status, code })
  }
  if (status === 429) {
    const retryAfterSec = parseRetryAfter(res.headers.get("Retry-After"))
    const wait = retryAfterSec ? ` Try again in ${retryAfterSec} s.` : " Wait a moment and try again."
    return new ApiError("rate_limited", `Too many analyses in a short time.${wait}`, { status, code, retryAfterSec })
  }
  if (status === 404) {
    return new ApiError("not_found", detail ?? "Nothing was found for this request.", { status, code })
  }
  if (status === 408 || status === 504) {
    return new ApiError("timeout", "The analysis took too long and was stopped by the server. Try quick scan or a smaller file.", { status, code })
  }
  if (status === 503 && code === "feature_unavailable") {
    // e.g. voice analysis on a server installed without the ML extras
    return new ApiError("server", detail ?? "This analysis is not available on this server.", { status, code })
  }
  if (status >= 400 && status < 500) {
    return new ApiError("bad_request", detail ?? `The server rejected the request (${status}).`, { status, code })
  }
  return new ApiError(
    "server",
    detail ? `The forensics engine failed: ${detail}` : `The forensics engine failed (${status}). Try again shortly.`,
    { status, code },
  )
}

interface RequestOptions {
  method?: "GET" | "POST"
  body?: FormData
  signal?: AbortSignal
  timeoutMs?: number
}

const DEFAULT_TIMEOUT_MS = 5 * 60 * 1000

async function send(path: string, opts: RequestOptions): Promise<Response> {
  const controller = new AbortController()
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, opts.timeoutMs ?? DEFAULT_TIMEOUT_MS)
  const onAbort = () => controller.abort()
  if (opts.signal) {
    if (opts.signal.aborted) controller.abort()
    else opts.signal.addEventListener("abort", onAbort, { once: true })
  }

  try {
    const res = await fetch(apiUrl(path), {
      method: opts.method ?? "GET",
      body: opts.body,
      signal: controller.signal,
      credentials: "same-origin",
      headers: { Accept: "application/json, application/pdf" },
    })
    if (!res.ok) throw await errorFromResponse(res)
    return res
  } catch (err) {
    if (err instanceof ApiError) throw err
    if (controller.signal.aborted) {
      if (timedOut) throw new ApiError("timeout", "No answer from the server in time. Try quick scan or a smaller file.")
      throw new ApiError("aborted", "Analysis cancelled.")
    }
    throw new ApiError(
      "network",
      "Can't reach the TrustCheck server. Check that it is running and that you are online.",
    )
  } finally {
    clearTimeout(timer)
    opts.signal?.removeEventListener("abort", onAbort)
  }
}

async function requestJson<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const res = await send(path, opts)
  let data: unknown
  try {
    data = await res.json()
  } catch {
    throw new ApiError("bad_response", "The server sent a reply that could not be read.", { status: res.status })
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    throw new ApiError("bad_response", "The server sent an unexpected reply.", { status: res.status })
  }
  // Some handlers report failures inside a 200 body.
  const embedded = (data as Record<string, unknown>).error
  if (embedded) {
    const { message } = extractServerMessage(data)
    throw new ApiError("server", message ? `The forensics engine failed: ${clip(message)}` : "The forensics engine failed.", {
      status: res.status,
    })
  }
  return data as T
}

// ── Request payloads ─────────────────────────────────────────

export interface ImageContext {
  claim: string
  sourceName: string
  sourceUrl: string
  claimedLocation: string
}

function imageForm(file: File, ctx: ImageContext, fast?: boolean): FormData {
  const form = new FormData()
  form.append("image", file)
  form.append("claim", ctx.claim.trim())
  form.append("source_name", ctx.sourceName.trim())
  form.append("source_url", ctx.sourceUrl.trim())
  form.append("claimed_location", ctx.claimedLocation.trim())
  if (fast !== undefined) form.append("fast", fast ? "true" : "false")
  return form
}

// ── Endpoints ────────────────────────────────────────────────

export function analyzeImage(file: File, ctx: ImageContext, fast: boolean, signal?: AbortSignal) {
  return requestJson<ImageAnalysis>("/analyze/image", { method: "POST", body: imageForm(file, ctx, fast), signal })
}

export async function analyzeVoice(file: File, signal?: AbortSignal) {
  const form = new FormData()
  form.append("audio", file)
  const data = await requestJson<VoiceAnalysis>("/analyze/voice", { method: "POST", body: form, signal })
  if (data.verdict === "error") {
    throw new ApiError("server", data.details ? `Voice analysis failed: ${clip(data.details)}` : "Voice analysis failed.")
  }
  return data
}

export function analyzeVideo(file: File, intervalSec: number, signal?: AbortSignal) {
  const form = new FormData()
  form.append("video", file)
  form.append("interval_sec", String(intervalSec))
  return requestJson<VideoAnalysis>("/analyze/video", { method: "POST", body: form, signal, timeoutMs: 10 * 60 * 1000 })
}

export function analyzeBatch(files: File[], claim: string, signal?: AbortSignal) {
  const form = new FormData()
  for (const f of files) form.append("images", f)
  form.append("claim", claim.trim())
  return requestJson<BatchAnalysis>("/analyze/batch", { method: "POST", body: form, signal, timeoutMs: 10 * 60 * 1000 })
}

export async function downloadCertificate(file: File, ctx: ImageContext, signal?: AbortSignal): Promise<Blob> {
  const res = await send("/report/certificate", { method: "POST", body: imageForm(file, ctx), signal })
  const blob = await res.blob()
  const type = res.headers.get("Content-Type") ?? blob.type
  if (!type.includes("pdf")) {
    throw new ApiError("bad_response", "The server did not return a PDF certificate.")
  }
  return blob
}

export function getStatus(signal?: AbortSignal) {
  return requestJson<StatusResponse>("/status", { signal, timeoutMs: 15_000 })
}

export function getHistory(limit = 25, signal?: AbortSignal) {
  const n = Math.min(100, Math.max(1, Math.floor(limit)))
  return requestJson<HistoryResponse>(`/history?limit=${n}`, { signal, timeoutMs: 20_000 })
}

const SHA256_RE = /^[a-f0-9]{64}$/i

export function getStoredAnalysis(sha256: string, signal?: AbortSignal) {
  if (!SHA256_RE.test(sha256)) {
    return Promise.reject(new ApiError("bad_request", "That is not a valid SHA-256 fingerprint."))
  }
  return requestJson<StoredAnalysis>(`/analysis/${sha256.toLowerCase()}`, { signal, timeoutMs: 20_000 })
}
