import type { AnyReport, RiskLevel } from "./types"

export const RISK_LEVELS: readonly RiskLevel[] = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

export interface Assessment {
  level: RiskLevel | null
  /** 0-100, higher means more trustworthy. */
  trust: number | null
  /** 0-1, higher means more suspicious. */
  risk: number | null
  verdict: string | null
  confidence: number | null
}

export function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v)
}

/** The first argument that is a finite number, else null. */
export function firstNum(...values: unknown[]): number | null {
  for (const v of values) if (isNum(v)) return v
  return null
}

export function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v))
}

function asLevel(v: unknown): RiskLevel | null {
  if (typeof v !== "string") return null
  const up = v.trim().toUpperCase()
  if (up === "MODERATE") return "MEDIUM"
  return (RISK_LEVELS as readonly string[]).includes(up) ? (up as RiskLevel) : null
}

/** Same thresholds as the backend (scoring.RISK_LEVEL_THRESHOLDS). */
export function levelFromRisk(risk: number): RiskLevel {
  if (risk >= 0.75) return "CRITICAL"
  if (risk >= 0.55) return "HIGH"
  if (risk >= 0.3) return "MEDIUM"
  return "LOW"
}

function levelFromVerdict(verdict: string | null): RiskLevel | null {
  switch (verdict) {
    case "likely_ai_generated":
    case "likely_manipulated":
      return "HIGH"
    case "likely_authentic":
      return "LOW"
    default:
      return null
  }
}

function build(fields: {
  level?: unknown
  trust?: unknown
  risk?: unknown
  verdict?: unknown
  confidence?: unknown
}): Assessment {
  const verdict = typeof fields.verdict === "string" && fields.verdict ? fields.verdict : null
  const risk = isNum(fields.risk) ? clamp01(fields.risk) : null
  let trust = isNum(fields.trust) ? Math.round(Math.min(100, Math.max(0, fields.trust))) : null
  if (trust === null && risk !== null) trust = Math.round((1 - risk) * 100)
  const level = asLevel(fields.level) ?? (risk !== null ? levelFromRisk(risk) : levelFromVerdict(verdict))
  const confidence = isNum(fields.confidence) ? clamp01(fields.confidence) : null
  return { level, trust, risk, verdict, confidence }
}

/** One assessment for any report, preferring what the backend decided. */
export function assess(report: AnyReport): Assessment {
  switch (report.kind) {
    case "image": {
      const d = report.data
      const s = d.synthesis ?? {}
      return build({
        level: d.risk_level ?? s.risk_level,
        trust: d.trust_score ?? s.trust_score,
        risk: d.risk_score ?? s.risk_score ?? d.ai_score,
        verdict: d.verdict ?? s.verdict,
        confidence: s.confidence,
      })
    }
    // Voice and video carry the same top-level risk fields as images; older
    // stored results only have the raw scores. A null ai_score means "not
    // scored" and is skipped rather than read as zero risk.
    case "audio": {
      const d = report.data
      return build({
        level: d.risk_level,
        trust: d.trust_score,
        risk: firstNum(d.risk_score, d.ai_score),
        verdict: d.verdict,
        confidence: d.confidence,
      })
    }
    case "video": {
      const d = report.data
      return build({
        level: d.risk_level,
        trust: d.trust_score,
        risk: firstNum(d.risk_score, d.ai_score, d.aggregate_ai_score, d.average_ai_score),
        verdict: d.verdict ?? d.overall_verdict,
      })
    }
    case "batch":
      return { level: null, trust: null, risk: null, verdict: null, confidence: null }
  }
}

export const LEVEL_COPY: Record<RiskLevel, { title: string; advice: string }> = {
  CRITICAL: {
    title: "Critical risk",
    advice: "Strong signs this media is synthetic or altered. Do not publish it as genuine.",
  },
  HIGH: {
    title: "High risk",
    advice: "Several signals point to manipulation. Verify with the original source before use.",
  },
  MEDIUM: {
    title: "Medium risk",
    advice: "The signals disagree. Treat it as unverified and look for corroboration.",
  },
  LOW: {
    title: "Low risk",
    advice: "No significant signs of generation or editing were found.",
  },
}

const VERDICT_LABELS: Record<string, string> = {
  likely_ai_generated: "Likely AI-generated",
  likely_manipulated: "Likely manipulated",
  likely_authentic: "Likely authentic",
  inconclusive: "Inconclusive",
  likely_true: "Likely true",
  likely_false: "Likely false",
  no_gps_data: "No GPS data",
  no_claim: "No claim given",
  highly_credible: "Highly credible",
  low_credibility: "Low credibility",
}

export function formatVerdict(v: unknown): string {
  if (typeof v !== "string" || !v) return "Not assessed"
  const known = VERDICT_LABELS[v]
  if (known) return known
  const words = v.replace(/[_-]+/g, " ").trim().toLowerCase()
  return words.charAt(0).toUpperCase() + words.slice(1)
}

export type Tone = "good" | "warn" | "bad" | "neutral"

const GOOD = new Set(["likely_authentic", "consistent", "likely_true", "credible", "highly_credible", "match", "authentic"])
const BAD = new Set([
  "likely_ai_generated",
  "likely_manipulated",
  "inconsistent",
  "likely_false",
  "low_credibility",
  "mismatch",
  "ai_generated",
  "manipulated",
  "error",
])
const WARN = new Set(["inconclusive", "uncertain", "mixed", "questionable", "unverifiable", "partial", "suspicious"])

export function toneOf(v: unknown): Tone {
  if (typeof v !== "string") return "neutral"
  if (GOOD.has(v)) return "good"
  if (BAD.has(v)) return "bad"
  if (WARN.has(v)) return "warn"
  return "neutral"
}

export function toneOfLevel(level: RiskLevel | null): Tone {
  if (level === "CRITICAL" || level === "HIGH") return "bad"
  if (level === "MEDIUM") return "warn"
  if (level === "LOW") return "good"
  return "neutral"
}

/** Tone for a 0-1 suspicion value. */
export function toneOfRisk(risk: number | null | undefined): Tone {
  if (!isNum(risk)) return "neutral"
  return toneOfLevel(levelFromRisk(risk))
}

export function pct(v: unknown, digits = 0): string {
  if (!isNum(v)) return "–"
  return `${(clamp01(v) * 100).toFixed(digits)}%`
}

export function num(v: unknown, digits = 3): string {
  if (!isNum(v)) return "–"
  return Number.isInteger(v) ? String(v) : v.toFixed(digits)
}

/** Readable name for a backend task key such as `fact_check`. */
export function axisName(key: string): string {
  const names: Record<string, string> = {
    authenticity: "AI-generation detector",
    heatmap: "Error level analysis",
    _heatmap_raw: "Error level analysis",
    geolocation: "EXIF and location",
    context: "Claim vs. image",
    fact_check: "Fact check",
    credibility: "Source credibility",
    visual: "Pixels",
    source: "Source",
  }
  return names[key] ?? formatVerdict(key)
}
