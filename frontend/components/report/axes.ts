import type { ImageContext } from "@/lib/api"

export interface PlannedAxis {
  key: string
  name: string
  /** Set when the backend will skip this axis for lack of input. */
  skipped?: string
}

export function plannedImageAxes(fast: boolean, ctx: ImageContext): PlannedAxis[] {
  const axes: PlannedAxis[] = [
    { key: "authenticity", name: "AI-generation detector" },
    { key: "heatmap", name: "Error level analysis" },
  ]
  if (fast) return axes
  const claim = ctx.claim.trim().length > 0
  const source = ctx.sourceName.trim().length > 0
  axes.push(
    { key: "geolocation", name: "EXIF and location" },
    { key: "context", name: "Claim vs. image", skipped: claim ? undefined : "No claim given" },
    { key: "fact_check", name: "Fact check", skipped: claim ? undefined : "No claim given" },
    { key: "credibility", name: "Source credibility", skipped: claim || source ? undefined : "No source or claim given" },
  )
  return axes
}

/** Timing keys use result names (`_heatmap_raw`), error keys use task names (`heatmap`). */
export function timingFor(timings: Record<string, number> | undefined, key: string): number | undefined {
  if (!timings) return undefined
  return timings[key] ?? (key === "heatmap" ? (timings._heatmap_raw ?? timings.heatmap_raw) : undefined)
}

export function errorFor(errors: Record<string, string> | undefined, key: string): string | undefined {
  if (!errors) return undefined
  return errors[key] ?? (key === "heatmap" ? errors._heatmap_raw : undefined)
}
