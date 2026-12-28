import type { AnyReport, BatchAnalysis, ImageAnalysis, StoredAnalysis, VideoAnalysis, VoiceAnalysis } from "./types"

function asObject(v: unknown): Record<string, unknown> | null {
  if (typeof v === "string") {
    try {
      return asObject(JSON.parse(v))
    } catch {
      return null
    }
  }
  return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null
}

/** Rebuilds a report from a stored record, or null when it can't be shown. */
export function reportFromStored(stored: StoredAnalysis): AnyReport | null {
  const results = asObject(stored.results)
  if (!results) return null
  const withHash = { sha256: stored.file_hash, filename: stored.filename, ...results }
  switch (stored.analysis_type) {
    case "image":
      return { kind: "image", data: withHash as ImageAnalysis }
    case "audio":
    case "voice":
      return { kind: "audio", data: withHash as VoiceAnalysis }
    case "video":
      return { kind: "video", data: withHash as VideoAnalysis }
    case "batch":
      // Batch items are stored one row per image.
      return { kind: "batch", data: { results: [withHash], total: 1 } as BatchAnalysis }
    default:
      if ("synthesis" in results || "heatmap" in results) return { kind: "image", data: withHash as ImageAnalysis }
      return null
  }
}

export function kindLabel(type: string | undefined): string {
  switch (type) {
    case "image":
      return "Image"
    case "audio":
    case "voice":
      return "Audio"
    case "video":
      return "Video"
    case "batch":
      return "Batch image"
    default:
      return "File"
  }
}
