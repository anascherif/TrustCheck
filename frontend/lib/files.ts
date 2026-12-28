import type { MediaKind } from "./types"

const MB = 1024 * 1024

interface KindRule {
  /** MIME prefixes or exact types accepted. */
  mimes: readonly string[]
  /** Fallback when the browser reports no MIME type. */
  extensions: readonly string[]
  maxBytes: number
  /** Value for the <input accept> attribute. */
  accept: string
  label: string
  /** Short list of accepted formats for error messages. */
  types: string
}

export const MAX_BATCH_FILES = 10

/**
 * Client-side limits, equal to the backend defaults (MAX_IMAGE_MB=15,
 * MAX_AUDIO_MB=25, MAX_VIDEO_MB=100, MAX_BATCH_FILES=10 in config.py). They
 * only save a pointless upload; the server enforces its own limits and its
 * answer always wins.
 */
export const FILE_RULES: Record<MediaKind, KindRule> = {
  image: {
    mimes: ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff", "image/gif"],
    extensions: ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif"],
    maxBytes: 15 * MB,
    accept: "image/jpeg,image/png,image/webp,image/bmp,image/tiff,image/gif",
    label: "JPEG, PNG, WebP, BMP, TIFF or GIF, up to 15 MB",
    types: "a JPEG, PNG, WebP, BMP, TIFF or GIF image",
  },
  batch: {
    mimes: ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff", "image/gif"],
    extensions: ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif"],
    maxBytes: 15 * MB,
    accept: "image/jpeg,image/png,image/webp,image/bmp,image/tiff,image/gif",
    label: `Up to ${MAX_BATCH_FILES} images, 15 MB each`,
    types: "JPEG, PNG, WebP, BMP, TIFF or GIF images",
  },
  audio: {
    mimes: ["audio/"],
    extensions: ["mp3", "wav", "ogg", "oga", "m4a", "flac", "aac", "webm", "opus"],
    maxBytes: 25 * MB,
    accept: "audio/*,.mp3,.wav,.ogg,.m4a,.flac,.aac,.opus",
    label: "MP3, WAV, OGG, M4A or FLAC, up to 25 MB",
    types: "an MP3, WAV, OGG, M4A or FLAC recording",
  },
  video: {
    mimes: ["video/"],
    extensions: ["mp4", "mov", "m4v", "webm", "avi", "mkv"],
    maxBytes: 100 * MB,
    accept: "video/*,.mp4,.mov,.m4v,.webm,.avi,.mkv",
    label: "MP4, MOV, WebM, AVI or MKV, up to 100 MB",
    types: "an MP4, MOV, WebM, AVI or MKV video",
  },
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "?"
  if (bytes < 1024) return `${bytes} B`
  if (bytes < MB) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / MB).toFixed(bytes < 10 * MB ? 1 : 0)} MB`
}

function extensionOf(name: string): string {
  const dot = name.lastIndexOf(".")
  return dot >= 0 ? name.slice(dot + 1).toLowerCase() : ""
}

/** Returns a user-facing problem with the file, or null when it can be sent. */
export function checkFile(file: File, kind: MediaKind): string | null {
  const rule = FILE_RULES[kind]
  const type = file.type.toLowerCase()
  const typeOk = type
    ? rule.mimes.some((m) => (m.endsWith("/") ? type.startsWith(m) : type === m))
    : rule.extensions.includes(extensionOf(file.name))
  if (!typeOk) {
    const noun = kind === "batch" ? "image" : kind
    return `“${file.name}” isn't a supported ${noun} file. Use ${rule.types}.`
  }
  if (file.size === 0) return `“${file.name}” is empty.`
  if (file.size > rule.maxBytes) {
    return `“${file.name}” is ${formatBytes(file.size)}. The limit is ${formatBytes(rule.maxBytes)}.`
  }
  return null
}

/** Guess which mode a dropped or pasted file belongs to. */
export function kindForFile(file: File): MediaKind | null {
  for (const kind of ["image", "audio", "video"] as const) {
    if (checkFile(file, kind) === null) return kind
  }
  const t = file.type
  if (t.startsWith("image/")) return "image"
  if (t.startsWith("audio/")) return "audio"
  if (t.startsWith("video/")) return "video"
  return null
}
