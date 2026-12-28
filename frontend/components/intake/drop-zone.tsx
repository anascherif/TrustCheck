"use client"

import { useRef, useState } from "react"
import { FileUp, X } from "lucide-react"
import { FILE_RULES, formatBytes } from "@/lib/files"
import type { MediaKind } from "@/lib/types"
import { useObjectUrl } from "@/hooks/useObjectUrl"
import { cn } from "@/lib/utils"

const PROMPT: Record<MediaKind, string> = {
  image: "Drop an image, paste one, or choose a file",
  audio: "Drop a voice recording or choose a file",
  video: "Drop a video clip or choose a file",
  batch: "Drop several images or choose files",
}

function Preview({ file, kind }: { file: File; kind: MediaKind }) {
  const url = useObjectUrl(file)
  if (!url) return null
  if (kind === "image") {
    return <img src={url} alt={`Preview of ${file.name}`} className="max-h-56 w-full rounded-[3px] bg-bench object-contain" />
  }
  if (kind === "audio") {
    return (
      <audio controls src={url} className="w-full" aria-label={`Play ${file.name}`}>
        Your browser cannot play this recording.
      </audio>
    )
  }
  if (kind === "video") {
    return (
      <video controls src={url} className="max-h-56 w-full rounded-[3px] bg-ink" aria-label={`Play ${file.name}`}>
        Your browser cannot play this video.
      </video>
    )
  }
  return null
}

function Thumb({ file }: { file: File }) {
  const url = useObjectUrl(file)
  return url ? (
    <img src={url} alt="" className="size-9 shrink-0 rounded-[2px] bg-bench object-cover" />
  ) : (
    <span className="size-9 shrink-0 rounded-[2px] bg-bench" />
  )
}

export function DropZone({
  kind,
  files,
  onFiles,
  onRemove,
  disabled,
  errorId,
}: {
  kind: MediaKind
  files: File[]
  onFiles: (files: File[]) => void
  onRemove: (index: number) => void
  disabled?: boolean
  errorId?: string
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const rule = FILE_RULES[kind]
  const multiple = kind === "batch"
  const single = !multiple ? files[0] : undefined

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragging(false)
    if (disabled) return
    const list = Array.from(e.dataTransfer.files)
    if (list.length) onFiles(list)
  }

  return (
    <div className="space-y-3">
      <div
        onDragEnter={(e) => {
          e.preventDefault()
          if (!disabled) setDragging(true)
        }}
        onDragOver={(e) => {
          e.preventDefault()
          e.dataTransfer.dropEffect = disabled ? "none" : "copy"
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false)
        }}
        onDrop={handleDrop}
        className={cn(
          "relative rounded-[5px] border-2 border-dashed px-4 py-6 text-center transition-colors",
          dragging ? "border-action bg-white" : "border-rule bg-bench/60",
          disabled && "opacity-60",
        )}
      >
        {single ? (
          <div className="space-y-3 text-left">
            <Preview file={single} kind={kind} />
            <div className="flex items-center gap-2">
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-semibold" title={single.name}>
                  {single.name}
                </p>
                <p className="text-[0.8125rem] text-ink-3">{formatBytes(single.size)}</p>
              </div>
              <button
                type="button"
                className="btn btn-quiet min-h-9 px-2.5 text-sm"
                onClick={() => inputRef.current?.click()}
                disabled={disabled}
              >
                Replace
              </button>
              <button
                type="button"
                className="btn btn-quiet min-h-9 px-2 text-sm"
                onClick={() => onRemove(0)}
                disabled={disabled}
                aria-label={`Remove ${single.name}`}
              >
                <X aria-hidden className="size-4" />
              </button>
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3">
            <FileUp aria-hidden className="size-7 text-ink-3" strokeWidth={1.5} />
            <p className="text-[0.9375rem] font-medium">{PROMPT[kind]}</p>
            <button
              type="button"
              className="btn btn-quiet bg-sheet"
              onClick={() => inputRef.current?.click()}
              disabled={disabled}
              aria-describedby={errorId}
            >
              {multiple ? "Choose images" : "Choose file"}
            </button>
            <p className="text-[0.8125rem] text-ink-3">{rule.label}</p>
          </div>
        )}
        <input
          ref={inputRef}
          type="file"
          accept={rule.accept}
          multiple={multiple}
          className="sr-only"
          tabIndex={-1}
          aria-hidden
          disabled={disabled}
          onChange={(e) => {
            const list = Array.from(e.target.files ?? [])
            if (list.length) onFiles(list)
            e.target.value = ""
          }}
        />
      </div>

      {multiple && files.length > 0 && (
        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <p className="text-sm font-semibold">
              {files.length} {files.length === 1 ? "image" : "images"}
            </p>
            <button
              type="button"
              className="text-sm font-medium text-action underline-offset-2 hover:underline"
              onClick={() => inputRef.current?.click()}
              disabled={disabled}
            >
              Add more
            </button>
          </div>
          <ul className="max-h-60 space-y-1 overflow-y-auto pr-1">
            {files.map((f, i) => (
              <li key={`${f.name}-${f.size}-${f.lastModified}`} className="flex items-center gap-2 rounded-[3px] bg-sheet px-2 py-1.5">
                <Thumb file={f} />
                <span className="min-w-0 flex-1 truncate text-sm" title={f.name}>
                  {f.name}
                </span>
                <span className="text-[0.8125rem] text-ink-3 tnum">{formatBytes(f.size)}</span>
                <button
                  type="button"
                  className="rounded-[3px] p-1.5 text-ink-3 hover:bg-bench hover:text-ink"
                  onClick={() => onRemove(i)}
                  disabled={disabled}
                  aria-label={`Remove ${f.name}`}
                >
                  <X aria-hidden className="size-4" />
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
