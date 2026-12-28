"use client"

import { CircleCheck, CircleDashed, CircleMinus, CircleX, LoaderCircle } from "lucide-react"
import { useElapsed } from "@/hooks/useAnalysis"
import type { MediaKind } from "@/lib/types"
import { cn } from "@/lib/utils"
import { VerdictTagSkeleton } from "./verdict-tag"
import type { PlannedAxis } from "./axes"
import { errorFor, timingFor } from "./axes"

const RUN_COPY: Record<MediaKind, string> = {
  image: "Checks run in parallel. A full analysis usually takes 10 to 60 seconds.",
  audio: "Extracting acoustic features from the recording.",
  video: "Sampling frames and scoring each one. Long clips take a few minutes.",
  batch: "Scoring every image. Larger batches take longer.",
}

export function RunProgress({
  kind,
  axes,
  startedAt,
  onCancel,
}: {
  kind: MediaKind
  axes: PlannedAxis[]
  startedAt: number
  onCancel: () => void
}) {
  const elapsed = useElapsed(startedAt)
  return (
    <div className="space-y-4" aria-busy="true">
      <VerdictTagSkeleton />
      <section className="sheet p-5 sm:p-6" aria-labelledby="run-heading">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 id="run-heading" className="flex items-center gap-2 text-lg font-semibold">
              <LoaderCircle aria-hidden className="spin size-5 text-action" />
              Analysing
              <span className="font-mono text-base font-medium text-ink-2 tnum" aria-hidden>
                {elapsed}s
              </span>
            </h2>
            <p className="mt-1 text-[0.9375rem] text-ink-2">{RUN_COPY[kind]}</p>
          </div>
          <button type="button" className="btn btn-quiet" onClick={onCancel}>
            Cancel
          </button>
        </div>
        {axes.length > 0 && (
          <ul className="mt-4 grid gap-x-6 gap-y-2 sm:grid-cols-2">
            {axes.map((a) => (
              <li key={a.key} className="flex items-center gap-2 text-[0.9375rem]">
                {a.skipped ? (
                  <CircleMinus aria-hidden className="size-4 text-ink-3" />
                ) : (
                  <CircleDashed aria-hidden className="spin size-4 text-action [animation-duration:3s]" />
                )}
                <span className={cn(a.skipped && "text-ink-3")}>{a.name}</span>
                <span className="text-[0.8125rem] text-ink-3">{a.skipped ? a.skipped : "running"}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}

/** Per-axis outcome of a finished image analysis. */
export function AxisStatus({
  axes,
  timings,
  errors,
}: {
  axes: PlannedAxis[]
  timings?: Record<string, number>
  errors?: Record<string, string>
}) {
  if (axes.length === 0) return null
  const failed = axes.filter((a) => errorFor(errors, a.key)).length
  return (
    <details className="sheet group" open={failed > 0}>
      <summary className="flex min-h-11 items-center justify-between gap-3 px-4 py-2.5 text-[0.9375rem]">
        <span className="font-semibold">Checks run</span>
        <span className={cn("text-sm", failed ? "font-semibold text-critical" : "text-ink-3")}>
          {failed ? `${failed} failed` : `${axes.filter((a) => !a.skipped).length} completed`}
        </span>
      </summary>
      <ul className="divide-y divide-rule-soft border-t border-rule-soft px-4">
        {axes.map((a) => {
          const err = errorFor(errors, a.key)
          const t = timingFor(timings, a.key)
          const Icon = err ? CircleX : a.skipped && t === undefined ? CircleMinus : CircleCheck
          return (
            <li key={a.key} className="flex items-start gap-2 py-2 text-[0.9375rem]">
              <Icon
                aria-hidden
                className={cn("mt-0.5 size-4 shrink-0", err ? "text-critical" : a.skipped && t === undefined ? "text-ink-3" : "text-low")}
              />
              <span className="min-w-0 flex-1">
                {a.name}
                {err && <span className="block text-[0.8125rem] break-words text-critical">Failed: {err.slice(0, 200)}</span>}
              </span>
              <span className="shrink-0 font-mono text-[0.8125rem] text-ink-3 tnum">
                {err ? "error" : t !== undefined ? `${t.toFixed(1)} s` : a.skipped ? "skipped" : "–"}
              </span>
            </li>
          )
        })}
      </ul>
    </details>
  )
}
