"use client"

import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { ScanLine } from "lucide-react"
import { AppHeader } from "@/components/app-header"
import { HistoryDialog } from "@/components/history-dialog"
import { ModeSwitch } from "@/components/intake/mode-switch"
import { DropZone } from "@/components/intake/drop-zone"
import {
  BatchClaimField,
  ImageContextFields,
  VideoIntervalField,
  sourceUrlProblem,
} from "@/components/intake/context-fields"
import { EmptyReport } from "@/components/report/empty-report"
import { ErrorNotice } from "@/components/report/error-notice"
import { ReportView, type LiveSource } from "@/components/report/report-view"
import { RunProgress } from "@/components/report/run-progress"
import { ReportBoundary } from "@/components/report/report-boundary"
import { plannedImageAxes } from "@/components/report/axes"
import { useAnalysis } from "@/hooks/useAnalysis"
import { useProviderStatus } from "@/hooks/useProviderStatus"
import { analyzeBatch, analyzeImage, analyzeVideo, analyzeVoice, type ImageContext } from "@/lib/api"
import { MAX_BATCH_FILES, checkFile, kindForFile } from "@/lib/files"
import { hostnameOf } from "@/lib/safe"
import type { AnyReport, MediaKind } from "@/lib/types"
import { LEVEL_COPY, assess } from "@/lib/verdict"

const EMPTY_CONTEXT: ImageContext = { claim: "", sourceName: "", sourceUrl: "", claimedLocation: "" }
const NO_FILES: Record<MediaKind, File[]> = { image: [], audio: [], video: [], batch: [] }

const RUN_LABEL: Record<MediaKind, string> = {
  image: "Analyse image",
  audio: "Analyse recording",
  video: "Analyse video",
  batch: "Analyse batch",
}

function announce(report: AnyReport): string {
  if (report.kind === "batch") return `Batch analysis complete. ${report.data.results?.length ?? 0} images checked.`
  const a = assess(report)
  const level = a.level ? LEVEL_COPY[a.level].title : "Risk undetermined"
  return `Analysis complete. ${level}${a.trust !== null ? `, trust score ${a.trust} out of 100` : ""}.`
}

export default function TrustCheckPage() {
  const [kind, setKind] = useState<MediaKind>("image")
  const [files, setFiles] = useState<Record<MediaKind, File[]>>(NO_FILES)
  const [context, setContext] = useState<ImageContext>(EMPTY_CONTEXT)
  const [batchClaim, setBatchClaim] = useState("")
  const [fast, setFast] = useState(false)
  const [interval, setIntervalSec] = useState(2)
  const [fileError, setFileError] = useState<string | null>(null)
  const [live, setLive] = useState<LiveSource | null>(null)
  const [savedAt, setSavedAt] = useState<string | undefined>(undefined)
  const [historyOpen, setHistoryOpen] = useState(false)

  const { state, run, show, cancel } = useAnalysis()
  const { status, refresh: refreshStatus } = useProviderStatus()
  const running = state.phase === "running"
  const current = files[kind]
  const reportRef = useRef<HTMLElement>(null)

  // ── File intake ────────────────────────────────────────────

  const addFiles = useCallback(
    (incoming: File[], target: MediaKind) => {
      if (running) return
      if (target === "batch") {
        const accepted: File[] = []
        const problems: string[] = []
        for (const f of incoming) {
          const problem = checkFile(f, "batch")
          if (problem) problems.push(problem)
          else accepted.push(f)
        }
        setFiles((prev) => {
          const seen = new Set(prev.batch.map((f) => `${f.name}:${f.size}:${f.lastModified}`))
          const merged = [...prev.batch, ...accepted.filter((f) => !seen.has(`${f.name}:${f.size}:${f.lastModified}`))]
          if (merged.length > MAX_BATCH_FILES) problems.push(`A batch holds at most ${MAX_BATCH_FILES} images. Extra files were left out.`)
          return { ...prev, batch: merged.slice(0, MAX_BATCH_FILES) }
        })
        setFileError(problems.length ? problems.slice(0, 3).join(" ") : null)
        return
      }
      const file = incoming[0]
      if (!file) return
      const problem = checkFile(file, target)
      if (problem) {
        setFileError(problem)
        return
      }
      setFileError(incoming.length > 1 ? `Only the first file was kept. Switch to Batch to check several images.` : null)
      setFiles((prev) => ({ ...prev, [target]: [file] }))
    },
    [running],
  )

  const onDropFiles = useCallback(
    (list: File[]) => {
      if (kind === "batch" || list.length === 0) return addFiles(list, kind)
      // A file of another type switches the mode instead of failing.
      const detected = kindForFile(list[0])
      if (detected && detected !== kind && checkFile(list[0], kind) !== null) {
        setKind(detected)
        addFiles(list, detected)
      } else {
        addFiles(list, kind)
      }
    },
    [addFiles, kind],
  )

  const removeFile = useCallback((index: number) => {
    setFileError(null)
    setFiles((prev) => ({ ...prev, [kind]: prev[kind].filter((_, i) => i !== index) }))
  }, [kind])

  // Paste an image (or any supported file) from the clipboard.
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const pasted = Array.from(e.clipboardData?.files ?? [])
      if (pasted.length === 0) return
      e.preventDefault()
      onDropFiles(pasted)
    }
    window.addEventListener("paste", onPaste)
    return () => window.removeEventListener("paste", onPaste)
  }, [onDropFiles])

  // ── Running ────────────────────────────────────────────────

  const urlProblem = kind === "image" ? sourceUrlProblem(context.sourceUrl) : null
  const canRun = current.length > 0 && !running && !urlProblem

  const startRun = useCallback(() => {
    if (current.length === 0 || urlProblem) return
    const snapshotFiles = [...current]
    const ctx: ImageContext = {
      ...context,
      sourceName: context.sourceName.trim() || hostnameOf(context.sourceUrl),
    }
    const axes = kind === "image" ? plannedImageAxes(fast, ctx) : []
    setLive({ files: snapshotFiles, context: ctx, axes })
    setSavedAt(undefined)

    const k = kind
    void run(async (signal): Promise<AnyReport> => {
      switch (k) {
        case "image":
          return { kind: "image", data: await analyzeImage(snapshotFiles[0], ctx, fast, signal) }
        case "audio":
          return { kind: "audio", data: await analyzeVoice(snapshotFiles[0], signal) }
        case "video":
          return { kind: "video", data: await analyzeVideo(snapshotFiles[0], interval, signal) }
        case "batch":
          return { kind: "batch", data: await analyzeBatch(snapshotFiles, batchClaim, signal) }
      }
    })
  }, [batchClaim, context, current, fast, interval, kind, run, urlProblem])

  // Move focus to the result once it lands so keyboard and screen-reader users start there.
  useEffect(() => {
    if (state.phase !== "done") return
    const heading = document.getElementById("verdict-heading")
    if (heading) {
      heading.focus({ preventScroll: true })
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches
      reportRef.current?.scrollIntoView?.({ block: "start", behavior: reduce ? "auto" : "smooth" })
    }
  }, [state])

  const liveMessage =
    state.phase === "done" ? announce(state.report) : state.phase === "running" ? "Analysis started." : ""

  const openFromHistory = useCallback(
    (report: AnyReport, at?: string) => {
      setLive(null)
      setSavedAt(at)
      show(report)
    },
    [show],
  )

  const runningAxes = useMemo(() => (live && running ? live.axes : []), [live, running])

  return (
    <div className="min-h-dvh">
      <a
        href="#report"
        className="sr-only z-50 rounded-[3px] bg-action px-3 py-2 font-semibold text-white focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
      >
        Skip to report
      </a>
      <AppHeader status={status} onRefreshStatus={refreshStatus} onOpenHistory={() => setHistoryOpen(true)} />

      <main className="mx-auto grid max-w-[90rem] gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[minmax(20rem,26rem)_minmax(0,1fr)] lg:gap-8 lg:py-8">
        <aside aria-labelledby="intake-heading" className="lg:sticky lg:top-6 lg:self-start">
          <form
            className="sheet space-y-5 p-5"
            onSubmit={(e) => {
              e.preventDefault()
              if (canRun) startRun()
            }}
          >
            <div>
              <h1 id="intake-heading" className="text-[1.625rem] leading-tight font-bold [font-stretch:82%]">
                Is this real?
              </h1>
              <p className="mt-1 text-[0.9375rem] leading-snug text-ink-2">
                Check a photo, voice note or clip for AI generation and editing before you share it.
              </p>
            </div>

            <ModeSwitch
              value={kind}
              onChange={(k) => {
                setKind(k)
                setFileError(null)
              }}
              disabled={running}
            />

            <DropZone
              kind={kind}
              files={current}
              onFiles={onDropFiles}
              onRemove={removeFile}
              disabled={running}
              errorId={fileError ? "file-error" : undefined}
            />
            {fileError && (
              <p id="file-error" role="alert" className="-mt-2 text-[0.875rem] font-medium leading-snug text-critical">
                {fileError}
              </p>
            )}

            {kind === "image" && (
              <ImageContextFields value={context} onChange={setContext} fast={fast} onFastChange={setFast} disabled={running} />
            )}
            {kind === "batch" && <BatchClaimField value={batchClaim} onChange={setBatchClaim} disabled={running} />}
            {kind === "video" && <VideoIntervalField value={interval} onChange={setIntervalSec} disabled={running} />}
            {kind === "audio" && (
              <p className="text-[0.875rem] leading-snug text-ink-3">
                Works best on 5 seconds or more of a single speaker. Music and heavy background noise lower the confidence.
              </p>
            )}

            <div className="flex gap-2">
              <button type="submit" className="btn btn-primary flex-1" disabled={!canRun}>
                <ScanLine aria-hidden className="size-4" />
                {RUN_LABEL[kind]}
              </button>
              {running && (
                <button type="button" className="btn btn-quiet" onClick={cancel}>
                  Cancel
                </button>
              )}
            </div>
            {current.length === 0 && !running && (
              <p className="-mt-3 text-[0.8125rem] text-ink-3">Add a file to enable the analysis.</p>
            )}
          </form>
        </aside>

        <section id="report" ref={reportRef} aria-label="Report" className="min-w-0 scroll-mt-4">
          <p aria-live="polite" role="status" className="sr-only">
            {liveMessage}
          </p>
          {state.phase === "idle" && <EmptyReport kind={kind} />}
          {state.phase === "running" && live && (
            <RunProgress kind={kind} axes={runningAxes} startedAt={state.startedAt} onCancel={cancel} />
          )}
          {state.phase === "failed" && (
            <div className="space-y-4">
              <ErrorNotice error={state.error} onRetry={current.length ? startRun : undefined} />
              <EmptyReport kind={kind} />
            </div>
          )}
          {state.phase === "done" && (
            <ReportBoundary key={state.finishedAt}>
              <ReportView
                report={state.report}
                live={live ?? undefined}
                durationMs={state.durationMs || undefined}
                savedAt={savedAt}
              />
            </ReportBoundary>
          )}
        </section>
      </main>

      <footer className="mx-auto max-w-[90rem] px-4 pb-8 text-[0.8125rem] leading-snug text-ink-3 sm:px-6">
        Automated forensics can be wrong. Treat the verdict as one input to your own verification, not proof.
      </footer>

      <HistoryDialog
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        onOpenReport={openFromHistory}
        storageConnected={status.state === "online" ? status.data.supabase_connected : undefined}
      />
    </div>
  )
}
