"use client"

import dynamic from "next/dynamic"
import { useMemo } from "react"
import type { ImageContext } from "@/lib/api"
import type { AnyReport } from "@/lib/types"
import { assess } from "@/lib/verdict"
import { useObjectUrl } from "@/hooks/useObjectUrl"
import { VerdictTag } from "./verdict-tag"
import { WhySection } from "./why"
import { AxisStatus } from "./run-progress"
import { CertificateButton } from "./certificate-button"
import type { PlannedAxis } from "./axes"

function PanelsSkeleton() {
  return (
    <div className="space-y-3" aria-hidden>
      {[0, 1, 2].map((i) => (
        <div key={i} className="sheet p-4">
          <div className="skeleton h-5 w-48" />
          <div className="skeleton mt-4 h-24 w-full" />
        </div>
      ))}
    </div>
  )
}

const ImageEvidence = dynamic(() => import("./image-evidence"), { loading: PanelsSkeleton })
const VoiceEvidence = dynamic(() => import("./media-evidence").then((m) => m.VoiceEvidence), { loading: PanelsSkeleton })
const VideoEvidence = dynamic(() => import("./media-evidence").then((m) => m.VideoEvidence), { loading: PanelsSkeleton })
const BatchEvidence = dynamic(() => import("./media-evidence").then((m) => m.BatchEvidence), { loading: PanelsSkeleton })

const CASE_LABEL: Record<AnyReport["kind"], string> = {
  image: "Image examined",
  audio: "Recording examined",
  video: "Video examined",
  batch: "Batch examined",
}

export interface LiveSource {
  files: File[]
  context: ImageContext
  axes: PlannedAxis[]
}

export function ReportView({
  report,
  live,
  durationMs,
  savedAt,
}: {
  report: AnyReport
  /** Present when the report came from a run in this session, not history. */
  live?: LiveSource
  durationMs?: number
  savedAt?: string
}) {
  const assessment = useMemo(() => assess(report), [report])
  const primaryFile = live?.files[0] ?? null
  const previewUrl = useObjectUrl(report.kind === "image" || report.kind === "audio" ? primaryFile : null)

  const meta = [
    durationMs ? (durationMs < 1000 ? "Analysed in under a second" : `Analysed in ${(durationMs / 1000).toFixed(1)} s`) : null,
    savedAt ? `Stored ${new Date(savedAt).toLocaleString()}` : null,
  ]
    .filter(Boolean)
    .join(". ")

  if (report.kind === "batch") {
    return (
      <div className="space-y-4">
        <BatchEvidence data={report.data} files={live?.files} />
      </div>
    )
  }

  const d = report.data
  return (
    <div className="space-y-4">
      <VerdictTag
        assessment={assessment}
        filename={d.filename ?? primaryFile?.name}
        sha256={d.sha256}
        caseLabel={CASE_LABEL[report.kind]}
        meta={meta || undefined}
        headingId="verdict-heading"
      />

      {report.kind === "image" && (
        <>
          <div className="flex flex-wrap items-start gap-3">
            {live && primaryFile ? (
              <CertificateButton file={primaryFile} context={live.context} />
            ) : (
              <p className="text-[0.8125rem] text-ink-3">To get a PDF certificate, upload the file again and run the analysis.</p>
            )}
          </div>
          <WhySection data={report.data} headingId="why-heading" />
          {live && <AxisStatus axes={live.axes} timings={report.data.taskTimings} errors={report.data.task_errors} />}
          <h2 className="pt-2 text-lg font-semibold">Evidence</h2>
          <ImageEvidence data={report.data} originalUrl={previewUrl} />
        </>
      )}

      {report.kind === "audio" && (
        <>
          <h2 className="pt-2 text-lg font-semibold">Evidence</h2>
          <VoiceEvidence data={report.data} audioUrl={previewUrl} />
        </>
      )}

      {report.kind === "video" && (
        <>
          <h2 className="pt-2 text-lg font-semibold">Evidence</h2>
          <VideoEvidence data={report.data} />
        </>
      )}
    </div>
  )
}
