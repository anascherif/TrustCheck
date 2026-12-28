import { CircleHelp } from "lucide-react"
import type { Assessment } from "@/lib/verdict"
import { LEVEL_COPY, formatVerdict } from "@/lib/verdict"
import { LEVEL_ICON, LEVEL_TEXT } from "@/components/ui/tone"
import { cn } from "@/lib/utils"
import { CopyHash } from "./copy-hash"

/**
 * The verdict, printed on an evidence tag: trust score, a rubber-stamped risk
 * level, the file name and its SHA-256 fingerprint.
 */
export function VerdictTag({
  assessment,
  filename,
  sha256,
  caseLabel,
  meta,
  headingId,
}: {
  assessment: Assessment
  filename?: string
  sha256?: string
  caseLabel: string
  meta?: string
  headingId: string
}) {
  const { level, trust, verdict, confidence } = assessment
  const LevelIcon = level ? LEVEL_ICON[level] : CircleHelp
  const copy = level ? LEVEL_COPY[level] : null

  return (
    <section aria-labelledby={headingId} className="tag-shape px-5 pt-10 pb-6 sm:px-8 min-[30rem]:pt-6 min-[30rem]:pl-14">
      <span className="tag-hole" aria-hidden />
      <div className="flex flex-wrap items-start gap-x-8 gap-y-5">
        <div className="min-w-0 flex-1 basis-64">
          <p className="text-sm font-medium text-tag-ink/80">{caseLabel}</p>
          <h2 id={headingId} tabIndex={-1} className="mt-0.5 truncate text-lg font-semibold focus:outline-none" title={filename}>
            {filename || "Untitled file"}
          </h2>

          <div className="mt-4 flex items-end gap-3">
            <p className="leading-none">
              <span className="block text-[clamp(3.75rem,10vw,5.5rem)] font-bold tracking-tight [font-stretch:75%] tnum">
                {trust ?? "–"}
              </span>
            </p>
            <p className="pb-2 text-sm leading-tight">
              <span className="block font-semibold">trust score</span>
              <span className="block text-tag-ink/80">out of 100</span>
            </p>
          </div>
          <p className="mt-2 text-[0.9375rem]">
            {formatVerdict(verdict ?? "inconclusive")}
            {confidence !== null && <span className="text-tag-ink/80">, {Math.round(confidence * 100)}% confidence</span>}
          </p>
        </div>

        <div className="flex flex-col items-start gap-3 pt-1 sm:items-end">
          <span className={cn("stamp stamp-in", level ? LEVEL_TEXT[level] : "text-neutral")}>
            <LevelIcon aria-hidden className="size-6" strokeWidth={2.25} />
            {copy ? copy.title : "Undetermined"}
          </span>
          {copy && <p className="max-w-[30ch] text-sm leading-snug sm:text-right">{copy.advice}</p>}
          {!copy && (
            <p className="max-w-[30ch] text-sm leading-snug sm:text-right">
              Not enough signal to grade the risk. Add a claim or source, or try another copy of the file.
            </p>
          )}
        </div>
      </div>

      {(sha256 || meta) && (
        <div className="mt-5 space-y-1 border-t border-tag-ink/20 pt-3">
          {sha256 && <CopyHash hash={sha256} />}
          {meta && <p className="text-[0.8125rem] text-tag-ink/80">{meta}</p>}
        </div>
      )}
    </section>
  )
}

export function VerdictTagSkeleton() {
  return (
    <div className="tag-shape px-5 pt-10 pb-6 opacity-70 sm:px-8 min-[30rem]:pt-6 min-[30rem]:pl-14" aria-hidden>
      <span className="tag-hole" />
      <div className="h-4 w-28 rounded bg-tag-ink/15" />
      <div className="mt-2 h-6 w-56 max-w-full rounded bg-tag-ink/15" />
      <div className="mt-5 h-20 w-36 rounded bg-tag-ink/15" />
      <div className="mt-3 h-4 w-44 rounded bg-tag-ink/15" />
    </div>
  )
}
