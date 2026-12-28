import { CircleAlert, CircleCheck, CircleHelp, OctagonAlert, TriangleAlert, type LucideIcon } from "lucide-react"
import type { RiskLevel } from "@/lib/types"
import type { Tone } from "@/lib/verdict"
import { cn } from "@/lib/utils"

export const TONE_TEXT: Record<Tone, string> = {
  good: "text-low",
  warn: "text-medium",
  bad: "text-critical",
  neutral: "text-neutral",
}

export const TONE_SURFACE: Record<Tone, string> = {
  good: "bg-low-tint text-low",
  warn: "bg-medium-tint text-medium",
  bad: "bg-critical-tint text-critical",
  neutral: "bg-neutral-tint text-neutral",
}

export const TONE_BAR: Record<Tone, string> = {
  good: "bg-low",
  warn: "bg-medium",
  bad: "bg-critical",
  neutral: "bg-neutral",
}

export const TONE_ICON: Record<Tone, LucideIcon> = {
  good: CircleCheck,
  warn: TriangleAlert,
  bad: CircleAlert,
  neutral: CircleHelp,
}

export const LEVEL_TEXT: Record<RiskLevel, string> = {
  CRITICAL: "text-critical",
  HIGH: "text-high",
  MEDIUM: "text-medium",
  LOW: "text-low",
}

export const LEVEL_ICON: Record<RiskLevel, LucideIcon> = {
  CRITICAL: OctagonAlert,
  HIGH: CircleAlert,
  MEDIUM: TriangleAlert,
  LOW: CircleCheck,
}

/** A small verdict label. The icon repeats the tone so colour is never the only cue. */
export function Chip({ tone, children, className }: { tone: Tone; children: React.ReactNode; className?: string }) {
  const Icon = TONE_ICON[tone]
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-[3px] px-1.5 py-0.5 text-[0.8125rem] font-semibold leading-tight whitespace-nowrap",
        TONE_SURFACE[tone],
        className,
      )}
    >
      <Icon aria-hidden className="size-3.5 shrink-0" strokeWidth={2.25} />
      {children}
    </span>
  )
}

/** Horizontal 0-1 meter with an accessible value. */
export function Meter({
  value,
  tone,
  label,
  valueText,
  className,
}: {
  value: number
  tone: Tone
  label: string
  valueText: string
  className?: string
}) {
  const v = Math.min(1, Math.max(0, value))
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(v * 100)}
      aria-valuetext={valueText}
      className={cn("h-2 w-full overflow-hidden rounded-full bg-rule-soft", className)}
    >
      <div className={cn("h-full rounded-full", TONE_BAR[tone])} style={{ width: `${v * 100}%` }} />
    </div>
  )
}
