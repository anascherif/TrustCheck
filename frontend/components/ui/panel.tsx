import { ChevronDown, type LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

/** Collapsible evidence section built on <details>, so it works without JS and with any AT. */
export function Panel({
  title,
  icon: Icon,
  badge,
  defaultOpen = false,
  children,
  className,
}: {
  title: string
  icon: LucideIcon
  badge?: React.ReactNode
  defaultOpen?: boolean
  children: React.ReactNode
  className?: string
}) {
  return (
    <details open={defaultOpen} className={cn("sheet group", className)}>
      <summary className="flex min-h-12 items-center gap-3 rounded-[6px] px-4 py-3 hover:bg-white">
        <Icon aria-hidden className="size-5 shrink-0 text-ink-2" strokeWidth={1.75} />
        <h3 className="flex-1 text-base font-semibold leading-snug">{title}</h3>
        {badge}
        <ChevronDown
          aria-hidden
          className="size-4 shrink-0 text-ink-3 transition-transform group-open:rotate-180"
          strokeWidth={2}
        />
      </summary>
      <div className="border-t border-rule-soft px-4 pt-4 pb-5">{children}</div>
    </details>
  )
}

/** Labelled reading in a definition list. */
export function Reading({ label, children, mono }: { label: string; children: React.ReactNode; mono?: boolean }) {
  return (
    <div className="min-w-0">
      <dt className="text-[0.8125rem] text-ink-3">{label}</dt>
      <dd className={cn("mt-0.5 break-words font-medium", mono && "font-mono text-[0.875rem] tnum")}>{children}</dd>
    </div>
  )
}

export function Prose({ children }: { children: React.ReactNode }) {
  return <p className="max-w-[68ch] whitespace-pre-line text-[0.9375rem] leading-relaxed text-ink-2">{children}</p>
}

export function SignalList({ items, tone }: { items: string[]; tone: "bad" | "good" | "neutral" }) {
  if (items.length === 0) return null
  const rule = tone === "bad" ? "border-critical" : tone === "good" ? "border-low" : "border-rule"
  return (
    <ul className="space-y-1.5">
      {items.map((item, i) => (
        <li key={`${i}-${item.slice(0, 24)}`} className={cn("border-l-2 pl-3 text-[0.9375rem] leading-snug", rule)}>
          {item}
        </li>
      ))}
    </ul>
  )
}

export function Notice({ tone = "neutral", children }: { tone?: "bad" | "warn" | "neutral"; children: React.ReactNode }) {
  const cls =
    tone === "bad"
      ? "border-critical/40 bg-critical-tint text-critical"
      : tone === "warn"
        ? "border-medium/40 bg-medium-tint text-medium"
        : "border-rule bg-neutral-tint text-ink-2"
  return <div className={cn("rounded-[3px] border px-3 py-2 text-[0.9375rem] leading-snug", cls)}>{children}</div>
}
