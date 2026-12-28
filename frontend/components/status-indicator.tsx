"use client"

import { useEffect, useId, useRef, useState } from "react"
import { RefreshCw } from "lucide-react"
import type { ProviderStatus } from "@/hooks/useProviderStatus"
import { cn } from "@/lib/utils"

function summary(status: ProviderStatus): { label: string; dot: string; shape: string } {
  if (status.state === "loading") return { label: "Checking engine", dot: "bg-ink-3", shape: "rounded-full" }
  if (status.state === "offline") return { label: "Engine offline", dot: "bg-critical", shape: "rounded-[1px] rotate-45" }
  const providers = Object.values(status.data.providers ?? {})
  const up = providers.filter((p) => p.connected).length
  if (providers.length === 0) return { label: "Engine online", dot: "bg-low", shape: "rounded-full" }
  if (up === 0) return { label: `Engine online, no AI providers`, dot: "bg-medium", shape: "rounded-[1px]" }
  return {
    label: `Engine online, ${up} of ${providers.length} providers`,
    dot: up === providers.length ? "bg-low" : "bg-medium",
    shape: up === providers.length ? "rounded-full" : "rounded-[1px]",
  }
}

export function StatusIndicator({ status, onRefresh }: { status: ProviderStatus; onRefresh: () => void }) {
  const [open, setOpen] = useState(false)
  const panelId = useId()
  const wrapRef = useRef<HTMLDivElement>(null)
  const s = summary(status)

  useEffect(() => {
    if (!open) return
    const onDown = (e: PointerEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false)
    }
    document.addEventListener("pointerdown", onDown)
    document.addEventListener("keydown", onKey)
    return () => {
      document.removeEventListener("pointerdown", onDown)
      document.removeEventListener("keydown", onKey)
    }
  }, [open])

  return (
    <div ref={wrapRef} className="relative">
      <button
        type="button"
        className="btn btn-quiet min-h-9 gap-2 px-2.5 text-sm font-medium"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((o) => !o)}
      >
        <span aria-hidden className={cn("size-2.5 shrink-0", s.dot, s.shape)} />
        <span className="hidden sm:inline">{s.label}</span>
        <span className="sr-only sm:hidden">{s.label}</span>
      </button>
      {open && (
        <div
          id={panelId}
          className="sheet absolute right-0 z-30 mt-2 w-[min(20rem,calc(100vw-2rem))] p-4 shadow-[0_8px_24px_-12px_rgb(23_34_42/0.35)]"
        >
          <div className="mb-3 flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold">Analysis providers</h2>
            <button type="button" className="btn btn-quiet min-h-8 px-2 text-sm" onClick={onRefresh}>
              <RefreshCw aria-hidden className="size-3.5" /> Recheck
            </button>
          </div>
          {status.state === "loading" && <p className="text-sm text-ink-2">Contacting the server…</p>}
          {status.state === "offline" && <p className="text-sm text-ink-2">{status.error.message}</p>}
          {status.state === "online" && (
            <ul className="space-y-1.5 text-sm">
              {Object.entries(status.data.providers ?? {}).map(([id, p]) => (
                <li key={id} className="flex items-center justify-between gap-3">
                  <span>{p.name ?? id}</span>
                  <span className={cn("font-medium", p.connected ? "text-low" : "text-ink-3")}>
                    {p.connected ? "Connected" : "Not configured"}
                  </span>
                </li>
              ))}
              <li className="flex items-center justify-between gap-3 border-t border-rule-soft pt-1.5">
                <span>History storage</span>
                <span className={cn("font-medium", status.data.supabase_connected ? "text-low" : "text-ink-3")}>
                  {status.data.supabase_connected ? "Connected" : "Not configured"}
                </span>
              </li>
            </ul>
          )}
          <p className="mt-3 text-[0.8125rem] leading-snug text-ink-3">
            Pixel-level checks run locally. Missing providers make the claim, fact and source checks less certain.
          </p>
        </div>
      )}
    </div>
  )
}
