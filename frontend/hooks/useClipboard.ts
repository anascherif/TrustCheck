"use client"

import { useCallback, useEffect, useRef, useState } from "react"

/** Copies text and reports success for a short moment. */
export function useClipboard(resetMs = 2000) {
  const [copied, setCopied] = useState<"idle" | "copied" | "failed">("idle")
  const timer = useRef<number | undefined>(undefined)

  useEffect(() => () => window.clearTimeout(timer.current), [])

  const copy = useCallback(
    async (text: string) => {
      try {
        await navigator.clipboard.writeText(text)
        setCopied("copied")
      } catch {
        setCopied("failed")
      }
      window.clearTimeout(timer.current)
      timer.current = window.setTimeout(() => setCopied("idle"), resetMs)
    },
    [resetMs],
  )

  return { copied, copy }
}
