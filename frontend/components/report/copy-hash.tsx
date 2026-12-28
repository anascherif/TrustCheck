"use client"

import { Check, Copy } from "lucide-react"
import { useClipboard } from "@/hooks/useClipboard"

export function CopyHash({ hash, className }: { hash: string; className?: string }) {
  const { copied, copy } = useClipboard()
  return (
    <div className={className}>
      <div className="flex min-w-0 items-center gap-2">
        <code className="min-w-0 flex-1 truncate font-mono text-[0.8125rem] tnum" title={hash}>
          {hash}
        </code>
        <button
          type="button"
          onClick={() => copy(hash)}
          className="inline-flex shrink-0 items-center gap-1 rounded-[3px] border border-current/30 px-2 py-1 text-[0.8125rem] font-semibold hover:bg-white/50"
        >
          {copied === "copied" ? <Check aria-hidden className="size-3.5" /> : <Copy aria-hidden className="size-3.5" />}
          {copied === "copied" ? "Copied" : copied === "failed" ? "Copy failed" : "Copy SHA-256"}
        </button>
      </div>
      <span role="status" className="sr-only">
        {copied === "copied" ? "SHA-256 copied to clipboard" : copied === "failed" ? "Could not copy. Select the hash and copy it manually." : ""}
      </span>
    </div>
  )
}
