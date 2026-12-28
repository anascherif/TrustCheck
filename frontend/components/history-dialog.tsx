"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { LoaderCircle, RefreshCw, X } from "lucide-react"
import { ApiError, getHistory, getStoredAnalysis } from "@/lib/api"
import { kindLabel, reportFromStored } from "@/lib/history"
import type { AnyReport, HistoryEntry } from "@/lib/types"

type ListState =
  | { phase: "loading" }
  | { phase: "ready"; items: HistoryEntry[] }
  | { phase: "failed"; message: string }

function formatDate(iso?: string): string {
  if (!iso) return "Unknown date"
  const d = new Date(iso.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })
}

export function HistoryDialog({
  open,
  onClose,
  onOpenReport,
  storageConnected,
}: {
  open: boolean
  onClose: () => void
  onOpenReport: (report: AnyReport, savedAt?: string) => void
  storageConnected?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [reload, setReload] = useState(0)
  const [opening, setOpening] = useState<string | null>(null)
  const [openError, setOpenError] = useState<string | null>(null)
  const [lookup, setLookup] = useState("")

  useEffect(() => {
    const el = ref.current
    if (!el) return
    if (open && !el.open) el.showModal()
    if (!open && el.open) el.close()
  }, [open])

  const openHash = useCallback(
    async (hash: string, savedAt?: string) => {
      setOpening(hash)
      setOpenError(null)
      try {
        const stored = await getStoredAnalysis(hash)
        const report = reportFromStored(stored)
        if (!report) throw new ApiError("bad_response", "This record is in a format the report view can't show.")
        onOpenReport(report, savedAt ?? stored.created_at)
        setOpenError(null)
        onClose()
      } catch (err) {
        setOpenError(err instanceof ApiError ? err.message : "The record could not be opened.")
      } finally {
        setOpening(null)
      }
    },
    [onClose, onOpenReport],
  )

  const close = useCallback(() => {
    setOpenError(null)
    onClose()
  }, [onClose])

  const lookupValid = /^[a-f0-9]{64}$/i.test(lookup.trim())

  return (
    <dialog
      ref={ref}
      onClose={close}
      aria-labelledby="history-title"
      className="m-auto max-h-[min(44rem,calc(100dvh-2rem))] w-[min(40rem,calc(100vw-1.5rem))] overflow-hidden rounded-[6px] border border-rule bg-sheet p-0 text-ink shadow-[0_24px_48px_-24px_rgb(23_34_42/0.5)]"
    >
      <div className="flex max-h-[inherit] flex-col">
        <div className="flex items-center gap-3 border-b border-rule px-5 py-4">
          <h2 id="history-title" className="flex-1 text-lg font-semibold">
            Case history
          </h2>
          <button type="button" className="btn btn-quiet min-h-9 px-2.5 text-sm" onClick={() => setReload((n) => n + 1)}>
            <RefreshCw aria-hidden className="size-3.5" /> Refresh
          </button>
          <button type="button" className="btn btn-quiet min-h-9 px-2" onClick={close} aria-label="Close case history">
            <X aria-hidden className="size-4" />
          </button>
        </div>

        <form
          className="flex flex-wrap items-end gap-2 border-b border-rule-soft px-5 py-3"
          onSubmit={(e) => {
            e.preventDefault()
            if (lookupValid) void openHash(lookup.trim().toLowerCase())
          }}
        >
          <div className="min-w-0 flex-1 basis-60">
            <label htmlFor="sha-lookup" className="block text-sm font-semibold">
              Find by SHA-256
            </label>
            <input
              id="sha-lookup"
              className="field mt-1 font-mono text-sm"
              value={lookup}
              onChange={(e) => setLookup(e.target.value)}
              placeholder="64 hexadecimal characters"
              spellCheck={false}
              autoComplete="off"
              maxLength={64}
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={!lookupValid || opening !== null}>
            Open
          </button>
        </form>

        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-3">
          {openError && (
            <p role="alert" className="mb-3 rounded-[3px] bg-critical-tint px-3 py-2 text-sm text-critical">
              {openError}
            </p>
          )}
          {open && (
            <HistoryList key={reload} opening={opening} onOpen={openHash} storageConnected={storageConnected} />
          )}
        </div>
      </div>
    </dialog>
  )
}

function HistoryList({
  opening,
  onOpen,
  storageConnected,
}: {
  opening: string | null
  onOpen: (hash: string, savedAt?: string) => void
  storageConnected?: boolean
}) {
  const [list, setList] = useState<ListState>({ phase: "loading" })

  useEffect(() => {
    const c = new AbortController()
    getHistory(30, c.signal)
      .then((res) => setList({ phase: "ready", items: Array.isArray(res.analyses) ? res.analyses : [] }))
      .catch((err: unknown) => {
        if (c.signal.aborted) return
        setList({ phase: "failed", message: err instanceof ApiError ? err.message : "History could not be loaded." })
      })
    return () => c.abort()
  }, [])

  return (
    <div aria-live="polite" aria-busy={list.phase === "loading"}>
          {list.phase === "loading" && (
            <ul className="space-y-2" aria-label="Loading history">
              {[0, 1, 2, 3].map((i) => (
                <li key={i} className="skeleton h-12" />
              ))}
            </ul>
          )}
          {list.phase === "failed" && <p className="text-[0.9375rem] text-ink-2">{list.message}</p>}
          {list.phase === "ready" && list.items.length === 0 && (
            <div className="py-6 text-center">
              <p className="font-semibold">No stored cases yet</p>
              <p className="mx-auto mt-1 max-w-[44ch] text-[0.9375rem] text-ink-2">
                {storageConnected === false
                  ? "History storage isn't configured on this server, so analyses are not kept."
                  : "Finished analyses appear here so you can reopen them by file fingerprint."}
              </p>
            </div>
          )}
          {list.phase === "ready" && list.items.length > 0 && (
            <ul className="divide-y divide-rule-soft">
              {list.items.map((item, i) => {
                const hash = item.file_hash ?? ""
                const valid = /^[a-f0-9]{64}$/i.test(hash)
                return (
                  <li key={`${item.id ?? hash}-${i}`} className="flex items-center gap-3 py-2.5">
                    <div className="min-w-0 flex-1">
                      <p className="truncate font-medium" title={item.filename}>
                        {item.filename || "Untitled file"}
                      </p>
                      <p className="text-[0.8125rem] text-ink-3">
                        {kindLabel(item.analysis_type)}, {formatDate(item.created_at)}
                        {valid && <span className="ml-2 font-mono tnum">{hash.slice(0, 12)}</span>}
                      </p>
                    </div>
                    <button
                      type="button"
                      className="btn btn-quiet min-h-9 px-3 text-sm"
                      disabled={!valid || opening !== null}
                      onClick={() => onOpen(hash, item.created_at)}
                      aria-label={`Open report for ${item.filename || "untitled file"}`}
                    >
                      {opening === hash ? <LoaderCircle aria-hidden className="spin size-4" /> : null}
                      Open
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
    </div>
  )
}
