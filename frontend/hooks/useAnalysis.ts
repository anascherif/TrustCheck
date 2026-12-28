"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { ApiError, isAbort } from "@/lib/api"
import type { AnyReport } from "@/lib/types"

export type RunState =
  | { phase: "idle" }
  | { phase: "running"; startedAt: number }
  | { phase: "done"; report: AnyReport; finishedAt: number; durationMs: number }
  | { phase: "failed"; error: ApiError }

function toApiError(err: unknown): ApiError {
  if (err instanceof ApiError) return err
  return new ApiError("server", err instanceof Error ? err.message : "Something went wrong while reading the result.")
}

/**
 * Runs one analysis at a time. Starting a new run, cancelling, resetting or
 * unmounting aborts the request in flight, so a stale answer never lands.
 */
export function useAnalysis() {
  const [state, setState] = useState<RunState>({ phase: "idle" })
  const controllerRef = useRef<AbortController | null>(null)

  const abortCurrent = useCallback(() => {
    controllerRef.current?.abort()
    controllerRef.current = null
  }, [])

  useEffect(() => abortCurrent, [abortCurrent])

  const run = useCallback(
    async (task: (signal: AbortSignal) => Promise<AnyReport>) => {
      abortCurrent()
      const controller = new AbortController()
      controllerRef.current = controller
      const startedAt = Date.now()
      setState({ phase: "running", startedAt })
      try {
        const report = await task(controller.signal)
        if (controller.signal.aborted) return
        const finishedAt = Date.now()
        setState({ phase: "done", report, finishedAt, durationMs: finishedAt - startedAt })
      } catch (err) {
        if (controller.signal.aborted && isAbort(err)) return
        if (controller.signal.aborted) return
        setState({ phase: "failed", error: toApiError(err) })
      } finally {
        if (controllerRef.current === controller) controllerRef.current = null
      }
    },
    [abortCurrent],
  )

  /** Show a report that did not come from a live run (e.g. history). */
  const show = useCallback(
    (report: AnyReport) => {
      abortCurrent()
      const now = Date.now()
      setState({ phase: "done", report, finishedAt: now, durationMs: 0 })
    },
    [abortCurrent],
  )

  const fail = useCallback(
    (error: ApiError) => {
      abortCurrent()
      setState({ phase: "failed", error })
    },
    [abortCurrent],
  )

  const cancel = useCallback(() => {
    abortCurrent()
    setState({ phase: "idle" })
  }, [abortCurrent])

  return { state, run, show, fail, cancel, reset: cancel }
}

/** Seconds since `startedAt`, ticking once a second while `active`. */
export function useElapsed(startedAt: number | null): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (startedAt === null) return
    const id = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(id)
  }, [startedAt])
  if (startedAt === null) return 0
  return Math.max(0, Math.floor((now - startedAt) / 1000))
}
