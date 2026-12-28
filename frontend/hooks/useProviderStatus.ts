"use client"

import { useCallback, useEffect, useState } from "react"
import { ApiError, getStatus } from "@/lib/api"
import type { StatusResponse } from "@/lib/types"

export type ProviderStatus =
  | { state: "loading" }
  | { state: "online"; data: StatusResponse; checkedAt: number }
  | { state: "offline"; error: ApiError; checkedAt: number }

const POLL_MS = 60_000

/** Polls GET /status while the tab is visible. */
export function useProviderStatus() {
  const [status, setStatus] = useState<ProviderStatus>({ state: "loading" })
  const [tick, setTick] = useState(0)

  const refresh = useCallback(() => setTick((t) => t + 1), [])

  useEffect(() => {
    const controller = new AbortController()
    getStatus(controller.signal)
      .then((data) => setStatus({ state: "online", data, checkedAt: Date.now() }))
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        const error = err instanceof ApiError ? err : new ApiError("network", "Status check failed.")
        setStatus({ state: "offline", error, checkedAt: Date.now() })
      })
    return () => controller.abort()
  }, [tick])

  useEffect(() => {
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") refresh()
    }, POLL_MS)
    const onVisible = () => {
      if (document.visibilityState === "visible") refresh()
    }
    document.addEventListener("visibilitychange", onVisible)
    return () => {
      window.clearInterval(id)
      document.removeEventListener("visibilitychange", onVisible)
    }
  }, [refresh])

  return { status, refresh }
}
