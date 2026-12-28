"use client"

import { useEffect, useRef, useState } from "react"
import { FileDown, LoaderCircle } from "lucide-react"
import { ApiError, downloadCertificate, isAbort, type ImageContext } from "@/lib/api"

function safeStem(name: string): string {
  const stem = name.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 60)
  return stem || "file"
}

export function CertificateButton({ file, context }: { file: File; context: ImageContext }) {
  const [state, setState] = useState<"idle" | "loading" | "done">("idle")
  const [error, setError] = useState<string | null>(null)
  const controller = useRef<AbortController | null>(null)

  useEffect(() => () => controller.current?.abort(), [])

  const onClick = async () => {
    controller.current?.abort()
    const c = new AbortController()
    controller.current = c
    setState("loading")
    setError(null)
    try {
      const blob = await downloadCertificate(file, context, c.signal)
      const url = URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = `TrustCheck_certificate_${safeStem(file.name)}.pdf`
      a.rel = "noopener"
      document.body.appendChild(a)
      a.click()
      a.remove()
      // Give the browser time to start the download before releasing the blob.
      window.setTimeout(() => URL.revokeObjectURL(url), 30_000)
      setState("done")
    } catch (err) {
      if (isAbort(err)) return
      setError(err instanceof ApiError ? err.message : "The certificate could not be created.")
      setState("idle")
    }
  }

  return (
    <div className="min-w-0">
      <button type="button" className="btn btn-primary w-full sm:w-auto" onClick={onClick} disabled={state === "loading"}>
        {state === "loading" ? <LoaderCircle aria-hidden className="spin size-4" /> : <FileDown aria-hidden className="size-4" />}
        {state === "loading" ? "Preparing certificate…" : "Download PDF certificate"}
      </button>
      <p role="status" className="mt-1 text-[0.8125rem] text-ink-3">
        {state === "done" ? "Certificate downloaded." : state === "loading" ? "The certificate re-runs every check, so it takes about as long as the analysis." : ""}
      </p>
      {error && (
        <p role="alert" className="mt-1 text-[0.8125rem] font-medium text-critical">
          {error}
        </p>
      )}
    </div>
  )
}
