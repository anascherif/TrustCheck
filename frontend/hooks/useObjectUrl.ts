"use client"

import { useEffect, useState } from "react"

/** A blob: URL for previewing a local file, revoked when the file changes. */
export function useObjectUrl(file: File | null | undefined): string | null {
  const [url, setUrl] = useState<string | null>(null)
  useEffect(() => {
    // The blob URL is an external resource: it must be created and revoked in
    // the same effect so Strict Mode remounts never leave a revoked URL behind.
    const next = file ? URL.createObjectURL(file) : null
    // eslint-disable-next-line react-hooks/set-state-in-effect -- syncing with the blob URL registry
    setUrl(next)
    return () => {
      if (next) URL.revokeObjectURL(next)
    }
  }, [file])
  return url
}
