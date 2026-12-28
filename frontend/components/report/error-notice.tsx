import { CloudOff, FileWarning, Hourglass, ServerCrash } from "lucide-react"
import type { ApiError } from "@/lib/api"

const TITLES: Partial<Record<ApiError["kind"], string>> = {
  network: "Server unreachable",
  timeout: "Analysis timed out",
  too_large: "File too large",
  unsupported_type: "Unsupported file type",
  rate_limited: "Slow down",
  not_found: "Not found",
  bad_request: "Request rejected",
  server: "Analysis failed",
  bad_response: "Unreadable reply",
}

export function ErrorNotice({ error, onRetry }: { error: ApiError; onRetry?: () => void }) {
  const Icon =
    error.kind === "network"
      ? CloudOff
      : error.kind === "rate_limited" || error.kind === "timeout"
        ? Hourglass
        : error.kind === "too_large" || error.kind === "unsupported_type"
          ? FileWarning
          : ServerCrash
  const canRetry = onRetry && !["too_large", "unsupported_type", "bad_request"].includes(error.kind)
  return (
    <div role="alert" className="sheet border-critical/40 bg-critical-tint p-5 text-critical">
      <div className="flex items-start gap-3">
        <Icon aria-hidden className="mt-0.5 size-5 shrink-0" />
        <div className="min-w-0 flex-1">
          <p className="font-semibold">{TITLES[error.kind] ?? "Something went wrong"}</p>
          <p className="mt-0.5 text-[0.9375rem] break-words text-ink">{error.message}</p>
          {error.status && <p className="mt-1 text-[0.8125rem] text-ink-2">HTTP {error.status}{error.code ? `, ${error.code}` : ""}</p>}
        </div>
        {canRetry && (
          <button type="button" className="btn btn-quiet shrink-0 bg-sheet text-ink" onClick={onRetry}>
            Try again
          </button>
        )}
      </div>
    </div>
  )
}
