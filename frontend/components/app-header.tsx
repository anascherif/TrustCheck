import { History } from "lucide-react"
import type { ProviderStatus } from "@/hooks/useProviderStatus"
import { BrandMark } from "./brand-mark"
import { StatusIndicator } from "./status-indicator"

export function AppHeader({
  status,
  onRefreshStatus,
  onOpenHistory,
}: {
  status: ProviderStatus
  onRefreshStatus: () => void
  onOpenHistory: () => void
}) {
  return (
    <header className="border-b border-rule bg-sheet/90 backdrop-blur-sm">
      <div className="mx-auto flex h-14 max-w-[90rem] items-center gap-3 px-4 sm:px-6">
        <BrandMark className="size-8 shrink-0" />
        <div className="mr-auto leading-tight">
          <p className="text-[1.0625rem] font-bold [font-stretch:85%]">TrustCheck</p>
          <p className="hidden text-[0.8125rem] text-ink-3 sm:block">Media forensics bench</p>
        </div>
        <StatusIndicator status={status} onRefresh={onRefreshStatus} />
        <button type="button" className="btn btn-quiet min-h-9 px-2.5 text-sm font-medium" onClick={onOpenHistory}>
          <History aria-hidden className="size-4" />
          <span className="hidden sm:inline">Case history</span>
          <span className="sr-only sm:hidden">Case history</span>
        </button>
      </div>
    </header>
  )
}
