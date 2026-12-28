import { AudioLines, Film, Image as ImageIcon, Images, type LucideIcon } from "lucide-react"
import type { MediaKind } from "@/lib/types"
import { cn } from "@/lib/utils"

const MODES: { id: MediaKind; label: string; icon: LucideIcon }[] = [
  { id: "image", label: "Image", icon: ImageIcon },
  { id: "audio", label: "Audio", icon: AudioLines },
  { id: "video", label: "Video", icon: Film },
  { id: "batch", label: "Batch", icon: Images },
]

export function ModeSwitch({
  value,
  onChange,
  disabled,
}: {
  value: MediaKind
  onChange: (kind: MediaKind) => void
  disabled?: boolean
}) {
  return (
    <fieldset disabled={disabled} className="min-w-0">
      <legend className="sr-only">What are you checking?</legend>
      <div className="grid grid-cols-4 gap-1 rounded-[5px] border border-rule bg-bench p-1">
        {MODES.map(({ id, label, icon: Icon }) => (
          <label
            key={id}
            className={cn(
              "relative flex min-h-10 cursor-pointer flex-col items-center justify-center gap-0.5 rounded-[3px] px-1 py-1.5 text-[0.8125rem] font-semibold text-ink-2 transition-colors sm:flex-row sm:gap-1.5 sm:text-sm",
              "has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-1 has-[:focus-visible]:outline-focus",
              value === id ? "bg-sheet text-ink shadow-[0_1px_0_rgb(23_34_42/0.12)]" : "hover:text-ink",
            )}
          >
            <input
              type="radio"
              name="media-kind"
              value={id}
              checked={value === id}
              onChange={() => onChange(id)}
              className="sr-only"
            />
            <Icon aria-hidden className="size-4" strokeWidth={value === id ? 2.25 : 1.75} />
            {label}
          </label>
        ))}
      </div>
    </fieldset>
  )
}
