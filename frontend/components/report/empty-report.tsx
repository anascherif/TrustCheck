import type { MediaKind } from "@/lib/types"

const CHECKS: Record<MediaKind, { title: string; items: [string, string][] }> = {
  image: {
    title: "An image goes through six checks",
    items: [
      ["AI-generation detector", "Vision model plus latent-space statistics look for synthesis fingerprints."],
      ["Error level analysis", "Re-compression reveals regions edited after capture."],
      ["EXIF and location", "Camera metadata, editing software and GPS against the claimed place."],
      ["Claim vs. image", "Whether what is visible matches the caption."],
      ["Fact check", "Published fact checks and plausibility of the claim."],
      ["Source credibility", "Reputation and risk signals of the publisher."],
    ],
  },
  audio: {
    title: "A recording is checked for synthetic speech",
    items: [
      ["Pitch and jitter", "Human voices wobble in ways text-to-speech rarely reproduces."],
      ["Loudness and noise floor", "Generated audio is often evenly loud with digital silence between words."],
      ["Spectral texture", "Flatness and entropy of the spectrum over time."],
    ],
  },
  video: {
    title: "A video is checked frame by frame",
    items: [
      ["Frame sampling", "One frame every few seconds, at the interval you choose."],
      ["Per-frame detector", "Each frame is scored for AI generation."],
      ["Timeline", "Spikes show where in the clip the suspicious material sits."],
    ],
  },
  batch: {
    title: "Each image in a batch gets a quick verdict",
    items: [
      ["AI-generation detector", "Run on every image."],
      ["Shared claim", "Optionally compared with each image."],
      ["Summary", "Flagged files rise to the top so you know where to look first."],
    ],
  },
}

export function EmptyReport({ kind }: { kind: MediaKind }) {
  const c = CHECKS[kind]
  return (
    <section className="sheet border-dashed bg-sheet/70 p-6 sm:p-8" aria-labelledby="empty-heading">
      <h2 id="empty-heading" className="text-xl font-semibold [font-stretch:90%]">
        No file under examination
      </h2>
      <p className="mt-1 max-w-[60ch] text-[0.9375rem] text-ink-2">
        Add a file on the left and run the analysis. The report opens here with the verdict first, then the evidence behind it.
      </p>
      <h3 className="mt-6 text-sm font-semibold text-ink-2">{c.title}</h3>
      <ul className="mt-2 grid gap-x-8 gap-y-3 sm:grid-cols-2">
        {c.items.map(([name, what]) => (
          <li key={name} className="border-l-2 border-tag-deep pl-3">
            <p className="font-semibold">{name}</p>
            <p className="text-[0.875rem] leading-snug text-ink-3">{what}</p>
          </li>
        ))}
      </ul>
    </section>
  )
}
