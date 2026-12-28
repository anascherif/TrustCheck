import { Scale, Zap } from "lucide-react"
import type { ImageAnalysis } from "@/lib/types"
import { formatVerdict, isNum, levelFromRisk, pct, toneOf, toneOfRisk } from "@/lib/verdict"
import { Chip, Meter } from "@/components/ui/tone"
import { Notice } from "@/components/ui/panel"

const AXES: { key: string; name: string; what: string }[] = [
  { key: "visual", name: "Pixels", what: "AI-generation detector and error level analysis" },
  { key: "context", name: "Claim", what: "Does the image match the caption, and does the claim hold up" },
  { key: "source", name: "Source", what: "Reputation and track record of who published it" },
]

function riskWord(risk: number): string {
  const level = levelFromRisk(risk)
  if (level === "LOW") return "Clean"
  if (level === "MEDIUM") return "Mixed"
  return "Suspicious"
}

export function WhySection({ data, headingId }: { data: ImageAnalysis; headingId: string }) {
  const s = data.synthesis ?? {}
  const narrative = s.narrative || data.reasoning || data.interpretation
  const decisive = s.decisive_factor && s.decisive_factor !== "unknown" ? s.decisive_factor : null
  const scores = s.axis_scores ?? {}
  const weights = s.axis_weights_used ?? s.axis_weights ?? {}
  const hasScores = AXES.some((a) => isNum(scores[a.key]))

  return (
    <section aria-labelledby={headingId} className="sheet p-5 sm:p-6">
      <h2 id={headingId} className="flex items-center gap-2 text-lg font-semibold">
        <Scale aria-hidden className="size-5 text-ink-2" strokeWidth={1.75} />
        Why this verdict
      </h2>

      {decisive && (
        <p className="mt-3 text-[1.0625rem] leading-snug">
          <span className="text-ink-2">Decisive factor: </span>
          <span className="font-semibold">{decisive.charAt(0).toUpperCase() + decisive.slice(1)}</span>
        </p>
      )}
      {narrative && <p className="mt-3 max-w-[68ch] text-[0.9375rem] leading-relaxed text-ink-2">{narrative}</p>}

      {s.visual_conflict && (
        <div className="mt-4">
          <Notice tone="warn">
            <span className="inline-flex items-start gap-2">
              <Zap aria-hidden className="mt-0.5 size-4 shrink-0" />
              <span>
                <strong>Detectors disagree.</strong> The AI detector and error level analysis point in opposite directions,
                a pattern typical of staged or carefully re-encoded fakes.
              </span>
            </span>
          </Notice>
        </div>
      )}

      {hasScores ? (
        <div className="mt-5">
          <h3 className="text-sm font-semibold text-ink-2">How each line of evidence scored</h3>
          <ul className="mt-2 divide-y divide-rule-soft">
            {AXES.map((axis) => {
              const risk = scores[axis.key]
              const weight = weights[axis.key]
              if (!isNum(risk)) return null
              const tone = toneOfRisk(risk)
              return (
                <li key={axis.key} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1.5 py-3">
                  <div className="min-w-0">
                    <p className="font-semibold">
                      {axis.name}
                      {isNum(weight) && (
                        <span className="ml-2 text-[0.8125rem] font-normal text-ink-3">weighs {pct(weight)}</span>
                      )}
                    </p>
                    <p className="text-[0.8125rem] leading-snug text-ink-3">{axis.what}</p>
                  </div>
                  <Chip tone={tone}>
                    {riskWord(risk)} <span className="font-mono tnum">{pct(risk)}</span>
                  </Chip>
                  <Meter
                    className="col-span-2"
                    value={risk}
                    tone={tone}
                    label={`${axis.name} risk`}
                    valueText={`${pct(risk)} risk, ${riskWord(risk).toLowerCase()}`}
                  />
                </li>
              )
            })}
          </ul>
        </div>
      ) : (
        <SubVerdicts data={data} />
      )}
    </section>
  )
}

/** Fallback when the backend did not send axis_scores. */
function SubVerdicts({ data }: { data: ImageAnalysis }) {
  const rows: { name: string; verdict?: string }[] = [
    { name: "AI-generation detector", verdict: data.authenticity?.verdict },
    { name: "Claim vs. image", verdict: data.context?.verdict },
    { name: "Fact check", verdict: data.fact_check?.verdict },
    { name: "Source credibility", verdict: data.credibility?.verdict },
    { name: "EXIF and location", verdict: data.geolocation?.verdict },
  ].filter((r) => r.verdict)
  if (rows.length === 0) return null
  return (
    <div className="mt-5">
      <h3 className="text-sm font-semibold text-ink-2">What each check found</h3>
      <ul className="mt-2 divide-y divide-rule-soft">
        {rows.map((r) => (
          <li key={r.name} className="flex items-center justify-between gap-3 py-2.5">
            <span>{r.name}</span>
            <Chip tone={toneOf(r.verdict)}>{formatVerdict(r.verdict)}</Chip>
          </li>
        ))}
      </ul>
    </div>
  )
}
