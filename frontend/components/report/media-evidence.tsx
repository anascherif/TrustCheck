"use client"

import { useMemo } from "react"
import { AudioWaveform, Film, Flag, Images, Table2 } from "lucide-react"
import type { BatchAnalysis, FrameScore, VideoAnalysis, VoiceAnalysis } from "@/lib/types"
import { safeDataImage } from "@/lib/safe"
import { formatVerdict, isNum, num, pct, toneOf, toneOfRisk } from "@/lib/verdict"
import { Chip } from "@/components/ui/tone"
import { Notice, Panel, Prose, Reading, SignalList } from "@/components/ui/panel"
import { useObjectUrl } from "@/hooks/useObjectUrl"

function strList(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && x.trim().length > 0) : []
}

// ── Voice ────────────────────────────────────────────────────

const VOICE_FEATURES: Record<string, { name: string; unit?: string; digits: number; hint: string }> = {
  duration_sec: { name: "Duration", unit: "s", digits: 1, hint: "Length of the analysed audio." },
  pitch_cv: { name: "Pitch variation", digits: 3, hint: "Natural speech wanders in pitch; synthetic voices are often flatter." },
  jitter_local: { name: "Pitch jitter", digits: 4, hint: "Cycle-to-cycle wobble of the voice. Very low values are unusual for humans." },
  rms_cv: { name: "Loudness variation", digits: 3, hint: "How much the level moves. Text-to-speech tends to be evenly loud." },
  hnr_db: { name: "Harmonics to noise", unit: "dB", digits: 1, hint: "Cleanliness of the voiced sound. Studio-clean values can point to synthesis." },
  spectral_flatness: { name: "Spectral flatness", digits: 4, hint: "How noise-like the spectrum is." },
  spectral_entropy: { name: "Spectral entropy", digits: 3, hint: "Disorder in the spectrum over time." },
  min_rms_db: { name: "Noise floor", unit: "dB", digits: 1, hint: "Quietest level. Digital silence suggests generated or heavily processed audio." },
}

export function VoiceEvidence({ data, audioUrl }: { data: VoiceAnalysis; audioUrl?: string | null }) {
  const flags = strList(data.flags)
  const evidence = strList(data.evidence)
  const features = data.features ?? {}
  const known = Object.entries(VOICE_FEATURES).filter(([k]) => isNum(features[k]))
  const extra = Object.entries(features).filter(([k, v]) => !(k in VOICE_FEATURES) && isNum(v)) as [string, number][]

  return (
    <div className="space-y-3">
      {audioUrl && (
        <div className="sheet p-4">
          <audio controls src={audioUrl} className="w-full" aria-label="Play the analysed recording">
            Your browser cannot play this recording.
          </audio>
        </div>
      )}
      <Panel
        title="Suspicious acoustic signals"
        icon={Flag}
        defaultOpen
        badge={flags.length ? <Chip tone="bad">{flags.length} found</Chip> : <Chip tone="good">None</Chip>}
      >
        <div className="space-y-4">
          {(data.interpretation || data.details) && <Prose>{data.interpretation || data.details}</Prose>}
          {flags.length > 0 ? (
            <SignalList items={flags} tone="bad" />
          ) : (
            <p className="text-[0.9375rem] text-ink-2">Nothing in the recording looks like a synthetic voice.</p>
          )}
          {evidence.length > 0 && (
            <div>
              <h4 className="mb-1.5 text-sm font-semibold">Consistent with a human speaker</h4>
              <SignalList items={evidence} tone="good" />
            </div>
          )}
        </div>
      </Panel>
      {(known.length > 0 || extra.length > 0) && (
        <Panel title="Acoustic measurements" icon={AudioWaveform}>
          <dl className="grid gap-x-6 gap-y-4 sm:grid-cols-2">
            {known.map(([key, meta]) => (
              <div key={key}>
                <dt className="flex items-baseline justify-between gap-3">
                  <span className="font-semibold">{meta.name}</span>
                  <span className="font-mono text-[0.875rem] tnum">
                    {num(features[key], meta.digits)}
                    {meta.unit ? ` ${meta.unit}` : ""}
                  </span>
                </dt>
                <dd className="mt-0.5 text-[0.8125rem] leading-snug text-ink-3">{meta.hint}</dd>
              </div>
            ))}
            {extra.map(([key, value]) => (
              <Reading key={key} label={formatVerdict(key)} mono>
                {num(value)}
              </Reading>
            ))}
          </dl>
          {data.model_used && <p className="mt-4 text-[0.8125rem] text-ink-3">Method: {data.model_used}</p>}
        </Panel>
      )}
    </div>
  )
}

// ── Video ────────────────────────────────────────────────────

const SUSPICIOUS = 0.6

function Timeline({ frames }: { frames: FrameScore[] }) {
  const pts = frames.flatMap((f) =>
    isNum(f.timestamp) && isNum(f.ai_score) ? [{ timestamp: f.timestamp, ai_score: f.ai_score }] : [],
  )
  if (pts.length === 0) return null
  const W = 640
  const H = 180
  const pad = { l: 36, r: 12, t: 12, b: 26 }
  const tMax = Math.max(...pts.map((p) => p.timestamp), 1)
  const x = (t: number) => pad.l + (t / tMax) * (W - pad.l - pad.r)
  const y = (s: number) => pad.t + (1 - s) * (H - pad.t - pad.b)
  const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p.timestamp).toFixed(1)},${y(p.ai_score).toFixed(1)}`).join(" ")
  const flagged = pts.filter((p) => p.ai_score >= SUSPICIOUS).length

  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`AI score per sampled frame. ${flagged} of ${pts.length} frames are above the ${pct(SUSPICIOUS)} threshold.`}>
        <rect x={pad.l} y={y(1)} width={W - pad.l - pad.r} height={y(SUSPICIOUS) - y(1)} fill="var(--color-critical-tint)" />
        {[0, 0.5, 1].map((g) => (
          <g key={g}>
            <line x1={pad.l} x2={W - pad.r} y1={y(g)} y2={y(g)} stroke="var(--color-rule)" strokeWidth={1} />
            <text x={pad.l - 6} y={y(g) + 4} textAnchor="end" fontSize={11} fill="var(--color-ink-3)">
              {g * 100}%
            </text>
          </g>
        ))}
        <line x1={pad.l} x2={W - pad.r} y1={y(SUSPICIOUS)} y2={y(SUSPICIOUS)} stroke="var(--color-critical)" strokeDasharray="4 3" strokeWidth={1.25} />
        <path d={line} fill="none" stroke="var(--color-ink)" strokeWidth={1.75} strokeLinejoin="round" />
        {pts.map((p, i) =>
          p.ai_score >= SUSPICIOUS ? (
            <rect key={i} x={x(p.timestamp) - 4} y={y(p.ai_score) - 4} width={8} height={8} fill="var(--color-critical)" />
          ) : (
            <circle key={i} cx={x(p.timestamp)} cy={y(p.ai_score)} r={3} fill="var(--color-sheet)" stroke="var(--color-ink)" strokeWidth={1.5} />
          ),
        )}
        <text x={pad.l} y={H - 6} fontSize={11} fill="var(--color-ink-3)">
          0 s
        </text>
        <text x={W - pad.r} y={H - 6} fontSize={11} textAnchor="end" fill="var(--color-ink-3)">
          {tMax.toFixed(1)} s
        </text>
      </svg>
      <figcaption className="mt-1 text-[0.8125rem] leading-snug text-ink-3">
        Each point is a sampled frame. Squares above the dashed line scored over {pct(SUSPICIOUS)} and are listed below.
      </figcaption>
      <details className="mt-2">
        <summary className="inline-flex items-center gap-1.5 text-sm font-medium text-action">
          <Table2 aria-hidden className="size-4" /> Frame scores as a table
        </summary>
        <div className="mt-2 max-h-64 overflow-auto">
          <table className="w-full text-left text-sm tnum">
            <thead>
              <tr className="border-b border-rule text-ink-3">
                <th className="py-1 pr-4 font-medium">Time</th>
                <th className="py-1 pr-4 font-medium">AI score</th>
                <th className="py-1 font-medium">Verdict</th>
              </tr>
            </thead>
            <tbody>
              {pts.map((p, i) => (
                <tr key={i} className="border-b border-rule-soft">
                  <td className="py-1 pr-4 font-mono">{p.timestamp.toFixed(1)} s</td>
                  <td className="py-1 pr-4 font-mono">{pct(p.ai_score)}</td>
                  <td className="py-1">{p.ai_score >= SUSPICIOUS ? "Suspicious" : "Below threshold"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  )
}

export function VideoEvidence({ data }: { data: VideoAnalysis }) {
  const frames = useMemo(
    () => (Array.isArray(data.frame_scores) ? data.frame_scores.filter((f): f is FrameScore => !!f) : []),
    [data.frame_scores],
  )
  const suspicious = useMemo(
    () =>
      (Array.isArray(data.suspicious_frames) ? data.suspicious_frames : [])
        .map((f) => ({ ...f, src: safeDataImage(f.image_base64, ["image/jpeg", "image/png"]) }))
        .sort((a, b) => (b.ai_score ?? 0) - (a.ai_score ?? 0)),
    [data.suspicious_frames],
  )
  const segments = useMemo(
    () =>
      (Array.isArray(data.suspicious_segments) ? data.suspicious_segments : []).filter(
        (s) => isNum(s?.start_time) && isNum(s?.end_time),
      ),
    [data.suspicious_segments],
  )
  const fallbackChart = useMemo(
    () => (frames.length === 0 ? safeDataImage(data.timeline_image_base64, ["image/png"]) : null),
    [frames.length, data.timeline_image_base64],
  )

  return (
    <div className="space-y-3">
      <Panel
        title="Frame timeline"
        icon={Film}
        defaultOpen
        badge={
          <Chip tone="neutral">
            {isNum(data.scored_frames) && isNum(data.total_frames) && data.scored_frames !== data.total_frames
              ? `${data.scored_frames} of ${data.total_frames} frames scored`
              : `${data.total_frames ?? frames.length} frames sampled`}
          </Chip>
        }
      >
        <div className="space-y-4">
          {data.details && <Prose>{data.details}</Prose>}
          {frames.length > 0 ? (
            <Timeline frames={frames} />
          ) : fallbackChart ? (
            <img src={fallbackChart} alt="AI score over the length of the video" className="w-full rounded-[3px]" />
          ) : (
            <Notice>No frames could be scored. The file may be corrupt or use an unsupported codec.</Notice>
          )}
          {segments.length > 0 && (
            <div>
              <h4 className="mb-1.5 text-sm font-semibold">Suspicious stretches</h4>
              <ul className="space-y-1 text-[0.9375rem] text-ink-2">
                {segments.map((s, i) => (
                  <li key={i} className="font-mono tnum">
                    {num(s.start_time, 1)} s to {num(s.end_time, 1)} s
                  </li>
                ))}
              </ul>
              <p className="mt-1 text-[0.8125rem] leading-snug text-ink-3">
                Consecutive frames that all scored high. A spliced-in synthetic shot often shows up this way even when the
                whole-video score stays low.
              </p>
            </div>
          )}
        </div>
      </Panel>
      <Panel
        title="Suspicious frames"
        icon={Images}
        defaultOpen={suspicious.length > 0}
        badge={suspicious.length ? <Chip tone="bad">{suspicious.length}</Chip> : <Chip tone="good">None</Chip>}
      >
        {suspicious.length === 0 ? (
          <p className="text-[0.9375rem] text-ink-2">No sampled frame crossed the suspicion threshold.</p>
        ) : (
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {suspicious.slice(0, 12).map((f, i) => (
              <li key={`${f.frame_index ?? i}`} className="overflow-hidden rounded-[3px] border border-rule bg-white">
                {f.src ? (
                  <img src={f.src} alt={`Frame at ${num(f.timestamp, 1)} seconds`} className="aspect-video w-full bg-ink object-cover" loading="lazy" />
                ) : (
                  <div className="aspect-video w-full bg-bench" />
                )}
                <p className="flex items-center justify-between gap-2 px-2 py-1.5 text-sm">
                  <span className="font-mono tnum">{num(f.timestamp, 1)} s</span>
                  <Chip tone={toneOfRisk(f.ai_score)}>
                    <span className="font-mono tnum">{pct(f.ai_score)}</span>
                  </Chip>
                </p>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </div>
  )
}

// ── Batch ────────────────────────────────────────────────────

export function BatchEvidence({ data, files }: { data: BatchAnalysis; files?: File[] }) {
  const rows = Array.isArray(data.results) ? data.results : []
  const counts = rows.reduce(
    (acc, r) => {
      const t = toneOf(r.authenticity?.verdict)
      acc[t] += 1
      return acc
    },
    { good: 0, warn: 0, bad: 0, neutral: 0 },
  )
  const byName = useMemo(() => new Map((files ?? []).map((f) => [f.name, f])), [files])

  return (
    <section aria-labelledby="verdict-heading" className="sheet p-5 sm:p-6">
      <h2 id="verdict-heading" tabIndex={-1} className="text-lg font-semibold focus:outline-none">
        {rows.length} {rows.length === 1 ? "image" : "images"} checked
      </h2>
      <dl className="mt-3 flex flex-wrap gap-2">
        {(
          [
            ["bad", "Flagged"],
            ["warn", "Inconclusive"],
            ["good", "Likely authentic"],
            ["neutral", "Not assessed"],
          ] as const
        ).map(([tone, label]) =>
          counts[tone] ? (
            <div key={tone} className="contents">
              <dt className="sr-only">{label}</dt>
              <dd>
                <Chip tone={tone}>
                  {counts[tone]} {label.toLowerCase()}
                </Chip>
              </dd>
            </div>
          ) : null,
        )}
      </dl>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[32rem] text-left text-[0.9375rem]">
          <thead>
            <tr className="border-b border-rule text-sm text-ink-3">
              <th className="py-2 pr-3 font-medium">File</th>
              <th className="py-2 pr-3 font-medium">Detector verdict</th>
              <th className="py-2 pr-3 font-medium">Confidence</th>
              <th className="py-2 font-medium">Claim match</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={`${r.sha256 ?? i}-${i}`} className="border-b border-rule-soft align-middle">
                <td className="max-w-[16rem] py-2 pr-3">
                  <BatchName name={r.filename ?? `Image ${i + 1}`} file={r.filename ? byName.get(r.filename) : undefined} />
                </td>
                <td className="py-2 pr-3">
                  {r.error ? <Chip tone="bad">Failed</Chip> : <Chip tone={toneOf(r.authenticity?.verdict)}>{formatVerdict(r.authenticity?.verdict)}</Chip>}
                </td>
                <td className="py-2 pr-3 font-mono tnum">{pct(r.authenticity?.confidence)}</td>
                <td className="py-2">{r.context?.verdict ? formatVerdict(r.context.verdict) : <span className="text-ink-3">No claim</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function BatchName({ name, file }: { name: string; file?: File }) {
  return (
    <span className="flex items-center gap-2">
      {file && <BatchThumb file={file} />}
      <span className="truncate" title={name}>
        {name}
      </span>
    </span>
  )
}

function BatchThumb({ file }: { file: File }) {
  const url = useObjectUrl(file)
  return url ? <img src={url} alt="" className="size-9 shrink-0 rounded-[2px] object-cover" /> : null
}

