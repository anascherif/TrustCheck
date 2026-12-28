"use client"

import { useId, useMemo, useState } from "react"
import { Camera, ExternalLink, Fingerprint, Landmark, Map as MapIcon, Newspaper, ScanSearch, Search } from "lucide-react"
import type {
  AuthenticityResult,
  CameraInfo,
  ContextResult,
  CredibilityResult,
  FactCheckResult,
  GeolocationResult,
  HeatmapResult,
  ImageAnalysis,
} from "@/lib/types"
import { safeDataImage, safeHttpUrl } from "@/lib/safe"
import { formatVerdict, isNum, num, pct, toneOf } from "@/lib/verdict"
import { Chip } from "@/components/ui/tone"
import { Notice, Panel, Prose, Reading, SignalList } from "@/components/ui/panel"
import { cn } from "@/lib/utils"

function hasContent<T extends object>(obj: T | null | undefined): obj is T {
  return !!obj && Object.keys(obj).length > 0
}

function strList(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && x.trim().length > 0) : []
}

// ── Heatmap ──────────────────────────────────────────────────

function HeatmapPanel({ hm, originalUrl }: { hm: HeatmapResult; originalUrl?: string | null }) {
  const src = useMemo(() => safeDataImage(hm.heatmap_image_base64, ["image/png"]), [hm.heatmap_image_base64])
  const [view, setView] = useState<"heatmap" | "original">("heatmap")
  const [grid, setGrid] = useState(false)
  const groupId = useId()
  const hotspots = strList(hm.hotspots)
  const cells = Array.isArray(hm.grid_scores) && hm.grid_scores.length === 3 ? hm.grid_scores.flat().filter(isNum) : []
  const showGrid = grid && cells.length === 9
  const shown = view === "original" && originalUrl ? originalUrl : src

  return (
    <Panel
      title="Error level analysis"
      icon={ScanSearch}
      defaultOpen
      badge={
        hotspots.length > 0 ? (
          <Chip tone="bad">
            {hotspots.length} {hotspots.length === 1 ? "hotspot" : "hotspots"}
          </Chip>
        ) : src ? (
          <Chip tone="good">No hotspots</Chip>
        ) : undefined
      }
    >
      {!src ? (
        <Notice>The heatmap could not be produced for this file.</Notice>
      ) : (
        <div className="grid gap-5 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <figure className="min-w-0">
            <div className="mb-2 flex flex-wrap items-center gap-2">
              {originalUrl && (
                <div role="group" aria-labelledby={groupId} className="inline-flex rounded-[3px] border border-rule p-0.5">
                  <span id={groupId} className="sr-only">
                    Image shown
                  </span>
                  {(["heatmap", "original"] as const).map((v) => (
                    <button
                      key={v}
                      type="button"
                      aria-pressed={view === v}
                      onClick={() => setView(v)}
                      className={cn(
                        "rounded-[2px] px-2.5 py-1 text-sm font-medium",
                        view === v ? "bg-ink text-white" : "text-ink-2 hover:text-ink",
                      )}
                    >
                      {v === "heatmap" ? "Heatmap" : "Original"}
                    </button>
                  ))}
                </div>
              )}
              {cells.length === 9 && (
                <label className="inline-flex items-center gap-1.5 text-sm">
                  <input type="checkbox" className="size-4" checked={grid} onChange={(e) => setGrid(e.target.checked)} />
                  Show region scores
                </label>
              )}
            </div>
            <div className="relative overflow-hidden rounded-[3px] bg-ink">
              {shown && (
                <img
                  src={shown}
                  alt={
                    view === "heatmap"
                      ? "Error level heatmap. Brighter, redder areas changed more when re-compressed, which can indicate editing."
                      : "The original uploaded image"
                  }
                  className="block max-h-[28rem] w-full object-contain"
                />
              )}
              {showGrid && (
                <div className="pointer-events-none absolute inset-0 grid grid-cols-3 grid-rows-3" aria-hidden>
                  {cells.map((score, i) => (
                    <div key={i} className="flex items-start justify-start border border-white/40 p-1">
                      <span
                        className={cn(
                          "rounded-[2px] px-1 font-mono text-xs font-semibold tnum",
                          score > 0.1 ? "bg-critical text-white" : "bg-white/85 text-ink",
                        )}
                      >
                        {pct(score)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
            <figcaption className="mt-2 text-[0.8125rem] leading-snug text-ink-3">
              Red areas lost more detail on re-compression than their surroundings. Uniform colour suggests a single,
              unedited capture.
            </figcaption>
            {showGrid && (
              <table className="sr-only">
                <caption>Error level score by region</caption>
                <tbody>
                  {[0, 1, 2].map((r) => (
                    <tr key={r}>
                      {[0, 1, 2].map((c) => (
                        <td key={c}>{pct(cells[r * 3 + c])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </figure>

          <div className="min-w-0 space-y-4">
            <dl className="grid grid-cols-2 gap-3">
              <Reading label="Mean error level" mono>
                {pct(hm.ela_mean, 1)}
              </Reading>
              <Reading label="Peak error level" mono>
                {pct(hm.ela_max, 1)}
              </Reading>
            </dl>
            {hm.overall_assessment && <Prose>{hm.overall_assessment}</Prose>}
            {hotspots.length > 0 ? (
              <div>
                <h4 className="mb-1.5 text-sm font-semibold">Hotspots</h4>
                <SignalList items={hotspots} tone="bad" />
              </div>
            ) : (
              <p className="text-[0.9375rem] text-ink-2">No region stands out from the rest of the image.</p>
            )}
          </div>
        </div>
      )}
    </Panel>
  )
}

// ── AI-generation detector ───────────────────────────────────

function AuthenticityPanel({ auth }: { auth: AuthenticityResult }) {
  const details = typeof auth.details === "string" ? auth.details.split(" | Math:")[0] : ""
  const math = auth.math_analysis
  const indicators = strList(auth.indicators_found ?? auth.indicators)
  return (
    <Panel
      title="AI-generation detector"
      icon={Fingerprint}
      defaultOpen
      badge={<Chip tone={toneOf(auth.verdict)}>{formatVerdict(auth.verdict)}</Chip>}
    >
      <div className="space-y-4">
        {details && <Prose>{details}</Prose>}
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Reading label="Confidence" mono>
            {pct(auth.confidence)}
          </Reading>
          {isNum(auth.llm_risk_score) && (
            <Reading label="Vision model risk" mono>
              {pct(auth.llm_risk_score)}
            </Reading>
          )}
          {isNum(auth.math_risk_score) && (
            <Reading label="Latent-space risk" mono>
              {pct(auth.math_risk_score)}
            </Reading>
          )}
          {isNum(auth.fused_risk_score) && (
            <Reading label="Combined risk" mono>
              {pct(auth.fused_risk_score)}
            </Reading>
          )}
        </dl>
        {math && math.status !== "unavailable" && (isNum(math.hf_ai_score) || isNum(math.kl_score)) && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Statistical detectors</h4>
            <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {isNum(math.hf_ai_score) && (
                <Reading label="Classifier AI probability" mono>
                  {pct(math.hf_ai_score, 1)}
                </Reading>
              )}
              {isNum(math.kl_score) && (
                <Reading label="KL divergence" mono>
                  {num(math.kl_score, 2)}
                </Reading>
              )}
              {isNum(math.psnr_score) && (
                <Reading label="Reconstruction PSNR" mono>
                  {num(math.psnr_score, 1)} dB
                </Reading>
              )}
              {isNum(math.mse_score) && (
                <Reading label="Reconstruction MSE" mono>
                  {num(math.mse_score, 4)}
                </Reading>
              )}
            </dl>
          </div>
        )}
        {indicators.length > 0 && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Indicators</h4>
            <SignalList items={indicators} tone="neutral" />
          </div>
        )}
        {auth.model_used && <p className="text-[0.8125rem] text-ink-3">Model: {auth.model_used}</p>}
      </div>
    </Panel>
  )
}

// ── EXIF and location ────────────────────────────────────────

function cameraRows(c: CameraInfo): [string, string][] {
  const make = [c.make, c.model].filter((v) => typeof v === "string" && v.trim()).join(" ")
  const rows: [string, unknown][] = [
    ["Camera", make],
    ["Captured", c.datetime_original ?? c.datetime],
    ["ISO", c.iso],
    ["Aperture", c.f_number ? `f/${c.f_number}` : null],
    ["Exposure", c.exposure_time],
    ["Focal length", c.focal_length ? `${c.focal_length} mm` : null],
    ["Flash", c.flash],
    ["Software", c.software],
    ["Resolution", c.resolution],
  ]
  return rows
    .filter(([, v]) => v !== null && v !== undefined && String(v).trim() !== "")
    .map(([k, v]) => [k, String(v)])
}

function GeolocationPanel({ geo }: { geo: GeolocationResult }) {
  const rows = geo.camera_info ? cameraRows(geo.camera_info) : []
  const signals = [...strList(geo.forensic_signals), ...strList(geo.software_flags)]
  const place = geo.geocoded_location?.display_name
  const comparison = geo.location_comparison
  return (
    <Panel
      title="EXIF metadata and location"
      icon={Camera}
      badge={geo.verdict ? <Chip tone={toneOf(geo.verdict)}>{formatVerdict(geo.verdict)}</Chip> : undefined}
    >
      <div className="space-y-4">
        {(geo.details || geo.explanation) && <Prose>{geo.details || geo.explanation}</Prose>}
        {signals.length > 0 && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Metadata warnings</h4>
            <SignalList items={signals} tone="bad" />
          </div>
        )}
        {rows.length > 0 ? (
          <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-3">
            {rows.map(([k, v]) => (
              <Reading key={k} label={k}>
                {v}
              </Reading>
            ))}
          </dl>
        ) : (
          <p className="text-[0.9375rem] text-ink-2">
            No camera metadata. Social platforms strip EXIF on upload, so absence alone is not suspicious.
          </p>
        )}
        <p className="flex items-start gap-2 text-[0.9375rem]">
          <MapIcon aria-hidden className="mt-0.5 size-4 shrink-0 text-ink-3" />
          <span>
            {geo.has_gps ? (place ? `GPS places the capture at ${place}.` : "GPS coordinates are present.") : "No GPS coordinates in the file."}
            {comparison?.explanation && <span className="block text-ink-2">{comparison.explanation}</span>}
          </span>
        </p>
      </div>
    </Panel>
  )
}

// ── Claim vs. image ──────────────────────────────────────────

function ContextPanel({ ctx }: { ctx: ContextResult }) {
  const elements = strList(ctx.visual_elements_found)
  const contra = ctx.contradicting_evidence && ctx.contradicting_evidence !== "None found" ? ctx.contradicting_evidence : null
  return (
    <Panel
      title="Claim vs. image"
      icon={Search}
      badge={
        <Chip tone={toneOf(ctx.verdict)}>
          {formatVerdict(ctx.verdict)}
          {isNum(ctx.match_score) && <span className="font-mono tnum">{pct(ctx.match_score)}</span>}
        </Chip>
      }
    >
      <div className="space-y-4">
        {ctx.analysis && <Prose>{ctx.analysis}</Prose>}
        {ctx.supporting_evidence && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Supports the claim</h4>
            <SignalList items={[ctx.supporting_evidence]} tone="good" />
          </div>
        )}
        {contra && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Contradicts the claim</h4>
            <SignalList items={[contra]} tone="bad" />
          </div>
        )}
        {elements.length > 0 && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Seen in the image</h4>
            <ul className="flex flex-wrap gap-1.5">
              {elements.map((e, i) => (
                <li key={`${i}-${e}`} className="rounded-[3px] bg-bench px-2 py-0.5 text-sm">
                  {e}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </Panel>
  )
}

// ── Fact check ───────────────────────────────────────────────

function ExternalAnchor({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer nofollow"
      referrerPolicy="no-referrer"
      className="inline-flex items-center gap-1 font-medium text-action underline underline-offset-2 hover:no-underline"
    >
      {children}
      <ExternalLink aria-hidden className="size-3.5" />
      <span className="sr-only">(opens in a new tab)</span>
    </a>
  )
}

function FactCheckPanel({ fc }: { fc: FactCheckResult }) {
  const reviews = Array.isArray(fc.google_results) ? fc.google_results.slice(0, 5) : []
  const flags = strList(fc.red_flags)
  return (
    <Panel
      title="Fact check"
      icon={Newspaper}
      badge={<Chip tone={toneOf(fc.verdict)}>{formatVerdict(fc.verdict)}</Chip>}
    >
      <div className="space-y-4">
        {fc.details && <Prose>{fc.details}</Prose>}
        {flags.length > 0 && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Red flags</h4>
            <SignalList items={flags} tone="bad" />
          </div>
        )}
        {reviews.length > 0 ? (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Published fact checks</h4>
            <ul className="divide-y divide-rule-soft">
              {reviews.map((r, i) => {
                const href = safeHttpUrl(r.review_url)
                return (
                  <li key={`${i}-${r.review_publisher}`} className="py-2.5 text-[0.9375rem]">
                    <p className="font-semibold">
                      {r.review_publisher || "Unknown publisher"}
                      {r.review_rating && <span className="font-normal text-ink-2">: rated “{r.review_rating}”</span>}
                    </p>
                    {r.review_title && <p className="text-ink-2">{r.review_title}</p>}
                    {href && (
                      <p className="mt-0.5">
                        <ExternalAnchor href={href}>Read the review</ExternalAnchor>
                      </p>
                    )}
                  </li>
                )
              })}
            </ul>
          </div>
        ) : (
          <p className="text-[0.9375rem] text-ink-2">No published fact check matched this claim.</p>
        )}
        {fc.source && <p className="text-[0.8125rem] text-ink-3">Checked with: {fc.source}</p>}
      </div>
    </Panel>
  )
}

// ── Source credibility ───────────────────────────────────────

function CredibilityPanel({ cred }: { cred: CredibilityResult }) {
  const risks = strList(cred.risk_indicators)
  const recs = strList(cred.recommendations)
  return (
    <Panel
      title="Source credibility"
      icon={Landmark}
      badge={
        <Chip tone={toneOf(cred.verdict)}>
          {formatVerdict(cred.verdict)}
          {isNum(cred.credibility_score) && <span className="font-mono tnum">{pct(cred.credibility_score)}</span>}
        </Chip>
      }
    >
      <div className="space-y-4">
        {cred.analysis && <Prose>{cred.analysis}</Prose>}
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          {cred.domain && <Reading label="Domain">{cred.domain}</Reading>}
          {cred.source_type && <Reading label="Source type">{formatVerdict(cred.source_type)}</Reading>}
          {cred.bias_direction && cred.bias_direction !== "none" && (
            <Reading label="Bias">
              {formatVerdict(cred.bias_direction)}
              {cred.bias_severity ? `, ${cred.bias_severity}` : ""}
            </Reading>
          )}
        </dl>
        {risks.length > 0 && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">Risk indicators</h4>
            <SignalList items={risks} tone="bad" />
          </div>
        )}
        {recs.length > 0 && (
          <div>
            <h4 className="mb-1.5 text-sm font-semibold">What to do next</h4>
            <SignalList items={recs} tone="neutral" />
          </div>
        )}
      </div>
    </Panel>
  )
}

export default function ImageEvidence({ data, originalUrl }: { data: ImageAnalysis; originalUrl?: string | null }) {
  return (
    <div className="space-y-3">
      {data.heatmap && <HeatmapPanel hm={data.heatmap} originalUrl={originalUrl} />}
      {hasContent(data.authenticity) && <AuthenticityPanel auth={data.authenticity} />}
      {hasContent(data.geolocation) && <GeolocationPanel geo={data.geolocation} />}
      {hasContent(data.context) && <ContextPanel ctx={data.context} />}
      {hasContent(data.fact_check) && <FactCheckPanel fc={data.fact_check} />}
      {hasContent(data.credibility) && <CredibilityPanel cred={data.credibility} />}
    </div>
  )
}
