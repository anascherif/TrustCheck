/**
 * Response shapes of the TrustCheck API. Every field is optional on purpose:
 * analyses degrade when a provider is down, and stored history records can be
 * older than the current contract. Normalisation lives in lib/verdict.ts.
 */

export type MediaKind = "image" | "audio" | "video" | "batch"

export type Verdict =
  | "likely_ai_generated"
  | "likely_manipulated"
  | "likely_authentic"
  | "inconclusive"

export type RiskLevel = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"

/** Per-axis sub-verdicts use a wider, open vocabulary. */
export type LooseVerdict = string

export interface AxisScores {
  visual?: number | null
  context?: number | null
  source?: number | null
  [axis: string]: number | null | undefined
}

export interface Synthesis {
  risk_level?: RiskLevel | string
  risk_score?: number
  verdict?: Verdict | string
  trust_score?: number
  confidence?: number
  decisive_factor?: string
  narrative?: string
  visual_conflict?: boolean
  axis_weights?: AxisScores
  /** Weights after unassessed axes were dropped and the rest renormalised. */
  axis_weights_used?: AxisScores
  axis_scores?: AxisScores
}

export interface MathAnalysis {
  status?: string
  hf_ai_score?: number | null
  hf_verdict?: string | null
  kl_score?: number | null
  mse_score?: number | null
  psnr_score?: number | null
  [key: string]: unknown
}

export interface DetectorSignal {
  name?: string
  probability?: number | null
  weight?: number
  available?: boolean
}

export interface AuthenticityResult {
  verdict?: LooseVerdict
  confidence?: number
  details?: string
  model_used?: string
  indicators?: string[]
  indicators_found?: string[]
  llm_risk_score?: number | null
  math_risk_score?: number | null
  fused_risk_score?: number | null
  ai_probability?: number | null
  signals?: DetectorSignal[]
  /** True when the vision LLM alone pointed to "authentic" and was not trusted for it. */
  authentic_guard?: boolean
  math_analysis?: MathAnalysis
}

export interface HeatmapResult {
  heatmap_image_base64?: string
  hotspots?: string[]
  ela_mean?: number
  ela_max?: number
  grid_scores?: number[][] | null
  overall_assessment?: string | null
  method?: string
}

export interface CameraInfo {
  make?: string | null
  model?: string | null
  datetime?: string | null
  datetime_original?: string | null
  iso?: string | number | null
  f_number?: string | number | null
  exposure_time?: string | number | null
  focal_length?: string | number | null
  flash?: string | null
  software?: string | null
  resolution?: string | null
  [key: string]: unknown
}

export interface GeocodedLocation {
  display_name?: string
  city?: string
  country?: string
  [key: string]: unknown
}

export interface GeolocationResult {
  verdict?: LooseVerdict
  details?: string
  explanation?: string
  has_gps?: boolean
  camera_info?: CameraInfo
  forensic_signals?: string[]
  software_flags?: string[]
  geocoded_location?: GeocodedLocation | null
  location_comparison?: { verdict?: string; explanation?: string; [key: string]: unknown } | null
  [key: string]: unknown
}

export interface ContextResult {
  verdict?: LooseVerdict
  match_score?: number
  analysis?: string
  supporting_evidence?: string
  contradicting_evidence?: string
  visual_elements_found?: string[]
}

export interface GoogleFactCheck {
  claim_text?: string
  claimant?: string
  review_publisher?: string
  review_rating?: string
  review_title?: string
  review_url?: string
}

export interface FactCheckResult {
  verdict?: LooseVerdict
  score?: number
  details?: string
  source?: string
  google_results?: GoogleFactCheck[]
  red_flags?: string[]
  recommended_sources?: string[]
}

export interface CredibilityResult {
  verdict?: LooseVerdict
  credibility_score?: number
  analysis?: string
  domain?: string
  source_type?: string
  bias_direction?: string
  bias_severity?: string
  risk_indicators?: string[]
  recommendations?: string[]
}

export interface ImageAnalysis {
  filename?: string
  sha256?: string
  timestamp?: string
  verdict?: Verdict | string
  risk_level?: RiskLevel | string
  risk_score?: number
  trust_score?: number
  ai_score?: number
  reasoning?: string
  interpretation?: string
  synthesis?: Synthesis
  authenticity?: AuthenticityResult
  heatmap?: HeatmapResult
  geolocation?: GeolocationResult
  context?: ContextResult
  fact_check?: FactCheckResult
  credibility?: CredibilityResult
  taskTimings?: Record<string, number>
  task_errors?: Record<string, string>
}

export interface VoiceFeatures {
  duration_sec?: number
  pitch_cv?: number
  rms_cv?: number
  spectral_flatness?: number
  spectral_entropy?: number
  jitter_local?: number
  hnr_db?: number
  min_rms_db?: number
  [key: string]: unknown
}

export interface VoiceAnalysis {
  filename?: string
  sha256?: string
  verdict?: Verdict | string
  risk_level?: RiskLevel | string
  /** 0-1, equals ai_score when the detector produced one, else 0.5 (no evidence). */
  risk_score?: number
  trust_score?: number
  /** null when there was too little speech to score. */
  ai_score?: number | null
  confidence?: number
  details?: string
  interpretation?: string
  flags?: string[]
  evidence?: string[]
  features?: VoiceFeatures
  model_used?: string
  sample_rate?: number
}

export interface FrameScore {
  timestamp?: number
  /** null when every detector failed on this frame. */
  ai_score?: number | null
  smoothed_ai_score?: number | null
  verdict?: string
  frame_index?: number
  sample_reason?: "interval" | "scene_cut" | string
}

export interface SuspiciousSegment {
  start_frame?: number
  end_frame?: number
  start_time?: number
  end_time?: number
}

export interface SuspiciousFrame extends FrameScore {
  image_base64?: string
}

export interface VideoAnalysis {
  filename?: string
  sha256?: string
  overall_verdict?: Verdict | string
  verdict?: Verdict | string
  risk_level?: RiskLevel | string
  /** 0-1, equals ai_score when frames were scored, else 0.5 (no evidence). */
  risk_score?: number
  trust_score?: number
  /** Robust temporal aggregate of the per-frame scores; null when no frame was scored. */
  ai_score?: number | null
  aggregate_ai_score?: number | null
  average_ai_score?: number | null
  details?: string
  total_frames?: number
  scored_frames?: number
  scene_cuts?: number
  /** "math" (default), "math+llm" when the vision LLM is enabled per frame. */
  frame_detectors?: string
  frame_scores?: (FrameScore | null)[]
  suspicious_segments?: SuspiciousSegment[]
  timeline_image_base64?: string
  suspicious_frames?: SuspiciousFrame[]
  cached?: boolean
}

export interface BatchItem {
  filename?: string
  sha256?: string
  authenticity?: AuthenticityResult
  context?: ContextResult | null
  error?: string | { code?: string; message?: string }
  task_errors?: Record<string, string>
}

export interface BatchAnalysis {
  results?: BatchItem[]
  total?: number
}

export interface ProviderInfo {
  name?: string
  emoji?: string
  connected?: boolean
}

export interface StatusLimits {
  max_image_mb?: number
  max_audio_mb?: number
  max_video_mb?: number
  max_batch_files?: number
  max_claim_chars?: number
  [key: string]: number | undefined
}

export interface StatusResponse {
  status?: string
  version?: string
  providers?: Record<string, ProviderInfo>
  supabase_connected?: boolean
  auth_required?: boolean
  ui_available?: boolean
  limits?: StatusLimits
}

export interface HistoryEntry {
  id?: string | number
  file_hash?: string
  filename?: string
  analysis_type?: string
  created_at?: string
}

export interface HistoryResponse {
  analyses?: HistoryEntry[]
}

export interface StoredAnalysis {
  id?: string | number
  file_hash?: string
  filename?: string
  analysis_type?: string
  created_at?: string
  results?: unknown
}

/** A finished analysis of any kind, tagged so the report can pick a layout. */
export type AnyReport =
  | { kind: "image"; data: ImageAnalysis }
  | { kind: "audio"; data: VoiceAnalysis }
  | { kind: "video"; data: VideoAnalysis }
  | { kind: "batch"; data: BatchAnalysis }
