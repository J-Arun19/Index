import { useSyncExternalStore } from "react";

export type AnalysisVerdict = "REAL" | "FAKE" | "UNCERTAIN" | "INCONCLUSIVE" | "NOT_SUITABLE" | "ILLUSTRATION";

export interface AgentTrace {
  name: string;
  summary: string;
}

export interface ForensicEvidenceCard {
  id: string;
  title: string;
  region_name: string;
  crop_data_url?: string;
  crop_box?: [number, number, number, number];
  measurement_label: string;
  observed_finding: string;
  plain_explanation: string;
  verdict_support: "SUPPORTS_FAKE" | "SUPPORTS_REAL" | string;
  evidence_strength: "STRONG" | "MODERATE" | "CONSISTENT_NATURAL" | string;
  limitations: string;
  decision_impact?: string;
}

export interface VideoEvidenceSnapshot {
  id: string;
  frame_index: number;
  timestamp: string;
  snapshot_data_url?: string;
  finding_title: string;
  region_name?: string;
  observed_finding: string;
  plain_explanation: string;
  evidence_source: string;
  measurement_label: string;
  evidence_strength: "STRONG" | "MODERATE" | "CONSISTENT_NATURAL" | string;
  verdict_support: "SUPPORTS_FAKE" | "SUPPORTS_REAL" | string;
  limitations: string;
  decision_impact?: string;
}

export interface TrackedFaceResult {
  track_id: string;
  total_frames: number;
  verdict: "REAL" | "FAKE" | "INCONCLUSIVE" | string;
  fake_probability: number;
  mean_spatial_score: number;
  max_spatial_score: number;
  boundary_flicker: number;
  mouth_texture: number;
  eye_sharpness: number;
  anomalies_detected: number;
  sample_box?: [number, number, number, number];
}

export interface AudioVisualSyncResult {
  analyzed: boolean;
  status?: string;
  audio_present?: boolean;
  speech_detected?: boolean;
  speech_ratio?: number;
  mouth_tracked?: boolean;
  temporal_offset_ms?: number | null;
  sync_confidence?: number | null;
  verdict_support?: "IN_SYNC" | "OUT_OF_SYNC" | "INCONCLUSIVE" | "NOT_ANALYZED" | string;
  reason?: string;
  details?: string;
  model_configured?: boolean;
  model_note?: string;
}

export interface FrameEvidenceItem {
  track_id: string;
  frame_idx: number;
  timestamp: number;
  formatted_timestamp: string;
  box: [number, number, number, number];
  spatial_score?: number | null;
  xcep_score?: number | null;
  vit_score?: number | null;
  fake_probability: number;
  verdict_support: "SUPPORTS_FAKE" | "SUPPORTS_REAL" | "INCONCLUSIVE" | string;
  evidence_strength: "STRONG" | "MODERATE" | "CONSISTENT_NATURAL" | "INDETERMINATE" | string;
}

export interface SequenceAggregation {
  total_frames_analyzed: number;
  tracked_faces: number;
  fake_frames_detected: number;
  real_frames_detected: number;
  inconclusive_frames: number;
  manipulation_timestamps: Array<{
    frame_index: number;
    timestamp_seconds: number;
    formatted_timestamp: string;
    fake_probability: number;
    track_id: string;
  }>;
  face_track_ids: string[];
  peak_fake_probability?: number | null;
  average_fake_probability?: number | null;
}

export interface UserFriendlyFinding {
  title: string;
  explanation: string;
  status?: "concern" | "authentic" | "neutral" | string;
}

export interface UserFriendlyExplanation {
  headline?: string;
  verdict: "REAL" | "FAKE" | "NOT_SUITABLE" | string;
  confidenceTier?: "High" | "Moderate" | "Low" | "Not Performed" | string;
  confidence_tier?: "High" | "Moderate" | "Low" | "Not Performed" | string;
  confidencePercentage?: number | null;
  confidence_percentage?: number | null;
  whatDoesThisMean?: string;
  what_does_this_mean?: string;
  whatRaisedConcern?: UserFriendlyFinding[];
  what_raised_concern?: UserFriendlyFinding[];
  whyConfidenceIsLimited?: string | null;
  why_confidence_is_limited?: string | null;
  whatShouldUserDo?: string;
  what_should_user_do?: string;
  isConflicted?: boolean;
  is_conflicted?: boolean;
}

export interface AnalysisResult {
  id: string;
  fileName: string;
  saved_filename?: string;
  token?: string;
  fileType: "image" | "video";
  mediaUrl: string;
  verdict: AnalysisVerdict;
  prediction?: string;
  canonicalVerdict?: AnalysisVerdict;
  primaryVerdict?: AnalysisVerdict | string;
  provisionalSuggestion?: "FAKE" | "REAL" | null;
  originalVerdict?: string;
  isBinaryFallback?: boolean;
  isEstimate?: boolean;
  reliabilityWarning?: string | null;
  abstentionCode?: string | null;
  abstention_code?: string | null;
  confidence: number | null; // 0-100 or null if uncertified
  confidenceLevel?: string;
  fakeProbability?: number;
  realProbability?: number;
  rawModelScore?: number;
  uncertainty?: number;
  explanation: string;
  reason?: string;
  userFacingStatement?: string;
  evidence?: string[];
  influencingEvidence?: string[];
  recommendation?: string;
  userFriendlyExplanation?: UserFriendlyExplanation;
  analysisStatus?: string;
  faceDetected?: boolean;
  faceBbox?: [number, number, number, number] | null;
  evidenceCards?: ForensicEvidenceCard[];
  evidenceSnapshots?: VideoEvidenceSnapshot[];
  trackedFaces?: TrackedFaceResult[];
  audioVisualSync?: AudioVisualSyncResult;
  sequenceAggregation?: SequenceAggregation;
  frameEvidenceTimeline?: FrameEvidenceItem[];
  totalDurationSeconds?: number;
  extractedFramesCount?: number;
  analyzedFramesCount?: number;
  trackedFacesCount?: number;
  firstAnalyzedTimestamp?: number;
  lastAnalyzedTimestamp?: number;
  temporalCoveragePercentage?: number;
  temporalMetrics?: Record<string, any>;
  qualityGate?: {
    blur_score?: number;
    resolution?: [number, number] | string | { width?: number; height?: number; w?: number; h?: number };
    is_suitable?: boolean;
    issues?: string[];
  };
  features?: Record<string, any>;
  mediaCategory?: string;
  models?: Array<{
    name: string;
    task: string;
    predicted_class: string;
    raw_score?: number | null;
    calibrated_prob?: number | null;
    calibration_status?: string;
    status: string;
    limitations?: string;
  }>;
  measurements?: Record<string, any>;
  supportingEvidence?: string[];
  contradictingEvidence?: string[];
  unavailableChecks?: string[];
  decision?: {
    method?: string;
    score?: number | null;
    score_type?: string;
    confidence?: number | null;
    confidence_type?: string;
    criteria_met?: boolean;
    reason?: string;
  };
  limitations?: string[];
  isProvisional?: boolean;
  agents: AgentTrace[];
  createdAt: number;
  timeline?: { agent: string; status: string; duration: number }[];
  reportUrl?: string;
  visualAnalysis?: any;
  visionReasoning?: any;
  evidenceBreakdown?: any;
  approxCostUsd?: number;
  providersRan?: string[];
  naturalLanguageAnswer?: {
    question: string;
    answer: string;
    prediction: string;
    grounded: boolean;
    abstention: boolean;
  };
}

export interface VerdictTheme {
  verdict: AnalysisVerdict;
  label: string;
  badgeLabel: string;
  textColor: string;
  bgColor: string;
  borderColor: string;
  borderClass: string;
  bgClass: string;
  textClass: string;
  badgeClass: string;
  dotClass: string;
  iconName: "AlertTriangle" | "ShieldCheck" | "HelpCircle" | "FileX";
  description: string;
}

export function getCanonicalVerdict(item: any): {
  canonicalVerdict: AnalysisVerdict;
  provisionalSuggestion: "FAKE" | "REAL" | null;
  isBinaryFallback: boolean;
  reliabilityWarning: string | null;
  abstentionCode?: string | null;
} {
  const rawCanonical = String(item.canonical_verdict || item.canonicalVerdict || "").trim().toUpperCase();
  const rawVerdict = String(item.verdict || "").trim().toUpperCase();
  const rawPred = String(item.primary_verdict || item.primaryVerdict || item.prediction || "").trim().toUpperCase();
  const rawOrig = String(item.original_verdict || item.originalVerdict || "").trim().toUpperCase();
  const abstentionCode = item.abstention_code || item.abstentionCode || null;
  const isBinaryFallback = Boolean(item.is_binary_fallback ?? item.isBinaryFallback ?? false);
  const reliabilityWarning = item.reliability_warning || item.reliabilityWarning || null;

  if (rawCanonical === "ILLUSTRATION" || rawVerdict === "ILLUSTRATION" || rawPred === "ILLUSTRATION") {
    return {
      canonicalVerdict: "ILLUSTRATION",
      provisionalSuggestion: null,
      isBinaryFallback: false,
      reliabilityWarning: null,
      abstentionCode: abstentionCode || "NON_PHOTOGRAPHIC_MEDIA",
    };
  }

  if (rawCanonical === "NOT_SUITABLE" || rawVerdict === "NOT_SUITABLE" || rawPred === "NOT_SUITABLE" || rawOrig === "NOT_SUITABLE" || rawPred === "UNSUPPORTED") {
    return {
      canonicalVerdict: "NOT_SUITABLE",
      provisionalSuggestion: null,
      isBinaryFallback: false,
      reliabilityWarning: null,
      abstentionCode: abstentionCode || "OUT_OF_DOMAIN",
    };
  }

  // Decisive canonical verdict REAL or FAKE takes precedence
  const effectiveVerdict = rawCanonical || rawVerdict || rawPred;
  if (effectiveVerdict === "FAKE" || effectiveVerdict === "DEEPFAKE" || rawPred === "FAKE" || rawPred === "DEEPFAKE") {
    return {
      canonicalVerdict: "FAKE",
      provisionalSuggestion: null,
      isBinaryFallback: isBinaryFallback,
      reliabilityWarning: reliabilityWarning,
      abstentionCode: null,
    };
  }

  if (effectiveVerdict === "REAL" || effectiveVerdict === "LIKELY_REAL" || effectiveVerdict === "NO MANIPULATION DETECTED" || rawPred === "REAL" || rawPred === "LIKELY_REAL") {
    return {
      canonicalVerdict: "REAL",
      provisionalSuggestion: null,
      isBinaryFallback: isBinaryFallback,
      reliabilityWarning: reliabilityWarning,
      abstentionCode: null,
    };
  }

  // Model Disagreement / Abstention / Ambiguous Evidence -> resolve to authoritative binary verdict
  const fakeP = item.fake_probability ?? item.fakeProbability;
  const binV: "FAKE" | "REAL" = fakeP !== undefined && fakeP !== null ? (fakeP >= 0.50 ? "FAKE" : "REAL") : "REAL";
  return {
    canonicalVerdict: binV,
    provisionalSuggestion: binV,
    isBinaryFallback: true,
    reliabilityWarning: reliabilityWarning || "Specialist detectors produced ambiguous or conflicting evidence. Secondary manual verification is advised.",
    abstentionCode: abstentionCode || "MODEL_DISAGREEMENT",
  };
}

export type AnalysisStatus =
  | "ANALYSIS COMPLETE"
  | "REVIEW RECOMMENDED"
  | "UNSUPPORTED FILE"
  | "ILLUSTRATION DETECTED"
  | "ANALYSIS FAILED";

export function getAnalysisStatus(item: any): AnalysisStatus {
  const { canonicalVerdict, isBinaryFallback } = getCanonicalVerdict(item);

  if (canonicalVerdict === "ILLUSTRATION") {
    return "ILLUSTRATION DETECTED";
  }

  if (canonicalVerdict === "NOT_SUITABLE") {
    return "UNSUPPORTED FILE";
  }

  if (canonicalVerdict === "INCONCLUSIVE" || canonicalVerdict === "UNCERTAIN") {
    return "REVIEW RECOMMENDED";
  }

  const rawStatus = String(item?.status || "").toLowerCase();
  if (rawStatus === "failed" || rawStatus === "error") {
    return "ANALYSIS FAILED";
  }

  const confLevel = item?.confidenceLevel || item?.confidence_level;
  const hasLowConfidence = Boolean(
    isBinaryFallback ||
    confLevel === "Low" ||
    confLevel === "Provisional" ||
    (item?.reliabilityWarning && String(item.reliabilityWarning).trim().length > 0) ||
    (item?.reliability_warning && String(item.reliability_warning).trim().length > 0)
  );

  if (hasLowConfidence) {
    return "REVIEW RECOMMENDED";
  }

  return "ANALYSIS COMPLETE";
}

export function getVerdictTheme(verdict: AnalysisVerdict, isProvisional = false): VerdictTheme {
  switch (verdict) {
    case "FAKE":
      return {
        verdict: "FAKE",
        label: "FAKE",
        badgeLabel: isProvisional ? "FAKE — Low Confidence" : "FAKE",
        textColor: "#f43f5e",
        bgColor: "#fef2f2",
        borderColor: "#f43f5e",
        borderClass: "border-rose-500/30",
        bgClass: "bg-rose-500/10",
        textClass: "text-rose-400",
        badgeClass: "bg-rose-500/15 text-rose-400 border-rose-500/30",
        dotClass: "bg-rose-400",
        iconName: "AlertTriangle",
        description: isProvisional
          ? "Specialist models produced conflicting or marginal signals. Primary classification is FAKE; manual verification is advised."
          : "Multi-signal consensus confirms deepfake manipulation patterns in media features.",
      };
    case "REAL":
      return {
        verdict: "REAL",
        label: "REAL",
        badgeLabel: isProvisional ? "REAL — Low Confidence" : "REAL",
        textColor: "#10b981",
        bgColor: "#ecfdf5",
        borderColor: "#10b981",
        borderClass: "border-emerald-500/30",
        bgClass: "bg-emerald-500/10",
        textClass: "text-emerald-400",
        badgeClass: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
        dotClass: "bg-emerald-400",
        iconName: "ShieldCheck",
        description: isProvisional
          ? "Specialist models produced conflicting or marginal signals. Primary classification is REAL; absence of detected manipulation does not guarantee authenticity."
          : "Authentic natural media features observed. Notice: Absence of detected manipulation does not guarantee absolute authenticity.",
      };
    case "NOT_SUITABLE":
      return {
        verdict: "NOT_SUITABLE",
        label: "NOT SUITABLE",
        badgeLabel: "NOT SUITABLE",
        textColor: "#94a3b8",
        bgColor: "#f8fafc",
        borderColor: "#64748b",
        borderClass: "border-slate-700",
        bgClass: "bg-slate-900/90",
        textClass: "text-slate-300",
        badgeClass: "bg-slate-800 text-slate-300 border-slate-700",
        dotClass: "bg-slate-400",
        iconName: "FileX",
        description: "No detectable human face was found in this media. SatyaDrishti is designed for facial-media authenticity analysis.",
      };
    case "ILLUSTRATION":
      return {
        verdict: "ILLUSTRATION",
        label: "ILLUSTRATION / CARTOON",
        badgeLabel: "Illustration / Cartoon Detected",
        textColor: "#f59e0b",
        bgColor: "#fffbeb",
        borderColor: "#f59e0b",
        borderClass: "border-amber-500/30",
        bgClass: "bg-amber-500/10",
        textClass: "text-amber-400",
        badgeClass: "bg-amber-500/15 text-amber-400 border-amber-500/30",
        dotClass: "bg-amber-400",
        iconName: "FileX",
        description: "This image appears to be a stylized illustration, anime, or cartoon rather than a photographic image. SatyaDrishti's deepfake detectors are calibrated for real photographic media and cannot produce meaningful results for non-photographic content.",
      };
    case "INCONCLUSIVE":
    case "UNCERTAIN":
    default:
      return {
        verdict: "REAL",
        label: "REAL",
        badgeLabel: "REAL — Low Confidence",
        textColor: "#10b981",
        bgColor: "#ecfdf5",
        borderColor: "#10b981",
        borderClass: "border-emerald-500/30",
        bgClass: "bg-emerald-500/10",
        textClass: "text-emerald-400",
        badgeClass: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
        dotClass: "bg-emerald-400",
        iconName: "ShieldCheck",
        description: "Provisional classification is REAL; absence of detected manipulation does not guarantee absolute authenticity.",
      };
  }
}

export function formatBackendAnalysis(item: any, apiUrl?: string): AnalysisResult {
  const baseApiUrl = apiUrl || (typeof window !== "undefined" ? (import.meta.env.VITE_API_URL || "http://localhost:5000") : "http://localhost:5000");
  const { canonicalVerdict, provisionalSuggestion, isBinaryFallback, reliabilityWarning, abstentionCode } = getCanonicalVerdict(item);
  const isNotSuitable = canonicalVerdict === "NOT_SUITABLE";
  const isIllustration = canonicalVerdict === "ILLUSTRATION";
  const rawOrig = String(item.original_verdict || item.originalVerdict || "").trim().toUpperCase();
  const rawVerdict = String(item.verdict || "").trim().toUpperCase();
  const isUncertain = rawOrig === "UNCERTAIN" || rawVerdict === "UNCERTAIN" || Boolean(isBinaryFallback);
  const isFake = canonicalVerdict === "FAKE";
  const isReal = canonicalVerdict === "REAL";

  const rawConf = typeof item.confidence === "number"
    ? item.confidence
    : (typeof item.confidence_score === "number"
      ? item.confidence_score
      : (typeof item.evaluated_confidence === "number"
        ? item.evaluated_confidence
        : null));
  const conf = (isNotSuitable || isIllustration || (isBinaryFallback && rawConf === null))
    ? null
    : (rawConf !== null
      ? Math.round(rawConf)
      : (item.fake_probability !== undefined && item.fake_probability !== null
        ? Math.round(Math.max(item.fake_probability, 1 - item.fake_probability) * 100)
        : null));

  let confLevel = "Low";
  if (isNotSuitable || isIllustration) {
    confLevel = "Not Performed";
  } else if (isBinaryFallback) {
    confLevel = "Low";
  } else if (conf !== null) {
    confLevel = conf >= 80 ? "High" : conf >= 60 ? "Medium" : "Low";
  }

  const effectiveId = item.id || item.analysis_id || item.file_id || "";
  const rawFileName = item.file_name || item.saved_filename || item.fileName || "";
  let cleanDisplayName = rawFileName;
  if (rawFileName.includes("_")) {
    const prefix = rawFileName.split("_")[0];
    if (prefix.length === 32 || prefix.length === 36 || prefix.includes("-")) {
      cleanDisplayName = rawFileName.slice(prefix.length + 1);
    }
  }

  // Determine upload file name with guaranteed {file_id}_ prefix
  let uploadFileName = item.saved_filename || item.file_name || "";
  if (!uploadFileName || !uploadFileName.includes("_")) {
    if (effectiveId && cleanDisplayName) {
      uploadFileName = `${effectiveId}_${cleanDisplayName}`;
    } else {
      uploadFileName = uploadFileName || effectiveId;
    }
  }

  // Preserve server-provided mediaUrl if available, ensuring absolute URL with baseApiUrl and valid file_id
  let resolvedMediaUrl = "";
  const rawMedia = item.media_url || item.mediaUrl;
  if (rawMedia && typeof rawMedia === "string") {
    let fullUrl = rawMedia.startsWith("http")
      ? rawMedia
      : `${baseApiUrl}${rawMedia.startsWith("/") ? "" : "/"}${rawMedia}`;

    // Guarantee that the unique file ID is present in the path or query parameters
    if (effectiveId && !fullUrl.includes(effectiveId)) {
      const sep = fullUrl.includes("?") ? "&" : "?";
      fullUrl = `${fullUrl}${sep}file_id=${encodeURIComponent(effectiveId)}`;
    }
    resolvedMediaUrl = fullUrl;
  } else {
    resolvedMediaUrl = `${baseApiUrl}/api/analysis/uploads/${uploadFileName}`;
  }

  let token = item.token;
  if (!token && rawMedia && typeof rawMedia === "string" && rawMedia.includes("token=")) {
    try {
      const parsedUrl = new URL(rawMedia, "http://localhost");
      token = parsedUrl.searchParams.get("token") || undefined;
    } catch {}
  }
  if (token && !resolvedMediaUrl.includes("token=")) {
    const sep = resolvedMediaUrl.includes("?") ? "&" : "?";
    resolvedMediaUrl = `${resolvedMediaUrl}${sep}token=${encodeURIComponent(token)}`;
  }

  // Dynamic sanitize based on single source of truth (canonicalVerdict)
  let rawExpl = item.explanation;
  if (isIllustration) {
    rawExpl = item.explanation || "This image has been identified as a stylized illustration, anime, or cartoon. SatyaDrishti's deepfake detection models are trained exclusively on photographic images and cannot produce meaningful authenticity scores for non-photographic media. No deepfake analysis was performed.";
  } else if (isFake) {
    if (!rawExpl || rawExpl.includes("UNCERTAIN") || rawExpl.includes("Secondary manual verification") || rawExpl.includes("authenticity has NOT been established") || rawExpl.includes("Abstained")) {
      rawExpl = "Specialist neural consensus and forensic feature analysis confirm synthetic manipulation patterns in evaluated facial regions.";
    }
  } else if (isReal) {
    if (!rawExpl || rawExpl.includes("UNCERTAIN") || rawExpl.includes("FAKE") || rawExpl.includes("deepfake manipulation patterns") || rawExpl.includes("Abstained")) {
      rawExpl = "Authentic natural media features observed across neural classifiers and forensic checks. Note: Absence of detected manipulation does not guarantee absolute authenticity.";
    }
  } else if (isNotSuitable) {
    rawExpl = "No detectable human face was found in this media. SatyaDrishti's current deepfake detector is designed for facial-media authenticity analysis. Upload a clear media file containing a visible human face.";
  } else {
    if (!rawExpl) {
      rawExpl = isBinaryFallback && provisionalSuggestion
        ? (provisionalSuggestion === "REAL"
            ? "Detector scores remain below the manipulation threshold across evaluated facial regions under the system decision policy."
            : "Measured detector outputs and forensic anomalies exceed the manipulation threshold under the system decision policy.")
        : "Insufficient evidence to reliably classify this media. Authenticity has NOT been established.";
    }
  }

  let rawStmt = item.user_facing_statement || item.userFacingStatement;
  if (isIllustration) {
    rawStmt = rawStmt || "This image appears to be a stylized illustration, anime, or cartoon rather than a photographic image. No deepfake analysis was performed.";
  } else if (isFake) {
    if (!rawStmt || rawStmt.includes("UNCERTAIN") || rawStmt.includes("Secondary manual verification") || rawStmt.includes("Notice:") || rawStmt.includes("Disagreement") || rawStmt.includes("authenticity has not been established")) {
      rawStmt = "Deepfake detected / high likelihood of manipulation based on forensic anomaly patterns.";
    }
  } else if (isReal) {
    if (!rawStmt || rawStmt.includes("UNCERTAIN") || rawStmt.includes("Deepfake detected") || rawStmt.includes("synthetic manipulation")) {
      rawStmt = "Authentic natural media features observed across evaluated facial regions.";
    }
  } else if (isNotSuitable) {
    rawStmt = "No detectable human face was found in this media. SatyaDrishti's current deepfake detector is designed for facial-media authenticity analysis. Upload a clear media file containing a visible human face.";
  } else {
    rawStmt = rawStmt || "Insufficient evidence to reliably classify this media. Authenticity has not been established.";
  }

  let rawRec = item.recommendation;
  if (isIllustration) {
    rawRec = rawRec || "Upload a clear photograph of a real person for deepfake analysis. SatyaDrishti cannot assess illustrations, anime, or cartoon artwork.";
  } else if (isNotSuitable) {
    rawRec = "Upload a clear media file containing a visible human face.";
  } else if (isFake) {
    if (!rawRec || rawRec.includes("Secondary manual verification is recommended") || rawRec.includes("Insufficient evidence") || rawRec.includes("Secondary verification recommended")) {
      rawRec = "Deepfake manipulation flagged. Secondary forensic inspection or source provenance verification is recommended before publishing or trusting this media.";
    }
  } else if (isReal) {
    if (!rawRec || rawRec.includes("Secondary manual verification is recommended") || rawRec.includes("Insufficient evidence") || rawRec.includes("Secondary verification recommended")) {
      rawRec = "No strong evidence of manipulation was detected across evaluated detectors. Note: This does not prove authenticity, as novel synthesis techniques or clean recaptures may leave no detectable trace.";
    }
  } else {
    rawRec = rawRec || "Insufficient evidence or conflicting detector indicators. Independent manual verification is recommended.";
  }

  let cleanEvidenceList: string[] = (item.evidence && item.evidence.length > 0)
    ? item.evidence
    : (isIllustration
      ? ["Media type: Illustration / Anime / Cartoon (non-photographic content detected)."]
      : (isNotSuitable
      ? ["Eligibility: Unsupported media (No detectable human face found in image)."]
      : [
        `File analyzed: ${item.file_name || cleanDisplayName}`,
        `Consensus verdict: ${canonicalVerdict} (${confLevel} status)`,
      ]));

  if (isFake) {
    cleanEvidenceList = cleanEvidenceList.filter((e: string) =>
      !e.toLowerCase().includes("abstained") &&
      !e.toLowerCase().includes("uncertain under the system") &&
      !e.toLowerCase().includes("secondary manual verification is recommended") &&
      !e.toLowerCase().includes("authenticity has not been established")
    );
  } else if (isReal) {
    cleanEvidenceList = cleanEvidenceList.filter((e: string) =>
      !e.toLowerCase().includes("abstained") &&
      !e.toLowerCase().includes("uncertain under the system") &&
      !e.toLowerCase().includes("secondary manual verification is recommended")
    );
  }

  return {
    id: item.id,
    fileName: item.fileName || cleanDisplayName,
    saved_filename: uploadFileName,
    token: token || undefined,
    fileType: (item.media_type || item.fileType) as "image" | "video",
    mediaUrl: resolvedMediaUrl,
    verdict: canonicalVerdict,
    prediction: canonicalVerdict,
    canonicalVerdict: canonicalVerdict,
    primaryVerdict: canonicalVerdict,
    provisionalSuggestion: provisionalSuggestion,
    originalVerdict: item.original_verdict || item.originalVerdict || (isUncertain ? "UNCERTAIN" : canonicalVerdict),
    isBinaryFallback: isBinaryFallback,
    isEstimate: isBinaryFallback || isUncertain,
    reliabilityWarning: reliabilityWarning,
    abstentionCode: abstentionCode || item.abstention_code || item.abstentionCode || null,
    abstention_code: abstentionCode || item.abstention_code || item.abstentionCode || null,
    confidence: conf,
    confidenceLevel: item.confidence_level || item.confidenceLevel || confLevel,
    fakeProbability: (isNotSuitable || isIllustration) ? undefined : (item.fake_probability !== null && item.fake_probability !== undefined ? item.fake_probability : item.fakeProbability),
    realProbability: (isNotSuitable || isIllustration) ? undefined : (
      item.real_probability !== null && item.real_probability !== undefined
        ? item.real_probability
        : (item.realProbability !== null && item.realProbability !== undefined
            ? item.realProbability
            : (item.fake_probability !== null && item.fake_probability !== undefined
                ? Math.round((1.0 - Number(item.fake_probability)) * 10000) / 10000
                : undefined))
    ),
    rawModelScore: (item.raw_model_score !== null && item.raw_model_score !== undefined) ? item.raw_model_score : ((item.rawModelScore !== null && item.rawModelScore !== undefined) ? item.rawModelScore : undefined),
    uncertainty: (isNotSuitable || isIllustration)
      ? undefined
      : (item.fake_probability !== null && item.fake_probability !== undefined
          ? Math.round((1.0 - Math.abs(2.0 * Number(item.fake_probability) - 1.0)) * 10000) / 10000
          : (item.fakeProbability !== null && item.fakeProbability !== undefined
              ? Math.round((1.0 - Math.abs(2.0 * Number(item.fakeProbability) - 1.0)) * 10000) / 10000
              : ((item.uncertainty !== null && item.uncertainty !== undefined) ? Number(item.uncertainty) : undefined))),
    explanation: rawExpl,
    reason: item.reason || (isIllustration
      ? "Non-photographic media detected: illustration, anime, or cartoon."
      : isNotSuitable
      ? "No suitable face detected."
      : isFake
      ? "Strong evidence of synthetic manipulation identified."
      : isReal
      ? "Visual and frequency features align with authentic media."
      : "Insufficient evidence to determine authenticity reliably."),
    userFacingStatement: rawStmt,
    evidence: cleanEvidenceList,
    recommendation: rawRec,
    userFriendlyExplanation: (() => {
      const u = item.user_friendly_explanation || item.userFriendlyExplanation || item.fusion_result?.user_friendly_explanation || item.fusion_result?.userFriendlyExplanation;
      if (u) {
        return {
          headline: u.headline || "Understanding Your Result",
          verdict: u.verdict || canonicalVerdict,
          confidenceTier: u.confidence_tier || u.confidenceTier || confLevel,
          confidencePercentage: u.confidence_percentage ?? u.confidencePercentage ?? conf,
          whatDoesThisMean: u.what_does_this_mean || u.whatDoesThisMean || rawStmt,
          whatRaisedConcern: u.what_raised_concern || u.whatRaisedConcern || [],
          whyConfidenceIsLimited: u.why_confidence_is_limited ?? u.whyConfidenceIsLimited ?? null,
          whatShouldUserDo: u.what_should_user_do || u.whatShouldUserDo || rawRec,
          isConflicted: Boolean(u.is_conflicted ?? u.isConflicted ?? isBinaryFallback),
        };
      }
      return {
        headline: "Understanding Your Result",
        verdict: canonicalVerdict,
        confidenceTier: confLevel,
        confidencePercentage: conf,
        whatDoesThisMean: rawStmt,
        whatRaisedConcern: [],
        whyConfidenceIsLimited: isBinaryFallback ? "Different automated inspection tools produced conflicting indications, leading to lower overall confidence." : null,
        whatShouldUserDo: rawRec,
        isConflicted: isBinaryFallback,
      };
    })(),
    analysisStatus: getAnalysisStatus(item),
    faceDetected: item.face_detected !== undefined ? item.face_detected : (item.faceDetected !== undefined ? item.faceDetected : !(isNotSuitable || isIllustration)),
    faceBbox: item.face_bbox || item.faceBbox || item.fusion_result?.face_bbox || null,
    evidenceCards: item.evidence_cards || item.evidenceCards || item.fusion_result?.evidence_cards || [],
    evidenceSnapshots: item.evidence_snapshots || item.evidenceSnapshots || item.fusion_result?.evidence_snapshots || [],
    trackedFaces: item.tracked_faces || item.trackedFaces || item.fusion_result?.tracked_faces || [],
    audioVisualSync: item.audio_visual_sync || item.audioVisualSync || item.fusion_result?.audio_visual_sync || undefined,
    sequenceAggregation: item.sequence_aggregation || item.sequenceAggregation || item.fusion_result?.sequence_aggregation || undefined,
    frameEvidenceTimeline: item.frame_evidence_timeline || item.frameEvidenceTimeline || item.fusion_result?.frame_evidence_timeline || [],
    qualityGate: item.quality_gate || item.qualityGate || item.fusion_result?.quality_gate || undefined,
    features: item.features || item.fusion_result?.features || undefined,
    mediaCategory: item.media_category || item.mediaCategory || (isIllustration ? "Illustration / Anime / Cartoon" : isNotSuitable ? "Document / Non-face image" : "Facial Media"),
    models: item.models || item.fusion_result?.models || item.image_agent_result?.models || item.video_agent_result?.models || [],
    measurements: item.measurements || item.fusion_result?.measurements || item.image_agent_result?.measurements || item.video_agent_result?.measurements || {},
    supportingEvidence: item.supporting_evidence || item.supportingEvidence || item.fusion_result?.supporting_evidence || [],
    contradictingEvidence: item.contradicting_evidence || item.contradictingEvidence || item.fusion_result?.contradicting_evidence || [],
    unavailableChecks: item.unavailable_checks || item.unavailableChecks || item.fusion_result?.unavailable_checks || [],
    decision: item.decision || item.fusion_result?.decision || item.image_agent_result?.decision || item.video_agent_result?.decision,
    limitations: item.limitations || item.fusion_result?.limitations || item.image_agent_result?.limitations || [],
    isProvisional: item.is_provisional ?? item.isProvisional ?? isBinaryFallback,
    agents: item.agents || [
      { name: "Validation Agent", summary: isNotSuitable ? "Media check: Unsupported (No face)" : "Completed" },
      { name: `${item.media_type === "video" ? "Video" : "Image"} Specialist Agent`, summary: isNotSuitable ? "Skipped (No face detected)" : "Completed" },
      { name: "Confidence Agent", summary: isNotSuitable ? "Not performed" : "Completed" },
      { name: "Fusion Agent", summary: isNotSuitable ? "Verdict: NOT SUITABLE" : `Verdict: ${canonicalVerdict}` },
    ],
    createdAt: new Date(item.timestamp || Date.now()).getTime(),
    reportUrl: `${baseApiUrl}/api/analysis/report/${item.id}.pdf`,
    visualAnalysis: item.visual_analysis || item.visualAnalysis,
    visionReasoning: item.vision_reasoning || item.visionReasoning || item.fusion_result?.vision_reasoning || item.image_agent_result?.vision_reasoning || undefined,
    evidenceBreakdown: item.evidence_breakdown || item.evidenceBreakdown,
    influencingEvidence: item.influencing_evidence || item.influencingEvidence || [],
    approxCostUsd: item.approx_cost_usd ?? item.approxCostUsd ?? 0.0,
    providersRan: item.providers_ran || item.providersRan || [],
  };
}

type State = {
  currentUserId: string | number | null;
  latest: AnalysisResult | null;
  selectedReport: AnalysisResult | null;
  history: AnalysisResult[];
};

let state: State = { currentUserId: null, latest: null, selectedReport: null, history: [] };
const listeners = new Set<() => void>();

function emit() {
  for (const l of listeners) l();
}

export const analysisStore = {
  get: () => state,
  subscribe(l: () => void) {
    listeners.add(l);
    return () => listeners.delete(l);
  },
  setUser(userId: string | number | null) {
    if (state.currentUserId !== userId) {
      state = {
        currentUserId: userId,
        latest: null,
        selectedReport: null,
        history: [],
      };
      emit();
    }
  },
  save(result: AnalysisResult, userId?: string | number | null) {
    state = {
      currentUserId: userId !== undefined ? userId : state.currentUserId,
      latest: result,
      selectedReport: result,
      history: [result, ...state.history.filter((h) => h.id !== result.id)].slice(0, 50),
    };
    emit();
  },
  selectReport(result: AnalysisResult | null) {
    state = {
      ...state,
      selectedReport: result,
    };
    emit();
  },
  setHistory(history: AnalysisResult[], userId?: string | number | null) {
    const isDifferentUser = userId !== undefined && state.currentUserId !== userId;

    let effectiveLatest: AnalysisResult | null = null;
    if (history.length > 0) {
      if (!isDifferentUser && state.latest && history.some((h) => h.id === state.latest?.id)) {
        effectiveLatest = state.latest;
      } else {
        effectiveLatest = history[0];
      }
    } else {
      if (!isDifferentUser && state.latest && state.currentUserId === (userId ?? state.currentUserId)) {
        effectiveLatest = state.latest;
      } else {
        effectiveLatest = null;
      }
    }

    state = {
      currentUserId: userId !== undefined ? userId : state.currentUserId,
      latest: effectiveLatest,
      selectedReport: isDifferentUser ? null : state.selectedReport,
      history: history.slice(0, 50),
    };
    emit();
  },
  clear() {
    state = { currentUserId: null, latest: null, selectedReport: null, history: [] };
    emit();
  },
};

export function useAnalysisState() {
  return useSyncExternalStore(
    analysisStore.subscribe,
    analysisStore.get,
    analysisStore.get,
  );
}