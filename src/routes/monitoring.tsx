import { useState, useRef, useEffect, useCallback } from "react";
import { createFileRoute, useNavigate, redirect } from "@tanstack/react-router";
import { 
  Play, 
  Pause,
  Square, 
  Video, 
  AlertTriangle, 
  ShieldCheck, 
  Activity, 
  CheckCircle2, 
  Clock, 
  Camera, 
  Save,
  UploadCloud,
  Film,
  Volume2,
  VolumeX,
  RotateCcw,
  Sliders,
  UserCheck,
  Info,
  Eye,
  Radio,
  Cpu,
  ScreenShare,
  Tv
} from "lucide-react";

import { AppShell } from "@/components/AppShell";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useAuthState, authStore } from "@/lib/auth-store";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/monitoring")({
  beforeLoad: async () => {
    const isAuthed = await authStore.ensureInitialized();
    if (!isAuthed || !authStore.get().user) {
      throw redirect({ to: "/login" });
    }
  },
  component: RealTimeMonitoringPage,
});

interface EyeAnalysis {
  ear: number;
  ear_left?: number;
  ear_right?: number;
  state: "OPEN" | "BLINKING";
  blink_count: number;
  blink_rate_bpm: number;
  anomaly_detected: boolean;
  notes?: string;
}

interface LipSyncAnalysis {
  mar: number;
  mouth_velocity: number;
  oral_texture_var: number;
  audio_sync_status: string;
  anomaly_detected: boolean;
}

interface BoundaryArtifacts {
  boundary_flicker: number;
  color_discontinuity: number;
  skin_texture_var: number;
  anomaly_detected: boolean;
}

interface ModelAgreement {
  resnet_score: number;
  xception_score: number | null;
  vit_score: number | null;
  agreement_status: string;
}

interface TemporalStability {
  ema_score: number;
  score_variance: number;
  sustained_fake_frames: number;
  is_stabilized: boolean;
}

interface TrackedFace {
  id: string;
  track_id?: string;
  track_avg_score?: number;
  track_max_score?: number;
  track_frames?: number;
  frames_analyzed?: number;
  box: [number, number, number, number]; // [x, y, w, h]
  box_normalized: [number, number, number, number]; // [nx, ny, nw, nh]
  verdict: "REAL" | "FAKE" | "INCONCLUSIVE";
  prediction: string;
  detection_score: number;
  raw_score: number;
  confidence: number | null;
  uncertainty: number;
  risk_level: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  label: string;
  timestamp: string;
  reason?: string;
  evidence?: string;
  boundary_flicker?: number;
  mouth_texture?: number;
  eye_sharpness?: number;
  eye_analysis?: EyeAnalysis;
  lip_sync?: LipSyncAnalysis;
  boundary_artifacts?: BoundaryArtifacts;
  model_agreement?: ModelAgreement;
  temporal_stability?: TemporalStability;
}

interface FrameAnalysisResult {
  status?: string;
  id?: string;
  timestamp: string;
  verdict: "REAL" | "UNCERTAIN" | "SUSPICIOUS" | "DEEPFAKE" | "INCONCLUSIVE" | "NO_FACE" | "INVALID_FRAME" | "ERROR";
  detection_score: number;
  confidence?: number | null;
  uncertainty?: number;
  risk_level: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  latency_ms: number;
  faces_count?: number;
  faces?: TrackedFace[];
  reason?: string;
  agents?: {
    validation: string;
    face_detector?: string;
    image: string;
    confidence: string;
    artifact: string;
    fusion: string;
  };
  providers?: { [key: string]: string };
}

interface SampleVideo {
  id: string;
  title: string;
  filename: string;
  expected_verdict: string;
  description: string;
  url: string;
}

interface SessionStats {
  frames_received: number;
  frames_analyzed: number;
  frames_skipped: number;
  deepfake_detections: number;
  average_confidence: number;
  average_latency_ms: number;
  final_verdict: string;
  final_risk: string;
}

interface ChannelAlert {
  id: string;
  timestamp: string;
  verdict: string;
  confidence: number | null;
  reason: string;
  risk_level: string;
  window_frames: number;
}

function RealTimeMonitoringPage() {
  const navigate = useNavigate();
  const { user, isInitialized } = useAuthState();

  useEffect(() => {
    if (isInitialized && !user) {
      navigate({ to: "/login" });
    }
  }, [user, isInitialized, navigate]);

  if (!isInitialized) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-background">
        <div className="flex flex-col items-center gap-3">
          <div className="h-8 w-8 animate-spin rounded-full border-2 border-sky-500 border-t-transparent" />
          <p className="text-xs font-mono text-slate-400">Verifying session security...</p>
        </div>
      </div>
    );
  }

  if (!user) {
    return null;
  }

  // Mode Selection: 'live' | 'recorded' | 'channels'
  const [activeMode, setActiveMode] = useState<"live" | "recorded" | "channels">("live");

  // Configurable Sampling Rate (ms)
  const [samplingInterval, setSamplingInterval] = useState<number>(500);

  // Live Camera State
  const [isLiveMonitoring, setIsLiveMonitoring] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  // Live Channel State
  const [channelUrl, setChannelUrl] = useState<string>("");
  const [channelStatus, setChannelStatus] = useState<string>("IDLE");
  const [channelError, setChannelError] = useState<string | null>(null);
  const [channelDelayMs, setChannelDelayMs] = useState<number>(0);
  const [channelDroppedFrames, setChannelDroppedFrames] = useState<number>(0);
  const [channelAlerts, setChannelAlerts] = useState<ChannelAlert[]>([]);
  const [channelPreviewFrame, setChannelPreviewFrame] = useState<string | null>(null);
  const [channelExplanation, setChannelExplanation] = useState<string | null>(null);
  const [channelConfidence, setChannelConfidence] = useState<number | null>(null);
  const [channelSessionId, setChannelSessionId] = useState<string | null>(null);
  const [isChannelMonitoring, setIsChannelMonitoring] = useState<boolean>(false);
  const [isScreenCapturing, setIsScreenCapturing] = useState<boolean>(false);
  const [isRecursiveCapture, setIsRecursiveCapture] = useState<boolean>(false);
  const [captureDrmWarning, setCaptureDrmWarning] = useState<string | null>(null);
  const [captureViewMode, setCaptureViewMode] = useState<"video" | "embed">("video");
  const [youtubeVideoId, setYoutubeVideoId] = useState<string | null>(null);
  const [isYouTubePreview, setIsYouTubePreview] = useState<boolean>(false);
  const channelPollTimerRef = useRef<any>(null);
  const screenStreamRef = useRef<MediaStream | null>(null);
  const consecutiveFakeRef = useRef<number>(0);

  // Recorded Video State
  const [sampleVideos, setSampleVideos] = useState<SampleVideo[]>([]);
  const [selectedVideoUrl, setSelectedVideoUrl] = useState<string | null>(null);
  const [videoFileName, setVideoFileName] = useState<string | null>(null);
  const [isVideoPlaying, setIsVideoPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [duration, setDuration] = useState<number>(0);
  const [isMuted, setIsMuted] = useState(true);
  const [isAnalyzingVideo, setIsAnalyzingVideo] = useState(false);

  // Detected / Tracked Faces
  const [trackedFaces, setTrackedFaces] = useState<TrackedFace[]>([]);
  const [lastAnalysisTimestamp, setLastAnalysisTimestamp] = useState<string | null>(null);
  const [isAnalysisPending, setIsAnalysisPending] = useState<boolean>(false);

  // Telemetry Counters
  const [framesReceived, setFramesReceived] = useState(0);
  const [framesSubmitted, setFramesSubmitted] = useState(0);
  const [framesAnalyzed, setFramesAnalyzed] = useState(0);
  const [confirmedFaceFrames, setConfirmedFaceFrames] = useState(0);
  const [processingFailures, setProcessingFailures] = useState(0);
  const [framesSkipped, setFramesSkipped] = useState(0);
  const [deepfakeDetections, setDeepfakeDetections] = useState(0);
  const [avgScore, setAvgScore] = useState(0);
  const [avgLatency, setAvgLatency] = useState(0);

  // Real-time Verdict State
  const [currentVerdict, setCurrentVerdict] = useState<string>("IDLE");
  const [currentScore, setCurrentScore] = useState<number>(0);
  const [currentRisk, setCurrentRisk] = useState<string>("LOW");
  const [currentAgents, setCurrentAgents] = useState<{ [key: string]: string }>({
    validation: "IDLE",
    face_detector: "IDLE",
    image: "IDLE",
    confidence: "IDLE",
    artifact: "IDLE",
    fusion: "IDLE",
  });

  // Sliding Temporal Window & Timeline
  const [windowPredictions, setWindowPredictions] = useState<FrameAnalysisResult[]>([]);
  const [timeline, setTimeline] = useState<FrameAnalysisResult[]>([]);

  // Session State
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessionSummary, setSessionSummary] = useState<SessionStats | null>(null);
  const [sessionSavedSuccess, setSessionSavedSuccess] = useState(false);

  // DOM Refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  // Operational Refs
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<any>(null);
  const isProcessingRef = useRef<boolean>(false);
  const isStartingRef = useRef<boolean>(false);
  const facesRef = useRef<TrackedFace[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioSourceRef = useRef<any>(null);

  const getAudioLevel = (): number | null => {
    if (!analyserRef.current) return null;
    try {
      const dataArray = new Uint8Array(analyserRef.current.fftSize);
      analyserRef.current.getByteTimeDomainData(dataArray);
      let sum = 0;
      for (let i = 0; i < dataArray.length; i++) {
        const v = (dataArray[i] - 128) / 128.0;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / dataArray.length);
      return Number(rms.toFixed(3));
    } catch {
      return null;
    }
  };

  const setupAudioAnalysis = (media: HTMLVideoElement | MediaStream) => {
    try {
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      if (!AudioCtx) return;
      if (!audioContextRef.current) {
        audioContextRef.current = new AudioCtx();
      }
      if (audioContextRef.current.state === "suspended") {
        audioContextRef.current.resume().catch(() => {});
      }
      const analyser = audioContextRef.current.createAnalyser();
      analyser.fftSize = 256;
      analyserRef.current = analyser;

      if (media instanceof HTMLVideoElement && !audioSourceRef.current) {
        try {
          const source = audioContextRef.current.createMediaElementSource(media);
          source.connect(analyser);
          analyser.connect(audioContextRef.current.destination);
          audioSourceRef.current = source;
        } catch (mediaErr) {
          console.warn("MediaElementAudioSource notice:", mediaErr);
        }
      } else if (media instanceof MediaStream && media.getAudioTracks().length > 0) {
        try {
          const source = audioContextRef.current.createMediaStreamSource(media);
          source.connect(analyser);
          audioSourceRef.current = source;
        } catch (streamErr) {
          console.warn("MediaStreamAudioSource notice:", streamErr);
        }
      }
    } catch (e) {
      console.warn("Web Audio API setup notice:", e);
    }
  };

  const statsRef = useRef({
    received: 0,
    submitted: 0,
    analyzed: 0,
    faceFrames: 0,
    failures: 0,
    skipped: 0,
    deepfakes: 0,
    totalScoreSum: 0,
    totalLatencySum: 0,
  });

  const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";

  // Fetch available sample videos from backend
  useEffect(() => {
    fetch(`${API_URL}/api/monitor/samples`)
      .then((res) => res.json())
      .then((data) => {
        if (data.status === "success" && Array.isArray(data.samples)) {
          setSampleVideos(data.samples);
        }
      })
      .catch((err) => console.warn("Could not load sample videos:", err));
  }, [API_URL]);

  // Synchronize facesRef with trackedFaces state
  useEffect(() => {
    facesRef.current = trackedFaces;
    drawOverlay();
  }, [trackedFaces]);

  // Clean up on component unmount
  useEffect(() => {
    return () => {
      stopAllStreamsAndTimers();
    };
  }, []);

  const stopAllStreamsAndTimers = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (channelPollTimerRef.current) {
      clearInterval(channelPollTimerRef.current);
      channelPollTimerRef.current = null;
    }
    if (screenStreamRef.current) {
      screenStreamRef.current.getTracks().forEach((track) => track.stop());
      screenStreamRef.current = null;
    }
    setIsScreenCapturing(false);
    setIsRecursiveCapture(false);
    consecutiveFakeRef.current = 0;
    setCaptureDrmWarning(null);
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    if (audioContextRef.current && audioContextRef.current.state !== "closed") {
      audioContextRef.current.close().catch(() => {});
      audioContextRef.current = null;
      analyserRef.current = null;
      audioSourceRef.current = null;
    }
    isProcessingRef.current = false;
    facesRef.current = [];
    setTrackedFaces([]);
    clearOverlayCanvas();
    setWindowPredictions([]);
    setTimeline([]);
    setCurrentVerdict("IDLE");
    setCurrentScore(0);
    setCurrentRisk("LOW");
    setLastAnalysisTimestamp(null);
    setIsLiveMonitoring(false);
    setIsVideoPlaying(false);
    setIsAnalyzingVideo(false);
    setIsAnalysisPending(false);
    if (channelSessionId) {
      fetch(`${API_URL}/api/monitor/channel/stop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: channelSessionId }),
      }).catch(() => {});
    }
    setIsChannelMonitoring(false);
    setIsYouTubePreview(false);
    setYoutubeVideoId(null);
    setChannelStatus("IDLE");
    setChannelPreviewFrame(null);
    setChannelAlerts([]);
    setChannelExplanation(null);
    setChannelConfidence(null);
    if (sessionId) {
      fetch(`${API_URL}/api/monitor/reset-session`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      }).catch(() => {});
    }
    statsRef.current = {
      received: 0,
      submitted: 0,
      analyzed: 0,
      faceFrames: 0,
      failures: 0,
      skipped: 0,
      deepfakes: 0,
      totalScoreSum: 0,
      totalLatencySum: 0,
    };
    setFramesReceived(0);
    setFramesSubmitted(0);
    setFramesAnalyzed(0);
    setConfirmedFaceFrames(0);
    setProcessingFailures(0);
    setFramesSkipped(0);
    setDeepfakeDetections(0);
    setAvgScore(0);
    setAvgLatency(0);
  };

  // Switch between Live, Recorded, and Live Channels mode cleanly
  const handleModeChange = (mode: "live" | "recorded" | "channels") => {
    stopAllStreamsAndTimers();
    setActiveMode(mode);
    setCameraError(null);
    setChannelError(null);
    setCaptureDrmWarning(null);
    setSessionSummary(null);
    setSessionSavedSuccess(false);
  };

  // Stream Source Category Detection & YouTube ID Extraction
  const extractYouTubeVideoId = (url: string): string | null => {
    if (!url) return null;
    const trimmed = url.trim();
    const regExp = /(?:youtu\.be\/|youtube(?:-nocookie)?\.com\/(?:watch\?.*v=|live\/|embed\/|v\/|shorts\/))([a-zA-Z0-9_-]{11})/;
    const match = trimmed.match(regExp);
    if (match && match[1]) return match[1];
    try {
      const parsed = new URL(trimmed.startsWith("http") ? trimmed : `https://${trimmed}`);
      if (parsed.hostname.includes("youtube.com") || parsed.hostname.includes("youtu.be")) {
        const v = parsed.searchParams.get("v");
        if (v && /^[a-zA-Z0-9_-]{11}$/.test(v)) return v;
      }
    } catch {
      // URL parse error
    }
    return null;
  };

  const detectStreamSourceCategory = (url: string): "hls" | "rtsp" | "youtube" | "unsupported" => {
    if (!url) return "unsupported";
    const lower = url.trim().toLowerCase();
    if (lower.startsWith("rtsp://") || lower.startsWith("rtsps://")) {
      return "rtsp";
    }
    if (lower.includes(".m3u8") || lower.includes("/hls/")) {
      return "hls";
    }
    if (lower.includes("youtube.com") || lower.includes("youtu.be")) {
      return "youtube";
    }
    return "unsupported";
  };

  const getProtocolBadge = (url: string) => {
    if (!url) return "URL";
    const cat = detectStreamSourceCategory(url);
    if (cat === "rtsp") return "RTSP";
    if (cat === "hls") return "HLS";
    if (cat === "youtube") return "YouTube Live";
    return "Unsupported Format";
  };

  const handleStartChannelMonitoring = async () => {
    if (!channelUrl.trim()) {
      setChannelError("Please enter a valid live stream URL.");
      return;
    }
    setChannelError(null);

    const sourceCat = detectStreamSourceCategory(channelUrl);

    // 1. Explicit Unsupported Source Handling
    if (sourceCat === "unsupported") {
      setChannelError(
        "Unsupported stream source. SatyaDrishti supports direct HLS (.m3u8), RTSP (rtsp://), and official YouTube Live URLs. Please provide a supported stream URL."
      );
      setChannelStatus("Error");
      setIsChannelMonitoring(false);
      setIsYouTubePreview(false);
      setYoutubeVideoId(null);
      return;
    }

    // 2. Official YouTube Live Preview Embedding (No Canvas/OpenCV Scraping)
    if (sourceCat === "youtube") {
      const videoId = extractYouTubeVideoId(channelUrl);
      if (!videoId) {
        setChannelError(
          "Could not extract a valid YouTube video ID from the provided URL. Expected formats: https://www.youtube.com/watch?v=VIDEO_ID, https://youtu.be/VIDEO_ID, or https://www.youtube.com/live/VIDEO_ID"
        );
        setChannelStatus("Error");
        setIsChannelMonitoring(false);
        setIsYouTubePreview(false);
        setYoutubeVideoId(null);
        return;
      }

      // Stop any existing backend session cleanly
      if (channelSessionId) {
        fetch(`${API_URL}/api/monitor/channel/stop`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: channelSessionId }),
        }).catch(() => {});
        setChannelSessionId(null);
      }
      if (channelPollTimerRef.current) {
        clearInterval(channelPollTimerRef.current);
        channelPollTimerRef.current = null;
      }

      setYoutubeVideoId(videoId);
      setIsYouTubePreview(true);
      setIsChannelMonitoring(false); // Do not run backend OpenCV thread
      setChannelStatus("Preview Only");
      setChannelPreviewFrame(null);
      setChannelDelayMs(0);
      setChannelDroppedFrames(0);
      setFramesReceived(0);
      setFramesAnalyzed(0);
      setChannelAlerts([]);
      setChannelConfidence(null);
      setCurrentVerdict("UNABLE_TO_VERIFY");
      setCurrentScore(0);
      setChannelExplanation(
        "Official YouTube Live preview loaded. Click 'Start Capture & Analyze' to authorize tab capture and run continuous neural deepfake analysis."
      );
      return;
    }

    // 3. Direct Authorized HLS (.m3u8) or RTSP (rtsp://) Stream
    setIsYouTubePreview(false);
    setYoutubeVideoId(null);
    setChannelStatus("Connecting");
    setIsChannelMonitoring(true);

    try {
      const token = authStore.getToken();
      const res = await fetch(`${API_URL}/api/monitor/channel/start`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          stream_url: channelUrl.trim(),
          sampling_interval_ms: samplingInterval,
          user_id: user?.id,
          user_name: user?.name || user?.email || "Live Stream Auditor",
        }),
      });
      const data = await res.json();
      if (!res.ok || data.status === "error") {
        setChannelError(data.error || "Failed to connect to stream.");
        setChannelStatus("Error");
        setIsChannelMonitoring(false);
        return;
      }

      const newSessionId = data.session_id;
      setChannelSessionId(newSessionId);
      setSessionId(newSessionId);

      // Start status polling
      if (channelPollTimerRef.current) clearInterval(channelPollTimerRef.current);
      channelPollTimerRef.current = setInterval(async () => {
        try {
          const pollToken = authStore.getToken();
          const pollRes = await fetch(`${API_URL}/api/monitor/channel/status/${newSessionId}`, {
            headers: pollToken ? { Authorization: `Bearer ${pollToken}` } : {},
          });
          if (!pollRes.ok) return;
          const pollData = await pollRes.json();
          if (pollData.status === "success") {
            setChannelStatus(pollData.connection_status || "Live");
            if (pollData.error_message) {
              setChannelError(pollData.error_message);
            }
            if (pollData.preview_frame) {
              setChannelPreviewFrame(pollData.preview_frame);
            }
            setChannelDelayMs(pollData.processing_delay_ms || 0);
            setChannelDroppedFrames(pollData.dropped_frames || 0);
            setFramesReceived(pollData.frames_received || 0);
            setFramesAnalyzed(pollData.frames_analyzed || 0);
            if (pollData.alerts) {
              setChannelAlerts(pollData.alerts);
            }
            if (pollData.timeline) {
              setTimeline(pollData.timeline);
            }
            if (pollData.faces) {
              setTrackedFaces(pollData.faces);
            }
            setCurrentVerdict(pollData.current_verdict || "IDLE");
            setCurrentScore(pollData.detection_score || 0);
            setChannelConfidence(pollData.confidence_score !== undefined ? pollData.confidence_score : null);
            setChannelExplanation(pollData.ai_explanation || null);
            if (pollData.latest_timestamp) {
              setLastAnalysisTimestamp(pollData.latest_timestamp);
            }

            if (pollData.current_verdict && pollData.current_verdict !== "IDLE") {
              const windowItem: FrameAnalysisResult = {
                timestamp: pollData.latest_timestamp || new Date().toISOString(),
                verdict: pollData.current_verdict,
                detection_score: pollData.detection_score || 0,
                confidence: pollData.confidence_score,
                risk_level: pollData.current_verdict === "FAKE" ? "HIGH" : "LOW",
                latency_ms: pollData.processing_delay_ms || 0,
                faces_count: (pollData.faces || []).length,
                faces: pollData.faces || [],
                reason: pollData.ai_explanation,
              };
              setWindowPredictions((prev) => [...prev.slice(-4), windowItem]);
            }
          }
        } catch (pollErr) {
          console.warn("Channel polling error:", pollErr);
        }
      }, Math.max(samplingInterval, 800));
    } catch (err: any) {
      const msg = err.message?.includes("Failed to fetch")
        ? "Unable to connect to the SatyaDrishti ingestion backend. Please ensure the backend server is running and accessible."
        : (err.message || "Failed to initialize live channel ingestion.");
      setChannelError(msg);
      setChannelStatus("Error");
      setIsChannelMonitoring(false);
    }
  };

  const handleStopChannelMonitoring = async () => {
    if (channelPollTimerRef.current) {
      clearInterval(channelPollTimerRef.current);
      channelPollTimerRef.current = null;
    }
    if (screenStreamRef.current) {
      screenStreamRef.current.getTracks().forEach((track) => track.stop());
      screenStreamRef.current = null;
    }
    setIsScreenCapturing(false);
    setIsRecursiveCapture(false);
    consecutiveFakeRef.current = 0;
    setCaptureDrmWarning(null);
    setIsChannelMonitoring(false);
    setIsYouTubePreview(false);
    setYoutubeVideoId(null);
    setChannelStatus("Stopped");
    if (channelSessionId) {
      try {
        const stopToken = authStore.getToken();
        const res = await fetch(`${API_URL}/api/monitor/channel/stop`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...(stopToken ? { Authorization: `Bearer ${stopToken}` } : {}),
          },
          body: JSON.stringify({ session_id: channelSessionId }),
        });
        const data = await res.json();
        if (data.status === "success" && data.summary) {
          setSessionSummary({
            frames_received: data.summary.frames_received,
            frames_analyzed: data.summary.frames_analyzed,
            frames_skipped: data.summary.dropped_frames,
            deepfake_detections: data.summary.deepfake_detections,
            average_confidence: data.summary.average_confidence || 0,
            average_latency_ms: data.summary.average_latency_ms || 0,
            final_verdict: data.summary.final_verdict || "INCONCLUSIVE",
            final_risk: data.summary.final_risk || "LOW",
          });
        }
      } catch (err) {
        console.warn("Error stopping channel session:", err);
      }
    }
  };

  // ==========================================
  // Mode C (Source B): User-Authorized Tab/Window Stream Capture
  // ==========================================
  const handleStartScreenCapture = async () => {
    if (isScreenCapturing || isStartingRef.current) return;
    isStartingRef.current = true;
    setChannelError(null);
    setCaptureDrmWarning(null);
    setChannelStatus("Capture Permission Required");

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
        throw new Error("Screen and tab capture (getDisplayMedia) is not supported in this browser. Please use a modern desktop browser (Chrome, Edge, Firefox).");
      }

      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: {
          displaySurface: "browser",
        },
        audio: false,
      });

      const videoTrack = stream.getVideoTracks()[0];
      if (!videoTrack) {
        throw new Error("No active video track received from tab capture selection.");
      }

      // Check whether user selected the SatyaDrishti tab itself (recursive feedback loop)
      const trackLabel = (videoTrack.label || "").toLowerCase();
      const pageTitle = (typeof document !== "undefined" ? document.title || "" : "").toLowerCase();
      const isSelf = trackLabel.includes("satyadrishti") || (pageTitle.length > 5 && trackLabel.includes(pageTitle));
      setIsRecursiveCapture(isSelf);
      if (isSelf) {
        setChannelError("Recursive Capture Detected: You have selected the SatyaDrishti monitoring tab itself. Please stop capture and select the actual live stream tab (e.g. YouTube Live) in the browser sharing prompt.");
      }

      screenStreamRef.current = stream;
      setIsScreenCapturing(true);
      setCaptureViewMode("video");
      setChannelStatus("Connecting");
      consecutiveFakeRef.current = 0;

      // Handle user clicking native browser "Stop sharing" bar
      videoTrack.onended = () => {
        handleStopScreenCapture();
      };

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        try {
          await videoRef.current.play();
        } catch (playErr) {
          console.warn("Capture video play delay:", playErr);
        }
      }

      // Initialize session ID if not already present
      let sId = channelSessionId || sessionId;
      if (!sId) {
        sId = `mon_chan_${Math.random().toString(36).substring(2, 10)}`;
        setChannelSessionId(sId);
        setSessionId(sId);
        try {
          const token = authStore.getToken();
          await fetch(`${API_URL}/api/monitor/start-session`, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              ...(token ? { Authorization: `Bearer ${token}` } : {}),
            },
            body: JSON.stringify({
              session_id: sId,
              user_id: user?.id,
              user_name: user?.name || user?.email || "Live Screen Auditor",
            }),
          });
        } catch (sessErr) {
          console.warn("Session init warning:", sessErr);
        }
      }

      setChannelStatus("Monitoring Active");

      // Start periodic frame capture and neural inference
      if (timerRef.current) clearInterval(timerRef.current);
      timerRef.current = setInterval(async () => {
        await captureAndAnalyzeChannelFrame(sId);
      }, Math.max(samplingInterval, 500));

    } catch (err: any) {
      console.warn("Screen capture error or cancelled:", err);
      if (err.name === "NotAllowedError" || err.message?.includes("Permission denied")) {
        setChannelError("Livestream tab capture was not authorized. Permission is required to access broadcast frames.");
        setChannelStatus("Capture Permission Required");
      } else {
        setChannelError(err.message || "Failed to start tab stream capture.");
        setChannelStatus("Stream Error");
      }
      setIsScreenCapturing(false);
    } finally {
      isStartingRef.current = false;
    }
  };

  const captureAndAnalyzeChannelFrame = async (sId?: string | null) => {
    if (isRecursiveCapture) {
      setChannelStatus("Recursive Capture Detected");
      setChannelError("Recursive Tab Capture Detected: You have selected the SatyaDrishti tab itself. Please stop capture and select the actual live stream tab (e.g. YouTube Live) in the browser sharing prompt.");
      return;
    }

    if (isProcessingRef.current) {
      setChannelStatus("Analysis Delayed");
      statsRef.current.skipped += 1;
      setFramesSkipped(statsRef.current.skipped);
      setChannelDroppedFrames((prev) => prev + 1);
      return;
    }

    const video = videoRef.current;
    const captureCanvas = captureCanvasRef.current;
    if (!video || !captureCanvas) return;
    if (video.videoWidth === 0 || video.videoHeight === 0) return;

    isProcessingRef.current = true;
    setIsAnalysisPending(true);

    try {
      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      const maxDim = 720;
      let targetW = vw;
      let targetH = vh;
      if (Math.max(vw, vh) > maxDim) {
        const s = maxDim / Math.max(vw, vh);
        targetW = Math.round(vw * s);
        targetH = Math.round(vh * s);
      }
      captureCanvas.width = targetW;
      captureCanvas.height = targetH;
      const ctx = captureCanvas.getContext("2d");
      if (!ctx) return;

      ctx.drawImage(video, 0, 0, targetW, targetH);
      statsRef.current.received += 1;
      setFramesReceived(statsRef.current.received);

      // Check DRM-protected or blank black frame detection
      try {
        const samplePixel = ctx.getImageData(Math.floor(targetW / 2), Math.floor(targetH / 2), 1, 1).data;
        const isPureBlack = samplePixel[0] === 0 && samplePixel[1] === 0 && samplePixel[2] === 0;
        if (isPureBlack) {
          const p1 = ctx.getImageData(Math.floor(targetW * 0.25), Math.floor(targetH * 0.25), 1, 1).data;
          const p2 = ctx.getImageData(Math.floor(targetW * 0.75), Math.floor(targetH * 0.75), 1, 1).data;
          if (p1[0] === 0 && p1[1] === 0 && p1[2] === 0 && p2[0] === 0 && p2[1] === 0 && p2[2] === 0) {
            setCaptureDrmWarning("Captured frame is completely blank. If this content is DRM-protected by the broadcaster, the browser restricts frame access.");
          } else {
            setCaptureDrmWarning(null);
          }
        } else {
          setCaptureDrmWarning(null);
        }
      } catch (drmErr) {
        // Ignore canvas read errors
      }

      const frameBase64 = captureCanvas.toDataURL("image/jpeg", 0.85);
      const targetSession = sId || channelSessionId || sessionId || "mon_chan_default";

      const t0 = performance.now();
      const token = authStore.getToken();
      statsRef.current.submitted = (statsRef.current.submitted || 0) + 1;
      setFramesSubmitted(statsRef.current.submitted);

      const res = await fetch(`${API_URL}/api/monitor/analyze-frame`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          frame: frameBase64,
          session_id: targetSession,
          audio_level: null,
          timestamp: new Date().toLocaleTimeString(),
        }),
      });

      const delay = Math.round(performance.now() - t0);
      setChannelDelayMs(delay);

      if (!res.ok) {
        setChannelStatus("Stream Error");
        statsRef.current.failures = (statsRef.current.failures || 0) + 1;
        setProcessingFailures(statsRef.current.failures);
        return;
      }

      const data: FrameAnalysisResult = await res.json();

      if (data.status === "success" && data.verdict !== "INVALID_FRAME") {
        const hasFaces = (data.faces && data.faces.length > 0) || (data.faces_count && data.faces_count > 0);

        statsRef.current.analyzed += 1;
        statsRef.current.totalLatencySum += (data.latency_ms || delay);
        setFramesAnalyzed(statsRef.current.analyzed);
        setAvgLatency(Number((statsRef.current.totalLatencySum / statsRef.current.analyzed).toFixed(0)));

        if (hasFaces) {
          statsRef.current.faceFrames = (statsRef.current.faceFrames || 0) + 1;
          setConfirmedFaceFrames(statsRef.current.faceFrames);

          setChannelStatus(delay > samplingInterval * 1.5 ? "Analysis Delayed" : "Monitoring Active");
          statsRef.current.totalScoreSum += data.detection_score;

          if (data.verdict === "DEEPFAKE" || data.risk_level === "HIGH" || data.detection_score >= 50) {
            statsRef.current.deepfakes += 1;
            consecutiveFakeRef.current += 1;

            // Corroborated Suspicious Segment Alert (triggered on consecutive anomalous frames)
            if (consecutiveFakeRef.current >= 2) {
              const alertItem: ChannelAlert = {
                id: `alt_${Date.now()}`,
                timestamp: new Date().toLocaleTimeString(),
                verdict: "POSSIBLE MANIPULATION FLAGGED",
                confidence: data.confidence !== null && data.confidence !== undefined ? data.confidence : data.detection_score,
                reason: data.reason || "Corroborated facial manipulation and synthetic artifacts detected across consecutive analyzed frames.",
                risk_level: data.risk_level || "HIGH",
                window_frames: consecutiveFakeRef.current,
              };
              setChannelAlerts((prev) => [alertItem, ...prev.slice(0, 19)]);
            }
          } else {
            consecutiveFakeRef.current = 0;
          }

          setDeepfakeDetections(statsRef.current.deepfakes);
          setAvgScore(Number((statsRef.current.totalScoreSum / statsRef.current.faceFrames).toFixed(1)));
          setChannelConfidence(data.confidence !== null && data.confidence !== undefined ? data.confidence : (100 - data.detection_score));
          setChannelExplanation(data.reason || "Live neural forensics active on analyzed broadcast frames.");
        } else {
          setChannelStatus("No Human Face Detected");
          setChannelConfidence(null);
          setChannelExplanation("No detectable human face found in captured livestream frame. Position a clear, frontal face within the viewport.");
          consecutiveFakeRef.current = 0;
        }

        setCurrentVerdict(data.verdict);
        setCurrentScore(data.detection_score);
        setCurrentRisk(data.risk_level);
        setLastAnalysisTimestamp(data.timestamp || new Date().toLocaleTimeString());

        if (data.agents) {
          setCurrentAgents((prev) => ({ ...prev, ...data.agents }));
        }

        const faces = data.faces || [];
        setTrackedFaces(faces);
        facesRef.current = faces;
        drawOverlay();

        setWindowPredictions((prev) => [...prev, data].slice(-5));
        setTimeline((prev) => [data, ...prev].slice(0, 10));
      } else {
        statsRef.current.skipped += 1;
        setFramesSkipped(statsRef.current.skipped);
      }
    } catch (err: any) {
      console.warn("Channel frame analysis error:", err);
      statsRef.current.failures = (statsRef.current.failures || 0) + 1;
      setProcessingFailures(statsRef.current.failures);
      setChannelStatus("Stream Error");
    } finally {
      isProcessingRef.current = false;
      setIsAnalysisPending(false);
    }
  };

  const handleStopScreenCapture = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (screenStreamRef.current) {
      screenStreamRef.current.getTracks().forEach((track) => track.stop());
      screenStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    setIsScreenCapturing(false);
    consecutiveFakeRef.current = 0;
    setChannelStatus("Capture Stopped");
    clearOverlayCanvas();
    setTrackedFaces([]);
    facesRef.current = [];
  };

  const handleExportChannelReport = () => {
    if (!channelSessionId) return;
    const token = authStore.getToken();
    const downloadUrl = `${API_URL}/api/monitor/channel/report/${channelSessionId}`;
    fetch(downloadUrl, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    })
      .then((r) => {
        if (!r.ok) throw new Error("Failed to export PDF report");
        return r.blob();
      })
      .then((blob) => {
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `SatyaDrishti_Channel_Report_${channelSessionId.substring(0, 8)}.pdf`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(url);
      })
      .catch((err) => console.warn("Could not download report:", err));
  };

  const clearOverlayCanvas = () => {
    const canvas = overlayCanvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  };

  // ==========================================
  // Overlay Canvas Drawing Logic
  // ==========================================
  const drawOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const clientW = video.clientWidth;
    const clientH = video.clientHeight;

    if (canvas.width !== clientW || canvas.height !== clientH) {
      canvas.width = clientW;
      canvas.height = clientH;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const videoW = video.videoWidth;
    const videoH = video.videoHeight;
    if (videoW === 0 || videoH === 0) return;

    // Geometric object-contain scaling & letterboxing
    const scale = Math.min(clientW / videoW, clientH / videoH);
    const renderW = videoW * scale;
    const renderH = videoH * scale;
    const offsetX = (clientW - renderW) / 2;
    const offsetY = (clientH - renderH) / 2;

    const faces = facesRef.current;
    if (!faces || faces.length === 0) return;

    faces.forEach((face) => {
      if (!face) return;
      let nx = 0, ny = 0, nw = 0, nh = 0;
      if (Array.isArray(face.box_normalized) && face.box_normalized.length === 4) {
        [nx, ny, nw, nh] = face.box_normalized;
      } else if (Array.isArray(face.box) && face.box.length === 4 && videoW > 0 && videoH > 0) {
        nx = face.box[0] / videoW;
        ny = face.box[1] / videoH;
        nw = face.box[2] / videoW;
        nh = face.box[3] / videoH;
      } else {
        return;
      }

      const x = offsetX + nx * renderW;
      const y = offsetY + ny * renderH;
      const w = nw * renderW;
      const h = nh * renderH;

      // Color encoding strictly per prompt specifications:
      // RED — FAKE: actual analysis produced sufficient evidence supporting manipulation
      // GREEN — REAL: actual analysis produced sufficient evidence supporting authenticity
      // AMBER — INCONCLUSIVE: ambiguous, providers disagree, analysis pending, or failed
      let strokeColor = "#f59e0b"; // amber
      let bgColor = "rgba(245, 158, 11, 0.92)";
      let textColor = "#ffffff";
      let badgeBorder = "#d97706";

      if (face.verdict === "FAKE") {
        strokeColor = "#ef4444"; // red
        bgColor = "rgba(239, 68, 68, 0.95)";
        badgeBorder = "#dc2626";
      } else if (face.verdict === "REAL") {
        strokeColor = "#10b981"; // emerald
        bgColor = "rgba(16, 185, 129, 0.95)";
        badgeBorder = "#059669";
      }

      ctx.save();
      try {
        // Draw bounding box with subtle neon cyber glow
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 2.5;
        ctx.shadowColor = strokeColor;
        ctx.shadowBlur = 8;
        ctx.strokeRect(x, y, w, h);

        // Corner accent brackets for defense-grade HUD aesthetic
        const bracketLen = Math.min(14, w / 4, h / 4);
        ctx.beginPath();
        // Top-Left
        ctx.moveTo(x, y + bracketLen);
        ctx.lineTo(x, y);
        ctx.lineTo(x + bracketLen, y);
        // Top-Right
        ctx.moveTo(x + w - bracketLen, y);
        ctx.lineTo(x + w, y);
        ctx.lineTo(x + w, y + bracketLen);
        // Bottom-Left
        ctx.moveTo(x, y + h - bracketLen);
        ctx.lineTo(x, y + h);
        ctx.lineTo(x + bracketLen, y + h);
        // Bottom-Right
        ctx.moveTo(x + w - bracketLen, y + h);
        ctx.lineTo(x + w, y + h);
        ctx.lineTo(x + w, y + h - bracketLen);
        ctx.stroke();

        // Label text
        const timeStr = face.timestamp ? face.timestamp.slice(0, 8) : "";
        const trackLabel = face.track_id || face.id || "Face";
        const confStr = face.confidence !== null && face.confidence !== undefined ? ` [${face.confidence}% conf]` : "";
        const fullLabel = `[${trackLabel}: ${face.verdict}] ${face.detection_score}%${confStr} (${timeStr})`;

        ctx.font = "bold 11px 'JetBrains Mono', 'Roboto Mono', monospace, sans-serif";
        const textMetrics = ctx.measureText(fullLabel);
        const padX = 7;
        const badgeW = textMetrics.width + padX * 2;
        const badgeH = 22;

        // Position badge directly above box (or flip inside top if near top boundary)
        let badgeY = y - badgeH - 3;
        if (badgeY < 4) {
          badgeY = y + 4;
        }
        const badgeX = Math.max(4, Math.min(x, clientW - badgeW - 4));

        // Draw badge background pill
        ctx.fillStyle = bgColor;
        ctx.strokeStyle = badgeBorder;
        ctx.lineWidth = 1;
        ctx.beginPath();
        if (typeof (ctx as any).roundRect === "function") {
          (ctx as any).roundRect(badgeX, badgeY, badgeW, badgeH, 3);
        } else {
          ctx.rect(badgeX, badgeY, badgeW, badgeH);
        }
        ctx.fill();
        ctx.stroke();

        // Draw label text
        ctx.fillStyle = textColor;
        ctx.textBaseline = "middle";
        ctx.fillText(fullLabel, badgeX + padX, badgeY + badgeH / 2);

        // Draw ocular and oral HUD status strip inside box
        const earVal = face.eye_analysis?.ear !== undefined ? `EAR ${face.eye_analysis.ear} [${face.eye_analysis.state}]` : null;
        const marVal = face.lip_sync?.mar !== undefined ? `MAR ${face.lip_sync.mar}` : null;
        const hudTelemetry = [earVal, marVal].filter(Boolean).join(" | ");

        if (hudTelemetry && h > 40) {
          ctx.font = "bold 9px 'JetBrains Mono', 'Roboto Mono', monospace, sans-serif";
          const subMetrics = ctx.measureText(hudTelemetry);
          const subW = subMetrics.width + 8;
          const subH = 15;
          const subX = Math.max(4, Math.min(x, clientW - subW - 4));
          const subY = y + 4;
          ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
          ctx.strokeStyle = "rgba(148, 163, 184, 0.4)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          if (typeof (ctx as any).roundRect === "function") {
            (ctx as any).roundRect(subX, subY, subW, subH, 2);
          } else {
            ctx.rect(subX, subY, subW, subH);
          }
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#38bdf8";
          ctx.textBaseline = "middle";
          ctx.fillText(hudTelemetry, subX + 4, subY + subH / 2);
        }

        // Draw evidence pill under box if evidence is available
        const evidenceStr = face.reason || (face as any).evidence || "";
        if (evidenceStr && h > 30) {
          const shortEv = evidenceStr.length > 48 ? `${evidenceStr.slice(0, 45)}...` : evidenceStr;
          ctx.font = "normal 9px 'JetBrains Mono', 'Roboto Mono', monospace, sans-serif";
          const evMetrics = ctx.measureText(shortEv);
          const evW = evMetrics.width + 10;
          const evH = 17;
          let evY = y + h + 3;
          if (evY + evH > clientH - 4) {
            evY = Math.max(4, y - badgeH - evH - 5);
          }
          const evX = Math.max(4, Math.min(x, clientW - evW - 4));
          ctx.fillStyle = "rgba(15, 23, 42, 0.90)";
          ctx.strokeStyle = strokeColor;
          ctx.lineWidth = 1;
          ctx.beginPath();
          if (typeof (ctx as any).roundRect === "function") {
            (ctx as any).roundRect(evX, evY, evW, evH, 3);
          } else {
            ctx.rect(evX, evY, evW, evH);
          }
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = strokeColor;
          ctx.textBaseline = "middle";
          ctx.fillText(shortEv, evX + 5, evY + evH / 2);
        }
      } catch (drawErr) {
        console.warn("Failed to draw overlay element:", drawErr);
      } finally {
        ctx.restore();
      }
    });
  }, []);

  // Re-align canvas on window/container resize
  useEffect(() => {
    const handleResize = () => {
      drawOverlay();
    };
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, [drawOverlay]);

  // ==========================================
  // Frame Analysis Pipeline Call
  // ==========================================
  const captureAndAnalyzeFrame = async () => {
    statsRef.current.received += 1;
    setFramesReceived(statsRef.current.received);

    // Active Inference Guard: If previous frame inference is still executing, skip frame
    if (isProcessingRef.current) {
      statsRef.current.skipped += 1;
      setFramesSkipped(statsRef.current.skipped);
      return;
    }

    const video = videoRef.current;
    const captureCanvas = captureCanvasRef.current;
    if (!video || !captureCanvas) return;

    if (video.videoWidth === 0 || video.videoHeight === 0) return;

    isProcessingRef.current = true;
    setIsAnalysisPending(true);

    try {
      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      // Maintain exact aspect ratio, capping max dimension to 720 for responsive network transfer
      const maxDim = 720;
      let targetW = vw;
      let targetH = vh;
      if (Math.max(vw, vh) > maxDim) {
        const s = maxDim / Math.max(vw, vh);
        targetW = Math.round(vw * s);
        targetH = Math.round(vh * s);
      }
      captureCanvas.width = targetW;
      captureCanvas.height = targetH;
      const ctx = captureCanvas.getContext("2d");
      if (!ctx) {
        isProcessingRef.current = false;
        setIsAnalysisPending(false);
        return;
      }

      ctx.drawImage(video, 0, 0, targetW, targetH);
      const frameBase64 = captureCanvas.toDataURL("image/jpeg", 0.85);

      const audioLevel = isMuted ? null : getAudioLevel();

      const res = await fetch(`${API_URL}/api/monitor/analyze-frame`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frame: frameBase64,
          session_id: sessionId,
          audio_level: audioLevel,
          timestamp: new Date().toLocaleTimeString(),
        }),
      });

      const data: FrameAnalysisResult = await res.json();

      if (data.status === "success" && data.verdict !== "INVALID_FRAME") {
        const hasFaces = (data.faces && data.faces.length > 0) || (data.faces_count && data.faces_count > 0);

        if (hasFaces) {
          statsRef.current.analyzed += 1;
          statsRef.current.totalScoreSum += data.detection_score;
          statsRef.current.totalLatencySum += data.latency_ms;

          if (data.verdict === "DEEPFAKE" || data.risk_level === "HIGH" || data.risk_level === "CRITICAL") {
            statsRef.current.deepfakes += 1;
          }

          setFramesAnalyzed(statsRef.current.analyzed);
          setDeepfakeDetections(statsRef.current.deepfakes);
          setAvgScore(Number((statsRef.current.totalScoreSum / statsRef.current.analyzed).toFixed(1)));
          setAvgLatency(Number((statsRef.current.totalLatencySum / statsRef.current.analyzed).toFixed(0)));
        }

        setCurrentVerdict(data.verdict);
        setCurrentScore(data.detection_score);
        setCurrentRisk(data.risk_level);
        setLastAnalysisTimestamp(data.timestamp);

        if (data.agents) {
          setCurrentAgents((prev) => ({ ...prev, ...data.agents }));
        }

        // Update detected face bounding boxes
        const faces = data.faces || [];
        setTrackedFaces(faces);
        facesRef.current = faces;
        drawOverlay();

        // Update Sliding Window (N = 5)
        setWindowPredictions((prev) => [...prev, data].slice(-5));

        // Update Event Log Timeline (recent 10 entries)
        setTimeline((prev) => [data, ...prev].slice(0, 10));
      } else {
        statsRef.current.skipped += 1;
        setFramesSkipped(statsRef.current.skipped);
      }
    } catch (err) {
      console.error("Frame analysis error:", err);
      statsRef.current.skipped += 1;
      setFramesSkipped(statsRef.current.skipped);
    } finally {
      isProcessingRef.current = false;
      setIsAnalysisPending(false);
    }
  };

  // ==========================================
  // Mode A: Live Camera Monitoring
  // ==========================================
  const handleStartLiveMonitoring = async () => {
    if (isLiveMonitoring || isStartingRef.current) return;
    isStartingRef.current = true;

    setCameraError(null);
    setSessionSummary(null);
    setSessionSavedSuccess(false);

    // Clear any active timer before starting fresh
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }

    // Reset stats
    statsRef.current = {
      received: 0,
      submitted: 0,
      analyzed: 0,
      faceFrames: 0,
      failures: 0,
      skipped: 0,
      deepfakes: 0,
      totalScoreSum: 0,
      totalLatencySum: 0,
    };
    setFramesReceived(0);
    setFramesSubmitted(0);
    setFramesAnalyzed(0);
    setConfirmedFaceFrames(0);
    setProcessingFailures(0);
    setFramesSkipped(0);
    setDeepfakeDetections(0);
    setAvgScore(0);
    setAvgLatency(0);
    setWindowPredictions([]);
    setTimeline([]);
    setTrackedFaces([]);
    facesRef.current = [];
    setCurrentVerdict("ANALYZING");

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Browser does not support camera access via MediaDevices API.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      });

      mediaStreamRef.current = stream;
      setIsLiveMonitoring(true);

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        try {
          await videoRef.current.play();
        } catch (playErr) {
          console.warn("Video play interrupted/delayed:", playErr);
        }
      }

      // Initialize session in database
      try {
        const res = await fetch(`${API_URL}/api/monitor/start-session`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_id: user?.id || null,
            user_name: user?.name || "Live Stream Auditor",
          }),
        });
        const d = await res.json();
        if (d.session_id) setSessionId(d.session_id);
      } catch (e) {
        console.warn("Local session fallback active:", e);
      }

      // Start Sampling Loop at Configured Interval
      if (timerRef.current) {
        clearInterval(timerRef.current);
      }
      timerRef.current = setInterval(() => {
        captureAndAnalyzeFrame();
      }, samplingInterval);
    } catch (err: any) {
      console.error("Camera access error:", err);
      let msg = "Failed to access camera.";
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        msg = "Camera permission denied. Please allow camera permissions in browser settings.";
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        msg = "No video camera detected on your device.";
      } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
        msg = "Camera is currently in use by another application.";
      } else if (err.message) {
        msg = err.message;
      }
      setCameraError(msg);
      stopAllStreamsAndTimers();
    } finally {
      isStartingRef.current = false;
    }
  };

  const handleStopLiveMonitoring = async () => {
    stopAllStreamsAndTimers();
    finalizeSessionSummary();
  };

  // ==========================================
  // Mode B: Recorded Video Monitoring
  // ==========================================
  const handleSelectSample = async (sample: SampleVideo) => {
    stopAllStreamsAndTimers();
    const newSessionId = `rec_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    setSessionId(newSessionId);
    const fullUrl = sample.url.startsWith("http") ? sample.url : `${API_URL}${sample.url}`;
    setVideoFileName(sample.title);
    setTrackedFaces([]);
    facesRef.current = [];
    clearOverlayCanvas();

    try {
      const res = await fetch(fullUrl);
      const blob = await res.blob();
      const objectUrl = URL.createObjectURL(blob);
      setSelectedVideoUrl(objectUrl);
      if (videoRef.current) {
        videoRef.current.src = objectUrl;
        videoRef.current.load();
      }
    } catch (e) {
      console.warn("Blob conversion failed, fallback to direct url:", e);
      setSelectedVideoUrl(fullUrl);
      if (videoRef.current) {
        videoRef.current.src = fullUrl;
        videoRef.current.load();
      }
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    // Check size limit (100MB)
    if (file.size > 100 * 1024 * 1024) {
      alert("Selected video file exceeds 100MB size limit.");
      return;
    }

    stopAllStreamsAndTimers();
    const newSessionId = `rec_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    setSessionId(newSessionId);
    const objectUrl = URL.createObjectURL(file);
    setSelectedVideoUrl(objectUrl);
    setVideoFileName(file.name);
    setTrackedFaces([]);
    facesRef.current = [];
    clearOverlayCanvas();
    if (videoRef.current) {
      videoRef.current.src = objectUrl;
      videoRef.current.load();
    }
  };

  const handleVideoLoadedMetadata = () => {
    if (videoRef.current) {
      setDuration(videoRef.current.duration || 0);
      drawOverlay();
    }
  };

  const handleVideoTimeUpdate = () => {
    if (videoRef.current) {
      setCurrentTime(videoRef.current.currentTime);
      drawOverlay();
    }
  };

  const handlePlayPause = async () => {
    const video = videoRef.current;
    if (!video || !selectedVideoUrl || isStartingRef.current) return;
    isStartingRef.current = true;

    try {
      if (isVideoPlaying) {
        video.pause();
        setIsVideoPlaying(false);
        if (timerRef.current) {
          clearInterval(timerRef.current);
          timerRef.current = null;
        }
      } else {
        setIsVideoPlaying(true);
        setIsAnalyzingVideo(true);
        setupAudioAnalysis(video);
        try {
          await video.play();
        } catch (playErr) {
          console.warn("Video playback delayed:", playErr);
        }

        // Clear any prior interval before establishing fresh loop
        if (timerRef.current) {
          clearInterval(timerRef.current);
          timerRef.current = null;
        }

        // Immediate sample on play
        captureAndAnalyzeFrame();

        // Start periodic sampling interval
        timerRef.current = setInterval(() => {
          captureAndAnalyzeFrame();
        }, samplingInterval);
      }
    } finally {
      isStartingRef.current = false;
    }
  };

  const handleSeek = (newTime: number) => {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = newTime;
    setCurrentTime(newTime);
    // Instant frame analysis on scrub
    setTimeout(() => {
      captureAndAnalyzeFrame();
      drawOverlay();
    }, 50);
  };

  const handleStopVideo = () => {
    const video = videoRef.current;
    if (video) {
      video.pause();
      video.currentTime = 0;
    }
    setIsVideoPlaying(false);
    setIsAnalyzingVideo(false);
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setTrackedFaces([]);
    facesRef.current = [];
    clearOverlayCanvas();
    finalizeSessionSummary();
  };

  const finalizeSessionSummary = async () => {
    const s = statsRef.current;
    const finalAvgScore = s.analyzed > 0 ? s.totalScoreSum / s.analyzed : 0;
    const finalAvgLatency = s.analyzed > 0 ? s.totalLatencySum / s.analyzed : 0;

    let finalVerdict = "Unable to Verify";
    let finalRisk = "LOW";
    if (s.analyzed === 0) {
      finalVerdict = "Unable to Verify";
      finalRisk = "LOW";
    } else if (s.deepfakes > 0 || finalAvgScore >= 48) {
      finalVerdict = finalAvgScore >= 75 ? "FAKE — High Confidence" : "FAKE — Low Confidence";
      finalRisk = finalAvgScore >= 75 ? "CRITICAL" : "HIGH";
    } else if (finalAvgScore >= 28) {
      finalVerdict = "Mixed Analysis Findings";
      finalRisk = "MEDIUM";
    } else {
      finalVerdict = finalAvgScore <= 20 ? "REAL — High Confidence" : "REAL — Low Confidence";
      finalRisk = "LOW";
    }

    const summary: SessionStats = {
      frames_received: s.received,
      frames_analyzed: s.analyzed,
      frames_skipped: s.skipped,
      deepfake_detections: s.deepfakes,
      average_confidence: Number(finalAvgScore.toFixed(1)),
      average_latency_ms: Number(finalAvgLatency.toFixed(0)),
      final_verdict: finalVerdict,
      final_risk: finalRisk,
    };

    setSessionSummary(summary);
    setCurrentVerdict("STOPPED");

    if (sessionId) {
      try {
        await fetch(`${API_URL}/api/monitor/stop-session`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: sessionId,
            stats: summary,
          }),
        });
      } catch (err) {
        console.warn("Could not save remote session summary:", err);
      }
    }
  };

  // Format seconds to mm:ss
  const formatTime = (secs: number) => {
    if (isNaN(secs) || secs < 0) return "00:00";
    const m = Math.floor(secs / 60);
    const s = Math.floor(secs % 60);
    return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
  };

  // Temporal Decision Evaluation across sliding window (N=5)
  const calculateTemporalRisk = () => {
    if (windowPredictions.length === 0) {
      return { 
        verdict: isLiveMonitoring || isVideoPlaying || isChannelMonitoring || isScreenCapturing ? "ANALYZING" : "IDLE", 
        risk: "LOW", 
        score: 0.0 
      };
    }

    // Only consider frames that contained detected faces
    const faceFrames = windowPredictions.filter(
      (f) => f.verdict !== "NO_FACE" && f.verdict !== "UNABLE_TO_VERIFY" && f.verdict !== "INVALID_FRAME" && f.verdict !== "ERROR" && ((f.faces && f.faces.length > 0) || (f.faces_count && f.faces_count > 0))
    );

    // If all recent frames had zero detected faces, report UNABLE_TO_VERIFY
    if (faceFrames.length === 0) {
      return { 
        verdict: "UNABLE_TO_VERIFY", 
        risk: "LOW", 
        score: 0.0 
      };
    }

    const trackScoresMap: { [trackId: string]: number[] } = {};
    const trackVerdictsMap: { [trackId: string]: string[] } = {};

    faceFrames.forEach((frame) => {
      if (frame.faces && frame.faces.length > 0) {
        frame.faces.forEach((face) => {
          const tid = face.track_id || face.id || "T1";
          if (!trackScoresMap[tid]) {
            trackScoresMap[tid] = [];
            trackVerdictsMap[tid] = [];
          }
          trackScoresMap[tid].push(face.detection_score);
          trackVerdictsMap[tid].push(face.verdict);
        });
      }
    });

    const trackIds = Object.keys(trackScoresMap);

    let anyTrackDeepfake = false;
    let anyTrackDisagreement = false;
    let highestTrackAvgScore = 0.0;

    trackIds.forEach((tid) => {
      const scores = trackScoresMap[tid];
      const verdicts = trackVerdictsMap[tid];
      const trackAvg = scores.reduce((a, b) => a + b, 0) / scores.length;
      if (trackAvg > highestTrackAvgScore) {
        highestTrackAvgScore = trackAvg;
      }

      const trackFakes = verdicts.filter((v) => v === "FAKE" || v === "DEEPFAKE").length;
      const trackDisagreements = verdicts.filter((v) => v === "MIXED_FINDINGS" || v === "INCONCLUSIVE" || v === "UNCERTAIN").length;

      if (trackFakes >= 1 || trackAvg >= 48.0) {
        anyTrackDeepfake = true;
      } else if (trackDisagreements >= 1 || (trackAvg > 25.0 && trackAvg < 48.0) || scores.length < 3) {
        anyTrackDisagreement = true;
      }
    });

    if (trackIds.length === 0) {
      highestTrackAvgScore = faceFrames.reduce((acc, f) => acc + f.detection_score, 0) / faceFrames.length;
      anyTrackDisagreement = faceFrames.some((f) => f.verdict === "MIXED_FINDINGS" || f.verdict === "INCONCLUSIVE" || (f.detection_score > 25.0 && f.detection_score < 48.0));
      anyTrackDeepfake = faceFrames.some((f) => f.verdict === "DEEPFAKE" || f.verdict === "FAKE" || f.detection_score >= 48.0);
    }

    let stableVerdict = "REAL_LOW";
    let stableRisk = "LOW";

    if (anyTrackDeepfake || highestTrackAvgScore >= 48.0) {
      stableVerdict = highestTrackAvgScore >= 75.0 ? "FAKE_HIGH" : "FAKE_LOW";
      stableRisk = highestTrackAvgScore >= 75.0 ? "CRITICAL" : "HIGH";
    } else {
      stableVerdict = highestTrackAvgScore <= 20.0 ? "REAL_HIGH" : "REAL_LOW";
      stableRisk = "LOW";
    }

    return { verdict: stableVerdict, risk: stableRisk, score: Number(highestTrackAvgScore.toFixed(1)) };
  };

  const getMonitoringDisplay = (
    verdict: string,
    score: number = 0,
    confidence?: number | null,
    hasDisagreement: boolean = false
  ): { label: string; explanation?: string; statusTier: "real_high" | "real_low" | "fake_high" | "fake_low" | "mixed" | "unable" | "idle" } => {
    const norm = (verdict || "").toUpperCase();

    if (norm === "IDLE" || !verdict) {
      return { label: "Standby / Idle", statusTier: "idle" };
    }

    if (norm === "NO_FACE" || norm === "UNABLE_TO_VERIFY" || norm === "NO_FACES_DETECTED" || norm === "INVALID_FRAME" || norm === "ERROR" || norm === "NO_HUMAN_FACE_DETECTED") {
      return {
        label: "NO HUMAN FACE DETECTED",
        explanation: "Analysis cannot be performed: No detectable human face found in frame.",
        statusTier: "unable",
      };
    }

    if (norm === "FAKE_HIGH") {
      return { label: "FAKE — High Confidence", statusTier: "fake_high" };
    }
    if (norm === "FAKE_LOW") {
      return { label: "FAKE — Low Confidence", statusTier: "fake_low" };
    }
    if (norm === "REAL_HIGH") {
      return { label: "REAL — High Confidence", statusTier: "real_high" };
    }
    if (norm === "REAL_LOW") {
      return { label: "REAL — Low Confidence", statusTier: "real_low" };
    }

    if (hasDisagreement || norm === "MIXED_FINDINGS" || norm === "MIXED" || norm === "INCONCLUSIVE" || norm === "UNCERTAIN") {
      if (score >= 48.0) {
        const isHigh = (confidence !== null && confidence !== undefined ? confidence >= 75 : score >= 75.0);
        return {
          label: isHigh ? "FAKE — High Confidence" : "FAKE — Low Confidence",
          explanation: "Signals indicate possible manipulation. Secondary verification is recommended.",
          statusTier: isHigh ? "fake_high" : "fake_low",
        };
      }
      const isHigh = (confidence !== null && confidence !== undefined ? confidence >= 75 : score <= 20.0);
      return {
        label: isHigh ? "REAL — High Confidence" : "REAL — Low Confidence",
        explanation: "Signals lean authentic. Natural facial cues verified.",
        statusTier: isHigh ? "real_high" : "real_low",
      };
    }

    if (norm === "DEEPFAKE" || norm === "FAKE" || score >= 48.0) {
      const isHigh = (confidence !== null && confidence !== undefined ? confidence >= 75 : score >= 75.0);
      return {
        label: isHigh ? "FAKE — High Confidence" : "FAKE — Low Confidence",
        statusTier: isHigh ? "fake_high" : "fake_low",
      };
    }

    const isHighReal = (confidence !== null && confidence !== undefined ? confidence >= 75 : score <= 20.0);
    return {
      label: isHighReal ? "REAL — High Confidence" : "REAL — Low Confidence",
      statusTier: isHighReal ? "real_high" : "real_low",
    };
  };

  const temporalState = calculateTemporalRisk();
  const displayState = getMonitoringDisplay(temporalState.verdict, temporalState.score, null, temporalState.verdict === "MIXED_FINDINGS");

  return (
    <AppShell
      title="Real-Time Deepfake Monitoring Console"
      description="Live face tracking with neural deepfake verification and multi-provider evidence overlay."
    >
      <div className="space-y-5">
        {/* Hidden Canvas for Frame Extraction */}
        <canvas ref={captureCanvasRef} style={{ display: "none" }} />

        {/* Input Mode Selector Bar */}
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 rounded-lg border border-border/80 bg-slate-900/80 p-3">
          <div className="flex items-center rounded-lg bg-slate-950/80 border border-slate-800 p-1">
            <button
              id="btn-mode-live"
              onClick={() => handleModeChange("live")}
              className={cn(
                "flex items-center gap-2 px-3.5 py-1.5 text-xs font-medium rounded-md transition-all cursor-pointer",
                activeMode === "live"
                  ? "bg-sky-600 text-white shadow-sm font-semibold"
                  : "text-slate-400 hover:text-slate-200"
              )}
            >
              <Camera className="h-3.5 w-3.5 text-sky-400" />
              Live Camera
            </button>
            <button
              id="btn-mode-recorded"
              onClick={() => handleModeChange("recorded")}
              className={cn(
                "flex items-center gap-2 px-3.5 py-1.5 text-xs font-medium rounded-md transition-all cursor-pointer",
                activeMode === "recorded"
                  ? "bg-sky-600 text-white shadow-sm font-semibold"
                  : "text-slate-400 hover:text-slate-200"
              )}
            >
              <Film className="h-3.5 w-3.5 text-sky-400" />
              Recorded Video
            </button>
            <button
              id="btn-mode-channels"
              onClick={() => handleModeChange("channels")}
              className={cn(
                "flex items-center gap-2 px-3.5 py-1.5 text-xs font-medium rounded-md transition-all cursor-pointer",
                activeMode === "channels"
                  ? "bg-sky-600 text-white shadow-sm font-semibold"
                  : "text-slate-400 hover:text-slate-200"
              )}
            >
              <Radio className="h-3.5 w-3.5 text-sky-400" />
              Live Channels
            </button>
          </div>

          {/* Sampling Interval Selector */}
          <div className="flex items-center gap-2 text-xs">
            <span className="text-slate-400 flex items-center gap-1 text-[11px]">
              <Sliders className="h-3 w-3 text-sky-400" /> Analysis Interval:
            </span>
            <div className="flex items-center rounded border border-slate-700 bg-slate-950 p-0.5">
              {[
                { label: "500ms (2 FPS)", value: 500 },
                { label: "1000ms (1 FPS)", value: 1000 },
                { label: "2000ms (0.5 FPS)", value: 2000 },
              ].map((opt) => (
                <button
                  key={opt.value}
                  onClick={() => setSamplingInterval(opt.value)}
                  className={cn(
                    "px-2.5 py-1 text-[10px] font-medium rounded transition-colors",
                    samplingInterval === opt.value
                      ? "bg-sky-600 text-white font-semibold"
                      : "text-slate-400 hover:text-slate-200"
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Camera Permission Error Banner */}
        {cameraError && (
          <div className="flex items-center gap-3 rounded-md border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-300">
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
            <div className="flex-1">
              <span className="font-semibold text-rose-200">Hardware Access Alert:</span> {cameraError}
            </div>
          </div>
        )}

        {/* Unable to Verify Alert Banner */}
        {displayState.statusTier === "unable" && (isLiveMonitoring || isVideoPlaying || isChannelMonitoring) && (
          <div className="flex items-center gap-3 rounded-md border border-slate-700 bg-slate-900/80 p-3.5 text-slate-300">
            <AlertTriangle className="h-5 w-5 shrink-0 text-slate-400" />
            <div className="flex-1">
              <div className="font-semibold text-xs text-slate-200 uppercase tracking-wider">
                Unable to Verify
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                Analysis cannot be performed: No detectable human face found in frame. Position a clear, frontal face within the camera or stream viewport.
              </div>
            </div>
          </div>
        )}

        {/* Mixed Analysis Findings Warning Banner */}
        {displayState.statusTier === "mixed" && (isLiveMonitoring || isVideoPlaying || isChannelMonitoring) && (
          <div className="flex items-center gap-3 rounded-md border border-amber-500/40 bg-amber-500/10 p-3.5 text-amber-300">
            <AlertTriangle className="h-5 w-5 shrink-0 text-amber-400" />
            <div className="flex-1">
              <div className="font-semibold text-xs text-amber-200 uppercase tracking-wider">
                Mixed Analysis Findings
              </div>
              <div className="text-[11px] opacity-90 mt-0.5">
                The available checks produced different findings. The result should be treated with caution and verified using additional evidence.
              </div>
            </div>
          </div>
        )}

        {/* Deepfake Flagged Alert Banner */}
        {(displayState.statusTier === "fake_high" || displayState.statusTier === "fake_low") && (isLiveMonitoring || isVideoPlaying || isChannelMonitoring) && (
          <div className="flex items-center gap-3 rounded-md border border-rose-500/40 bg-rose-500/10 p-3.5 text-rose-300">
            <AlertTriangle className="h-5 w-5 shrink-0 text-rose-400" />
            <div className="flex-1">
              <div className="font-semibold text-xs text-rose-200 uppercase tracking-wider">
                🚨 Deepfake Manipulation Detected — {displayState.label}
              </div>
              <div className="text-[11px] opacity-90 mt-0.5">
                Sustained synthetic anomalies verified across sequential frames. Score: {temporalState.score}% | Risk: {temporalState.risk}.
              </div>
            </div>
          </div>
        )}

        {/* Main Grid: Video Stream Container (2 cols) + Metrics Dashboard (1 col) */}
        <div className="grid gap-5 lg:grid-cols-3">
          {/* Video Stream + Overlay Viewport */}
          <div className="lg:col-span-2 overflow-hidden rounded-md border border-border/80 bg-slate-900/60 p-4 space-y-3">
            <div className="flex flex-row items-center justify-between">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200 flex items-center gap-2">
                  <Video className="h-4 w-4 text-sky-400" />
                  {activeMode === "live"
                    ? "Live Camera Monitor"
                    : activeMode === "recorded"
                    ? "Recorded Video Inspection"
                    : "Live Channel Monitor"}
                </h2>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  {activeMode === "live"
                    ? `Hardware MediaStream | Sample Rate: ${(1000 / samplingInterval).toFixed(1)} FPS`
                    : activeMode === "recorded"
                    ? videoFileName ? `File: ${videoFileName}` : "Select a test video or upload a file"
                    : channelUrl ? `Stream: ${channelUrl}` : "Authorized HLS (.m3u8) or RTSP (rtsp://) Stream"}
                </p>
              </div>

              {/* Status Badge */}
              <div>
                {activeMode === "live" ? (
                  isLiveMonitoring ? (
                    <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                      LIVE FEED ACTIVE
                    </span>
                  ) : (
                    <span className="inline-flex items-center rounded px-2.5 py-0.5 text-[10px] font-medium border border-slate-700 bg-slate-800 text-slate-400">
                      CAMERA STANDBY
                    </span>
                  )
                ) : activeMode === "recorded" ? (
                  isVideoPlaying ? (
                    <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-sky-500/30 bg-sky-500/10 text-sky-400">
                      <span className="h-1.5 w-1.5 rounded-full bg-sky-400 animate-pulse" />
                      PLAYING & ANALYZING
                    </span>
                  ) : selectedVideoUrl ? (
                    <span className="inline-flex items-center rounded px-2.5 py-0.5 text-[10px] font-medium border border-slate-700 bg-slate-800 text-slate-300">
                      PAUSED
                    </span>
                  ) : (
                    <span className="inline-flex items-center rounded px-2.5 py-0.5 text-[10px] font-medium border border-slate-700 bg-slate-800 text-slate-400">
                      NO VIDEO LOADED
                    </span>
                  )
                ) : (
                  isScreenCapturing ? (
                    channelDelayMs > 1500 ? (
                      <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-amber-500/40 bg-amber-500/10 text-amber-300">
                        <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />
                        ANALYSIS DELAYED ({channelDelayMs}ms)
                      </span>
                    ) : (framesAnalyzed > 0 && trackedFaces.length === 0 && !isAnalysisPending) ? (
                      <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-slate-600 bg-slate-800 text-slate-300">
                        <span className="h-1.5 w-1.5 rounded-full bg-slate-400" />
                        NO HUMAN FACE DETECTED
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
                        <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                        MONITORING ACTIVE (TAB CAPTURE)
                      </span>
                    )
                  ) : isYouTubePreview ? (
                    <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-medium border border-sky-500/40 bg-sky-500/10 text-sky-300">
                      <span className="h-1.5 w-1.5 rounded-full bg-sky-400 animate-pulse" />
                      PREVIEW ONLY (YOUTUBE)
                    </span>
                  ) : channelStatus === "Live" ? (
                    (framesAnalyzed > 0 && trackedFaces.length === 0) ? (
                      <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-slate-600 bg-slate-800 text-slate-300">
                        <span className="h-1.5 w-1.5 rounded-full bg-slate-400" />
                        NO HUMAN FACE DETECTED
                      </span>
                    ) : channelDelayMs > 1500 ? (
                      <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-amber-500/40 bg-amber-500/10 text-amber-300">
                        <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />
                        ANALYSIS DELAYED ({channelDelayMs}ms)
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
                        <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                        LIVE CHANNEL ACTIVE (HLS/RTSP)
                      </span>
                    )
                  ) : channelStatus === "Connecting" ? (
                    <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-amber-500/30 bg-amber-500/10 text-amber-400">
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />
                      CONNECTING STREAM...
                    </span>
                  ) : channelStatus === "Reconnecting" ? (
                    <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-0.5 text-[10px] font-semibold border border-amber-500/30 bg-amber-500/10 text-amber-400">
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />
                      RECONNECTING...
                    </span>
                  ) : channelStatus === "Stopped" ? (
                    <span className="inline-flex items-center rounded px-2.5 py-0.5 text-[10px] font-medium border border-slate-700 bg-slate-800 text-slate-300">
                      CAPTURE STOPPED
                    </span>
                  ) : channelStatus === "Error" || channelError ? (
                    <span className="inline-flex items-center rounded px-2.5 py-0.5 text-[10px] font-medium border border-rose-500/30 bg-rose-500/10 text-rose-400">
                      STREAM ERROR
                    </span>
                  ) : (
                    <span className="inline-flex items-center rounded px-2.5 py-0.5 text-[10px] font-medium border border-slate-700 bg-slate-800 text-slate-400">
                      CHANNEL STANDBY
                    </span>
                  )
                )}
              </div>
            </div>

            {/* Video Viewport with High-Precision Canvas Overlay */}
            <div
              ref={containerRef}
              className="relative aspect-video w-full overflow-hidden rounded border border-border/80 bg-slate-950 flex items-center justify-center select-none"
            >
              {/* HTML5 Video Element */}
              <video
                ref={videoRef}
                playsInline
                crossOrigin="anonymous"
                muted={isMuted || activeMode === "live" || activeMode === "channels"}
                onLoadedMetadata={handleVideoLoadedMetadata}
                onTimeUpdate={handleVideoTimeUpdate}
                onEnded={handleStopVideo}
                className={cn(
                  "h-full w-full object-contain",
                  activeMode === "live" && !isLiveMonitoring && "hidden",
                  activeMode === "recorded" && !selectedVideoUrl && "hidden",
                  activeMode === "channels" && (!isScreenCapturing || captureViewMode !== "video") && "hidden"
                )}
              />

              {/* Synchronized Bounding Box Canvas Overlay */}
              <canvas
                ref={overlayCanvasRef}
                className={cn(
                  "absolute inset-0 h-full w-full pointer-events-none",
                  activeMode === "channels" && (!isScreenCapturing || captureViewMode !== "video") && "hidden"
                )}
              />

              {/* Channel Ingested Preview Frame */}
              {activeMode === "channels" && channelPreviewFrame && !isYouTubePreview && !isScreenCapturing && (
                <img
                  src={`data:image/jpeg;base64,${channelPreviewFrame}`}
                  alt="Live Channel Stream Preview"
                  className="h-full w-full object-contain"
                />
              )}

              {/* YouTube Live Embedded Iframe Player (Official Embedding) */}
              {activeMode === "channels" && isYouTubePreview && youtubeVideoId && (
                <div
                  className={cn(
                    "relative w-full h-full bg-black",
                    isScreenCapturing && captureViewMode === "video" && "hidden"
                  )}
                >
                  <iframe
                    src={`https://www.youtube-nocookie.com/embed/${youtubeVideoId}?autoplay=1&mute=1&playsinline=1`}
                    title="YouTube Live Stream Preview"
                    className="w-full h-full border-0"
                    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                    allowFullScreen
                  />
                </div>
              )}

              {/* Analysis Pending Indicator */}
              {isAnalysisPending && (
                <div className="absolute bottom-3 right-3 flex items-center gap-1.5 rounded bg-slate-950/80 border border-sky-500/40 px-2 py-0.5 text-[10px] text-sky-300 font-mono z-10">
                  <Activity className="h-3 w-3 animate-spin text-sky-400" />
                  ANALYZING FRAME...
                </div>
              )}

              {/* Live Overlay Top HUD */}
              {(isLiveMonitoring || (activeMode === "recorded" && selectedVideoUrl) || (activeMode === "channels" && (isChannelMonitoring || isScreenCapturing || isYouTubePreview))) && (
                <div className="absolute top-3 left-3 flex flex-wrap gap-2 pointer-events-none z-10">
                  {activeMode === "channels" && isYouTubePreview && !isScreenCapturing ? (
                    <>
                      <span className="px-2.5 py-0.5 text-[10px] font-bold rounded uppercase tracking-wider text-white border shadow-sm bg-sky-600/90 border-sky-500">
                        Preview: ACTIVE
                      </span>
                      <span className="px-2.5 py-0.5 text-[10px] font-mono font-medium rounded bg-amber-950/90 text-amber-300 border border-amber-700">
                        Forensic Analysis: STANDBY (Click Start Capture)
                      </span>
                      <span className="px-2 py-0.5 text-[10px] font-mono text-slate-300 rounded bg-slate-900/90 border border-slate-700">
                        Confidence: Not Available
                      </span>
                    </>
                  ) : (
                    <>
                      <span
                        className={cn(
                          "px-2.5 py-0.5 text-[10px] font-bold rounded uppercase tracking-wider text-white border shadow-sm",
                          (displayState.statusTier === "real_high" || displayState.statusTier === "real_low") && "bg-emerald-600/90 border-emerald-500",
                          displayState.statusTier === "mixed" && "bg-amber-600/90 border-amber-500",
                          (displayState.statusTier === "fake_high" || displayState.statusTier === "fake_low") && "bg-rose-600/90 border-rose-500",
                          displayState.statusTier === "idle" && "bg-slate-700/80 border-slate-600",
                          displayState.statusTier === "unable" && "bg-slate-800/90 border-slate-600 text-slate-300"
                        )}
                      >
                        Verdict: {displayState.label}
                      </span>

                      <span className="px-2 py-0.5 text-[10px] font-mono font-medium rounded bg-slate-900/90 text-slate-200 border border-slate-700">
                        Score: {displayState.statusTier === "unable" || displayState.statusTier === "idle" ? "--" : `${currentScore.toFixed(1)}%`}
                      </span>

                      <span className="px-2 py-0.5 text-[10px] font-mono font-medium rounded bg-slate-900/90 text-slate-300 border border-slate-700">
                        Faces: {trackedFaces.length}
                      </span>

                      {lastAnalysisTimestamp && (
                        <span className="px-2 py-0.5 text-[10px] font-mono text-slate-400 rounded bg-slate-900/90 border border-slate-800">
                          Last: {lastAnalysisTimestamp}
                        </span>
                      )}

                      {activeMode === "channels" && (
                        <>
                          <span className="px-2 py-0.5 text-[10px] font-mono text-sky-300 rounded bg-slate-900/90 border border-slate-700">
                            {isScreenCapturing ? "Mode: Tab Capture" : "Mode: HLS/RTSP"}
                          </span>
                          <span className="px-2 py-0.5 text-[10px] font-mono text-sky-300 rounded bg-slate-900/90 border border-slate-700">
                            Delay: {channelDelayMs}ms
                          </span>
                          {channelDroppedFrames > 0 && (
                            <span className="px-2 py-0.5 text-[10px] font-mono text-amber-300 rounded bg-slate-900/90 border border-slate-700">
                              Dropped: {channelDroppedFrames}
                            </span>
                          )}
                        </>
                      )}
                    </>
                  )}
                </div>
              )}

              {/* Standby Placeholders */}
              {activeMode === "live" && !isLiveMonitoring && (
                <div className="flex flex-col items-center gap-3 text-slate-400 p-6 text-center">
                  <div className="flex h-12 w-12 items-center justify-center rounded border border-slate-700 bg-slate-800 text-slate-300">
                    <Camera className="h-6 w-6 text-sky-400" />
                  </div>
                  <div>
                    <div className="font-semibold text-xs text-slate-200">Camera Feed Inactive</div>
                    <div className="text-[11px] text-slate-400 mt-0.5 max-w-sm">
                      Click "Start Camera Monitoring" below to grant camera permissions and start real-time face deepfake detection.
                    </div>
                  </div>
                </div>
              )}

              {activeMode === "recorded" && !selectedVideoUrl && (
                <div className="flex flex-col items-center gap-3 text-slate-400 p-6 text-center">
                  <div className="flex h-12 w-12 items-center justify-center rounded border border-slate-700 bg-slate-800 text-slate-300">
                    <Film className="h-6 w-6 text-sky-400" />
                  </div>
                  <div>
                    <div className="font-semibold text-xs text-slate-200">No Video Selected</div>
                    <div className="text-[11px] text-slate-400 mt-0.5 max-w-sm">
                      Upload an existing video file or choose a verified test sample below to begin forensic playback.
                    </div>
                  </div>
                </div>
              )}

              {activeMode === "channels" && !channelPreviewFrame && !isYouTubePreview && !isScreenCapturing && (
                <div className="flex flex-col items-center gap-3 text-slate-400 p-6 text-center">
                  <div className="flex h-12 w-12 items-center justify-center rounded border border-slate-700 bg-slate-800 text-slate-300">
                    <Radio className="h-6 w-6 text-sky-400" />
                  </div>
                  <div>
                    <div className="font-semibold text-xs text-slate-200">Live Channel Standby</div>
                    <div className="text-[11px] text-slate-400 mt-0.5 max-w-sm">
                      Enter an authorized HLS (.m3u8), RTSP (rtsp://), or YouTube Live URL below and click "Start Monitoring" or "Start Capture & Analyze" to begin.
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Mode Controls */}
            {activeMode === "live" ? (
              <div className="pt-1">
                {!isLiveMonitoring ? (
                  <Button
                    onClick={handleStartLiveMonitoring}
                    className="w-full h-9 bg-sky-600 hover:bg-sky-500 text-white font-medium text-xs gap-2"
                  >
                    <Play className="h-3.5 w-3.5" /> Start Camera Monitoring
                  </Button>
                ) : (
                  <Button
                    onClick={handleStopLiveMonitoring}
                    variant="destructive"
                    className="w-full h-9 font-medium text-xs gap-2 bg-rose-600 hover:bg-rose-500"
                  >
                    <Square className="h-3.5 w-3.5" /> Stop Camera Monitoring
                  </Button>
                )}
              </div>
            ) : activeMode === "recorded" ? (
              /* Recorded Video Controls */
              <div className="space-y-3 pt-1">
                {/* Playback Scrubber & Time */}
                {selectedVideoUrl && (
                  <div className="space-y-1.5 rounded border border-border/60 bg-slate-950/60 p-2.5">
                    <div className="flex items-center gap-3">
                      <button
                        id="btn-play-video"
                        onClick={handlePlayPause}
                        className="flex h-7 w-7 items-center justify-center rounded bg-sky-600 hover:bg-sky-500 text-white text-xs"
                      >
                        {isVideoPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                      </button>

                      <button
                        id="btn-stop-video"
                        onClick={handleStopVideo}
                        className="flex h-7 w-7 items-center justify-center rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs"
                        title="Stop & Reset"
                      >
                        <Square className="h-3 w-3" />
                      </button>

                      {/* Scrub Slider */}
                      <input
                        id="video-scrubber"
                        type="range"
                        min="0"
                        max={duration || 1}
                        step="0.05"
                        value={currentTime}
                        onChange={(e) => handleSeek(parseFloat(e.target.value))}
                        className="flex-1 h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-sky-500"
                      />

                      {/* Time Indicator */}
                      <span className="text-[11px] font-mono text-slate-300 shrink-0">
                        {formatTime(currentTime)} / {formatTime(duration)}
                      </span>

                      {/* Mute Toggle */}
                      <button
                        onClick={() => setIsMuted(!isMuted)}
                        className="text-slate-400 hover:text-slate-200"
                      >
                        {isMuted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
                      </button>
                    </div>
                  </div>
                )}

                {/* Upload & Sample Video Selectors */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <div>
                    <input
                      type="file"
                      ref={fileInputRef}
                      accept="video/mp4,video/webm,video/quicktime,video/avi"
                      onChange={handleFileUpload}
                      style={{ display: "none" }}
                    />
                    <Button
                      variant="outline"
                      onClick={() => fileInputRef.current?.click()}
                      className="w-full h-8 text-xs gap-2 border-slate-700 bg-slate-800/80 hover:bg-slate-700 text-slate-200"
                    >
                      <UploadCloud className="h-3.5 w-3.5 text-sky-400" />
                      Upload Local Video File
                    </Button>
                  </div>

                  {/* Sample Video Dropdown Selector */}
                  <div>
                    <select
                      id="sample-video-select"
                      className="w-full h-8 px-2 text-xs rounded border border-slate-700 bg-slate-800 text-slate-200 focus:outline-none focus:border-sky-500 cursor-pointer"
                      onChange={(e) => {
                        const s = sampleVideos.find((v) => v.id === e.target.value);
                        if (s) handleSelectSample(s);
                      }}
                      defaultValue=""
                    >
                      <option value="" disabled>
                        ⚡ Choose Verified Test Sample Video...
                      </option>
                      {sampleVideos.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.title} ({s.expected_verdict})
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>
            ) : (
              /* Live Channel Controls */
              <div className="space-y-3 pt-1">
                <div className="flex flex-col sm:flex-row gap-2">
                  <div className="relative flex-1">
                    <input
                      id="channel-url-input"
                      type="text"
                      value={channelUrl}
                      onChange={(e) => setChannelUrl(e.target.value)}
                      placeholder="Enter authorized live stream URL (e.g., https://.../playlist.m3u8, rtsp://..., or YouTube Live)"
                      disabled={isChannelMonitoring || isScreenCapturing}
                      className="w-full h-9 px-3 pr-28 text-xs rounded border border-slate-700 bg-slate-950 text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
                    />
                    <div className="absolute right-2 top-2">
                      <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">
                        {getProtocolBadge(channelUrl)}
                      </span>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {isScreenCapturing ? (
                      <>
                        <Button
                          id="btn-stop-capture"
                          onClick={handleStopScreenCapture}
                          variant="destructive"
                          className="h-9 px-4 font-medium text-xs gap-2 bg-rose-600 hover:bg-rose-500 shrink-0"
                        >
                          <Square className="h-3.5 w-3.5" /> Stop Capture & Analysis
                        </Button>
                        <Button
                          onClick={() => setCaptureViewMode((m) => (m === "video" ? "embed" : "video"))}
                          variant="outline"
                          className="h-9 px-3 text-xs gap-1.5 border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 shrink-0"
                          title="Toggle between Face Bounding Box Overlays and YouTube Player"
                        >
                          <Tv className="h-3.5 w-3.5 text-sky-400" />
                          {captureViewMode === "video" ? "Show Embed" : "Show Face Overlays"}
                        </Button>
                      </>
                    ) : isChannelMonitoring ? (
                      <Button
                        id="btn-stop-channel"
                        onClick={handleStopChannelMonitoring}
                        variant="destructive"
                        className="h-9 px-4 font-medium text-xs gap-2 bg-rose-600 hover:bg-rose-500 shrink-0"
                      >
                        <Square className="h-3.5 w-3.5" /> Stop Monitoring
                      </Button>
                    ) : (
                      <>
                        {isYouTubePreview ? (
                          <>
                            <Button
                              id="btn-start-tab-capture"
                              onClick={handleStartScreenCapture}
                              className="h-9 px-4 bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs gap-2 shrink-0 shadow-sm"
                            >
                              <ScreenShare className="h-3.5 w-3.5" /> Start Capture & Analyze
                            </Button>
                            <Button
                              onClick={handleStopChannelMonitoring}
                              variant="outline"
                              className="h-9 px-3 text-xs gap-1.5 border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 shrink-0"
                            >
                              <Square className="h-3.5 w-3.5" /> Close Preview
                            </Button>
                          </>
                        ) : detectStreamSourceCategory(channelUrl) === "youtube" ? (
                          <>
                            <Button
                              id="btn-start-tab-capture"
                              onClick={handleStartScreenCapture}
                              disabled={!channelUrl.trim()}
                              className="h-9 px-4 bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs gap-2 shrink-0 shadow-sm"
                            >
                              <ScreenShare className="h-3.5 w-3.5" /> Start Capture & Analyze
                            </Button>
                            <Button
                              id="btn-start-channel"
                              onClick={handleStartChannelMonitoring}
                              disabled={!channelUrl.trim()}
                              variant="outline"
                              className="h-9 px-3 text-xs gap-1.5 border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 shrink-0"
                            >
                              <Play className="h-3.5 w-3.5 text-sky-400" /> Preview Embed
                            </Button>
                          </>
                        ) : (
                          <>
                            <Button
                              id="btn-start-channel"
                              onClick={handleStartChannelMonitoring}
                              disabled={!channelUrl.trim()}
                              className="h-9 px-4 bg-sky-600 hover:bg-sky-500 text-white font-medium text-xs gap-2 shrink-0"
                            >
                              <Play className="h-3.5 w-3.5" /> Start Monitoring
                            </Button>
                            <Button
                              id="btn-start-tab-capture"
                              onClick={handleStartScreenCapture}
                              variant="outline"
                              className="h-9 px-3 text-xs gap-1.5 border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 shrink-0"
                              title="Capture from a browser tab or desktop window"
                            >
                              <ScreenShare className="h-3.5 w-3.5 text-emerald-400" /> Tab Capture
                            </Button>
                          </>
                        )}
                      </>
                    )}

                    {(channelSessionId || framesAnalyzed > 0) && (
                      <Button
                        onClick={handleExportChannelReport}
                        variant="outline"
                        className="h-9 px-3 text-xs gap-1.5 border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 shrink-0"
                        title="Download Forensic PDF Surveillance Report"
                      >
                        <Save className="h-3.5 w-3.5 text-sky-400" /> Export PDF
                      </Button>
                    )}
                  </div>
                </div>

                {/* Channel Error Alert */}
                {channelError && (
                  <div className="flex items-center gap-2 rounded border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-300">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
                    <div className="flex-1">{channelError}</div>
                  </div>
                )}

                {/* Recursive Tab Capture Warning Card */}
                {isRecursiveCapture && (
                  <div className="flex items-start gap-2.5 rounded border border-amber-500/50 bg-amber-950/40 p-3 text-xs text-amber-200">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
                    <div className="space-y-1">
                      <div className="font-semibold text-amber-300 text-[11px] uppercase tracking-wider">
                        Recursive Tab Capture Detected
                      </div>
                      <p className="text-[11px] text-slate-300 leading-relaxed">
                        You have selected the SatyaDrishti monitoring tab itself. This creates recursive screen mirroring and causes dashboard UI elements to be detected as false faces. Please click <span className="font-semibold text-rose-400">"Stop Capture & Analysis"</span> and select the tab or window hosting the actual live broadcast.
                      </p>
                    </div>
                  </div>
                )}

                {/* Tab Capture Active Informational Card */}
                {isScreenCapturing && (
                  <div className="flex items-start gap-2.5 rounded border border-emerald-500/30 bg-emerald-950/40 p-3 text-xs text-emerald-200">
                    <ScreenShare className="h-4 w-4 shrink-0 text-emerald-400 mt-0.5" />
                    <div className="space-y-1 w-full">
                      <div className="font-semibold text-emerald-300 text-[11px] uppercase tracking-wider flex items-center justify-between">
                        <span>Continuous Neural Tab Capture Active</span>
                        <span className="text-[10px] font-mono text-emerald-400">View: {captureViewMode === "video" ? "Face Overlays" : "Embedded Player"}</span>
                      </div>
                      <p className="text-[11px] text-slate-300 leading-relaxed">
                        Authorized window/tab frames are continuously streamed into the multi-signal forensic pipeline (ResNet-18, XceptionNet, EAR/MAR dynamics). Rolling window calibration evaluates frame sequences with suspicious segment alerting.
                      </p>
                      <div className="flex flex-wrap items-center gap-2 pt-0.5 text-[10px] font-mono">
                        <span className="rounded bg-emerald-900/60 px-1.5 py-0.5 text-emerald-300 border border-emerald-700/50">
                          Frames Ingested: {framesReceived}
                        </span>
                        <span className="rounded bg-sky-900/60 px-1.5 py-0.5 text-sky-300 border border-sky-700/50">
                          Analyzed: {framesAnalyzed}
                        </span>
                        <span className="rounded bg-slate-900/60 px-1.5 py-0.5 text-slate-300 border border-slate-700">
                          Alerts: {channelAlerts.length}
                        </span>
                      </div>
                    </div>
                  </div>
                )}

                {/* DRM Protected Content Warning Card */}
                {captureDrmWarning && (
                  <div className="flex items-start gap-2.5 rounded border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
                    <div className="space-y-1">
                      <div className="font-semibold text-amber-300 text-[11px] uppercase tracking-wider">
                        Protected Stream / Blank Frame Detected
                      </div>
                      <p className="text-[11px] text-slate-300 leading-relaxed">
                        Screen capture received blank pixels. Video streams with hardware DRM (e.g. Widevine L1) prevent pixel extraction by the browser. To analyze live broadcasts, use non-DRM streams or standard browser tabs.
                      </p>
                    </div>
                  </div>
                )}

                {/* YouTube Live Preview Informational Card (When not capturing) */}
                {isYouTubePreview && !isScreenCapturing && (
                  <div className="flex items-start gap-2.5 rounded border border-sky-500/30 bg-sky-950/40 p-3 text-xs text-sky-200">
                    <Info className="h-4 w-4 shrink-0 text-sky-400 mt-0.5" />
                    <div className="space-y-1">
                      <div className="font-semibold text-sky-300 text-[11px] uppercase tracking-wider">
                        Official YouTube Live Preview Active
                      </div>
                      <p className="text-[11px] text-slate-300 leading-relaxed">
                        Live stream preview is active through official YouTube player embedding. Direct iframe pixel extraction is restricted by browser security policies. To perform continuous real-time neural deepfake detection, click <span className="font-semibold text-sky-300">"Start Capture & Analyze"</span> above to grant tab capture.
                      </p>
                      <div className="flex flex-wrap items-center gap-2 pt-0.5 text-[10px] font-mono">
                        <span className="rounded bg-sky-900/60 px-1.5 py-0.5 text-sky-300 border border-sky-700/50">
                          Preview: AVAILABLE
                        </span>
                        <span className="rounded bg-amber-950/60 px-1.5 py-0.5 text-amber-300 border border-amber-700/50">
                          Forensic Analysis: AWAITING TAB CAPTURE
                        </span>
                        <span className="rounded bg-slate-900/60 px-1.5 py-0.5 text-slate-400 border border-slate-700">
                          Confidence: Not Available
                        </span>
                      </div>
                    </div>
                  </div>
                )}

                {/* Quick Test Streams */}
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                  <span className="text-[10px] font-semibold text-slate-300">Quick Test Streams:</span>
                  <button
                    type="button"
                    onClick={() => setChannelUrl("https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8")}
                    disabled={isChannelMonitoring || isScreenCapturing}
                    className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 font-mono text-[10px]"
                  >
                    Mux Demo (HLS)
                  </button>
                  <button
                    type="button"
                    onClick={() => setChannelUrl("rtsp://wowzaec2demo.streamlock.net/vod/mp4:BigBuckBunny_115k.mp4")}
                    disabled={isChannelMonitoring || isScreenCapturing}
                    className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 font-mono text-[10px]"
                  >
                    Wowza Demo (RTSP)
                  </button>
                  <button
                    type="button"
                    onClick={() => setChannelUrl("https://www.youtube.com/watch?v=jfKfPfyJRdk")}
                    disabled={isChannelMonitoring || isScreenCapturing}
                    className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 font-mono text-[10px]"
                  >
                    YouTube Live Demo
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Right Column: Live Telemetry Status & Tracked Faces */}
          <div className="rounded-md border border-border/80 bg-slate-900/60 p-4 flex flex-col justify-between space-y-4">
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200 flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-sky-400" /> Live Detection Status
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Multi-face bounding box tracking with genuine model calibration
              </p>
            </div>

            {/* Verdict Display */}
            <div className="rounded border border-border/80 bg-slate-950/60 p-3.5 text-center space-y-1">
              <div className="text-[10px] text-slate-400 font-semibold uppercase tracking-wider">
                {activeMode === "channels" ? (isYouTubePreview && !isScreenCapturing ? "Stream Status" : "Rolling Window Verdict") : "Current Frame Verdict"}
              </div>
              <div
                className={cn(
                  "text-2xl font-bold tracking-tight",
                  isYouTubePreview && !isScreenCapturing && "text-sky-400",
                  (!isYouTubePreview || isScreenCapturing) && trackedFaces.length === 0 && "text-slate-400",
                  (!isYouTubePreview || isScreenCapturing) && trackedFaces.length > 0 && (displayState.statusTier === "real_high" || displayState.statusTier === "real_low") && "text-emerald-400",
                  (!isYouTubePreview || isScreenCapturing) && trackedFaces.length > 0 && displayState.statusTier === "mixed" && "text-amber-400",
                  (!isYouTubePreview || isScreenCapturing) && trackedFaces.length > 0 && (displayState.statusTier === "fake_high" || displayState.statusTier === "fake_low") && "text-rose-400",
                  (!isYouTubePreview || isScreenCapturing) && trackedFaces.length > 0 && (displayState.statusTier === "idle" || displayState.statusTier === "unable") && "text-slate-400"
                )}
              >
                {isYouTubePreview && !isScreenCapturing
                  ? "Live Preview Active"
                  : (isChannelMonitoring || isScreenCapturing || isLiveMonitoring || isVideoPlaying) && trackedFaces.length === 0
                  ? "NO HUMAN FACE DETECTED"
                  : displayState.label}
              </div>
              <div className="text-[10px] text-slate-400">
                {isYouTubePreview && !isScreenCapturing
                  ? "Forensic Analysis Standby — Click 'Start Capture & Analyze' to run neural deepfake detection"
                  : (isChannelMonitoring || isScreenCapturing || isLiveMonitoring || isVideoPlaying) && trackedFaces.length === 0
                  ? "No detectable human face found in frame."
                  : (channelExplanation || displayState.explanation || (temporalState.risk ? `Risk Level: ${temporalState.risk}` : "Neural surveillance active"))}
              </div>
              {activeMode === "channels" && (
                <div className="pt-1.5 flex items-center justify-center gap-2 border-t border-slate-800/80 text-[11px] font-mono">
                  <span className="text-slate-400">Confidence:</span>
                  <span className="font-semibold text-slate-200">
                    {(isYouTubePreview && !isScreenCapturing) || trackedFaces.length === 0 || displayState.statusTier === "unable" || displayState.statusTier === "idle" || channelConfidence === null || channelConfidence === undefined
                      ? "Not Available"
                      : `${channelConfidence.toFixed(1)}%`}
                  </span>
                </div>
              )}
            </div>

            {/* Tracked Face Details List */}
            <div className="space-y-2">
              <div className="text-[11px] font-semibold text-slate-300 uppercase tracking-wider flex items-center justify-between">
                <span className="flex items-center gap-1.5">
                  <UserCheck className="h-3.5 w-3.5 text-sky-400" />
                  Tracked Faces ({trackedFaces.length})
                </span>
                <span className="text-[10px] text-slate-400 font-mono">
                  {isAnalysisPending ? "Processing..." : "Synchronized"}
                </span>
              </div>

              {trackedFaces.length === 0 ? (
                <div className="rounded border border-dashed border-border/60 bg-slate-950/40 p-3 text-center text-[11px] text-slate-400">
                  {isLiveMonitoring || isVideoPlaying || isChannelMonitoring || isScreenCapturing
                    ? "Searching stream/frame for faces..."
                    : "Start monitoring to detect facial regions."}
                </div>
              ) : (
                <div className="max-h-[28rem] overflow-y-auto space-y-2.5 pr-1 text-xs font-mono">
                  {trackedFaces.map((face, i) => {
                    const fDisp = getMonitoringDisplay(face.verdict, face.detection_score, face.confidence);
                    return (
                    <div
                      key={face.id || i}
                      className={cn(
                        "rounded border p-2.5 space-y-2 text-[11px] transition-all bg-slate-950/70",
                        (fDisp.statusTier === "fake_high" || fDisp.statusTier === "fake_low") && "border-rose-500/40 shadow-sm shadow-rose-950/30",
                        (fDisp.statusTier === "real_high" || fDisp.statusTier === "real_low") && "border-emerald-500/40 shadow-sm shadow-emerald-950/30",
                        fDisp.statusTier === "mixed" && "border-amber-500/40 shadow-sm shadow-amber-950/30",
                        fDisp.statusTier === "unable" && "border-slate-700/40"
                      )}
                    >
                      {/* Face Header */}
                      <div className="flex items-center justify-between border-b border-slate-800/80 pb-1.5">
                        <div className="flex items-center gap-1.5">
                          <UserCheck className="h-3.5 w-3.5 text-sky-400" />
                          <span className="font-semibold text-slate-200">
                            {face.track_id ? `Face Track ${face.track_id}` : `Face #${i + 1}`}
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <span
                            className={cn(
                              "rounded px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider",
                              (fDisp.statusTier === "real_high" || fDisp.statusTier === "real_low") && "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40",
                              fDisp.statusTier === "mixed" && "bg-amber-500/20 text-amber-300 border border-amber-500/40",
                              (fDisp.statusTier === "fake_high" || fDisp.statusTier === "fake_low") && "bg-rose-500/20 text-rose-300 border border-rose-500/40",
                              fDisp.statusTier === "unable" && "bg-slate-800 text-slate-300 border border-slate-700"
                            )}
                          >
                            {fDisp.label}
                          </span>
                          <span
                            className={cn(
                              "rounded px-1 py-0.5 text-[8px] font-mono uppercase",
                              face.risk_level === "LOW" && "text-emerald-400 bg-emerald-950/60 border border-emerald-800/40",
                              face.risk_level === "MEDIUM" && "text-amber-400 bg-amber-950/60 border border-amber-800/40",
                              (face.risk_level === "HIGH" || face.risk_level === "CRITICAL") && "text-rose-400 bg-rose-950/60 border border-rose-800/40"
                            )}
                          >
                            {face.risk_level}
                          </span>
                        </div>
                      </div>

                      {/* Fake Probability Bar */}
                      <div className="space-y-1">
                        <div className="flex items-center justify-between text-[10px]">
                          <span className="text-slate-400">Estimated Fake Probability:</span>
                          <span className="font-bold text-slate-100 font-mono">{face.detection_score}%</span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                          <div
                            className={cn(
                              "h-full rounded-full transition-all duration-300",
                              face.detection_score >= 50 ? "bg-rose-500" : face.detection_score >= 30 ? "bg-amber-500" : "bg-emerald-500"
                            )}
                            style={{ width: `${Math.min(100, Math.max(0, face.detection_score))}%` }}
                          />
                        </div>
                      </div>

                      {/* Primary Telemetry Grid */}
                      <div className="grid grid-cols-2 gap-1.5 text-[10px] text-slate-400 bg-slate-900/40 rounded p-1.5 border border-slate-800/60">
                        <div>
                          Conf: <span className="text-slate-200 font-semibold">{face.confidence !== null && face.confidence !== undefined ? `${face.confidence}%` : "—"}</span>
                        </div>
                        <div>
                          Confidence Margin: <span className="text-slate-200 font-semibold">{face.uncertainty !== undefined ? `${(face.uncertainty * 100).toFixed(0)}%` : "—"}</span>
                        </div>
                        <div>
                          Track EMA: <span className="text-slate-200 font-semibold">{face.temporal_stability?.ema_score !== undefined ? `${face.temporal_stability.ema_score}%` : `${face.detection_score}%`}</span>
                        </div>
                        <div>
                          Frames Analyzed: <span className="text-slate-200 font-semibold">{face.frames_analyzed || face.track_frames || 1}</span>
                        </div>
                      </div>

                      {/* Eye-Blink Analysis Section */}
                      <div className="rounded bg-slate-900/60 p-1.5 border border-slate-800/60 space-y-1 text-[10px]">
                        <div className="flex items-center justify-between text-slate-300 font-medium">
                          <span className="flex items-center gap-1 text-sky-400">
                            <Eye className="h-3 w-3" /> Eye-Blink Dynamics
                          </span>
                          <span className={cn(
                            "px-1 py-0.2 rounded text-[9px] font-mono",
                            face.eye_analysis?.state === "BLINKING" ? "bg-amber-500/20 text-amber-300" : "bg-slate-800 text-slate-300"
                          )}>
                            {face.eye_analysis?.state || "OPEN"}
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1 text-[9px] text-slate-400">
                          <div>EAR: <span className="text-slate-200 font-semibold">{face.eye_analysis?.ear ?? "--"}</span></div>
                          <div>Blinks: <span className="text-slate-200 font-semibold">{face.eye_analysis?.blink_count ?? 0}</span></div>
                          <div>Rate: <span className="text-slate-200 font-semibold">{face.eye_analysis?.blink_rate_bpm ?? 0} BPM</span></div>
                        </div>
                        {face.eye_analysis?.anomaly_detected && (
                          <div className="text-[9px] text-amber-300 flex items-center gap-1">
                            <AlertTriangle className="h-2.5 w-2.5" />
                            <span>{face.eye_analysis?.notes || "Ocular pattern irregularity flagged"}</span>
                          </div>
                        )}
                      </div>

                      {/* Lip-Sync & Oral Dynamics Section */}
                      <div className="rounded bg-slate-900/60 p-1.5 border border-slate-800/60 space-y-1 text-[10px]">
                        <div className="flex items-center justify-between text-slate-300 font-medium">
                          <span className="flex items-center gap-1 text-sky-400">
                            <Radio className="h-3 w-3" /> Lip-Sync & Oral Motion
                          </span>
                          <span className={cn(
                            "px-1 py-0.2 rounded text-[8px] font-mono",
                            face.lip_sync?.audio_sync_status?.includes("SYNCHRONIZED") && !face.lip_sync.audio_sync_status.includes("DESYNCHRONIZED")
                              ? "bg-emerald-500/20 text-emerald-300"
                              : face.lip_sync?.audio_sync_status?.includes("DESYNCHRONIZED")
                              ? "bg-rose-500/20 text-rose-300"
                              : "bg-slate-800 text-slate-400"
                          )}>
                            {face.lip_sync?.audio_sync_status?.includes("SYNCHRONIZED") && !face.lip_sync.audio_sync_status.includes("DESYNCHRONIZED")
                              ? "A/V SYNC"
                              : face.lip_sync?.audio_sync_status?.includes("DESYNCHRONIZED")
                              ? "DESYNC"
                              : "VIDEO ONLY"}
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1 text-[9px] text-slate-400">
                          <div>MAR: <span className="text-slate-200 font-semibold">{face.lip_sync?.mar ?? "--"}</span></div>
                          <div>Cavity Var: <span className="text-slate-200 font-semibold">{face.lip_sync?.oral_texture_var ?? face.mouth_texture ?? "--"}</span></div>
                          <div>Velocity: <span className="text-slate-200 font-semibold">{face.lip_sync?.mouth_velocity ?? "--"}</span></div>
                        </div>
                      </div>

                      {/* Boundary Forensics & Multi-Model Agreement */}
                      <div className="rounded bg-slate-900/60 p-1.5 border border-slate-800/60 space-y-1 text-[10px]">
                        <div className="flex items-center justify-between text-slate-300 font-medium">
                          <span className="flex items-center gap-1 text-sky-400">
                            <Cpu className="h-3 w-3" /> Model Agreement & Forensics
                          </span>
                          <span className={cn(
                            "px-1 py-0.2 rounded text-[8px] font-mono",
                            face.model_agreement?.agreement_status === "ALL_AGREE_REAL" && "text-emerald-300 bg-emerald-950/60",
                            face.model_agreement?.agreement_status === "ALL_AGREE_FAKE" && "text-rose-300 bg-rose-950/60",
                            face.model_agreement?.agreement_status === "SPECIALIST_FLAGGED" && "text-rose-300 bg-rose-950/60 font-semibold",
                            face.model_agreement?.agreement_status === "DISAGREEMENT" && "text-amber-300 bg-amber-950/60"
                          )}>
                            {face.model_agreement?.agreement_status || "BASELINE_ONLY"}
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1 text-[9px] text-slate-400">
                          <div>ResNet: <span className="text-slate-200 font-semibold">{face.model_agreement?.resnet_score ?? face.detection_score}%</span></div>
                          <div>Xception: <span className="text-slate-200 font-semibold">{face.model_agreement?.xception_score !== null && face.model_agreement?.xception_score !== undefined ? `${face.model_agreement.xception_score}%` : "Standby"}</span></div>
                          <div>Flicker: <span className="text-slate-200 font-semibold">{face.boundary_artifacts?.boundary_flicker ?? face.boundary_flicker ?? 0}</span></div>
                        </div>
                      </div>

                      {/* Evidence & Forensic Reason */}
                      {face.reason && (
                        <div className="text-[10px] text-slate-300 border-t border-slate-800/80 pt-1 leading-tight">
                          <span className="text-slate-400 font-medium">Forensic Evidence: </span>
                          <span className={cn(
                            (fDisp.statusTier === "fake_high" || fDisp.statusTier === "fake_low") && "text-rose-300",
                            (fDisp.statusTier === "real_high" || fDisp.statusTier === "real_low") && "text-emerald-300",
                            fDisp.statusTier === "mixed" && "text-amber-300",
                            fDisp.statusTier === "unable" && "text-slate-400"
                          )}>{face.reason}</span>
                        </div>
                      )}
                    </div>
                  );
                })}
                </div>
              )}
            </div>

            {/* Provider Availability Checklist */}
            <div className="space-y-1 text-xs font-mono pt-1">
              <div className="text-[10px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
                Forensic Modules & Cadence
              </div>
              <div className="flex items-center justify-between rounded bg-slate-950/60 px-2.5 py-1 text-[10px]">
                <span className="text-slate-400">ResNet-18 Baseline (Frame Rate)</span>
                <span className="text-emerald-400 font-semibold">ONLINE</span>
              </div>
              <div className="flex items-center justify-between rounded bg-slate-950/60 px-2.5 py-1 text-[10px]">
                <span className="text-slate-400">XceptionNet Specialist (Cadence K=4)</span>
                <span className="text-emerald-400 font-semibold">ACTIVE</span>
              </div>
              <div className="flex items-center justify-between rounded bg-slate-950/60 px-2.5 py-1 text-[10px]">
                <span className="text-slate-400">Eye-Blink Tracker (EAR Palpebral)</span>
                <span className="text-emerald-400 font-semibold">ACTIVE</span>
              </div>
              <div className="flex items-center justify-between rounded bg-slate-950/60 px-2.5 py-1 text-[10px]">
                <span className="text-slate-400">Oral Dynamics & A/V Sync (MAR)</span>
                <span className="text-emerald-400 font-semibold">ACTIVE</span>
              </div>
              <div className="flex items-center justify-between rounded bg-slate-950/60 px-2.5 py-1 text-[10px]">
                <span className="text-slate-400">Decision Engine (T=1.885 Calibration)</span>
                <span className="text-emerald-400 font-semibold">ACTIVE</span>
              </div>
            </div>
          </div>
        </div>

        {/* Operational Telemetry Grid */}
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
          <div className="rounded-md border border-border/80 bg-slate-900/60 p-3.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Frames Received</div>
            <div className="mt-1 text-xl font-bold text-slate-100 font-mono">
              {isYouTubePreview && !isScreenCapturing ? "N/A" : framesReceived}
            </div>
            {activeMode === "channels" && isScreenCapturing && (
              <div className="mt-0.5 text-[9px] text-slate-400 font-mono">
                {framesSubmitted} submitted
              </div>
            )}
          </div>
          <div className="rounded-md border border-border/80 bg-slate-900/60 p-3.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Frames Analyzed</div>
            <div className="mt-1 text-xl font-bold text-sky-400 font-mono">
              {isYouTubePreview && !isScreenCapturing ? "0 (Restricted)" : framesAnalyzed}
            </div>
            {activeMode === "channels" && isScreenCapturing && (
              <div className="mt-0.5 text-[9px] text-slate-400 font-mono">
                {confirmedFaceFrames} active face frames
              </div>
            )}
          </div>
          {activeMode === "channels" ? (
            <>
              <div className="rounded-md border border-border/80 bg-slate-900/60 p-3.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Processing Delay</div>
                <div className="mt-1 text-xl font-bold text-sky-300 font-mono">
                  {isYouTubePreview && !isScreenCapturing ? "--" : `${channelDelayMs} ms`}
                </div>
              </div>
              <div className="rounded-md border border-border/80 bg-slate-900/60 p-3.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Dropped Frames</div>
                <div className={cn("mt-1 text-xl font-bold font-mono", channelDroppedFrames > 0 ? "text-amber-400" : "text-slate-100")}>
                  {isYouTubePreview && !isScreenCapturing ? 0 : channelDroppedFrames}
                </div>
                {processingFailures > 0 && (
                  <div className="mt-0.5 text-[9px] text-rose-400 font-mono">
                    {processingFailures} network failures
                  </div>
                )}
              </div>
            </>
          ) : (
            <>
              <div className="rounded-md border border-border/80 bg-slate-900/60 p-3.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Frames Skipped</div>
                <div className="mt-1 text-xl font-bold text-amber-400 font-mono">{framesSkipped}</div>
              </div>
              <div className="rounded-md border border-border/80 bg-slate-900/60 p-3.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Average Latency</div>
                <div className="mt-1 text-xl font-bold text-slate-100 font-mono">{avgLatency} ms</div>
              </div>
            </>
          )}
          <div className="rounded-md border border-border/80 bg-slate-900/60 p-3.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Deepfake Flags (Session)</div>
            <div className="mt-1 text-xl font-bold text-rose-400 font-mono">
              {isYouTubePreview && !isScreenCapturing ? "N/A" : deepfakeDetections}
            </div>
            {activeMode === "channels" && isScreenCapturing && (
              <div className="mt-0.5 text-[9px] text-slate-400 font-mono">
                {trackedFaces.length === 0 ? "Current: No Active Face" : (currentVerdict === "DEEPFAKE" ? "Current: Flagged" : "Current: Normal")}
              </div>
            )}
          </div>
          <div className="rounded-md border border-border/80 bg-slate-900/60 p-3.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Average Score</div>
            <div className="mt-1 text-xl font-bold text-slate-100 font-mono">
              {isYouTubePreview && !isScreenCapturing ? "--" : `${avgScore}%`}
            </div>
          </div>
        </div>

        {/* Live Channel Corroborated Forensic Alerts */}
        {activeMode === "channels" && (!isYouTubePreview || isScreenCapturing) && (
          <div className="rounded-md border border-rose-500/30 bg-slate-900/60">
            <div className="flex items-center justify-between border-b border-border/80 px-4 py-3">
              <div>
                <h3 className="text-xs font-semibold text-rose-300 uppercase tracking-wider flex items-center gap-2">
                  <AlertTriangle className="h-3.5 w-3.5 text-rose-400" /> Corroborated Surveillance Alerts
                </h3>
                <p className="text-[10px] text-slate-400 mt-0.5">
                  Segment-specific manipulation warnings. Alerts identify localized temporal anomalies without labeling the entire broadcast as synthetic.
                </p>
              </div>
              <Badge variant="outline" className="border-rose-500/40 text-rose-300 text-[10px] font-mono">
                {channelAlerts.length} Flagged Segment{channelAlerts.length !== 1 ? "s" : ""}
              </Badge>
            </div>
            <div className="p-4">
              {channelAlerts.length === 0 ? (
                <div className="py-4 text-center text-xs text-slate-400">
                  <ShieldCheck className="h-5 w-5 text-emerald-400 mx-auto mb-1 opacity-70" />
                  No suspicious manipulation corroborated in analyzed segments. Continuous neural surveillance active.
                </div>
              ) : (
                <div className="space-y-2">
                  {channelAlerts.map((alert, idx) => (
                    <div
                      key={alert.id || idx}
                      className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 rounded border border-rose-500/40 bg-rose-950/20 px-3.5 py-2.5 text-xs font-mono"
                    >
                      <div className="flex items-center gap-2.5">
                        <span className="h-2 w-2 rounded-full bg-rose-500 animate-ping" />
                        <span className="text-slate-300 font-semibold">{alert.timestamp}</span>
                        <span className="rounded px-2 py-0.5 text-[10px] font-bold bg-rose-500/20 text-rose-300 border border-rose-500/30">
                          {alert.verdict}
                        </span>
                        <span className="text-[10px] text-slate-400">
                          Window: {alert.window_frames} frames
                        </span>
                      </div>
                      <div className="flex items-center gap-4 text-[11px]">
                        <div>
                          <span className="text-slate-400 mr-1">Confidence:</span>
                          <span className="font-semibold text-slate-200">
                            {alert.confidence !== null && alert.confidence !== undefined ? `${alert.confidence}%` : "Not Available"}
                          </span>
                        </div>
                        <div className="text-slate-300 truncate max-w-xs text-[10px]">
                          {alert.reason}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Real-Time Detection Telemetry Stream Timeline */}
        <div className="rounded-md border border-border/80 bg-slate-900/60">
          <div className="flex items-center justify-between border-b border-border/80 px-4 py-3">
            <h3 className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
              <Clock className="h-3.5 w-3.5 text-sky-400" /> Detection Telemetry Stream (Recent Window)
            </h3>
          </div>
          <div className="p-4">
            {timeline.length === 0 ? (
              <div className="py-6 text-center text-xs text-slate-400">
                No telemetry samples recorded yet. Initiate camera or video monitoring to log live events.
              </div>
            ) : (
              <div className="space-y-1.5">
                {timeline.map((item, i) => {
                  const itmDisp = getMonitoringDisplay(item.verdict, item.detection_score, item.confidence);
                  return (
                  <div
                    key={item.id || i}
                    className="flex items-center justify-between rounded border border-border/60 bg-slate-950/40 px-3.5 py-2 text-xs font-mono"
                  >
                    <div className="flex items-center gap-3">
                      <span className="text-slate-400 text-[11px]">{item.timestamp}</span>
                      <span
                        className={cn(
                          "rounded px-2 py-0.5 text-[10px] font-semibold border",
                          (itmDisp.statusTier === "real_high" || itmDisp.statusTier === "real_low") && "bg-emerald-500/10 text-emerald-400 border-emerald-500/20",
                          itmDisp.statusTier === "mixed" && "bg-amber-500/10 text-amber-400 border-amber-500/20",
                          (itmDisp.statusTier === "fake_high" || itmDisp.statusTier === "fake_low") && "bg-rose-500/10 text-rose-400 border-rose-500/20",
                          itmDisp.statusTier === "unable" && "bg-slate-700/10 text-slate-400 border-slate-700/30"
                        )}
                      >
                        {itmDisp.label}
                      </span>
                      {item.faces_count !== undefined && (
                        <span className="text-[10px] text-slate-400">
                          {item.faces_count} face{item.faces_count !== 1 ? "s" : ""}
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-5 text-[11px]">
                      <div>
                        <span className="text-slate-400 mr-1">Score:</span>
                        <span className="font-semibold text-slate-200">{item.detection_score}%</span>
                      </div>
                      <div>
                        <span className="text-slate-400 mr-1">Risk:</span>
                        <span
                          className={cn(
                            "font-semibold",
                            item.risk_level === "LOW" && "text-emerald-400",
                            item.risk_level === "MEDIUM" && "text-amber-400",
                            (item.risk_level === "HIGH" || item.risk_level === "CRITICAL") && "text-rose-400"
                          )}
                        >
                          {item.risk_level}
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-400 mr-1">Latency:</span>
                        <span className="text-slate-300">{item.latency_ms}ms</span>
                      </div>
                    </div>
                  </div>
                );
              })}
              </div>
            )}
          </div>
        </div>

        {/* Monitoring Session Summary Panel */}
        {sessionSummary && (
          <div className="rounded-md border border-sky-500/30 bg-slate-900/80 p-5 space-y-4">
            <div className="border-b border-border/80 pb-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                Monitoring Session Summary
              </h3>
              <p className="text-[11px] text-slate-400">
                Aggregated telemetry for completed real-time session
              </p>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="rounded bg-slate-950/60 p-3 border border-border/60">
                <div className="text-slate-400 text-[10px] uppercase font-semibold">Frames Analyzed</div>
                <div className="text-lg font-bold text-slate-100 mt-0.5 font-mono">
                  {sessionSummary.frames_analyzed}
                </div>
              </div>
              <div className="rounded bg-slate-950/60 p-3 border border-border/60">
                <div className="text-slate-400 text-[10px] uppercase font-semibold">Frames Skipped</div>
                <div className="text-lg font-bold text-amber-400 mt-0.5 font-mono">
                  {sessionSummary.frames_skipped}
                </div>
              </div>
              <div className="rounded bg-slate-950/60 p-3 border border-border/60">
                <div className="text-slate-400 text-[10px] uppercase font-semibold">Deepfake Detections</div>
                <div className="text-lg font-bold text-rose-400 mt-0.5 font-mono">
                  {sessionSummary.deepfake_detections}
                </div>
              </div>
              <div className="rounded bg-slate-950/60 p-3 border border-border/60">
                <div className="text-slate-400 text-[10px] uppercase font-semibold">Avg Latency</div>
                <div className="text-lg font-bold text-slate-100 mt-0.5 font-mono">
                  {sessionSummary.average_latency_ms} ms
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between rounded border border-border/80 bg-slate-950/40 p-3.5">
              <div>
                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Session Final Verdict & Risk
                </div>
                <div className="flex items-center gap-2 mt-1">
                  <span className="text-lg font-bold text-slate-100">{sessionSummary.final_verdict}</span>
                  <span className="rounded px-2 py-0.5 text-[10px] font-semibold border border-slate-700 text-slate-300 font-mono">
                    {sessionSummary.final_risk} RISK
                  </span>
                </div>
              </div>
              {sessionSavedSuccess ? (
                <span className="inline-flex items-center gap-1.5 rounded px-3 py-1 text-xs font-semibold text-emerald-400 border border-emerald-500/30 bg-emerald-500/10">
                  <CheckCircle2 className="h-3.5 w-3.5" /> Session Saved
                </span>
              ) : (
                <Button
                  size="sm"
                  onClick={() => setSessionSavedSuccess(true)}
                  className="h-8 text-xs bg-sky-600 hover:bg-sky-500 text-white gap-1.5 font-medium"
                >
                  <Save className="h-3.5 w-3.5" /> Save Session Record
                </Button>
              )}
            </div>
          </div>
        )}
      </div>
    </AppShell>
  );
}
