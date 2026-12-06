import { useState, useEffect, useCallback } from "react";
import {
  ShieldCheck,
  AlertTriangle,
  FileCheck2,
  CheckCircle2,
  XCircle,
  Clock,
  RotateCcw,
  Sparkles,
  Database,
  Cpu,
  Layers,
  ArrowRight,
  Eye,
  Loader2,
  Filter,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { authStore } from "@/lib/auth-store";
import { toast } from "sonner";

interface FeedbackItem {
  id: string;
  analysis_id: string;
  original_prediction: string;
  predicted_verdict?: string;
  confidence: number | null;
  confidence_level?: string;
  feedback_type: string;
  user_correction?: string;
  user_comment?: string;
  reason?: string;
  issue_category?: string;
  media_reference?: string;
  status: "PENDING" | "VERIFIED" | "REJECTED" | "USED_FOR_TRAINING";
  verification_status?: string;
  verified_label?: "REAL" | "FAKE" | "UNVERIFIED" | null;
  verifier_notes?: string | null;
  verified_by?: string | null;
  verified_at?: string | null;
  eligible_for_training?: boolean;
  dataset_version?: string | null;
  created_at?: string;
}

interface ModelRegistryData {
  production_version: string;
  previous_production_version?: string;
  models: Record<string, any>;
}

interface AdminFeedbackReviewHubProps {
  userRole?: "admin" | "analyst" | "user";
  isAdmin?: boolean;
}

export function AdminFeedbackReviewHub({ userRole, isAdmin: propIsAdmin }: AdminFeedbackReviewHubProps = {}) {
  const currentUser = authStore.get().user;
  const isAdmin = propIsAdmin ?? currentUser?.isAdmin ?? (currentUser?.role === "admin");
  const isAnalyst = currentUser?.isAnalyst ?? (currentUser?.role === "analyst" || isAdmin);

  const [queue, setQueue] = useState<FeedbackItem[]>([]);
  const [filter, setFilter] = useState<string>("ALL");
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [selectedItem, setSelectedItem] = useState<FeedbackItem | null>(null);

  // Review Form State
  const [decisionLabel, setDecisionLabel] = useState<"REAL" | "FAKE" | "UNVERIFIED">("REAL");
  const [decisionStatus, setDecisionStatus] = useState<"VERIFIED" | "REJECTED">("VERIFIED");
  const [verifierNotes, setVerifierNotes] = useState<string>("");
  const [isSubmittingReview, setIsSubmittingReview] = useState<boolean>(false);

  // Model Governance State
  const [registry, setRegistry] = useState<ModelRegistryData | null>(null);
  const [isCuratingDataset, setIsCuratingDataset] = useState<boolean>(false);
  const [isRetraining, setIsRetraining] = useState<boolean>(false);
  const [isEvaluating, setIsEvaluating] = useState<boolean>(false);
  const [isPromoting, setIsPromoting] = useState<boolean>(false);
  const [isRollingBack, setIsRollingBack] = useState<boolean>(false);
  const [candidateVersion, setCandidateVersion] = useState<string>("v2.5.0-candidate");
  const [evaluationReport, setEvaluationReport] = useState<any>(null);

  const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";

  const getAuthHeaders = useCallback((): Record<string, string> => {
    const token = authStore.getToken();
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    return headers;
  }, []);

  const fetchQueue = useCallback(async () => {
    setIsLoading(true);
    try {
      const headers = getAuthHeaders();
      const res = await fetch(`${API_URL}/api/analysis/feedback/queue?status=${filter}`, { headers });
      if (res.status === 401) {
        toast.error("Session expired or authentication required.");
        return;
      }
      if (res.status === 403) {
        toast.error("Forbidden: Analyst or Administrator privileges required to access the review queue.");
        return;
      }
      if (res.ok) {
        const data = await res.json();
        setQueue(data.queue || []);
      }
    } catch (e) {
      console.error("Failed to load feedback queue:", e);
    } finally {
      setIsLoading(false);
    }
  }, [API_URL, filter, getAuthHeaders]);

  const fetchRegistry = useCallback(async () => {
    try {
      const headers = getAuthHeaders();
      const res = await fetch(`${API_URL}/api/models/registry`, { headers });
      if (res.ok) {
        const data = await res.json();
        setRegistry(data.registry);
      }
    } catch (e) {
      console.error("Failed to load model registry:", e);
    }
  }, [API_URL, getAuthHeaders]);

  useEffect(() => {
    fetchQueue();
    fetchRegistry();
  }, [fetchQueue, fetchRegistry]);

  const handleReviewSubmit = async () => {
    if (!selectedItem) return;
    setIsSubmittingReview(true);
    try {
      const reviewer = authStore.get().user?.name || "Senior Forensic Analyst";
      const res = await fetch(`${API_URL}/api/analysis/feedback/${selectedItem.id}/review`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({
          status: decisionStatus,
          verified_label: decisionStatus === "REJECTED" ? "UNVERIFIED" : decisionLabel,
          verifier_notes: verifierNotes,
          verified_by: reviewer,
        }),
      });
      const data = await res.json();
      if (res.ok && data.status === "success") {
        toast.success(`Determination recorded: ${decisionStatus} (${decisionStatus === "REJECTED" ? "Dismissed" : decisionLabel})`);
        setSelectedItem(null);
        setVerifierNotes("");
        fetchQueue();
      } else {
        toast.error(data.error || "Failed to update review status.");
      }
    } catch (e: any) {
      toast.error(`Review error: ${e.message}`);
    } finally {
      setIsSubmittingReview(false);
    }
  };

  const handleCurateDataset = async () => {
    if (!isAdmin) {
      toast.error("Forbidden: Dataset curation requires Administrator privileges.");
      return;
    }
    setIsCuratingDataset(true);
    try {
      const version = `ds_v${Date.now().toString().slice(-6)}_verified`;
      const res = await fetch(`${API_URL}/api/analysis/feedback/dataset/curate`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({ dataset_version: version, train_ratio: 0.8 }),
      });
      const data = await res.json();
      if (res.ok && data.status === "success") {
        toast.success(`Curated dataset '${version}' (${data.manifest.total_samples} verified samples, 0 leakage).`);
        fetchQueue();
      } else {
        toast.error(data.error || "Failed to curate dataset.");
      }
    } catch (e: any) {
      toast.error(`Curation error: ${e.message}`);
    } finally {
      setIsCuratingDataset(false);
    }
  };

  const handleTriggerRetraining = async () => {
    if (!isAdmin) {
      toast.error("Forbidden: Model retraining requires Administrator privileges.");
      return;
    }
    setIsRetraining(true);
    try {
      const res = await fetch(`${API_URL}/api/models/retrain`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({
          candidate_version: candidateVersion,
          dataset_version: "v1.0_verified",
          epochs: 2,
          batch_size: 8,
          learning_rate: 0.0001,
        }),
      });
      const data = await res.json();
      if (res.ok && data.status === "success") {
        toast.success(`Candidate '${candidateVersion}' retrained successfully. Production model UNCHANGED.`);
        fetchRegistry();
      } else {
        toast.error(data.error || "Candidate retraining failed.");
      }
    } catch (e: any) {
      toast.error(`Retraining error: ${e.message}`);
    } finally {
      setIsRetraining(false);
    }
  };

  const handleEvaluateCandidate = async () => {
    if (!isAdmin) {
      toast.error("Forbidden: Candidate evaluation requires Administrator privileges.");
      return;
    }
    setIsEvaluating(true);
    try {
      const res = await fetch(`${API_URL}/api/models/candidate/evaluate`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({ candidate_version: candidateVersion }),
      });
      const data = await res.json();
      if (res.ok && data.status === "success") {
        setEvaluationReport(data.report);
        if (data.report.gate_passed) {
          toast.success("Candidate PASSED all validation benchmarks and safety deployment gates!");
        } else {
          toast.error("Candidate FAILED safety deployment gating requirements.");
        }
        fetchRegistry();
      } else {
        toast.error(data.error || "Evaluation failed.");
      }
    } catch (e: any) {
      toast.error(`Evaluation error: ${e.message}`);
    } finally {
      setIsEvaluating(false);
    }
  };

  const handlePromoteCandidate = async () => {
    if (!isAdmin) {
      toast.error("Forbidden: Model promotion requires Administrator privileges.");
      return;
    }
    setIsPromoting(true);
    try {
      const reviewer = authStore.get().user?.name || "Lead Forensic Administrator";
      const res = await fetch(`${API_URL}/api/models/candidate/promote`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({
          candidate_version: candidateVersion,
          approved_by: reviewer,
          approval_notes: "Authorized promotion after passing independent test validation.",
        }),
      });
      const data = await res.json();
      if (res.ok && data.status === "success") {
        toast.success(`Model '${candidateVersion}' promoted to PRODUCTION! Previous version safely archived.`);
        fetchRegistry();
      } else {
        toast.error(data.error || "Promotion failed.");
      }
    } catch (e: any) {
      toast.error(`Promotion error: ${e.message}`);
    } finally {
      setIsPromoting(false);
    }
  };

  const handleRollback = async () => {
    if (!isAdmin) {
      toast.error("Forbidden: Model rollback requires Administrator privileges.");
      return;
    }
    setIsRollingBack(true);
    try {
      const reviewer = authStore.get().user?.name || "Lead Forensic Administrator";
      const res = await fetch(`${API_URL}/api/models/rollback`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({
          approved_by: reviewer,
          reason: "Emergency operational rollback to previous certified baseline.",
        }),
      });
      const data = await res.json();
      if (res.ok && data.status === "success") {
        toast.success(`Production rolled back to '${data.rollback.restored_version}'.`);
        fetchRegistry();
      } else {
        toast.error(data.error || "Rollback failed.");
      }
    } catch (e: any) {
      toast.error(`Rollback error: ${e.message}`);
    } finally {
      setIsRollingBack(false);
    }
  };

  // Metrics Counters
  const pendingCount = queue.filter((q) => (q.status || q.verification_status) === "PENDING" || (q.status || q.verification_status) === "UNVERIFIED").length;
  const verifiedRealCount = queue.filter((q) => q.verified_label === "REAL").length;
  const verifiedFakeCount = queue.filter((q) => q.verified_label === "FAKE").length;
  const eligibleTrainingCount = queue.filter((q) => q.eligible_for_training).length;

  if (!isAnalyst && !isAdmin) {
    return (
      <div className="rounded border border-rose-500/30 bg-rose-950/20 p-6 text-center">
        <AlertTriangle className="mx-auto h-8 w-8 text-rose-400 mb-2" />
        <h3 className="text-sm font-semibold text-rose-200 uppercase tracking-wider">Access Restricted</h3>
        <p className="mt-1 text-xs text-slate-300">
          The Feedback Review & Model Governance console requires forensic analyst or administrator privileges.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Top Banner Notice */}
      <div className="rounded-md border border-slate-800 bg-slate-900/90 p-4">
        <div className="flex items-start gap-3">
          <ShieldCheck className="h-5 w-5 text-sky-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h3 className="text-xs font-semibold text-slate-100 uppercase tracking-wider">
              Human-in-the-Loop Feedback Review & Model Governance Engine
            </h3>
            <p className="text-xs text-slate-300">
              User submissions are kept as unverified dispute candidates. Only expert-reviewed and confirmed cases
              contribute to versioned improvement datasets. Production models are strictly gated and never retrained automatically.
            </p>
          </div>
        </div>
      </div>

      {/* KPI Counters */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="rounded border border-slate-800 bg-slate-900/60 p-3.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400 font-medium">
            <span>Pending Review</span>
            <Clock className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-1 text-2xl font-bold font-mono text-amber-300">{pendingCount}</div>
        </div>
        <div className="rounded border border-slate-800 bg-slate-900/60 p-3.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400 font-medium">
            <span>Verified Authentic</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-1 text-2xl font-bold font-mono text-emerald-300">{verifiedRealCount}</div>
        </div>
        <div className="rounded border border-slate-800 bg-slate-900/60 p-3.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400 font-medium">
            <span>Verified Deepfake</span>
            <AlertTriangle className="h-4 w-4 text-rose-400" />
          </div>
          <div className="mt-1 text-2xl font-bold font-mono text-rose-300">{verifiedFakeCount}</div>
        </div>
        <div className="rounded border border-slate-800 bg-slate-900/60 p-3.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400 font-medium">
            <span>Training Eligible</span>
            <Database className="h-4 w-4 text-purple-400" />
          </div>
          <div className="mt-1 text-2xl font-bold font-mono text-purple-300">{eligibleTrainingCount}</div>
        </div>
      </div>

      {/* Filter Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-1.5">
          {["ALL", "PENDING", "VERIFIED", "REJECTED", "USED_FOR_TRAINING"].map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={cn(
                "rounded px-2.5 py-1 text-xs font-semibold uppercase tracking-wider transition-colors",
                filter === f ? "bg-sky-600 text-white" : "bg-slate-900 text-slate-400 hover:text-slate-200"
              )}
            >
              {f}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          {isAdmin ? (
            <Button
              size="sm"
              variant="outline"
              onClick={handleCurateDataset}
              disabled={isCuratingDataset || eligibleTrainingCount === 0}
              className="h-8 text-xs border-purple-500/40 text-purple-300 hover:bg-purple-950/40"
            >
              {isCuratingDataset ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <Database className="mr-1.5 h-3.5 w-3.5" />}
              Curate Training Batch
            </Button>
          ) : (
            <div className="flex items-center gap-1.5 text-[11px] text-slate-400 bg-slate-950/60 px-2.5 py-1 rounded border border-slate-800" title="Dataset curation requires Administrator privileges">
              <Database className="h-3.5 w-3.5 text-purple-400/60" />
              <span>Curate Training Batch: <span className="text-amber-400 font-medium">Admin Only</span></span>
            </div>
          )}
        </div>
      </div>

      {/* Disputed Cases Table */}
      <div className="rounded border border-slate-800 bg-slate-900/60 overflow-hidden">
        <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between bg-slate-950/40">
          <span className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
            Feedback Audit Ledger ({queue.length} items)
          </span>
          <span className="text-[11px] text-slate-400">Strictly prevents automated ground-truth pollution</span>
        </div>

        {isLoading ? (
          <div className="p-8 text-center text-xs text-slate-400 flex items-center justify-center gap-2">
            <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
            Loading feedback records...
          </div>
        ) : queue.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-400">
            No feedback entries match filter '{filter}'.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 text-left text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-3.5 py-2.5">Analysis ID</th>
                  <th className="px-3.5 py-2.5">Original Pred.</th>
                  <th className="px-3.5 py-2.5">User Claim</th>
                  <th className="px-3.5 py-2.5">Reason / Comment</th>
                  <th className="px-3.5 py-2.5">Status</th>
                  <th className="px-3.5 py-2.5">Verified Label</th>
                  <th className="px-3.5 py-2.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {queue.map((item) => {
                  const status = item.status || item.verification_status || "PENDING";
                  return (
                    <tr key={item.id} className="hover:bg-slate-800/40 transition-colors">
                      <td className="px-3.5 py-2.5 font-mono text-slate-200">{item.analysis_id?.slice(0, 14)}...</td>
                      <td className="px-3.5 py-2.5">
                        <span className={cn(
                          "rounded px-1.5 py-0.5 text-[10px] font-bold uppercase",
                          item.original_prediction === "REAL" ? "bg-emerald-950 text-emerald-300 border border-emerald-800" : "bg-rose-950 text-rose-300 border border-rose-800"
                        )}>
                          {item.original_prediction} ({item.confidence ?? 0}%)
                        </span>
                      </td>
                      <td className="px-3.5 py-2.5 font-semibold text-slate-300">
                        {item.user_correction ? (
                          <span className={item.user_correction === "REAL" ? "text-emerald-400" : "text-rose-400"}>
                            {item.user_correction}
                          </span>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="px-3.5 py-2.5 text-slate-300 max-w-[220px] truncate" title={item.user_comment || item.reason || ""}>
                        {item.user_comment || item.reason || "—"}
                      </td>
                      <td className="px-3.5 py-2.5">
                        <span className={cn(
                          "rounded-full px-2 py-0.5 text-[10px] font-mono font-bold uppercase",
                          status === "VERIFIED" ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" :
                          status === "REJECTED" ? "bg-rose-500/20 text-rose-300 border border-rose-500/30" :
                          status === "USED_FOR_TRAINING" ? "bg-purple-500/20 text-purple-300 border border-purple-500/30" :
                          "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                        )}>
                          {status}
                        </span>
                      </td>
                      <td className="px-3.5 py-2.5 font-mono font-bold">
                        {item.verified_label ? (
                          <span className={item.verified_label === "REAL" ? "text-emerald-400" : item.verified_label === "FAKE" ? "text-rose-400" : "text-slate-400"}>
                            {item.verified_label}
                          </span>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="px-3.5 py-2.5 text-right">
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => {
                            setSelectedItem(item);
                            setDecisionLabel(item.user_correction === "REAL" ? "REAL" : "FAKE");
                            setDecisionStatus("VERIFIED");
                            setVerifierNotes(item.verifier_notes || "");
                          }}
                          className="h-7 text-xs text-sky-400 hover:text-sky-300 hover:bg-slate-800"
                        >
                          Review Case
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Review Modal / Drawer */}
      {selectedItem && (
        <div className="rounded-md border border-sky-500/50 bg-slate-900/95 p-5 space-y-4 shadow-xl">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div>
              <h4 className="text-xs font-semibold text-slate-100 uppercase tracking-wider">
                Forensic Case Determination — {selectedItem.analysis_id}
              </h4>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Inspect media, original model predictions, user discrepancy claim, and record official determination.
              </p>
            </div>
            <Button size="sm" variant="ghost" onClick={() => setSelectedItem(null)} className="h-7 text-slate-400 hover:text-slate-200">
              Close
            </Button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            {/* Left: Disputed Case Details */}
            <div className="rounded border border-slate-800 bg-slate-950/60 p-3.5 space-y-2.5">
              <span className="text-[10px] font-semibold text-slate-400 uppercase tracking-wider">Original Analysis Finding</span>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">System Prediction:</span>
                <span className="font-bold text-slate-100">{selectedItem.original_prediction} ({selectedItem.confidence}%)</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">User Discrepancy Category:</span>
                <span className="text-amber-300 font-mono">{selectedItem.issue_category || "UNSPECIFIED"}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">User Claimed Correction:</span>
                <span className="font-bold text-sky-400">{selectedItem.user_correction || "Not specified"}</span>
              </div>
              {selectedItem.media_reference && (
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Media Reference:</span>
                  <span className="text-slate-300 font-mono text-[11px] max-w-[200px] truncate">{selectedItem.media_reference}</span>
                </div>
              )}
              <div className="pt-2 border-t border-slate-800">
                <span className="text-slate-400 block text-[11px]">User Observation:</span>
                <p className="mt-1 text-slate-200 italic bg-slate-900/60 p-2 rounded border border-slate-800/80">
                  {selectedItem.user_comment || selectedItem.reason || "No comment provided."}
                </p>
              </div>
            </div>

            {/* Right: Reviewer Determination Action Form */}
            <div className="rounded border border-slate-800 bg-slate-950/60 p-3.5 space-y-3.5">
              <span className="text-[10px] font-semibold text-slate-400 uppercase tracking-wider">Official Determination</span>
              
              <div className="space-y-1.5">
                <label className="text-[11px] text-slate-300 font-medium">Verification Status</label>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => setDecisionStatus("VERIFIED")}
                    className={cn(
                      "flex-1 rounded border px-3 py-1.5 text-xs font-semibold transition-colors",
                      decisionStatus === "VERIFIED" ? "border-emerald-500 bg-emerald-950/50 text-emerald-300" : "border-slate-800 bg-slate-900 text-slate-400"
                    )}
                  >
                    Confirm & Verify
                  </button>
                  <button
                    type="button"
                    onClick={() => setDecisionStatus("REJECTED")}
                    className={cn(
                      "flex-1 rounded border px-3 py-1.5 text-xs font-semibold transition-colors",
                      decisionStatus === "REJECTED" ? "border-rose-500 bg-rose-950/50 text-rose-300" : "border-slate-800 bg-slate-900 text-slate-400"
                    )}
                  >
                    Dismiss / Reject Dispute
                  </button>
                </div>
              </div>

              {decisionStatus === "VERIFIED" && (
                <div className="space-y-1.5">
                  <label className="text-[11px] text-slate-300 font-medium">Assign True Ground-Truth Label</label>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setDecisionLabel("REAL")}
                      className={cn(
                        "flex-1 rounded border px-3 py-1.5 text-xs font-semibold transition-colors",
                        decisionLabel === "REAL" ? "border-emerald-500 bg-emerald-950 text-emerald-300" : "border-slate-800 bg-slate-900 text-slate-400"
                      )}
                    >
                      REAL (Authentic)
                    </button>
                    <button
                      type="button"
                      onClick={() => setDecisionLabel("FAKE")}
                      className={cn(
                        "flex-1 rounded border px-3 py-1.5 text-xs font-semibold transition-colors",
                        decisionLabel === "FAKE" ? "border-rose-500 bg-rose-950 text-rose-300" : "border-slate-800 bg-slate-900 text-slate-400"
                      )}
                    >
                      FAKE (Deepfake)
                    </button>
                  </div>
                </div>
              )}

              <div className="space-y-1.5">
                <label className="text-[11px] text-slate-300 font-medium">Reviewer Justification & Notes</label>
                <textarea
                  rows={2}
                  value={verifierNotes}
                  onChange={(e) => setVerifierNotes(e.target.value)}
                  placeholder="Document biological artifacts, source audit, or reasons for determination..."
                  className="w-full rounded border border-slate-700 bg-slate-900 p-2 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                />
              </div>

              <div className="flex justify-end gap-2 pt-2 border-t border-slate-800">
                <Button size="sm" variant="ghost" onClick={() => setSelectedItem(null)}>
                  Cancel
                </Button>
                <Button
                  size="sm"
                  onClick={handleReviewSubmit}
                  disabled={isSubmittingReview}
                  className="bg-sky-600 hover:bg-sky-500 text-white font-medium"
                >
                  {isSubmittingReview ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <FileCheck2 className="mr-1.5 h-3.5 w-3.5" />}
                  Submit Determination
                </Button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Model Governance & Controlled Deployment Panel */}
      <div className="rounded border border-slate-800 bg-slate-900/60 p-4 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-sky-400" />
            <h4 className="text-xs font-semibold text-slate-100 uppercase tracking-wider">
              Controlled Retraining, Independent Evaluation & Deployment Gate
            </h4>
          </div>
          {registry && (
            <Badge variant="outline" className="border-sky-500/40 bg-sky-950/40 text-sky-300 text-[10px] font-mono">
              Active Production: {registry.production_version}
            </Badge>
          )}
        </div>

        {/* Action Controls */}
        {!isAdmin && (
          <div className="rounded border border-amber-500/30 bg-amber-950/20 px-3.5 py-2.5 flex items-center gap-2 text-xs text-amber-300">
            <ShieldCheck className="h-4 w-4 shrink-0 text-amber-400" />
            <span>
              <strong>Analyst Inspection Mode:</strong> Model governance registry is accessible for review. Model retraining, evaluation gating, and production promotion/rollback actions require Administrator privileges.
            </span>
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="rounded border border-slate-800 bg-slate-950/60 p-3 space-y-2">
            <span className="text-[11px] font-semibold text-slate-300 block">1. Retrain Candidate Model</span>
            <p className="text-[11px] text-slate-400">
              Fine-tune on verified samples. Candidate checkpoint is stored isolated; production stays untouched.
            </p>
            <Button
              size="sm"
              variant="outline"
              onClick={handleTriggerRetraining}
              disabled={isRetraining || !isAdmin}
              title={!isAdmin ? "Requires Administrator privileges" : undefined}
              className={cn(
                "w-full text-xs border-slate-700 hover:bg-slate-800 text-slate-200",
                !isAdmin && "opacity-60 cursor-not-allowed"
              )}
            >
              {isRetraining ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <Cpu className="mr-1.5 h-3.5 w-3.5" />}
              {isAdmin ? `Retrain Candidate (${candidateVersion})` : "Retrain Candidate (Admin Only)"}
            </Button>
          </div>

          <div className="rounded border border-slate-800 bg-slate-950/60 p-3 space-y-2">
            <span className="text-[11px] font-semibold text-slate-300 block">2. Evaluate Against Benchmark</span>
            <p className="text-[11px] text-slate-400">
              Enforce independent test benchmarks. Requires FPR &le; 5%, FNR &le; 6%, and zero regression.
            </p>
            <Button
              size="sm"
              variant="outline"
              onClick={handleEvaluateCandidate}
              disabled={isEvaluating || !isAdmin}
              title={!isAdmin ? "Requires Administrator privileges" : undefined}
              className={cn(
                "w-full text-xs border-slate-700 hover:bg-slate-800 text-slate-200",
                !isAdmin && "opacity-60 cursor-not-allowed"
              )}
            >
              {isEvaluating ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <Layers className="mr-1.5 h-3.5 w-3.5" />}
              {isAdmin ? "Evaluate Candidate Gate" : "Evaluate Gate (Admin Only)"}
            </Button>
          </div>

          <div className="rounded border border-slate-800 bg-slate-950/60 p-3 space-y-2">
            <span className="text-[11px] font-semibold text-slate-300 block">3. Promote / Rollback</span>
            <p className="text-[11px] text-slate-400">
              Only authorized admin can promote candidate. Immediate rollback capability is preserved.
            </p>
            <div className="flex gap-2">
              <Button
                size="sm"
                onClick={handlePromoteCandidate}
                disabled={isPromoting || !isAdmin}
                title={!isAdmin ? "Requires Administrator privileges" : undefined}
                className={cn(
                  "flex-1 text-xs bg-emerald-600 hover:bg-emerald-500 text-white",
                  !isAdmin && "opacity-60 cursor-not-allowed"
                )}
              >
                {isPromoting ? <Loader2 className="h-3 w-3 animate-spin" /> : isAdmin ? "Promote" : "Promote (Admin)"}
              </Button>
              <Button
                size="sm"
                variant="outline"
                onClick={handleRollback}
                disabled={isRollingBack || !isAdmin}
                title={!isAdmin ? "Requires Administrator privileges" : undefined}
                className={cn(
                  "text-xs border-amber-600/40 text-amber-300 hover:bg-amber-950/40",
                  !isAdmin && "opacity-60 cursor-not-allowed"
                )}
              >
                {isRollingBack ? <Loader2 className="h-3 w-3 animate-spin" /> : <RotateCcw className="h-3 w-3" />}
              </Button>
            </div>
          </div>
        </div>

        {/* Evaluation Gating Report if available */}
        {evaluationReport && (
          <div className="rounded border border-slate-800 bg-slate-950/80 p-3 space-y-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-200">
                Evaluation Report for {evaluationReport.candidate_version}:
              </span>
              <span className={cn(
                "rounded px-2 py-0.5 text-[10px] font-mono font-bold uppercase",
                evaluationReport.gate_passed ? "bg-emerald-950 text-emerald-300 border border-emerald-800" : "bg-rose-950 text-rose-300 border border-rose-800"
              )}>
                {evaluationReport.evaluation_status}
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono text-slate-300">
              <div>Accuracy: {(evaluationReport.metrics.accuracy * 100).toFixed(1)}%</div>
              <div>Macro-F1: {evaluationReport.metrics.f1_score}</div>
              <div>FPR: {(evaluationReport.metrics.false_positive_rate * 100).toFixed(1)}%</div>
              <div>FNR: {(evaluationReport.metrics.false_negative_rate * 100).toFixed(1)}%</div>
            </div>
            <div className="text-[11px] text-slate-400">
              {evaluationReport.gate_reasons?.join(" ")}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

