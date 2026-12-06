import { createFileRoute, Link, useNavigate, redirect } from "@tanstack/react-router";
import { useEffect, useState, useCallback } from "react";
import { AdminFeedbackReviewHub } from "@/components/AdminFeedbackReviewHub";
import {
  Activity,
  ShieldCheck,
  AlertTriangle,
  Gauge,
  Plus,
  ArrowUpRight,
  ImageIcon,
  Video,
  RotateCcw,
} from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { useAnalysisState, analysisStore, AnalysisVerdict, formatBackendAnalysis, getCanonicalVerdict, getVerdictTheme, getAnalysisStatus } from "@/lib/analysis-store";
import { cn } from "@/lib/utils";
import { useAuthState, authStore } from "@/lib/auth-store";

export const Route = createFileRoute("/dashboard")({
  validateSearch: (search: Record<string, unknown>) => {
    return {
      tab: (typeof search.tab === "string" ? search.tab : undefined) as "overview" | "feedback_review" | undefined,
    };
  },
  beforeLoad: async () => {
    const isAuthed = await authStore.ensureInitialized();
    if (!isAuthed || !authStore.get().user) {
      throw redirect({ to: "/login" });
    }
  },
  head: () => ({
    meta: [
      { title: "SatyaDrishti | Dashboard" },
      { name: "description", content: "Overview of your recent deepfake analyses." },
    ],
  }),
  component: DashboardPage,
});

function DashboardPage() {
  const navigate = useNavigate();
  const search = Route.useSearch();
  const { history } = useAnalysisState();
  const { user, isInitialized } = useAuthState();

  const [isLoadingHistory, setIsLoadingHistory] = useState<boolean>(true);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const canAccessGovernance = Boolean(user?.isAnalyst || user?.isAdmin);
  const activeTab: "overview" | "feedback_review" =
    canAccessGovernance && search.tab === "feedback_review" ? "feedback_review" : "overview";

  useEffect(() => {
    if (isInitialized && !canAccessGovernance && search.tab === "feedback_review") {
      navigate({ to: "/dashboard", search: { tab: "overview" }, replace: true });
    }
  }, [isInitialized, canAccessGovernance, search.tab, navigate]);

  useEffect(() => {
    if (isInitialized && !user) {
      navigate({ to: "/login" });
    }
  }, [user, isInitialized, navigate]);

  const fetchHistory = useCallback(async () => {
    if (!user) return;
    setIsLoadingHistory(true);
    setHistoryError(null);
    try {
      const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";
      const token = authStore.getToken();
      const headers: Record<string, string> = {};
      if (token) {
        headers["Authorization"] = `Bearer ${token}`;
      }
      const res = await fetch(`${API_URL}/api/history?user_id=${encodeURIComponent(String(user.id))}`, { headers });
      if (res.status === 401) {
        console.warn("Session expired or invalid on backend; signing out.");
        await authStore.signOut();
        navigate({ to: "/login" });
        return;
      }
      if (res.status === 403) {
        setHistoryError("Access denied: You do not have permission to view this history ledger.");
        return;
      }
      if (!res.ok) {
        const errJson = await res.json().catch(() => null);
        const errMsg = errJson?.error || `Server responded with status ${res.status}: ${res.statusText}`;
        setHistoryError(`Failed to load analysis history: ${errMsg}`);
        return;
      }
      const data = await res.json();
      if (data.status === "success" && Array.isArray(data.history)) {
        const formatted = data.history.map((item: any) => formatBackendAnalysis(item, API_URL));
        analysisStore.setHistory(formatted, user.id);
        setHistoryError(null);
      } else {
        const errMsg = data?.error || "Received unexpected response structure from analysis history service.";
        setHistoryError(errMsg);
      }
    } catch (err: any) {
      console.error("Failed to fetch analysis history:", err);
      setHistoryError(err?.message || "Network or connection error while reaching the analysis history service.");
    } finally {
      setIsLoadingHistory(false);
    }
  }, [user, navigate]);

  useEffect(() => {
    if (!isInitialized) return;
    if (!user) {
      analysisStore.clear();
      setIsLoadingHistory(false);
      return;
    }

    analysisStore.setUser(user.id);
    fetchHistory();
  }, [user, isInitialized, fetchHistory]);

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

  const firstName = user?.name ? user.name.split(" ")[0] : "Researcher";

  const total = history.length;
  const real = history.filter((h) => getCanonicalVerdict(h).canonicalVerdict === "REAL").length;
  const fake = history.filter((h) => getCanonicalVerdict(h).canonicalVerdict === "FAKE").length;
  const reviewRecommended = history.filter((h) => {
    const cv = getCanonicalVerdict(h);
    return cv.isBinaryFallback || cv.canonicalVerdict === "NOT_SUITABLE" || cv.canonicalVerdict === "ILLUSTRATION";
  }).length;
  const certifiedAnalyses = history.filter((h) => typeof h.confidence === "number" && h.confidence !== null);
  const accuracy =
    certifiedAnalyses.length === 0
      ? "—"
      : `${Math.round(
          certifiedAnalyses.reduce((s, h) => s + (h.confidence as number), 0) / certifiedAnalyses.length,
        )}%`;

  const cards = [
    {
      label: "Total analyses",
      value: isLoadingHistory ? "..." : historyError ? "—" : total,
      icon: Activity,
      tone: "text-foreground",
    },
    {
      label: "Real media",
      value: isLoadingHistory ? "..." : historyError ? "—" : real,
      icon: ShieldCheck,
      tone: "text-emerald-400",
    },
    {
      label: "Deepfakes detected",
      value: isLoadingHistory ? "..." : historyError ? "—" : fake,
      icon: AlertTriangle,
      tone: "text-rose-400",
    },
    {
      label: "Avg. confidence",
      value: isLoadingHistory ? "..." : historyError ? "—" : accuracy,
      icon: Gauge,
      tone: "text-primary",
    },
  ];

  return (
    <AppShell
      title="Dashboard"
      description="Overview of media authenticity operations and analysis history."
      actions={
        <Button asChild size="sm" className="bg-sky-600 text-white hover:bg-sky-500 font-medium">
          <Link to="/analysis">
            <Plus className="mr-1.5 h-3.5 w-3.5" /> Execute New Analysis
          </Link>
        </Button>
      }
    >
      {/* Workspace Header Panel */}
      <section className="mb-6 rounded-md border border-border/80 bg-slate-900/80 p-5">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-sky-400">
              Operational Workspace
            </div>
            <h2 className="mt-1 text-base font-semibold tracking-tight text-slate-100 sm:text-lg">
              {user ? `Auditor Workspace — ${firstName}` : "Media Authenticity Forensics"}
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Submit digital images or video streams for multi-agent forensic verification.
            </p>
          </div>
          <div className="shrink-0">
            <Button asChild variant="outline" size="sm" className="h-8 text-xs border-slate-700 text-slate-300 hover:bg-slate-800 hover:text-slate-100">
              <Link to="/analysis">
                Launch Pipeline <ArrowUpRight className="ml-1 h-3.5 w-3.5 text-slate-400" />
              </Link>
            </Button>
          </div>
        </div>
      </section>

      {/* Navigation Mode Switcher - only exposed to authorized analysts and administrators */}
      {canAccessGovernance && (
        <div className="mb-6 flex border-b border-border/80">
          <button
            onClick={() => navigate({ to: "/dashboard", search: { tab: "overview" } })}
            className={cn(
              "flex items-center gap-2 border-b-2 px-4 py-2.5 text-xs font-semibold uppercase tracking-wider transition-colors",
              activeTab === "overview"
                ? "border-sky-500 text-sky-400 bg-slate-900/40"
                : "border-transparent text-slate-400 hover:text-slate-200"
            )}
          >
            <Activity className="h-3.5 w-3.5" />
            Forensic Operations & Media Ledger
          </button>
          <button
            onClick={() => navigate({ to: "/dashboard", search: { tab: "feedback_review" } })}
            className={cn(
              "flex items-center gap-2 border-b-2 px-4 py-2.5 text-xs font-semibold uppercase tracking-wider transition-colors",
              activeTab === "feedback_review"
                ? "border-sky-500 text-sky-400 bg-slate-900/40"
                : "border-transparent text-slate-400 hover:text-slate-200"
            )}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            Feedback Review & Model Governance
            <Badge variant="outline" className="ml-1 text-[9px] uppercase border-sky-500/40 text-sky-300">
              {user.isAdmin ? "Admin" : "Analyst"}
            </Badge>
          </button>
        </div>
      )}

      {activeTab === "overview" || !canAccessGovernance ? (
        <>
      {/* Metric Modules Row */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {cards.map((c) => {
          const Icon = c.icon;
          return (
            <div
              key={c.label}
              className="rounded-md border border-border/80 bg-slate-900/60 p-4 transition-colors hover:border-slate-700"
            >
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className="font-medium uppercase tracking-wider text-[10px]">
                  {c.label}
                </span>
                <Icon className={cn("h-4 w-4", c.tone)} />
              </div>
              <div className="mt-2 text-2xl font-bold tracking-tight text-slate-100 font-mono">
                {c.value}
              </div>
            </div>
          );
        })}
      </section>

      {/* Recent Analyses Data Table */}
      <section className="mt-6 rounded-md border border-border/80 bg-slate-900/60">
        <div className="flex items-center justify-between border-b border-border/80 px-4 py-3">
          <div>
            <h3 className="text-xs font-semibold text-slate-200 uppercase tracking-wider">Recent Analyses</h3>
            <p className="text-[11px] text-slate-400">
              Audit log of completed media verification tasks.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="ghost"
              className="h-7 px-2 text-xs text-slate-400 hover:text-slate-200"
              onClick={fetchHistory}
              disabled={isLoadingHistory}
              title="Refresh ledger"
            >
              <RotateCcw className={cn("h-3.5 w-3.5", isLoadingHistory && "animate-spin text-sky-400")} />
            </Button>
            <Button asChild size="sm" variant="ghost" className="h-7 text-xs text-slate-400 hover:text-slate-200">
              <Link to="/analysis">New Analysis</Link>
            </Button>
          </div>
        </div>

        {isLoadingHistory ? (
          <div className="px-4 py-12 text-center">
            <div className="mx-auto grid h-10 w-10 place-items-center rounded border border-border/80 bg-slate-800/60 text-sky-400">
              <Activity className="h-4 w-4 animate-pulse" />
            </div>
            <p className="mt-3 text-xs font-medium text-slate-300">Retrieving media ledger audit trail...</p>
            <p className="mt-1 text-[11px] text-slate-400">Connecting to secure verification backend.</p>
          </div>
        ) : historyError ? (
          <div className="px-4 py-8 text-center">
            <div className="mx-auto grid h-10 w-10 place-items-center rounded border border-rose-500/30 bg-rose-950/20 text-rose-400">
              <AlertTriangle className="h-4 w-4" />
            </div>
            <p className="mt-3 text-xs font-semibold text-rose-300">History Retrieval Failed</p>
            <p className="mt-1 text-[11px] text-slate-400 max-w-md mx-auto">{historyError}</p>
            <Button
              size="sm"
              variant="outline"
              className="mt-3 h-8 text-xs border-slate-700 text-slate-200 hover:bg-slate-800"
              onClick={fetchHistory}
            >
              <RotateCcw className="mr-1.5 h-3.5 w-3.5" /> Retry Ledger Sync
            </Button>
          </div>
        ) : history.length === 0 ? (
          <div className="px-4 py-12 text-center">
            <div className="mx-auto grid h-10 w-10 place-items-center rounded border border-border/80 bg-slate-800/60 text-slate-400">
              <Activity className="h-4 w-4" />
            </div>
            <p className="mt-3 text-xs font-medium text-slate-300">No media analyses logged</p>
            <p className="mt-1 text-[11px] text-slate-400">
              Execute your first media analysis to populate the audit record.
            </p>
            <Button asChild size="sm" className="mt-3 h-8 text-xs bg-sky-600 hover:bg-sky-500 text-white">
              <Link to="/analysis">Execute Analysis</Link>
            </Button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="border-b border-border/80 bg-slate-950/40 text-left text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">File Name</th>
                  <th className="px-4 py-2.5">Media Type</th>
                  <th className="px-4 py-2.5">Verdict</th>
                  <th className="px-4 py-2.5">Confidence</th>
                  <th className="px-4 py-2.5">Timestamp</th>
                  <th className="px-4 py-2.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {history.map((h) => {
                  const { canonicalVerdict, provisionalSuggestion, isBinaryFallback } = getCanonicalVerdict(h);
                  const theme = getVerdictTheme(canonicalVerdict, isBinaryFallback);
                  const status = getAnalysisStatus(h);

                  return (
                    <tr
                      key={h.id}
                      className="hover:bg-slate-800/40 transition-colors"
                    >
                      <td className="max-w-[240px] truncate px-4 py-2.5 font-medium text-slate-200 font-mono">
                        {h.fileName}
                      </td>
                      <td className="px-4 py-2.5 text-slate-400">
                        <span className="inline-flex items-center gap-1.5 uppercase text-[10px] tracking-wide">
                          {h.fileType === "image" ? (
                            <ImageIcon className="h-3 w-3 text-slate-400" />
                          ) : (
                            <Video className="h-3 w-3 text-slate-400" />
                          )}
                          {h.fileType}
                        </span>
                      </td>
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span
                            className={cn(
                              "inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-semibold border",
                              theme.badgeClass
                            )}
                          >
                            <span className={cn("h-1.5 w-1.5 rounded-full", theme.dotClass)} />
                            {theme.label}
                          </span>
                          {status === "REVIEW RECOMMENDED" && (
                            <span className="inline-flex items-center rounded bg-amber-500/10 border border-amber-500/20 px-1.5 py-0.5 text-[9px] font-medium text-amber-300" title="Review Recommended">
                              Review Recommended
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-4 py-2.5 text-slate-300 font-mono">
                        {status === "UNSUPPORTED FILE" ? (
                          <span className="text-slate-500 text-[11px]">— (Unsupported)</span>
                        ) : status === "ANALYSIS FAILED" ? (
                          <span className="text-rose-400 text-[11px]">Failed</span>
                        ) : typeof h.confidence === "number" && h.confidence !== null ? (
                          `${h.confidence}%`
                        ) : status === "REVIEW RECOMMENDED" ? (
                          <span className="text-amber-400 text-[11px]">Review</span>
                        ) : (
                          <span className="text-slate-400 text-[11px]">—</span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 text-slate-400">
                        {formatRelative(h.createdAt)}
                      </td>
                    <td className="px-4 py-2.5 text-right">
                      <Button
                        asChild
                        size="sm"
                        variant="ghost"
                        className="h-7 px-2 text-xs text-sky-400 hover:text-sky-300 hover:bg-slate-800"
                        onClick={() => {
                          analysisStore.selectReport(h);
                        }}
                      >
                        <Link to="/result" search={{ id: h.id }}>
                          View Report
                        </Link>
                      </Button>
                    </td>
                  </tr>
                );
              })}
              </tbody>
            </table>
          </div>
        )}
      </section>
        </>
      ) : canAccessGovernance ? (
        <AdminFeedbackReviewHub userRole={user.role} isAdmin={user.isAdmin} />
      ) : null}
    </AppShell>
  );
}

function formatRelative(ts: number) {
  const diff = Date.now() - ts;
  const m = Math.floor(diff / 60_000);
  if (m < 1) return "just now";
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.floor(h / 24);
  return `${d}d ago`;
}