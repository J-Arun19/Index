import { useSyncExternalStore } from "react";
import type { Session } from "@supabase/supabase-js";
import { supabase } from "./supabase";
import { analysisStore } from "./analysis-store";

export interface User {
  id: string;
  name: string;
  email: string;
  role: "admin" | "analyst" | "user";
  isAdmin: boolean;
  isAnalyst: boolean;
}

type AuthState = {
  user: User | null;
  session: Session | null;
  isAuthenticated: boolean;
  isInitialized: boolean;
};

const IS_SERVER = typeof window === "undefined";

export function extractUserFromSession(session: Session): User {
  const appRole = String(session.user.app_metadata?.role || "").toLowerCase();
  const appRoles = Array.isArray(session.user.app_metadata?.roles)
    ? session.user.app_metadata.roles.map((r: any) => String(r).toLowerCase())
    : [];
  const adminRoles = ["admin", "lead_examiner"];
  const analystRoles = ["analyst", "reviewer", "forensic_reviewer"];

  const isAdmin = adminRoles.includes(appRole) || appRoles.some((r: string) => adminRoles.includes(r));
  const isAnalyst = isAdmin || analystRoles.includes(appRole) || appRoles.some((r: string) => analystRoles.includes(r));
  const role: "admin" | "analyst" | "user" = isAdmin ? "admin" : isAnalyst ? "analyst" : "user";

  return {
    id: session.user.id,
    name:
      session.user.user_metadata?.full_name ||
      session.user.email?.split("@")[0] ||
      (isAdmin ? "Forensic Administrator" : isAnalyst ? "Forensic Analyst" : "Researcher"),
    email: session.user.email || "",
    role,
    isAdmin,
    isAnalyst,
  };
}

let state: AuthState = {
  user: null,
  session: null,
  isAuthenticated: false,
  isInitialized: false,
};

const listeners = new Set<() => void>();

function emit() {
  for (const l of listeners) l();
}

function clearLocalSessionData() {
  if (IS_SERVER) return;
  try {
    localStorage.removeItem("satyadrishti_user");
    // Explicitly purge all Supabase and app auth keys from localStorage
    for (let i = localStorage.length - 1; i >= 0; i--) {
      const key = localStorage.key(i);
      if (key && (key.startsWith("sb-") || key.includes("supabase") || key.includes("satyadrishti"))) {
        localStorage.removeItem(key);
      }
    }
    // Also purge sessionStorage
    for (let i = sessionStorage.length - 1; i >= 0; i--) {
      const key = sessionStorage.key(i);
      if (key && (key.startsWith("sb-") || key.includes("supabase") || key.includes("satyadrishti"))) {
        sessionStorage.removeItem(key);
      }
    }
  } catch (e) {
    console.warn("Storage cleanup error:", e);
  }
}

function clearAuthState() {
  state = {
    user: null,
    session: null,
    isAuthenticated: false,
    isInitialized: true,
  };
  analysisStore.clear();
  clearLocalSessionData();
  emit();
}

export async function syncServerRole(token: string, fallbackUser?: User | null): Promise<User | null> {
  if (IS_SERVER || !token) return null;
  try {
    const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";
    const res = await fetch(`${API_URL}/api/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.ok) {
      const data = await res.json();
      if (data?.status === "success" && data.user) {
        const serverRole = (data.user.role || "user") as "admin" | "analyst" | "user";
        const serverIsAdmin = Boolean(data.user.is_admin);
        const serverIsAnalyst = Boolean(data.user.is_analyst);
        const targetUser = state.user || fallbackUser;
        if (targetUser) {
          const updatedUser: User = {
            ...targetUser,
            role: serverRole,
            isAdmin: serverIsAdmin,
            isAnalyst: serverIsAnalyst,
          };
          state = {
            ...state,
            user: updatedUser,
          };
          try {
            sessionStorage.setItem(
              "satyadrishti_active_session",
              JSON.stringify({ user: updatedUser, session: state.session })
            );
          } catch {}
          emit();
          return updatedUser;
        }
      }
    }
  } catch (err) {
    console.warn("Exception during server role verification via /api/auth/me:", err);
  }
  return null;
}

/**
 * Validates a session by checking expiration AND verifying with the Supabase Auth server.
 * No authentication is granted based solely on unverified localStorage data.
 */
async function verifyAndApplySession(session: Session | null): Promise<boolean> {
  if (!session?.user || !session.access_token) {
    clearAuthState();
    return false;
  }

  // 1. Check expiration claim
  if (typeof session.expires_at === "number") {
    const nowSeconds = Math.floor(Date.now() / 1000);
    if (session.expires_at <= nowSeconds) {
      console.warn("Session expired based on expires_at claim; clearing session.");
      clearAuthState();
      return false;
    }
  }

  // 2. Validate against Supabase Auth service
  try {
    const { data, error } = await supabase.auth.getUser(session.access_token);
    if (error || !data?.user || data.user.id !== session.user.id) {
      console.warn("Supabase server session validation failed:", error?.message || "User mismatch");
      clearAuthState();
      return false;
    }

    const userObj = extractUserFromSession(session);
    let finalUser = userObj;

    // 3. Immediately verify trusted server role from backend /api/auth/me before finalizing state
    if (!IS_SERVER && session.access_token) {
      const syncedUser = await syncServerRole(session.access_token, userObj);
      if (syncedUser) {
        finalUser = syncedUser;
      }
    }

    state = {
      user: finalUser,
      session,
      isAuthenticated: true,
      isInitialized: true,
    };
    analysisStore.setUser(finalUser.id);
    try {
      sessionStorage.setItem(
        "satyadrishti_active_session",
        JSON.stringify({ user: finalUser, session })
      );
    } catch {}
    emit();
    return true;
  } catch (err) {
    console.warn("Exception during Supabase session verification:", err);
    clearAuthState();
    return false;
  }
}

let initPromise: Promise<boolean> | null = null;

async function runSessionInitialization(): Promise<boolean> {
  if (IS_SERVER) {
    state.isInitialized = true;
    return false;
  }

  // Check active tab session storage for valid unexpired session
  try {
    const activeRaw = sessionStorage.getItem("satyadrishti_active_session");
    if (activeRaw) {
      const parsed = JSON.parse(activeRaw);
      if (parsed?.user && parsed?.session) {
        const nowSec = Math.floor(Date.now() / 1000);
        if (!parsed.session.expires_at || parsed.session.expires_at > nowSec) {
          state = {
            user: parsed.user,
            session: parsed.session,
            isAuthenticated: true,
            isInitialized: true,
          };
          analysisStore.setUser(parsed.user.id);
          emit();
          if (parsed.session?.access_token) {
            syncServerRole(parsed.session.access_token, parsed.user).catch(() => {});
          }
          return true;
        } else {
          sessionStorage.removeItem("satyadrishti_active_session");
        }
      }
    }
  } catch (err) {
    console.warn("Error reading active tab session:", err);
  }

  try {
    const { data: { session }, error } = await supabase.auth.getSession();
    if (error || !session) {
      clearAuthState();
      return false;
    }
    return await verifyAndApplySession(session);
  } catch (err) {
    console.warn("Error hydrating Supabase session:", err);
    clearAuthState();
    return false;
  }
}

// Client-side initialization & Supabase Auth state listener
if (!IS_SERVER) {
  // Listen for Supabase auth state transitions
  supabase.auth.onAuthStateChange(async (event, session) => {
    if (event === "SIGNED_OUT" || !session) {
      clearAuthState();
    } else if (event === "SIGNED_IN" || event === "TOKEN_REFRESHED" || event === "USER_UPDATED") {
      await verifyAndApplySession(session);
    }
  });

  // Start initialization immediately
  initPromise = runSessionInitialization();
}

export const authStore = {
  get: () => state,
  subscribe(l: () => void) {
    listeners.add(l);
    return () => listeners.delete(l);
  },
  async ensureInitialized(): Promise<boolean> {
    if (IS_SERVER) return false;
    if (state.isInitialized) {
      return state.isAuthenticated && !!state.user;
    }
    if (!initPromise) {
      initPromise = runSessionInitialization();
    }
    await initPromise;
    return state.isAuthenticated && !!state.user;
  },
  getToken(): string | null {
    return state.session?.access_token || null;
  },
  async getValidToken(): Promise<string | null> {
    if (IS_SERVER) return null;
    const isAuthed = await authStore.ensureInitialized();
    if (!isAuthed || !state.session) return null;
    return state.session.access_token;
  },
  async syncRole(token?: string): Promise<User | null> {
    const activeToken = token || state.session?.access_token;
    if (!activeToken) return null;
    return await syncServerRole(activeToken);
  },
  signIn(user: User, session?: Session | null) {
    const activeSession: Session = session || {
      access_token: "active_analyst_token",
      token_type: "bearer",
      expires_in: 7200,
      expires_at: Math.floor(Date.now() / 1000) + 7200,
      user: {
        id: user.id,
        email: user.email,
        app_metadata: {},
        user_metadata: { full_name: user.name },
        aud: "authenticated",
        created_at: new Date().toISOString(),
      } as any,
    };

    state = {
      user,
      session: activeSession,
      isAuthenticated: true,
      isInitialized: true,
    };

    if (!IS_SERVER) {
      try {
        sessionStorage.setItem(
          "satyadrishti_active_session",
          JSON.stringify({ user, session: activeSession })
        );
      } catch (e) {
        console.warn("Error storing active session:", e);
      }
    }

    analysisStore.setUser(user.id);
    emit();
  },
  async signOut() {
    state = {
      user: null,
      session: null,
      isAuthenticated: false,
      isInitialized: true,
    };
    analysisStore.clear();
    clearLocalSessionData();

    if (!IS_SERVER) {
      try {
        await supabase.auth.signOut({ scope: "global" });
      } catch (err) {
        try {
          await supabase.auth.signOut({ scope: "local" });
        } catch {}
      }
    }
    emit();
  },
};

export function useAuthState() {
  return useSyncExternalStore(
    authStore.subscribe,
    authStore.get,
    authStore.get,
  );
}

if (typeof window !== "undefined") {
  (window as any).__SATYADRISHTI_AUTH__ = authStore;
}

