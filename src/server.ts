// SatyaDrishti SSR Server Entry & Error Wrapper
// Self-contained to avoid ModuleRunner RPC transport deadlocks during dev server SSR evaluation.

let lastCapturedError: { error: unknown; at: number } | undefined;
const TTL_MS = 5_000;

function recordError(error: unknown) {
  lastCapturedError = { error, at: Date.now() };
}

let isErrorCaptureInitialized = false;

function initErrorCapture(): void {
  if (isErrorCaptureInitialized) return;
  isErrorCaptureInitialized = true;
  try {
    if (typeof globalThis.addEventListener === "function") {
      globalThis.addEventListener("error", (event) => recordError((event as ErrorEvent).error ?? event));
      globalThis.addEventListener("unhandledrejection", (event) =>
        recordError((event as PromiseRejectionEvent).reason),
      );
    }
  } catch {
    // Graceful fallback if EventTarget is restricted
  }
}

function consumeLastCapturedError(): unknown {
  if (!lastCapturedError) return undefined;
  if (Date.now() - lastCapturedError.at > TTL_MS) {
    lastCapturedError = undefined;
    return undefined;
  }
  const { error } = lastCapturedError;
  lastCapturedError = undefined;
  return error;
}

function renderErrorPage(): string {
  return `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta http-equiv="refresh" content="3" />
    <title>SatyaDrishti - Loading...</title>
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <style>
      body { font: 15px/1.5 system-ui, -apple-system, sans-serif; background: #0a0f1d; color: #f1f5f9; display: grid; place-items: center; min-height: 100vh; margin: 0; padding: 1.5rem; }
      .card { max-width: 28rem; width: 100%; text-align: center; padding: 2rem; background: #1e293b; border-radius: 0.75rem; border: 1px solid #334155; box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5); }
      h1 { font-size: 1.25rem; margin: 0 0 0.5rem; color: #38bdf8; }
      p { color: #94a3b8; margin: 0 0 1.5rem; }
      .spinner { width: 32px; height: 32px; border: 3px solid #334155; border-top-color: #38bdf8; border-radius: 50%; animation: spin 1s linear infinite; margin: 0 auto 1.5rem; }
      @keyframes spin { to { transform: rotate(360deg); } }
      .actions { display: flex; gap: 0.5rem; justify-content: center; flex-wrap: wrap; }
      a, button { padding: 0.5rem 1rem; border-radius: 0.375rem; font: inherit; cursor: pointer; text-decoration: none; border: 1px solid transparent; }
      .primary { background: #38bdf8; color: #0f172a; font-weight: 600; }
      .secondary { background: #334155; color: #f1f5f9; border-color: #475569; }
    </style>
  </head>
  <body>
    <div class="card">
      <div class="spinner"></div>
      <h1>SatyaDrishti Initializing</h1>
      <p>The forensic detection engine is preparing. This page will refresh automatically in a few seconds...</p>
      <div class="actions">
        <button class="primary" onclick="location.reload()">Refresh Now</button>
        <a class="secondary" href="/">Home</a>
      </div>
    </div>
  </body>
</html>`;
}

type ServerEntry = {
  fetch: (request: Request, env: unknown, ctx: unknown) => Promise<Response> | Response;
};

let serverEntryPromise: Promise<ServerEntry> | undefined;

async function getServerEntry(): Promise<ServerEntry> {
  if (!serverEntryPromise) {
    serverEntryPromise = import("@tanstack/react-start/server-entry")
      .then((m) => (m.default ?? m) as ServerEntry)
      .catch((err) => {
        // Reset cached promise so transient errors don't poison subsequent requests
        serverEntryPromise = undefined;
        throw err;
      });
  }
  return serverEntryPromise;
}

// Eager background warmup upon module load
void getServerEntry().catch(() => {});

// h3 swallows in-handler throws into a normal 500 Response with body
// {"unhandled":true,"message":"HTTPError"} — try/catch alone never fires for those.
async function normalizeCatastrophicSsrResponse(response: Response): Promise<Response> {
  if (response.status < 500) return response;
  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes("application/json")) return response;

  const body = await response.clone().text();
  if (!isH3SwallowedErrorBody(body)) return response;

  console.error(consumeLastCapturedError() ?? new Error(`h3 swallowed SSR error: ${body}`));
  return new Response(renderErrorPage(), {
    status: 500,
    headers: { "content-type": "text/html; charset=utf-8" },
  });
}

function isH3SwallowedErrorBody(body: string): boolean {
  try {
    const payload = JSON.parse(body) as { unhandled?: unknown; message?: unknown };
    return payload.unhandled === true && payload.message === "HTTPError";
  } catch {
    return false;
  }
}

export default {
  async fetch(request: Request, env: unknown, ctx: unknown) {
    initErrorCapture();
    try {
      const handler = await getServerEntry();
      const response = await handler.fetch(request, env, ctx);
      return await normalizeCatastrophicSsrResponse(response);
    } catch (error) {
      console.error("[SatyaDrishti SSR Error]", error);
      return new Response(renderErrorPage(), {
        status: 500,
        headers: { "content-type": "text/html; charset=utf-8" },
      });
    }
  },
};
