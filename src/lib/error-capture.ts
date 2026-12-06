// Captures the original Error out-of-band so server.ts can recover the stack
// when h3 has already swallowed the throw into a generic 500 Response.

let lastCapturedError: { error: unknown; at: number } | undefined;
const TTL_MS = 5_000;

function record(error: unknown) {
  lastCapturedError = { error, at: Date.now() };
}

let isInitialized = false;

export function initErrorCapture(): void {
  if (isInitialized) return;
  isInitialized = true;
  try {
    if (typeof globalThis.addEventListener === "function") {
      globalThis.addEventListener("error", (event) => record((event as ErrorEvent).error ?? event));
      globalThis.addEventListener("unhandledrejection", (event) =>
        record((event as PromiseRejectionEvent).reason),
      );
    }
  } catch {
    // Gracefully ignore if addEventListener is restricted or fails in SSR
  }
}

// Safely schedule initialization without blocking module load
if (typeof queueMicrotask === "function") {
  queueMicrotask(() => initErrorCapture());
} else {
  setTimeout(() => initErrorCapture(), 0);
}

export function consumeLastCapturedError(): unknown {
  if (!lastCapturedError) return undefined;
  if (Date.now() - lastCapturedError.at > TTL_MS) {
    lastCapturedError = undefined;
    return undefined;
  }
  const { error } = lastCapturedError;
  lastCapturedError = undefined;
  return error;
}
