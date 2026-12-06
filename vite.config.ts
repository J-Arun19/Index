// @lovable.dev/vite-tanstack-config already includes the following — do NOT add them manually
// or the app will break with duplicate plugins:
//   - TanStack devtools (dev-only, first), tanstackStart, viteReact, tailwindcss, tsConfigPaths,
//     nitro (build-only using cloudflare as a default target), VITE_* env injection, @ path alias,
//     React/TanStack dedupe, error logger plugins, and sandbox detection (port/host/strictPort).
// You can pass additional config via defineConfig({ vite: { ... }, etc... }) if needed.
import { defineConfig } from "@lovable.dev/vite-tanstack-config";
import type { Plugin } from "vite";

/**
 * SatyaDrishti SSR Hardening Plugin
 * Permanently eliminates Vite 6 ModuleRunner SSR transport timeouts:
 * 1. Disables the artificial 60,000ms transport timeout on the SSR runner.
 * 2. Eagerly pre-warms the TanStack Start server entry in the background on boot.
 */
function satyaSsrHardeningPlugin(): Plugin {
  return {
    name: "satya-ssr-hardening",
    configureServer(server) {
      const disableTransportTimeout = () => {
        const ssrEnv = server.environments?.ssr;
        if (ssrEnv?.runner) {
          if (ssrEnv.runner.options?.transport) {
            ssrEnv.runner.options.transport.timeout = 0;
          }
          if (ssrEnv.runner.transport) {
            ssrEnv.runner.transport.timeout = 0;
          }
        }
      };

      // Disable immediately
      disableTransportTimeout();

      // When the server begins listening, ensure timeout is disabled and trigger background warmup
      server.httpServer?.once("listening", () => {
        disableTransportTimeout();
        server.environments?.ssr?.runner
          ?.import("virtual:tanstack-start-server-entry")
          .then(() => {
            server.config.logger.info("[SatyaDrishti] SSR engine pre-warmed successfully.");
          })
          .catch((err: any) => {
            server.config.logger.warn(`[SatyaDrishti] SSR warmup: ${err?.message || err}`);
          });
      });
    },
  };
}

export default defineConfig({
  tanstackStart: {
    // Redirect TanStack Start's bundled server entry to src/server.ts (our SSR error wrapper).
    // nitro/vite builds from this
    server: { entry: "server" },
  },
  vite: {
    plugins: [satyaSsrHardeningPlugin()],
    server: {
      host: "127.0.0.1",
      port: 8080,
      watch: {
        ignored: [
          "**/backend/**",
          "**/.venv/**",
          "**/dist/**",
          "**/.git/**",
          "**/scratch/**",
          "**/*.py",
          "**/*.pyc",
          "**/__pycache__/**",
          "**/tests/**",
        ],
      },
      warmup: {
        ssr: ["./src/server.ts", "./src/router.tsx", "./src/start.ts"],
      },
    },
    optimizeDeps: {
      include: ["@supabase/supabase-js"],
    },
  },
});
