import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { GpuPreference, PluginConfig } from "./types.ts";

export const DEFAULT_CONFIG: Readonly<PluginConfig> = {
  gpu: "G4",
  idleTimeoutSec: 1200,
  maxActiveVm: 1,
  basePort: 18081,
  bootTimeoutSec: 600,
  modelRepo: "unsloth/Qwen4-35B-A3B-GGUF",
  modelAlias: "Qwen4-35B-A3B",
  g4Quant: "UD-Q6_K",
  g4CtxSize: 262144,
  l4Quant: "UD-Q3_K_XL",
  l4CtxSize: 32768,
  sshKeyPath: "",
  colabBin: "colab",
  quotaProjectId: "",
  usePublicApi: true,
  proxyUrl: "",
  oauthClientId: "",
  oauthClientSecret: "",
};

export function expandHomePath(inputPath: string): string {
  const trimmed = inputPath.trim();
  if (trimmed === "~") return os.homedir();
  if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
    return path.join(os.homedir(), trimmed.slice(2));
  }
  return trimmed;
}

function isExecutableFile(filePath: string): boolean {
  try {
    const stat = fs.statSync(filePath);
    if (!stat.isFile()) return false;
    fs.accessSync(filePath, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

export function resolveColabBinPath(rawBin: string): string {
  const expanded = expandHomePath(rawBin || DEFAULT_CONFIG.colabBin);
  if (expanded.includes("/") || expanded.includes("\\")) {
    return expanded;
  }
  const pathEnv = process.env.PATH || "";
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, expanded);
    if (isExecutableFile(candidate)) return candidate;
  }
  if (expanded === "colab") {
    const candidates = [
      path.join(os.homedir(), ".local", "bin", "colab"),
      path.join(os.homedir(), ".local", "share", "uv", "tools", "google-colab-cli", "bin", "colab"),
      "/opt/homebrew/bin/colab",
      "/usr/local/bin/colab",
    ];
    for (const c of candidates) {
      if (isExecutableFile(c)) return c;
    }
  }
  return expanded;
}

function asInt(value: unknown, fallback: number, min: number, max: number): number {
  const n = typeof value === "number" ? value : typeof value === "string" ? Number(value) : NaN;
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, Math.floor(n)));
}

function asNonEmptyString(value: unknown, fallback: string): string {
  if (typeof value !== "string") return fallback;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : fallback;
}

function asStringAllowEmpty(value: unknown, fallback: string): string {
  if (typeof value !== "string") return fallback;
  return value.trim();
}

function asGpu(value: unknown, fallback: GpuPreference): GpuPreference {
  if (typeof value !== "string") return fallback;
  const up = value.trim().toUpperCase();
  if (up === "G4" || up === "A100" || up === "L4" || up === "H100") return up;
  return fallback;
}

export function resolveConfig(raw?: Record<string, unknown>): PluginConfig {
  const o = raw && typeof raw === "object" ? raw : {};
  return {
    gpu: asGpu(o.gpu, DEFAULT_CONFIG.gpu),
    idleTimeoutSec: asInt(o.idleTimeoutSec, DEFAULT_CONFIG.idleTimeoutSec, 60, 86400),
    maxActiveVm: asInt(o.maxActiveVm, DEFAULT_CONFIG.maxActiveVm, 1, 8),
    basePort: asInt(o.basePort, DEFAULT_CONFIG.basePort, 1024, 60000),
    bootTimeoutSec: asInt(o.bootTimeoutSec, DEFAULT_CONFIG.bootTimeoutSec, 120, 3600),
    modelRepo: asNonEmptyString(o.modelRepo, DEFAULT_CONFIG.modelRepo),
    modelAlias: asNonEmptyString(o.modelAlias, DEFAULT_CONFIG.modelAlias),
    g4Quant: asNonEmptyString(o.g4Quant, DEFAULT_CONFIG.g4Quant),
    g4CtxSize: asInt(o.g4CtxSize, DEFAULT_CONFIG.g4CtxSize, 8192, 1048576),
    l4Quant: asNonEmptyString(o.l4Quant, DEFAULT_CONFIG.l4Quant),
    l4CtxSize: asInt(o.l4CtxSize, DEFAULT_CONFIG.l4CtxSize, 8192, 131072),
    sshKeyPath: asStringAllowEmpty(o.sshKeyPath, DEFAULT_CONFIG.sshKeyPath)
      ? expandHomePath(asStringAllowEmpty(o.sshKeyPath, DEFAULT_CONFIG.sshKeyPath))
      : "",
    colabBin: resolveColabBinPath(asNonEmptyString(o.colabBin, DEFAULT_CONFIG.colabBin)),
    quotaProjectId: asStringAllowEmpty(o.quotaProjectId, DEFAULT_CONFIG.quotaProjectId),
    usePublicApi: typeof o.usePublicApi === "boolean" ? o.usePublicApi : DEFAULT_CONFIG.usePublicApi,
    proxyUrl: asStringAllowEmpty(o.proxyUrl, DEFAULT_CONFIG.proxyUrl),
    oauthClientId: asStringAllowEmpty(o.oauthClientId, DEFAULT_CONFIG.oauthClientId),
    oauthClientSecret: asStringAllowEmpty(o.oauthClientSecret, DEFAULT_CONFIG.oauthClientSecret),
  };
}

export class AsyncSemaphore {
  private readonly limit: number;
  private active = 0;
  private readonly waiters: Array<() => void> = [];

  constructor(limit: number) {
    this.limit = Math.max(1, Math.floor(limit));
  }

  async acquire(signal?: AbortSignal): Promise<() => void> {
    if (signal?.aborted) {
      throw signal.reason ?? new DOMException("Aborted", "AbortError");
    }
    if (this.active < this.limit) {
      this.active++;
      return this.makeReleaser();
    }
    return new Promise<() => void>((resolve, reject) => {
      const entry = () => {
        if (signal) signal.removeEventListener("abort", onAbort);
        this.active++;
        resolve(this.makeReleaser());
      };
      const onAbort = () => {
        const idx = this.waiters.indexOf(entry);
        if (idx >= 0) this.waiters.splice(idx, 1);
        reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
      };
      if (signal) signal.addEventListener("abort", onAbort, { once: true });
      this.waiters.push(entry);
    });
  }

  async run<T>(fn: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    const release = await this.acquire(signal);
    try {
      return await fn();
    } finally {
      release();
    }
  }

  private makeReleaser(): () => void {
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.active = Math.max(0, this.active - 1);
      const next = this.waiters.shift();
      if (next) next();
    };
  }
}

export function isLoopbackUrl(input: string | URL): boolean {
  try {
    const u = input instanceof URL ? input : new URL(input);
    const host = u.hostname.toLowerCase().replace(/^\[|\]$/g, "");
    return host === "localhost" || host.endsWith(".localhost") || host === "::1" || /^127\./.test(host);
  } catch {
    return false;
  }
}

interface ProxyFetchInit extends RequestInit {
  proxy?: string;
}

export function proxyFetch(
  url: string | URL,
  init: RequestInit | undefined,
  proxyUrl: string,
): Promise<Response> {
  if (isLoopbackUrl(url)) return fetch(url, init);
  const trimmed = proxyUrl.trim();
  if (!trimmed) return fetch(url, init);
  const opts: ProxyFetchInit = { ...(init ?? {}) };
  if (trimmed.toLowerCase() === "direct") {
    opts.proxy = undefined;
  } else {
    opts.proxy = trimmed;
  }
  return fetch(url, opts as RequestInit);
}

export function stripXssiPrefix(text: string): string {
  const trimmed = text.trimStart();
  if (trimmed.startsWith(")]}'")) {
    const nl = trimmed.indexOf("\n");
    return nl >= 0 ? trimmed.slice(nl + 1) : trimmed.slice(4);
  }
  return text;
}

export function sanitizeShellToken(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

export function truncateText(value: string, maxChars: number): string {
  const clean = value.replace(/\s+/g, " ").trim();
  if (clean.length <= maxChars) return clean;
  return clean.slice(0, Math.max(0, maxChars - 1)) + "…";
}
