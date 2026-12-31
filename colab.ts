import fs from "node:fs";
import path from "node:path";
import { buildColabEnv, ensureSshKeyPath, readJsonSafe } from "./accounts.ts";
import { AsyncSemaphore, sanitizeShellToken, truncateText } from "./config.ts";
import {
  REMOTE_BOOT_SCRIPT_ABS_PATH,
  REMOTE_BOOT_SCRIPT_UPLOAD_PATH,
  REMOTE_LLAMA_PORT,
  type AccountPaths,
  type BootEvent,
  type GpuPreference,
  type PluginConfig,
} from "./types.ts";

export const colabControlSemaphore = new AsyncSemaphore(2);
export const colabBootExecSemaphore = new AsyncSemaphore(2);

const MAX_CAPTURE_BYTES = 64 * 1024;
const BOOT_EVENT_PREFIX = "BOOT_EVENT:";

export interface SubprocessResult {
  exitCode: number;
  stdout: string;
  stderr: string;
  timedOut: boolean;
  aborted: boolean;
}

export interface RunSubprocessOptions {
  cwd?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
  stdinText?: string;
  onStdoutLine?: (line: string) => void;
  onStderrLine?: (line: string) => void;
}

function appendBounded(buf: string, chunk: string, maxLen = MAX_CAPTURE_BYTES): string {
  const combined = buf + chunk;
  return combined.length <= maxLen ? combined : combined.slice(combined.length - maxLen);
}

async function drainStream(
  stream: ReadableStream<Uint8Array> | null | undefined,
  onLine?: (line: string) => void,
): Promise<string> {
  if (!stream) return "";
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let tail = "";
  let lineBuf = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      const text = decoder.decode(value, { stream: true });
      tail = appendBounded(tail, text);
      if (onLine) {
        lineBuf += text;
        let idx: number;
        while ((idx = lineBuf.indexOf("\n")) >= 0) {
          const line = lineBuf.slice(0, idx).replace(/\r$/, "");
          lineBuf = lineBuf.slice(idx + 1);
          try {
            onLine(line);
          } catch {
            // Keep draining.
          }
        }
      }
    }
    const rem = decoder.decode();
    if (rem) {
      tail = appendBounded(tail, rem);
      if (onLine) lineBuf += rem;
    }
    if (onLine && lineBuf.length > 0) {
      try {
        onLine(lineBuf.replace(/\r$/, ""));
      } catch {
        // Ignore.
      }
    }
  } catch {
    // Stream closed on kill.
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Ignore.
    }
  }
  return tail;
}

export async function runSubprocess(
  cmd: string[],
  env: Record<string, string>,
  opts: RunSubprocessOptions = {},
): Promise<SubprocessResult> {
  if (opts.signal?.aborted) {
    return { exitCode: -1, stdout: "", stderr: "Aborted before launch", timedOut: false, aborted: true };
  }

  const proc = Bun.spawn(cmd, {
    env,
    cwd: opts.cwd,
    stdin: opts.stdinText !== undefined ? "pipe" : "ignore",
    stdout: "pipe",
    stderr: "pipe",
  });

  if (opts.stdinText !== undefined && proc.stdin && typeof proc.stdin !== "number") {
    try {
      proc.stdin.write(opts.stdinText);
      await proc.stdin.end();
    } catch {
      // Ignore early exit.
    }
  }

  let timedOut = false;
  let aborted = false;
  let forceKillTimer: ReturnType<typeof setTimeout> | null = null;

  const terminate = () => {
    try {
      proc.kill("SIGTERM");
    } catch {
      // Ignore.
    }
    if (!forceKillTimer) {
      forceKillTimer = setTimeout(() => {
        try {
          proc.kill("SIGKILL");
        } catch {
          // Ignore.
        }
      }, 3000);
      forceKillTimer.unref?.();
    }
  };

  let timeoutHandle: ReturnType<typeof setTimeout> | null = null;
  if (typeof opts.timeoutMs === "number" && opts.timeoutMs > 0) {
    timeoutHandle = setTimeout(() => {
      timedOut = true;
      terminate();
    }, opts.timeoutMs);
    timeoutHandle.unref?.();
  }

  const onAbort = () => {
    aborted = true;
    terminate();
  };
  if (opts.signal) opts.signal.addEventListener("abort", onAbort, { once: true });

  try {
    const [stdout, stderr, exitCode] = await Promise.all([
      drainStream(proc.stdout as ReadableStream<Uint8Array> | null, opts.onStdoutLine),
      drainStream(proc.stderr as ReadableStream<Uint8Array> | null, opts.onStderrLine),
      proc.exited,
    ]);
    return { exitCode, stdout, stderr, timedOut, aborted };
  } finally {
    if (timeoutHandle) clearTimeout(timeoutHandle);
    if (forceKillTimer) clearTimeout(forceKillTimer);
    if (opts.signal) opts.signal.removeEventListener("abort", onAbort);
  }
}

export function buildColabBaseArgs(
  paths: AccountPaths,
  cfg: PluginConfig,
  usePublicApi = false,
): string[] {
  const args = [cfg.colabBin, "--auth", "adc", "--config", paths.sessionsFile];
  if (usePublicApi) args.push("--public-api");
  return args;
}

export function buildSshProxyCommand(
  paths: AccountPaths,
  sessionName: string,
  cfg: PluginConfig,
  force = false,
  usePublicApi = false,
): string {
  const sshKeyPath = ensureSshKeyPath(paths, cfg);
  // Never pass --rm so the VM survives temporary SSH tunnel drops.
  const parts = [
    sanitizeShellToken(cfg.colabBin),
    "--auth",
    "adc",
    "--config",
    sanitizeShellToken(paths.sessionsFile),
  ];
  if (usePublicApi) parts.push("--public-api");
  parts.push(
    "ssh",
    "--proxy-mode",
    "-s",
    sanitizeShellToken(sessionName),
    "-i",
    sanitizeShellToken(sshKeyPath),
  );
  if (force) parts.push("--force");
  return parts.join(" ");
}

export function isSsh429Error(output: string): boolean {
  return /\b429\b|already-active-session|too many ssh|active ssh session/i.test(output);
}

export function parseBootEventLine(line: string): BootEvent | null {
  const idx = line.indexOf(BOOT_EVENT_PREFIX);
  if (idx < 0) return null;
  const payload = line.slice(idx + BOOT_EVENT_PREFIX.length).trim();
  if (!payload.startsWith("{")) return null;
  try {
    const parsed = JSON.parse(payload) as BootEvent;
    if (parsed && typeof parsed === "object" && typeof parsed.stage === "string") {
      return parsed;
    }
  } catch {
    // Ignore malformed lines.
  }
  return null;
}

export function hasLocalSessionEntry(paths: AccountPaths, sessionName: string): boolean {
  const data = readJsonSafe<Record<string, unknown>>(paths.sessionsFile);
  if (!data || typeof data !== "object") return false;
  if (sessionName in data) return true;
  const sessions = data.sessions;
  if (sessions && typeof sessions === "object" && !Array.isArray(sessions)) {
    return sessionName in (sessions as Record<string, unknown>);
  }
  if (Array.isArray(sessions)) {
    return sessions.some(
      (s) => s && typeof s === "object" && (s as { name?: unknown }).name === sessionName,
    );
  }
  return false;
}

export async function colabSessions(
  paths: AccountPaths,
  cfg: PluginConfig,
  signal?: AbortSignal,
  usePublicApi = false,
): Promise<SubprocessResult> {
  const env = buildColabEnv(paths, cfg);
  const cmd = [...buildColabBaseArgs(paths, cfg, usePublicApi), "sessions"];
  return colabControlSemaphore.run(
    () => runSubprocess(cmd, env, { cwd: paths.rootDir, timeoutMs: 30_000, signal }),
    signal,
  );
}

function readLastColabLogError(paths: AccountPaths): string {
  try {
    const logPath = path.join(paths.colabConfigDir, "colab.log");
    if (!fs.existsSync(logPath)) return "";
    const lines = fs.readFileSync(logPath, "utf8").trim().split(/\r?\n/).slice(-12);
    const hit = [...lines]
      .reverse()
      .find((l) => /Failed to refresh token:|NameResolutionError|ProxyError|SSLError|invalid_grant/i.test(l));
    return hit ? truncateText(hit.replace(/^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2},\d+\s*-\s*/, ""), 240) : "";
  } catch {
    return "";
  }
}

export async function colabNewGpu(
  paths: AccountPaths,
  sessionName: string,
  gpu: GpuPreference,
  cfg: PluginConfig,
  signal?: AbortSignal,
  usePublicApi = false,
): Promise<void> {
  const env = buildColabEnv(paths, cfg);
  env.COLAB_CLI_ASSIGN_RETRIES = "0";
  // Single-shape GPUs (G4, L4, H100) must NOT receive --high-mem.
  const cmd = [...buildColabBaseArgs(paths, cfg, usePublicApi), "new", "-s", sessionName, "--gpu", gpu];
  const res = await colabControlSemaphore.run(
    () => runSubprocess(cmd, env, { cwd: paths.rootDir, timeoutMs: 75_000, signal }),
    signal,
  );
  if (res.aborted) throw new DOMException(`Colab ${gpu} allocation aborted`, "AbortError");
  if (res.timedOut) throw new Error(`申请 Colab ${gpu} 超时 (75s)`);
  if (res.exitCode !== 0) {
    const combined = `${res.stderr}\n${res.stdout}`.trim();
    if (/No valid default credentials found/i.test(combined)) {
      const logDetail = readLastColabLogError(paths);
      if (logDetail) {
        throw new Error(`colab 认证/网络失败 (${gpu}): ${logDetail}`);
      }
    }
    throw new Error(`colab new --gpu ${gpu} failed (exit ${res.exitCode}): ${truncateText(combined, 320)}`);
  }
}

export async function colabStop(
  paths: AccountPaths,
  sessionName: string,
  cfg: PluginConfig,
  signal?: AbortSignal,
  usePublicApi = false,
): Promise<{ ok: boolean; detail: string }> {
  const env = buildColabEnv(paths, cfg);
  const cmd = [...buildColabBaseArgs(paths, cfg, usePublicApi), "stop", "-s", sessionName];
  const res = await colabControlSemaphore.run(
    () => runSubprocess(cmd, env, { cwd: paths.rootDir, timeoutMs: 45_000, signal }),
    signal,
  );
  const detail = truncateText(`${res.stderr}\n${res.stdout}`, 240);
  if (res.exitCode === 0) return { ok: true, detail };
  if (/not found|no session|already stopped|does not exist|no active/i.test(detail)) {
    return { ok: true, detail: "already stopped" };
  }
  return { ok: false, detail: detail || `exit ${res.exitCode}` };
}

export async function colabSshExec(
  paths: AccountPaths,
  sessionName: string,
  remoteCmd: string,
  cfg: PluginConfig,
  opts: {
    timeoutMs?: number;
    signal?: AbortSignal;
    stdinText?: string;
    onStdoutLine?: (line: string) => void;
    onStderrLine?: (line: string) => void;
    force?: boolean;
    longRunning?: boolean;
    usePublicApi?: boolean;
  } = {},
): Promise<SubprocessResult> {
  if (!hasLocalSessionEntry(paths, sessionName)) {
    return {
      exitCode: 2,
      stdout: "",
      stderr: `Session '${sessionName}' not found in ${paths.sessionsFile}`,
      timedOut: false,
      aborted: false,
    };
  }
  const env = buildColabEnv(paths, cfg);
  const sem = opts.longRunning ? colabBootExecSemaphore : colabControlSemaphore;
  const sshKeyPath = ensureSshKeyPath(paths, cfg);
  const usePublicApi = opts.usePublicApi === true;

  const runOnce = (force: boolean): Promise<SubprocessResult> => {
    const cmd = [
      "ssh",
      "-T",
      "-i",
      sshKeyPath,
      "-o",
      `ProxyCommand=${buildSshProxyCommand(paths, sessionName, cfg, force, usePublicApi)}`,
      "-o",
      "StrictHostKeyChecking=no",
      "-o",
      "UserKnownHostsFile=/dev/null",
      "-o",
      "ControlMaster=no",
      "-o",
      "ControlPath=none",
      "-o",
      "BatchMode=yes",
      "-o",
      "ConnectTimeout=30",
      "-o",
      "ServerAliveInterval=30",
      "-o",
      "ServerAliveCountMax=3",
      "root@colab-runtime",
      remoteCmd,
    ];
    return sem.run(
      () =>
        runSubprocess(cmd, env, {
          cwd: paths.rootDir,
          timeoutMs: opts.timeoutMs ?? 60_000,
          signal: opts.signal,
          stdinText: opts.stdinText,
          onStdoutLine: opts.onStdoutLine,
          onStderrLine: opts.onStderrLine,
        }),
      opts.signal,
    );
  };

  const first = await runOnce(opts.force === true);
  if (
    !opts.force &&
    first.exitCode !== 0 &&
    !first.aborted &&
    !first.timedOut &&
    isSsh429Error(`${first.stderr}\n${first.stdout}`)
  ) {
    return runOnce(true);
  }
  return first;
}

export async function colabUploadBootScript(
  paths: AccountPaths,
  sessionName: string,
  localBootScriptPath: string,
  cfg: PluginConfig,
  signal?: AbortSignal,
  usePublicApi = false,
): Promise<void> {
  if (!fs.existsSync(localBootScriptPath)) {
    throw new Error(`boot_llama.py not found at ${localBootScriptPath}`);
  }
  const env = buildColabEnv(paths, cfg);
  const uploadCmd = [
    ...buildColabBaseArgs(paths, cfg, usePublicApi),
    "upload",
    "-s",
    sessionName,
    localBootScriptPath,
    REMOTE_BOOT_SCRIPT_UPLOAD_PATH,
  ];
  const res = await colabControlSemaphore.run(
    () => runSubprocess(uploadCmd, env, { cwd: paths.rootDir, timeoutMs: 60_000, signal }),
    signal,
  );
  if (res.exitCode === 0) return;
  if (res.aborted) throw new DOMException("Boot script upload aborted", "AbortError");

  // Fallback: pipe script directly over SSH stdin.
  const content = fs.readFileSync(localBootScriptPath, "utf8");
  const sshRes = await colabSshExec(
    paths,
    sessionName,
    `cat > ${sanitizeShellToken(REMOTE_BOOT_SCRIPT_ABS_PATH)} && chmod +x ${sanitizeShellToken(REMOTE_BOOT_SCRIPT_ABS_PATH)}`,
    cfg,
    { timeoutMs: 60_000, signal, stdinText: content, usePublicApi },
  );
  if (sshRes.exitCode !== 0) {
    throw new Error(`上传 boot_llama.py 失败: ${truncateText(`${res.stderr}\n${sshRes.stderr}`, 300)}`);
  }
}

export function buildBootScriptRemoteCommand(
  cfg: PluginConfig,
  opts: { enableVision: boolean; enableThinking: boolean },
): string {
  const args = [
    "python3",
    REMOTE_BOOT_SCRIPT_ABS_PATH,
    "--port",
    String(REMOTE_LLAMA_PORT),
    "--model-repo",
    cfg.modelRepo,
    "--model-alias",
    cfg.modelAlias,
    "--g4-quant",
    cfg.g4Quant,
    "--g4-ctx",
    String(cfg.g4CtxSize),
    "--l4-quant",
    cfg.l4Quant,
    "--l4-ctx",
    String(cfg.l4CtxSize),
    opts.enableVision ? "--vision" : "--no-vision",
    opts.enableThinking ? "--thinking" : "--no-thinking",
  ];
  return args.map(sanitizeShellToken).join(" ");
}

export interface TunnelHandle {
  pid: number;
  force: boolean;
  exited: Promise<number>;
  getStderrTail: () => string;
  isAlive: () => boolean;
  kill: () => void;
}

export function spawnLocalTunnel(
  paths: AccountPaths,
  sessionName: string,
  localPort: number,
  cfg: PluginConfig,
  force = false,
  usePublicApi = false,
): TunnelHandle {
  if (!hasLocalSessionEntry(paths, sessionName)) {
    throw new Error(`无法建立 SSH 隧道: 会话 '${sessionName}' 不在 ${paths.sessionsFile}`);
  }
  const env = buildColabEnv(paths, cfg);
  const sshKeyPath = ensureSshKeyPath(paths, cfg);
  const cmd = [
    "ssh",
    "-N",
    "-T",
    "-L",
    `127.0.0.1:${localPort}:127.0.0.1:${REMOTE_LLAMA_PORT}`,
    "-i",
    sshKeyPath,
    "-o",
    `ProxyCommand=${buildSshProxyCommand(paths, sessionName, cfg, force, usePublicApi)}`,
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "UserKnownHostsFile=/dev/null",
    "-o",
    "ControlMaster=no",
    "-o",
    "ControlPath=none",
    "-o",
    "ExitOnForwardFailure=yes",
    "-o",
    "TCPKeepAlive=yes",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
    "root@colab-runtime",
  ];

  const proc = Bun.spawn(cmd, {
    env,
    cwd: paths.rootDir,
    stdin: "ignore",
    stdout: "ignore",
    stderr: "pipe",
  });

  let alive = true;
  let stderrTail = "";
  void drainStream(proc.stderr as ReadableStream<Uint8Array> | null, (line) => {
    stderrTail = appendBounded(stderrTail, line + "\n", 8192);
  });

  const exited = proc.exited.then((code) => {
    alive = false;
    return code;
  });

  return {
    pid: proc.pid,
    force,
    exited,
    getStderrTail: () => stderrTail,
    isAlive: () => alive,
    kill: () => {
      if (!alive) return;
      alive = false;
      try {
        proc.kill("SIGTERM");
      } catch {
        // Ignore.
      }
      const t = setTimeout(() => {
        try {
          proc.kill("SIGKILL");
        } catch {
          // Ignore.
        }
      }, 2000);
      t.unref?.();
    },
  };
}

export async function checkLocalHealth(
  localPort: number,
  timeoutMs = 2500,
  signal?: AbortSignal,
): Promise<boolean> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  timer.unref?.();
  const onAbort = () => ctl.abort();
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    const res = await fetch(`http://127.0.0.1:${localPort}/health`, {
      method: "GET",
      signal: ctl.signal,
    });
    return res.status === 200;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}

export function isProcessAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 1) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e: unknown) {
    return (e as { code?: string })?.code === "EPERM";
  }
}

export function killPidQuietly(pid: number): void {
  if (!Number.isInteger(pid) || pid <= 1) return;
  try {
    process.kill(pid, "SIGTERM");
  } catch {
    // Already dead.
  }
}
