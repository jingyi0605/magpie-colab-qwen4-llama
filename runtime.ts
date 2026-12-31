import path from "node:path";
import {
  listAllPersistedStates,
  readPersistedState,
  syncAdcFile,
  writeCachedQuotaProject,
  writePersistedState,
} from "./accounts.ts";
import {
  buildBootScriptRemoteCommand,
  checkLocalHealth,
  colabNewGpu,
  colabSessions,
  colabSshExec,
  colabStop,
  colabUploadBootScript,
  hasLocalSessionEntry,
  isProcessAlive,
  isSsh429Error,
  killPidQuietly,
  parseBootEventLine,
  spawnLocalTunnel,
  type TunnelHandle,
} from "./colab.ts";
import { AsyncSemaphore, truncateText } from "./config.ts";
import {
  checkPublicApiStatus,
  discoverQuotaProject,
  fetchAssignments,
  refreshAccessToken,
  resolveColabOAuthClient,
} from "./oauth.ts";
import {
  HttpStatusError,
  OPTION_ENABLE_THINKING,
  OPTION_ENABLE_VISION,
  OPTION_FALLBACK_L4,
  PROVIDER_ID,
  type AccountIdentity,
  type AccountPaths,
  type BootEvent,
  type ColabAuth,
  type MagpieApi,
  type PersistedRuntimeState,
  type PluginConfig,
  type RuntimeLifecycleState,
} from "./types.ts";

export interface AccountRuntime {
  identity: AccountIdentity;
  paths: AccountPaths;
  state: RuntimeLifecycleState;
  activeStreams: number;
  lastActiveAt: number;
  startedAt: number | null;
  bootStartedAt: number | null;
  gpuAllocated: string;
  quantLoaded: string;
  ctxLoaded: number;
  slotReserved: boolean;
  hasRemoteVm: boolean;
  bootStage: string;
  lastError: string;
  tunnel: TunnelHandle | null;
  idleTimer: ReturnType<typeof setTimeout> | null;
  bootPromise: Promise<void> | null;
  bootAbort: AbortController | null;
  stopPromise: Promise<{ ok: boolean; detail: string }> | null;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    timer.unref?.();
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function raceAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (v) => {
        signal.removeEventListener("abort", onAbort);
        resolve(v);
      },
      (e) => {
        signal.removeEventListener("abort", onAbort);
        reject(e);
      },
    );
  });
}

export class RuntimeManager {
  private readonly cfg: PluginConfig;
  private readonly dataRoot: string;
  private readonly bootScriptPath: string;
  private readonly magpie?: MagpieApi;
  private readonly log: (level: "info" | "warn" | "error", msg: string) => void;
  private readonly runtimes = new Map<string, AccountRuntime>();
  private readonly gpuCooldownUntil = new Map<string, number>();
  private readonly slotLock = new AsyncSemaphore(1);
  private readonly watchdogTimer: ReturnType<typeof setInterval>;

  constructor(opts: {
    cfg: PluginConfig;
    dataRoot: string;
    pluginDir: string;
    magpie?: MagpieApi;
    log: (level: "info" | "warn" | "error", msg: string) => void;
  }) {
    this.cfg = opts.cfg;
    this.dataRoot = opts.dataRoot;
    this.bootScriptPath = path.join(opts.pluginDir, "boot_llama.py");
    this.magpie = opts.magpie;
    this.log = opts.log;

    this.reconcilePersistedStates();

    this.watchdogTimer = setInterval(() => {
      void this.runWatchdogSweep();
    }, 30_000);
    this.watchdogTimer.unref?.();

    const cleanupTunnels = () => {
      for (const rt of this.runtimes.values()) {
        rt.tunnel?.kill();
        if (rt.idleTimer) clearTimeout(rt.idleTimer);
      }
    };
    process.once("SIGTERM", cleanupTunnels);
    process.once("SIGINT", cleanupTunnels);
    process.once("beforeExit", cleanupTunnels);
  }

  private isOptionEnabled(key: string, fallback: boolean): boolean {
    if (!this.magpie || typeof this.magpie.option !== "function") return fallback;
    try {
      return this.magpie.option(PROVIDER_ID, key);
    } catch {
      return fallback;
    }
  }

  private getOrCreate(identity: AccountIdentity, paths: AccountPaths): AccountRuntime {
    const existing = this.runtimes.get(identity.xdgSlug);
    if (existing) {
      existing.identity = identity;
      existing.paths = paths;
      return existing;
    }
    const persisted = readPersistedState(paths);
    const rt: AccountRuntime = {
      identity,
      paths,
      state: persisted?.active ? "running" : "idle",
      activeStreams: 0,
      lastActiveAt: persisted?.lastActiveAt || Date.now(),
      startedAt: persisted?.startedAt ?? null,
      bootStartedAt: null,
      gpuAllocated: persisted?.gpuAllocated || "",
      quantLoaded: persisted?.quantLoaded || "",
      ctxLoaded: persisted?.ctxLoaded || 0,
      slotReserved: Boolean(persisted?.hasRemoteVm ?? persisted?.active),
      hasRemoteVm: Boolean(persisted?.hasRemoteVm ?? persisted?.active),
      bootStage: persisted?.active ? "recovered" : "",
      lastError: persisted?.lastError || "",
      tunnel: null,
      idleTimer: null,
      bootPromise: null,
      bootAbort: null,
      stopPromise: null,
    };
    this.runtimes.set(identity.xdgSlug, rt);
    if (rt.state === "running") this.armIdleTimer(rt);
    return rt;
  }

  getSnapshot(identity: AccountIdentity, paths: AccountPaths): AccountRuntime {
    return this.getOrCreate(identity, paths);
  }

  private persist(rt: AccountRuntime): void {
    const active = rt.state === "booting" || rt.state === "running" || rt.slotReserved || rt.hasRemoteVm;
    const payload: PersistedRuntimeState = {
      xdgSlug: rt.identity.xdgSlug,
      sessionName: rt.identity.sessionName,
      localPort: rt.identity.localPort,
      email: rt.identity.email,
      state: rt.state,
      active,
      tunnelPid: rt.tunnel?.isAlive() ? rt.tunnel.pid : null,
      lastActiveAt: rt.lastActiveAt,
      startedAt: rt.startedAt,
      gpuAllocated: rt.gpuAllocated,
      quantLoaded: rt.quantLoaded,
      ctxLoaded: rt.ctxLoaded,
      hasRemoteVm: rt.hasRemoteVm,
      bootStage: rt.bootStage,
      lastError: rt.lastError,
      updatedAt: Date.now(),
    };
    try {
      writePersistedState(rt.paths, payload);
    } catch (e) {
      this.log("warn", `Failed to persist state for ${rt.identity.xdgSlug}: ${String(e)}`);
    }
  }

  private clearIdleTimer(rt: AccountRuntime): void {
    if (rt.idleTimer) {
      clearTimeout(rt.idleTimer);
      rt.idleTimer = null;
    }
  }

  private armIdleTimer(rt: AccountRuntime): void {
    this.clearIdleTimer(rt);
    if (rt.activeStreams > 0 || rt.bootPromise) return;
    if (rt.state !== "running" && !rt.tunnel && !rt.hasRemoteVm) return;

    const elapsed = Math.max(0, Date.now() - rt.lastActiveAt);
    const delayMs = Math.max(1000, this.cfg.idleTimeoutSec * 1000 - elapsed);

    rt.idleTimer = setTimeout(() => {
      rt.idleTimer = null;
      if (rt.activeStreams > 0 || rt.bootPromise) return;
      if (rt.state !== "running" && !rt.tunnel && !rt.hasRemoteVm) return;
      const idleElapsed = Date.now() - rt.lastActiveAt;
      if (idleElapsed < this.cfg.idleTimeoutSec * 1000 - 500) {
        this.armIdleTimer(rt);
        return;
      }
      this.log(
        "info",
        `[${rt.identity.sessionName}] Idle for ${Math.round(idleElapsed / 1000)}s; stopping Colab GPU.`,
      );
      void this.releaseAccount(rt.identity, rt.paths, "idle-timeout");
    }, delayMs);
    rt.idleTimer.unref?.();
  }

  private reconcilePersistedStates(): void {
    const now = Date.now();
    for (const { paths, state } of listAllPersistedStates(this.dataRoot)) {
      if (!state.active && !state.tunnelPid) continue;
      const identity: AccountIdentity = {
        accountKey: PROVIDER_ID,
        xdgSlug: state.xdgSlug,
        localPort: state.localPort,
        sessionName: state.sessionName,
        email: state.email || state.xdgSlug,
        uid: "",
        quotaProjectId: this.cfg.quotaProjectId,
      };
      const rt = this.getOrCreate(identity, paths);
      if (state.tunnelPid && isProcessAlive(state.tunnelPid)) {
        killPidQuietly(state.tunnelPid);
      }
      rt.state = state.active ? "running" : "idle";
      rt.lastActiveAt = state.lastActiveAt || state.updatedAt || now;
      this.persist(rt);
      if (rt.state === "running") {
        if (now - rt.lastActiveAt >= this.cfg.idleTimeoutSec * 1000) {
          void this.releaseAccount(rt.identity, rt.paths, "recovered-idle-expired");
        } else {
          this.armIdleTimer(rt);
        }
      }
    }
  }

  private async runWatchdogSweep(): Promise<void> {
    const now = Date.now();
    const idleLimitMs = this.cfg.idleTimeoutSec * 1000;

    for (const rt of this.runtimes.values()) {
      if (
        (rt.state === "running" || rt.hasRemoteVm) &&
        rt.activeStreams === 0 &&
        !rt.bootPromise &&
        !rt.stopPromise
      ) {
        if (now - rt.lastActiveAt >= idleLimitMs) {
          void this.releaseAccount(rt.identity, rt.paths, "watchdog-idle");
        } else if (!rt.idleTimer) {
          this.armIdleTimer(rt);
        }
      }
    }

    for (const { paths, state } of listAllPersistedStates(this.dataRoot)) {
      if (!state.active || this.runtimes.has(state.xdgSlug)) continue;
      const lastAt = state.lastActiveAt || state.updatedAt || 0;
      if (now - lastAt >= idleLimitMs) {
        const identity: AccountIdentity = {
          accountKey: PROVIDER_ID,
          xdgSlug: state.xdgSlug,
          localPort: state.localPort,
          sessionName: state.sessionName,
          email: state.email || state.xdgSlug,
          uid: "",
          quotaProjectId: this.cfg.quotaProjectId,
        };
        void this.releaseAccount(identity, paths, "watchdog-orphaned");
      }
    }
  }

  acquireStream(
    identity: AccountIdentity,
    paths: AccountPaths,
  ): { runtime: AccountRuntime; release: () => void } {
    const rt = this.getOrCreate(identity, paths);
    this.clearIdleTimer(rt);
    rt.activeStreams++;
    rt.lastActiveAt = Date.now();

    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      rt.activeStreams = Math.max(0, rt.activeStreams - 1);
      rt.lastActiveAt = Date.now();
      this.persist(rt);
      if (rt.activeStreams === 0 && !rt.bootPromise && (rt.state === "running" || rt.tunnel || rt.hasRemoteVm)) {
        this.armIdleTimer(rt);
      }
    };
    return { runtime: rt, release };
  }

  private countActiveOtherAccounts(excludeSlug: string): number {
    const active = new Set<string>();
    for (const [slug, rt] of this.runtimes.entries()) {
      if (slug !== excludeSlug && (rt.state === "booting" || rt.state === "running" || rt.slotReserved || rt.hasRemoteVm)) {
        active.add(slug);
      }
    }
    return active.size;
  }

  private async reserveSlot(rt: AccountRuntime, stage: string, signal?: AbortSignal): Promise<void> {
    await this.slotLock.run(async () => {
      if (!rt.slotReserved && !rt.hasRemoteVm && this.countActiveOtherAccounts(rt.identity.xdgSlug) >= this.cfg.maxActiveVm) {
        throw new HttpStatusError(
          503,
          `已达同时运行 Colab GPU 上限 (${this.cfg.maxActiveVm})，请先在卡片点击『立即释放 GPU』。`,
          "max_active_vm_reached",
        );
      }
      rt.slotReserved = true;
      rt.state = "booting";
      rt.bootStartedAt = Date.now();
      rt.bootStage = stage;
      rt.lastError = "";
      this.persist(rt);
    }, signal);
  }

  private handleBootEventLine(rt: AccountRuntime, line: string): void {
    const ev: BootEvent | null = parseBootEventLine(line);
    if (!ev) return;
    rt.bootStage = ev.detail ? `${ev.stage}: ${truncateText(String(ev.detail), 70)}` : ev.stage;
    if (typeof ev.gpu === "string" && ev.gpu) rt.gpuAllocated = ev.gpu;
    if (typeof ev.quant === "string" && ev.quant) rt.quantLoaded = ev.quant;
    if (typeof ev.ctx === "number" && ev.ctx > 0) rt.ctxLoaded = ev.ctx;
    this.log("info", `[${rt.identity.sessionName}] ${rt.bootStage}`);
    this.persist(rt);
  }

  private async hasLiveRemoteSession(
    rt: AccountRuntime,
    auth: ColabAuth,
    usePublicApi: boolean,
    signal?: AbortSignal,
  ): Promise<boolean> {
    try {
      await colabSessions(rt.paths, this.cfg, signal, usePublicApi);
    } catch {
      // Non-fatal.
    }
    let remoteCount: number | null = null;
    if (auth.access) {
      try {
        const list = await fetchAssignments(auth.access, this.cfg.proxyUrl, signal);
        remoteCount = list.length;
        if (list.length === 0) return false;
      } catch {
        // Continue to SSH probe.
      }
    }
    if (!hasLocalSessionEntry(rt.paths, rt.identity.sessionName)) return false;
    const probe = await colabSshExec(
      rt.paths,
      rt.identity.sessionName,
      "echo __COLAB_SSH_ALIVE__",
      this.cfg,
      { timeoutMs: 25_000, signal, usePublicApi },
    );
    if (probe.exitCode === 0 && probe.stdout.includes("__COLAB_SSH_ALIVE__")) {
      return true;
    }
    // If a remote VM is genuinely alive for this account, do NOT fall through
    // to `colab new` (which would collide with the active VM or hit 429).
    if (remoteCount !== null && remoteCount > 0) {
      const detail = truncateText(`${probe.stderr}\n${probe.stdout}`, 280);
      throw new Error(
        `已有在线 Colab 实例 (${rt.identity.sessionName})，但 SSH 探测失败 (exit ${probe.exitCode}): ${detail || "unknown"}`,
      );
    }
    return false;
  }

  private async ensureTunnelHealthy(
    rt: AccountRuntime,
    usePublicApi: boolean,
    signal?: AbortSignal,
  ): Promise<void> {
    if (rt.tunnel?.isAlive() && (await checkLocalHealth(rt.identity.localPort, 2000, signal))) {
      return;
    }
    rt.tunnel?.kill();
    rt.tunnel = null;

    const tryOpen = async (force: boolean): Promise<{ ok: boolean; saw429: boolean; detail: string }> => {
      const handle = spawnLocalTunnel(
        rt.paths,
        rt.identity.sessionName,
        rt.identity.localPort,
        this.cfg,
        force,
        usePublicApi,
      );
      rt.tunnel = handle;
      this.persist(rt);

      let exitedCode: number | null = null;
      void handle.exited.then((code) => {
        exitedCode = code;
        if (rt.tunnel === handle) {
          rt.tunnel = null;
          this.persist(rt);
        }
      });

      const deadline = Date.now() + (force ? 60_000 : 45_000);
      while (Date.now() < deadline) {
        if (signal?.aborted) {
          handle.kill();
          throw signal.reason ?? new DOMException("Aborted", "AbortError");
        }
        if (exitedCode !== null) {
          const tail = handle.getStderrTail();
          return {
            ok: false,
            saw429: isSsh429Error(tail),
            detail: truncateText(tail, 260) || `ssh tunnel exited (${exitedCode})`,
          };
        }
        if (await checkLocalHealth(rt.identity.localPort, 2000, signal)) {
          return { ok: true, saw429: false, detail: "healthy" };
        }
        await sleep(500, signal);
      }

      const tail = handle.getStderrTail();
      handle.kill();
      if (rt.tunnel === handle) rt.tunnel = null;
      return {
        ok: false,
        saw429: isSsh429Error(tail),
        detail: truncateText(tail, 260) || `等待 127.0.0.1:${rt.identity.localPort}/health 超时`,
      };
    };

    const first = await tryOpen(false);
    if (first.ok) return;
    if (first.saw429) {
      this.log("warn", `[${rt.identity.sessionName}] SSH tunnel hit 429; retrying with --force.`);
      const second = await tryOpen(true);
      if (second.ok) return;
      throw new Error(`SSH 隧道重试失败: ${second.detail}`);
    }
    throw new Error(`SSH 隧道建立失败: ${first.detail}`);
  }

  async ensureReady(rt: AccountRuntime, auth: ColabAuth, signal?: AbortSignal): Promise<number> {
    while (rt.stopPromise) {
      await raceAbort(rt.stopPromise, signal);
    }

    if (rt.state === "running" && rt.tunnel?.isAlive()) {
      if (await checkLocalHealth(rt.identity.localPort, 2000, signal)) {
        return rt.identity.localPort;
      }
    }

    if (!rt.bootPromise) {
      const bootAbort = new AbortController();
      rt.bootAbort = bootAbort;
      rt.bootPromise = this.doBootServe(rt, auth, bootAbort.signal)
        .catch((err) => {
          if (!rt.hasRemoteVm) rt.slotReserved = false;
          if (!bootAbort.signal.aborted) {
            rt.lastError = err instanceof Error ? err.message : String(err);
            if (rt.state === "booting") rt.state = "error";
            this.persist(rt);
          }
          throw err;
        })
        .finally(() => {
          rt.bootPromise = null;
          rt.bootAbort = null;
          rt.bootStartedAt = null;
          if (rt.activeStreams === 0 && !rt.stopPromise && (rt.state === "running" || rt.tunnel || rt.hasRemoteVm)) {
            this.armIdleTimer(rt);
          }
        });
    }

    await raceAbort(rt.bootPromise, signal);
    return rt.identity.localPort;
  }

  startWarmStart(identity: AccountIdentity, paths: AccountPaths, auth: ColabAuth): {
    alreadyRunning: boolean;
    stage: string;
  } {
    const rt = this.getOrCreate(identity, paths);
    if (rt.state === "running" && rt.tunnel?.isAlive()) {
      return { alreadyRunning: true, stage: "running" };
    }
    if (rt.bootPromise) {
      return { alreadyRunning: true, stage: rt.bootStage || "booting" };
    }
    void this.ensureReady(rt, auth).catch((err) => {
      this.log("error", `[${identity.sessionName}] Warm start failed: ${String(err)}`);
    });
    return { alreadyRunning: false, stage: rt.bootStage || "starting" };
  }

  private async doBootServe(rt: AccountRuntime, auth: ColabAuth, signal: AbortSignal): Promise<void> {
    if (await checkLocalHealth(rt.identity.localPort, 2000, signal)) {
      rt.slotReserved = true;
      rt.hasRemoteVm = true;
      rt.state = "running";
      rt.bootStage = "ready";
      rt.lastError = "";
      rt.lastActiveAt = Date.now();
      this.persist(rt);
      return;
    }

    await this.reserveSlot(rt, "checking_session", signal);

    let accessToken = auth.access || "";
    if (auth.refresh && (!accessToken || (typeof auth.expires === "number" && Date.now() >= auth.expires - 60_000))) {
      try {
        const refreshed = await refreshAccessToken(auth.refresh, this.cfg, signal);
        accessToken = refreshed.access;
      } catch (e) {
        this.log("warn", `[${rt.identity.sessionName}] Pre-boot token refresh failed: ${String(e)}`);
      }
    }

    let quotaProjectId = rt.identity.quotaProjectId || this.cfg.quotaProjectId;
    if (!quotaProjectId && this.cfg.usePublicApi && accessToken) {
      quotaProjectId = await discoverQuotaProject(accessToken, this.cfg.proxyUrl, signal);
      if (quotaProjectId) {
        rt.identity.quotaProjectId = quotaProjectId;
        writeCachedQuotaProject(rt.paths, quotaProjectId);
        this.log("info", `[${rt.identity.sessionName}] Auto-discovered GCP quota project: ${quotaProjectId}`);
      }
    }

    let usePublicApi = false;
    if (this.cfg.usePublicApi && quotaProjectId && accessToken) {
      const pubCheck = await checkPublicApiStatus(accessToken, quotaProjectId, this.cfg.proxyUrl, signal);
      if (pubCheck.ok) {
        usePublicApi = true;
      } else if (pubCheck.enableUrl) {
        this.log(
          "warn",
          `[${rt.identity.sessionName}] Colab Public API 未在项目 ${quotaProjectId} 启用（启用链接: ${pubCheck.enableUrl}），将回退 Tunnel API。`,
        );
      }
    }

    syncAdcFile(
      rt.paths,
      auth.refresh,
      resolveColabOAuthClient(this.cfg),
      usePublicApi ? quotaProjectId : "colab-cli",
    );

    // Fast path: if this account already has a booted remote VM in sessions.json
    // and only the local SSH tunnel dropped, try re-opening the tunnel directly
    // before spending extra SSH sessions on probes / re-uploads / boot_llama.py.
    if (rt.hasRemoteVm && hasLocalSessionEntry(rt.paths, rt.identity.sessionName)) {
      rt.bootStage = "reconnecting_ssh_tunnel";
      this.persist(rt);
      try {
        await this.ensureTunnelHealthy(rt, usePublicApi, signal);
        rt.state = "running";
        rt.bootStage = "ready";
        rt.lastError = "";
        rt.lastActiveAt = Date.now();
        this.persist(rt);
        this.log("info", `[${rt.identity.sessionName}] Reconnected SSH tunnel to live llama-server.`);
        return;
      } catch (e) {
        this.log(
          "warn",
          `[${rt.identity.sessionName}] Fast tunnel reconnect failed (${truncateText(String(e), 120)}); falling back to full session check.`,
        );
      }
    }

    const alive = await this.hasLiveRemoteSession(rt, { ...auth, access: accessToken }, usePublicApi, signal);
    if (!alive) {
      const targetGpu = this.cfg.gpu;
      const allowFallback = this.isOptionEnabled(OPTION_FALLBACK_L4, true);
      const nowMs = Date.now();
      const candidates: Array<"G4" | "A100" | "L4" | "H100"> = [];
      const targetCooldown = this.gpuCooldownUntil.get(targetGpu) ?? 0;
      if (targetGpu === "L4" || !allowFallback || nowMs >= targetCooldown) {
        candidates.push(targetGpu);
      } else {
        this.log(
          "info",
          `[${rt.identity.sessionName}] Skipping ${targetGpu} (${Math.ceil((targetCooldown - nowMs) / 1000)}s cooldown left after recent resource_exhausted); going straight to L4.`,
        );
      }
      if (allowFallback && !candidates.includes("L4")) {
        candidates.push("L4");
      }

      let allocated = false;
      let lastAllocErr: unknown = null;
      for (let i = 0; i < candidates.length; i++) {
        const gpu = candidates[i];
        const maxAttempts = gpu === "L4" ? 2 : 1;
        for (let attempt = 1; attempt <= maxAttempts; attempt++) {
          rt.bootStage =
            gpu === targetGpu
              ? `allocating_${gpu}${attempt > 1 ? `_retry${attempt}` : ""}`
              : `allocating_${gpu}_fallback${attempt > 1 ? `_retry${attempt}` : ""}`;
          this.persist(rt);
          this.log(
            "info",
            `[${rt.identity.sessionName}] Allocating Colab ${gpu} (attempt ${attempt}/${maxAttempts}, publicApi=${usePublicApi})...`,
          );
          try {
            await colabNewGpu(rt.paths, rt.identity.sessionName, gpu, this.cfg, signal, usePublicApi);
            this.gpuCooldownUntil.delete(gpu);
            rt.gpuAllocated = gpu;
            allocated = true;
            break;
          } catch (err) {
            lastAllocErr = err;
            if (signal.aborted) throw err;
            // Only stop fallback if account genuinely already holds an active remote assignment.
            let hasActive = false;
            if (accessToken) {
              try {
                const list = await fetchAssignments(accessToken, this.cfg.proxyUrl, signal);
                hasActive = list.length > 0;
              } catch {
                // Ignore probe failure and continue fallback.
              }
            }
            if (hasActive) {
              throw err;
            }
            const msg = err instanceof Error ? err.message : String(err);
            if (/429|RATE_LIMIT_EXCEEDED|Quota exceeded/i.test(msg)) {
              throw new Error(
                "Colab Public API 创建实例触发每分钟限流 (429)，请等待约 30–60 秒后重试。",
              );
            }
            if (gpu !== "L4" && /precondition|resource_exhausted|503|capacity|超时/i.test(msg)) {
              // Avoid wasting ~36s on an exhausted flagship GPU on every retry for 10 minutes.
              this.gpuCooldownUntil.set(gpu, Date.now() + 10 * 60_000);
            }
            this.log(
              "warn",
              `[${rt.identity.sessionName}] ${gpu} attempt ${attempt}/${maxAttempts} failed (${truncateText(msg, 120)}).`,
            );
            if (attempt < maxAttempts) {
              await sleep(2500, signal);
            }
          }
        }
        if (allocated) break;
      }
      if (!allocated) throw lastAllocErr ?? new Error("无法分配任何可用的 Colab GPU");
      rt.hasRemoteVm = true;
      rt.startedAt = Date.now();
      this.persist(rt);
    } else {
      this.log("info", `[${rt.identity.sessionName}] Reusing live Colab session.`);
      rt.hasRemoteVm = true;
      rt.startedAt ??= Date.now();
    }

    rt.bootStage = "uploading_boot_script";
    this.persist(rt);
    await colabUploadBootScript(
      rt.paths,
      rt.identity.sessionName,
      this.bootScriptPath,
      this.cfg,
      signal,
      usePublicApi,
    );

    rt.bootStage = "starting_llama_server";
    this.persist(rt);
    const enableVision = this.isOptionEnabled(OPTION_ENABLE_VISION, true);
    const enableThinking = this.isOptionEnabled(OPTION_ENABLE_THINKING, true);
    const remoteCmd = buildBootScriptRemoteCommand(this.cfg, { enableVision, enableThinking });
    const bootRes = await colabSshExec(rt.paths, rt.identity.sessionName, remoteCmd, this.cfg, {
      timeoutMs: this.cfg.bootTimeoutSec * 1000,
      signal,
      longRunning: true,
      usePublicApi,
      onStdoutLine: (line) => this.handleBootEventLine(rt, line),
    });

    if (bootRes.aborted) throw new DOMException("Colab boot aborted", "AbortError");
    if (bootRes.timedOut) {
      throw new Error(`启动 llama-server 超时 (${this.cfg.bootTimeoutSec}s, stage=${rt.bootStage})`);
    }
    if (bootRes.exitCode !== 0) {
      const detail = truncateText(`${bootRes.stderr}\n${bootRes.stdout}`, 360);
      throw new Error(`boot_llama.py 失败 (exit ${bootRes.exitCode}): ${detail}`);
    }

    rt.bootStage = "opening_ssh_tunnel";
    this.persist(rt);
    await this.ensureTunnelHealthy(rt, usePublicApi, signal);

    rt.state = "running";
    rt.bootStage = "ready";
    rt.lastError = "";
    rt.lastActiveAt = Date.now();
    this.persist(rt);
    this.log(
      "info",
      `[${rt.identity.sessionName}] Ready on 127.0.0.1:${rt.identity.localPort} (${rt.gpuAllocated}, ${rt.quantLoaded}, ctx=${rt.ctxLoaded}).`,
    );
  }

  async releaseAccount(
    identity: AccountIdentity,
    paths: AccountPaths,
    reason: string,
    signal?: AbortSignal,
  ): Promise<{ ok: boolean; detail: string }> {
    const rt = this.getOrCreate(identity, paths);
    if (rt.stopPromise) return rt.stopPromise;

    const doStop = async (): Promise<{ ok: boolean; detail: string }> => {
      this.clearIdleTimer(rt);
      const inflight = rt.bootPromise;
      if (rt.bootAbort) {
        try {
          rt.bootAbort.abort(new Error(`Released (${reason})`));
        } catch {
          // Ignore.
        }
      }
      if (inflight) {
        await Promise.race([inflight.catch(() => {}), sleep(5000, signal).catch(() => {})]);
      }

      if (rt.tunnel) {
        rt.tunnel.kill();
        rt.tunnel = null;
      }
      const persisted = readPersistedState(rt.paths);
      if (persisted?.tunnelPid && isProcessAlive(persisted.tunnelPid)) {
        killPidQuietly(persisted.tunnelPid);
      }

      rt.state = "stopping";
      this.persist(rt);

      let stopRes: { ok: boolean; detail: string };
      try {
        // Tunnel API stop works for both legacy and Public API runtimes without requiring GCP project header.
        stopRes = await colabStop(rt.paths, rt.identity.sessionName, this.cfg, signal, false);
      } catch (e) {
        stopRes = { ok: false, detail: e instanceof Error ? e.message : String(e) };
      }

      rt.state = "idle";
      rt.bootStage = "";
      rt.gpuAllocated = "";
      rt.quantLoaded = "";
      rt.ctxLoaded = 0;
      rt.startedAt = null;
      rt.slotReserved = false;
      rt.hasRemoteVm = false;
      rt.tunnel = null;
      if (stopRes.ok) rt.lastError = "";
      this.persist(rt);

      this.log(
        stopRes.ok ? "info" : "warn",
        `[${rt.identity.sessionName}] Release (${reason}): ok=${stopRes.ok} ${stopRes.detail}`,
      );
      return stopRes;
    };

    rt.stopPromise = doStop().finally(() => {
      rt.stopPromise = null;
    });
    return rt.stopPromise;
  }

  formatStatusDisplay(rt: AccountRuntime): string {
    if (rt.state === "booting") {
      const elapsedSec = rt.bootStartedAt ? Math.max(0, Math.round((Date.now() - rt.bootStartedAt) / 1000)) : 0;
      const elapsedPart = elapsedSec > 0 ? `已耗时 ${elapsedSec}s · ` : "";
      return `启动中 · ${rt.bootStage || "starting"} (${elapsedPart}${rt.activeStreams} req)`;
    }
    if (rt.state === "stopping") {
      return "正在释放 GPU…";
    }
    if (rt.state === "running") {
      const tag = [rt.gpuAllocated || this.cfg.gpu, rt.quantLoaded, rt.ctxLoaded ? `${Math.round(rt.ctxLoaded / 1024)}K` : ""]
        .filter(Boolean)
        .join(" · ");
      if (rt.activeStreams > 0) {
        return `运行中 (${tag}) · ${rt.activeStreams} 个活跃请求`;
      }
      const remSec = Math.max(
        0,
        Math.ceil((this.cfg.idleTimeoutSec * 1000 - (Date.now() - rt.lastActiveAt)) / 1000),
      );
      const remMin = Math.floor(remSec / 60);
      const remS = remSec % 60;
      return `运行中 (${tag}) · ${remMin}m${remS}s 后空闲自动释放`;
    }
    if (rt.state === "error" && rt.lastError) {
      return `已停止 · 上次错误: ${truncateText(rt.lastError, 100)}`;
    }
    return "已停止 (0 CU/h · 发消息自动按需拉起)";
  }
}
