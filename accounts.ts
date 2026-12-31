import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  PROVIDER_ID,
  type AccountIdentity,
  type AccountPaths,
  type ColabAuth,
  type ColabOAuthClient,
  type PersistedRuntimeState,
  type PluginConfig,
} from "./types.ts";

interface PortsMap {
  [xdgSlug: string]: number;
}

export function pluginDataRoot(magpieDir?: string): string {
  const base =
    magpieDir && magpieDir.trim()
      ? magpieDir.trim()
      : path.join(os.homedir(), ".config", "magpie");
  return path.join(base, PROVIDER_ID);
}

export function ensureDir(dirPath: string, mode = 0o700): void {
  fs.mkdirSync(dirPath, { recursive: true, mode });
}

export function writeFileAtomic(filePath: string, content: string, mode = 0o600): void {
  const dir = path.dirname(filePath);
  ensureDir(dir, 0o700);
  const tmp = `${filePath}.tmp.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}`;
  fs.writeFileSync(tmp, content, { mode });
  try {
    fs.chmodSync(tmp, mode);
  } catch {
    // Ignore chmod failures on non-POSIX filesystems.
  }
  fs.renameSync(tmp, filePath);
}

export function readJsonSafe<T>(filePath: string): T | null {
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
  } catch {
    return null;
  }
}

export function computeSlug(uid: string, email: string, fallbackKey = PROVIDER_ID): string {
  const seed = (uid || email || fallbackKey).trim().toLowerCase();
  const hash8 = createHash("sha256").update(seed).digest("hex").slice(0, 8);
  const localPart = (email ? email.split("@")[0] : fallbackKey)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 14);
  return localPart ? `${localPart}-${hash8}` : `acct-${hash8}`;
}

export function computeSessionName(xdgSlug: string): string {
  const hash8 = createHash("sha256").update(xdgSlug).digest("hex").slice(0, 8);
  return `qwen4-${hash8}`;
}

export function allocateOrGetPort(
  dataRoot: string,
  xdgSlug: string,
  basePort: number,
  preferredPort?: number,
): number {
  const portsFile = path.join(dataRoot, "ports.json");
  const current: PortsMap = readJsonSafe<PortsMap>(portsFile) ?? {};
  const existing = current[xdgSlug];
  if (typeof existing === "number" && Number.isInteger(existing) && existing >= 1024 && existing <= 65535) {
    return existing;
  }
  const used = new Set<number>(
    Object.entries(current)
      .filter(([slug, port]) => slug !== xdgSlug && typeof port === "number")
      .map(([, port]) => port),
  );
  let chosen =
    typeof preferredPort === "number" &&
    Number.isInteger(preferredPort) &&
    preferredPort >= 1024 &&
    preferredPort <= 65535 &&
    !used.has(preferredPort)
      ? preferredPort
      : basePort;
  while (used.has(chosen) && chosen < 65000) chosen++;
  current[xdgSlug] = chosen;
  writeFileAtomic(portsFile, JSON.stringify(current, null, 2) + "\n", 0o600);
  return chosen;
}

export function getAccountPaths(dataRoot: string, xdgSlug: string): AccountPaths {
  const rootDir = path.join(dataRoot, "accounts", xdgSlug);
  const configDir = path.join(rootDir, "config");
  const dataDir = path.join(rootDir, "data");
  const homeDir = path.join(rootDir, "home");
  const colabConfigDir = path.join(configDir, "colab-cli");
  return {
    rootDir,
    configDir,
    dataDir,
    homeDir,
    colabConfigDir,
    adcFile: path.join(rootDir, "adc.json"),
    sessionsFile: path.join(rootDir, "sessions.json"),
    stateFile: path.join(rootDir, "runtime-state.json"),
    quotaProjectFile: path.join(rootDir, "quota-project.json"),
    managedSshKeyFile: path.join(rootDir, "colab_ed25519"),
  };
}

export function ensureSshKeyPath(paths: AccountPaths, cfg: PluginConfig): string {
  const configured = cfg.sshKeyPath.trim();
  if (configured) return configured;

  ensureDir(paths.rootDir, 0o700);
  const keyPath = paths.managedSshKeyFile;
  const pubPath = `${keyPath}.pub`;
  if (!fs.existsSync(keyPath) || !fs.existsSync(pubPath)) {
    const res = spawnSync(
      "ssh-keygen",
      ["-t", "ed25519", "-N", "", "-f", keyPath, "-C", "magpie-colab-qwen4-llama", "-q"],
      { stdio: ["ignore", "pipe", "pipe"], encoding: "utf8", timeout: 15_000 },
    );
    if (res.status !== 0) {
      throw new Error(`自动生成专用 SSH 密钥失败: ${(res.stderr || res.stdout || "").trim()}`);
    }
    try {
      fs.chmodSync(keyPath, 0o600);
      fs.chmodSync(pubPath, 0o644);
    } catch {
      // Non-fatal.
    }
  }
  return keyPath;
}

export function readCachedQuotaProject(paths: AccountPaths): string {
  const parsed = readJsonSafe<{ quotaProjectId?: unknown }>(paths.quotaProjectFile);
  return typeof parsed?.quotaProjectId === "string" ? parsed.quotaProjectId.trim() : "";
}

export function writeCachedQuotaProject(paths: AccountPaths, quotaProjectId: string): void {
  if (!quotaProjectId.trim()) return;
  writeFileAtomic(
    paths.quotaProjectFile,
    JSON.stringify({ quotaProjectId: quotaProjectId.trim(), updatedAt: Date.now() }, null, 2) + "\n",
    0o600,
  );
}

export function ensureAccountLayout(paths: AccountPaths): void {
  ensureDir(paths.rootDir, 0o700);
  ensureDir(paths.configDir, 0o700);
  ensureDir(paths.colabConfigDir, 0o700);
  ensureDir(paths.dataDir, 0o700);
  ensureDir(paths.homeDir, 0o700);

  // Silence colab-cli update banners in isolated config dir.
  const cliSettingsPath = path.join(paths.colabConfigDir, "settings.json");
  if (!fs.existsSync(cliSettingsPath)) {
    try {
      writeFileAtomic(cliSettingsPath, JSON.stringify({ enable_update_check: false }, null, 2) + "\n", 0o600);
    } catch {
      // Non-fatal.
    }
  }

  const homeConfigDir = path.join(paths.homeDir, ".config");
  ensureDir(homeConfigDir, 0o700);
  const linkPath = path.join(homeConfigDir, "colab-cli");
  try {
    const stat = fs.lstatSync(linkPath);
    if (!stat.isSymbolicLink() && !stat.isDirectory()) {
      fs.unlinkSync(linkPath);
      fs.symlinkSync(paths.colabConfigDir, linkPath, "dir");
    }
  } catch {
    try {
      fs.symlinkSync(paths.colabConfigDir, linkPath, "dir");
    } catch {
      ensureDir(linkPath, 0o700);
    }
  }
}

export function syncAdcFile(
  paths: AccountPaths,
  refreshToken: string,
  oauthClient: Pick<ColabOAuthClient, "clientId" | "clientSecret">,
  quotaProjectId = "colab-cli",
): void {
  if (!refreshToken) return;
  ensureAccountLayout(paths);
  const payload = {
    type: "authorized_user",
    client_id: oauthClient.clientId,
    client_secret: oauthClient.clientSecret,
    refresh_token: refreshToken,
    quota_project_id: quotaProjectId || "colab-cli",
  };
  const serialized = JSON.stringify(payload, null, 2) + "\n";
  try {
    if (fs.readFileSync(paths.adcFile, "utf8") === serialized) return;
  } catch {
    // Write fresh.
  }
  writeFileAtomic(paths.adcFile, serialized, 0o600);
}

export function resolveAccountIdentity(
  auth: ColabAuth,
  accountKey: string,
  dataRoot: string,
  cfg: PluginConfig,
  oauthClient?: Pick<ColabOAuthClient, "clientId" | "clientSecret">,
): { identity: AccountIdentity; paths: AccountPaths } {
  const email =
    (typeof auth.email === "string" && auth.email.trim()) ||
    (typeof auth.accountId === "string" && auth.accountId.trim()) ||
    "";
  const uid = typeof auth.uid === "string" ? auth.uid.trim() : "";
  const xdgSlug =
    typeof auth.xdgSlug === "string" && /^[a-z0-9][a-z0-9_-]{1,40}$/.test(auth.xdgSlug)
      ? auth.xdgSlug
      : computeSlug(uid, email, accountKey);
  const sessionName =
    typeof auth.sessionName === "string" && /^[a-zA-Z0-9_-]{2,48}$/.test(auth.sessionName)
      ? auth.sessionName
      : computeSessionName(xdgSlug);
  const preferredPort =
    typeof auth.localPort === "number" && Number.isInteger(auth.localPort)
      ? auth.localPort
      : undefined;
  const localPort = allocateOrGetPort(dataRoot, xdgSlug, cfg.basePort, preferredPort);
  const paths = getAccountPaths(dataRoot, xdgSlug);
  ensureAccountLayout(paths);
  const quotaProjectId =
    cfg.quotaProjectId.trim() ||
    (typeof auth.quotaProjectId === "string" ? auth.quotaProjectId.trim() : "") ||
    readCachedQuotaProject(paths);
  if (oauthClient && typeof auth.refresh === "string" && auth.refresh) {
    syncAdcFile(paths, auth.refresh, oauthClient, quotaProjectId);
  }
  return {
    identity: { accountKey, xdgSlug, localPort, sessionName, email, uid, quotaProjectId },
    paths,
  };
}

const SUBPROCESS_ENV_ALLOWLIST = [
  "PATH",
  "USER",
  "LOGNAME",
  "TMPDIR",
  "TEMP",
  "TMP",
  "LANG",
  "LC_ALL",
  "LC_CTYPE",
  "SSL_CERT_FILE",
  "REQUESTS_CA_BUNDLE",
  "HTTP_PROXY",
  "HTTPS_PROXY",
  "ALL_PROXY",
  "http_proxy",
  "https_proxy",
  "all_proxy",
  "NO_PROXY",
  "no_proxy",
  "SYSTEMROOT",
  "COMSPEC",
  "PATHEXT",
  "WINDIR",
  "APPDATA",
  "LOCALAPPDATA",
] as const;

export function buildColabEnv(paths: AccountPaths, cfg: PluginConfig): Record<string, string> {
  // Build a clean allowlisted environment so unrelated host/plugin variables
  // (e.g. Electron/Node/custom *_PROXY vars or host secrets) cannot break
  // Python DNS resolution or leak into colab/ssh subprocesses.
  const env: Record<string, string> = {};
  for (const key of SUBPROCESS_ENV_ALLOWLIST) {
    const val = process.env[key];
    if (typeof val === "string" && val.length > 0) env[key] = val;
  }
  if (!env.PATH) {
    env.PATH =
      process.platform === "win32"
        ? "C:\\Windows\\System32;C:\\Windows"
        : "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
  }
  env.HOME = paths.homeDir;
  env.XDG_CONFIG_HOME = paths.configDir;
  env.XDG_DATA_HOME = paths.dataDir;
  env.GOOGLE_APPLICATION_CREDENTIALS = paths.adcFile;
  env.COLAB_CLI_REQUEST_TIMEOUT = String(Math.max(30, Math.min(180, cfg.bootTimeoutSec)));
  env.PYTHONUNBUFFERED = "1";
  env.NO_COLOR = "1";
  env.TERM = "dumb";

  const proxy = cfg.proxyUrl.trim();
  const hasExistingProxy = Boolean(
    env.HTTPS_PROXY || env.https_proxy || env.HTTP_PROXY || env.http_proxy || env.ALL_PROXY || env.all_proxy,
  );
  if (proxy && proxy.toLowerCase() !== "direct" && !hasExistingProxy) {
    env.HTTP_PROXY = proxy;
    env.HTTPS_PROXY = proxy;
    env.http_proxy = proxy;
    env.https_proxy = proxy;
  }

  const noProxyParts = new Set(
    (env.NO_PROXY || env.no_proxy || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
  );
  noProxyParts.add("127.0.0.1");
  noProxyParts.add("localhost");
  noProxyParts.add("::1");
  const noProxy = Array.from(noProxyParts).join(",");
  env.NO_PROXY = noProxy;
  env.no_proxy = noProxy;
  return env;
}

export function readPersistedState(paths: AccountPaths): PersistedRuntimeState | null {
  return readJsonSafe<PersistedRuntimeState>(paths.stateFile);
}

export function writePersistedState(paths: AccountPaths, state: PersistedRuntimeState): void {
  writeFileAtomic(paths.stateFile, JSON.stringify(state, null, 2) + "\n", 0o600);
}

export function listAllPersistedStates(dataRoot: string): Array<{
  paths: AccountPaths;
  state: PersistedRuntimeState;
}> {
  const accountsDir = path.join(dataRoot, "accounts");
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(accountsDir, { withFileTypes: true });
  } catch {
    return [];
  }
  const results: Array<{ paths: AccountPaths; state: PersistedRuntimeState }> = [];
  for (const ent of entries) {
    if (!ent.isDirectory()) continue;
    const paths = getAccountPaths(dataRoot, ent.name);
    const state = readPersistedState(paths);
    if (state) results.push({ paths, state });
  }
  return results;
}
