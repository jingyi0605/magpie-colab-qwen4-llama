export const PROVIDER_ID = "colab-qwen4-llama" as const;

export const OPTION_FALLBACK_L4 = "fallback_l4" as const;
export const OPTION_ENABLE_VISION = "enable_vision" as const;
export const OPTION_ENABLE_THINKING = "enable_thinking" as const;

export const ACTION_RELEASE_GPU = "release-gpu" as const;
export const ACTION_WARM_START = "warm-start" as const;

export const REMOTE_LLAMA_PORT = 18080;
export const REMOTE_BOOT_SCRIPT_UPLOAD_PATH = "content/boot_llama.py";
export const REMOTE_BOOT_SCRIPT_ABS_PATH = "/content/boot_llama.py";

// Google Colab OAuth endpoints & scopes (client_id / client_secret resolved at runtime
// from google-colab-cli's bundled oauth_config.json or plugin options — zero hardcoded secrets).
export const COLAB_OAUTH_AUTH_URI = "https://accounts.google.com/o/oauth2/auth";
export const COLAB_OAUTH_TOKEN_URI = "https://oauth2.googleapis.com/token";
export const COLAB_OAUTH_USERINFO_URI = "https://www.googleapis.com/oauth2/v3/userinfo";
export const COLAB_OAUTH_REDIRECT_URI =
  "https://sdk.cloud.google.com/applicationdefaultauthcode.html";

export const COLAB_OAUTH_SCOPES = [
  "openid",
  "https://www.googleapis.com/auth/userinfo.profile",
  "https://www.googleapis.com/auth/userinfo.email",
  "https://www.googleapis.com/auth/cloud-platform",
  "https://www.googleapis.com/auth/colaboratory",
  "https://www.googleapis.com/auth/drive.file",
] as const;

export const COLAB_CCU_INFO_URL =
  "https://colab.research.google.com/tun/m/ccu-info?authuser=0";
export const COLAB_ASSIGNMENTS_URL =
  "https://colab.research.google.com/tun/m/assignments?authuser=0";
export const COLAB_CLIENT_AGENT = "colab-cli";

export type GpuPreference = "G4" | "A100" | "L4" | "H100";

export interface ColabOAuthClient {
  clientId: string;
  clientSecret: string;
  authUri: string;
  tokenUri: string;
  source: string;
}

export interface PluginConfig {
  gpu: GpuPreference;
  idleTimeoutSec: number;
  maxActiveVm: number;
  basePort: number;
  bootTimeoutSec: number;
  modelRepo: string;
  modelAlias: string;
  g4Quant: string;
  g4CtxSize: number;
  l4Quant: string;
  l4CtxSize: number;
  sshKeyPath: string;
  colabBin: string;
  quotaProjectId: string;
  usePublicApi: boolean;
  proxyUrl: string;
  oauthClientId: string;
  oauthClientSecret: string;
}

export interface ColabAuth {
  type: "oauth";
  refresh: string;
  access: string;
  expires: number;
  accountId?: string;
  uid?: string;
  email?: string;
  xdgSlug?: string;
  localPort?: number;
  sessionName?: string;
  quotaProjectId?: string;
  [key: string]: unknown;
}

export interface AccountIdentity {
  accountKey: string;
  xdgSlug: string;
  localPort: number;
  sessionName: string;
  email: string;
  uid: string;
  quotaProjectId: string;
}

export interface AccountPaths {
  rootDir: string;
  configDir: string;
  dataDir: string;
  homeDir: string;
  colabConfigDir: string;
  adcFile: string;
  sessionsFile: string;
  stateFile: string;
  quotaProjectFile: string;
  managedSshKeyFile: string;
}

export type RuntimeLifecycleState = "idle" | "booting" | "running" | "stopping" | "error";

export interface PersistedRuntimeState {
  xdgSlug: string;
  sessionName: string;
  localPort: number;
  email: string;
  state: RuntimeLifecycleState;
  active: boolean;
  tunnelPid: number | null;
  lastActiveAt: number;
  startedAt: number | null;
  gpuAllocated: string;
  quantLoaded: string;
  ctxLoaded: number;
  hasRemoteVm: boolean;
  bootStage: string;
  lastError: string;
  updatedAt: number;
}

export interface BootEvent {
  stage: string;
  detail?: string;
  gpu?: string;
  quant?: string;
  ctx?: number;
  vram_mb?: number;
  [key: string]: unknown;
}

export interface CcuInfo {
  currentBalance: number;
  consumptionRateHourly: number;
  assignmentsCount: number;
  eligibleGpus: string[];
}

export interface ColabAssignment {
  endpoint?: string;
  accelerator?: string;
  variant?: string;
  shape?: string;
  [key: string]: unknown;
}

export interface ProviderModelConfig {
  name: string;
  id?: string;
  limit?: { context?: number; input?: number; output?: number };
  reasoning?: boolean;
  tool_call?: boolean;
  attachment?: boolean;
  modalities?: { input?: string[]; output?: string[] };
  variants?: Record<string, Record<string, unknown>>;
}

export interface ProviderConfig {
  name: string;
  npm: string;
  api: string;
  website?: string;
  models: Record<string, ProviderModelConfig>;
  [key: string]: unknown;
}

export interface OpenCodeProvider {
  id: string;
  name: string;
  npm?: string;
  api?: string;
  models: Record<string, Record<string, unknown>>;
  [key: string]: unknown;
}

export interface ProviderOption {
  key: string;
  label: string;
  description?: string;
  default?: boolean;
  labels?: Record<string, string>;
  descriptions?: Record<string, string>;
  placement?: "top";
}

export interface UsageWindow {
  name: string;
  display?: string;
  balance?: number | null;
  unit?: string;
  aside?: boolean;
}

export interface UsageAction {
  id: string;
  label: string;
  labels?: Record<string, string>;
  confirm?: string;
  confirms?: Record<string, string>;
}

export interface UsageResult {
  plan?: string;
  user?: string;
  balance?: string;
  error?: string;
  signIn?: "expired" | "kept" | "renewed";
  windows?: UsageWindow[];
  actions?: UsageAction[];
}

export interface ActionResult {
  message?: string;
  messages?: Record<string, string>;
  url?: string;
}

export interface OAuthAuthorizeResult {
  url: string;
  instructions: string;
  method: "code" | "auto";
  callback: (
    code?: string,
    opts?: { signal?: AbortSignal },
  ) => Promise<
    | ({ type: "success" } & Record<string, unknown>)
    | { type: "failed"; error?: string }
  >;
}

export interface OAuthMethod {
  type: "oauth";
  label: string;
  labels?: Record<string, string>;
  authorize: (
    inputs?: Record<string, string>,
    opts?: { signal?: AbortSignal },
  ) => Promise<OAuthAuthorizeResult | { type: "failed"; error?: string }>;
}

export interface LoaderResult {
  baseURL?: string;
  apiKey?: string;
  headers?: Record<string, string>;
  fetch?: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
}

export interface MagpieApi {
  option(provider: string, key: string): boolean;
  options(provider: string): Record<string, boolean>;
  account(provider: string): string;
  cardActions?: boolean;
}

export interface PluginInput {
  client?: {
    auth?: {
      set?: (opts: {
        path: { id: string };
        body: Record<string, unknown>;
      }) => Promise<{ data: unknown }>;
    };
    app?: {
      log?: (opts: {
        body: { service?: string; level?: string; message: string };
      }) => Promise<{ data: unknown }>;
    };
  };
  directory?: string;
  magpie?: MagpieApi;
}

export interface AuthHook {
  provider: string;
  methods: OAuthMethod[];
  loader?: (
    getAuth: () => Promise<ColabAuth | undefined>,
    provider: OpenCodeProvider,
  ) => Promise<LoaderResult>;
  refresh?: (
    auth: ColabAuth,
    provider: string,
  ) => Promise<Partial<ColabAuth> | undefined | void>;
  refreshLead?: number;
  keepAlive?: boolean;
  usage?: (
    getAuth: () => Promise<ColabAuth | undefined>,
    provider: OpenCodeProvider,
    opts?: { signal?: AbortSignal; printOnly?: boolean; asked?: boolean },
  ) => Promise<UsageResult>;
  action?: (
    getAuth: () => Promise<ColabAuth | undefined>,
    provider: OpenCodeProvider,
    ctx: { id: string; signal?: AbortSignal },
  ) => Promise<ActionResult>;
  options?: ProviderOption[];
  same?: (a: ColabAuth, b: ColabAuth) => boolean | undefined;
  maxConcurrency?: number;
  maxAccounts?: number;
}

export interface PluginHooks {
  config?: (cfg: { provider?: Record<string, ProviderConfig> }) => Promise<void> | void;
  auth?: AuthHook;
}

export class HttpStatusError extends Error {
  status: number;
  code: string;
  constructor(status: number, message: string, code = "server_error") {
    super(message);
    this.name = "HttpStatusError";
    this.status = status;
    this.code = code;
  }
}

export class SignInExpiredError extends Error {
  signIn: "expired" = "expired";
  constructor(message: string) {
    super(message);
    this.name = "SignInExpiredError";
  }
}
