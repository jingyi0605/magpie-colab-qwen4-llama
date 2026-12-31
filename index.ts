import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  allocateOrGetPort,
  computeSessionName,
  computeSlug,
  ensureAccountLayout,
  getAccountPaths,
  pluginDataRoot,
  resolveAccountIdentity,
  syncAdcFile,
  writeCachedQuotaProject,
} from "./accounts.ts";
import { resolveConfig, truncateText } from "./config.ts";
import {
  createAuthorizeSession,
  discoverQuotaProject,
  exchangeCodeForTokens,
  fetchCcuInfo,
  fetchUserInfo,
  refreshAccessToken,
  resolveColabOAuthClient,
} from "./oauth.ts";
import { RuntimeManager } from "./runtime.ts";
import {
  ACTION_RELEASE_GPU,
  ACTION_WARM_START,
  HttpStatusError,
  OPTION_ENABLE_THINKING,
  OPTION_ENABLE_VISION,
  OPTION_FALLBACK_L4,
  PROVIDER_ID,
  SignInExpiredError,
  type ActionResult,
  type ColabAuth,
  type PluginHooks,
  type PluginInput,
  type UsageAction,
  type UsageResult,
  type UsageWindow,
} from "./types.ts";

const PLUGIN_DIR = path.dirname(fileURLToPath(import.meta.url));

function makeOpenAiErrorResponse(status: number, message: string, code = "server_error"): Response {
  return new Response(
    JSON.stringify({
      error: {
        message,
        type: status === 503 ? "service_unavailable" : "server_error",
        code,
      },
    }),
    { status, headers: { "content-type": "application/json; charset=utf-8" } },
  );
}

function wrapStreamingResponse(
  res: Response,
  release: () => void,
  signal?: AbortSignal | null,
): Response {
  const headers = new Headers(res.headers);
  if (res.status === 401 && !headers.has("x-magpie-sign-in")) {
    headers.set("x-magpie-sign-in", "kept");
  }
  if (!res.body) {
    release();
    return new Response(null, { status: res.status, statusText: res.statusText, headers });
  }

  headers.delete("content-length");
  headers.delete("content-encoding");

  const reader = res.body.getReader();
  const onAbort = () => {
    void reader.cancel().catch(() => {});
    release();
  };
  if (signal) {
    if (signal.aborted) onAbort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }

  const cleanup = () => {
    if (signal) signal.removeEventListener("abort", onAbort);
    release();
  };

  const wrappedBody = new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const { done, value } = await reader.read();
        if (done) {
          cleanup();
          try {
            controller.close();
          } catch {
            // Already closed.
          }
          return;
        }
        if (value && value.byteLength > 0) controller.enqueue(value);
      } catch (err) {
        cleanup();
        try {
          controller.error(err);
        } catch {
          // Already closed.
        }
      }
    },
    async cancel(reason) {
      try {
        await reader.cancel(reason);
      } catch {
        // Ignore.
      } finally {
        cleanup();
      }
    },
  });

  return new Response(wrappedBody, { status: res.status, statusText: res.statusText, headers });
}

const server = async (
  input: PluginInput = {},
  rawOptions?: Record<string, unknown>,
): Promise<PluginHooks> => {
  const cfg = resolveConfig(rawOptions);
  const dataRoot = pluginDataRoot(input.directory);

  const log = (level: "info" | "warn" | "error", message: string) => {
    const line = `[colab-qwen4-llama] ${message}`;
    if (input.client?.app?.log) {
      void input.client.app.log({ body: { service: PROVIDER_ID, level, message } }).catch(() => {});
    }
    if (level === "error") console.error(line);
    else console.log(line);
  };

  const runtimeManager = new RuntimeManager({
    cfg,
    dataRoot,
    pluginDir: PLUGIN_DIR,
    magpie: input.magpie,
    log,
  });

  const buildCardActions = (): UsageAction[] | undefined => {
    if (input.magpie?.cardActions !== true) return undefined;
    return [
      {
        id: ACTION_WARM_START,
        label: "Start GPU Now",
        labels: { zh: "预启动 GPU", "zh-TW": "預啟動 GPU" },
      },
      {
        id: ACTION_RELEASE_GPU,
        label: "Release GPU Now",
        labels: { zh: "立即释放 GPU", "zh-TW": "立即釋放 GPU" },
        confirm: "Immediately stop this account's Colab GPU runtime and stop compute unit billing?",
        confirms: {
          zh: "确认立即释放当前账号的 Colab GPU 运行时并停止消耗计算单元？",
          "zh-TW": "確認立即釋放目前帳號的 Colab GPU 執行階段並停止消耗計算單元？",
        },
      },
    ];
  };

  return {
    config: async (magpieCfg) => {
      magpieCfg.provider ??= {};
      magpieCfg.provider[PROVIDER_ID] ??= {
        name: "Colab Qwen4 (llama.cpp)",
        npm: "@ai-sdk/openai-compatible",
        api: `http://127.0.0.1:${cfg.basePort}/v1`,
        website: "https://colab.research.google.com",
        models: {
          [cfg.modelAlias]: {
            name: "Qwen4 35B-A3B (Colab G4/L4)",
            id: cfg.modelAlias,
            limit: { context: cfg.g4CtxSize, output: 32768 },
            reasoning: true,
            tool_call: true,
            attachment: true,
            modalities: { input: ["text", "image"], output: ["text"] },
          },
        },
      };
    },

    auth: {
      provider: PROVIDER_ID,
      keepAlive: true,
      refreshLead: 300_000,
      maxAccounts: cfg.maxActiveVm,
      maxConcurrency: 2,

      options: [
        {
          key: OPTION_FALLBACK_L4,
          label: "Fallback to L4 if G4 unavailable",
          description:
            "If G4 (96GB) is unavailable, automatically allocate L4 (24GB) with UD-Q3_K_XL and 32K context.",
          default: true,
          placement: "top",
          labels: { zh: "G4 不可用时自动降级 L4", "zh-TW": "G4 不可用時自動降級 L4" },
          descriptions: {
            zh: "若当前时段 G4 (96GB) 紧缺，自动改申请 L4 (24GB) 并切到 UD-Q3_K_XL + 32K 防止爆显存。",
            "zh-TW": "若目前時段 G4 (96GB) 緊缺，自動改申請 L4 (24GB) 並切到 UD-Q3_K_XL + 32K 防止爆顯存。",
          },
        },
        {
          key: OPTION_ENABLE_VISION,
          label: "Enable Vision (mmproj-BF16)",
          description: "Load mmproj-BF16.gguf (~900 MB) so image inputs work without 500 errors.",
          default: true,
          placement: "top",
          labels: { zh: "开启多模态视觉 (mmproj)", "zh-TW": "開啟多模態視覺 (mmproj)" },
          descriptions: {
            zh: "加载 mmproj-BF16.gguf（约 900 MB），支持 Agent 发送图片不报 500 错误。",
            "zh-TW": "載入 mmproj-BF16.gguf（約 900 MB），支援 Agent 傳送圖片不報 500 錯誤。",
          },
        },
        {
          key: OPTION_ENABLE_THINKING,
          label: "Enable Thinking Mode",
          description: "Enable Qwen4 native reasoning/thinking output.",
          default: true,
          placement: "top",
          labels: { zh: "开启深度思考模式", "zh-TW": "開啟深度思考模式" },
          descriptions: {
            zh: "开启 Qwen4 原生思考链（关闭后更适合纯快速直出）。",
            "zh-TW": "開啟 Qwen4 原生思考鏈（關閉後更適合純快速直出）。",
          },
        },
      ],

      same: (a, b) => {
        if (typeof a?.uid === "string" && a.uid && typeof b?.uid === "string" && b.uid) {
          return a.uid === b.uid;
        }
        const ea = (a?.email ?? a?.accountId ?? "").toString().trim().toLowerCase();
        const eb = (b?.email ?? b?.accountId ?? "").toString().trim().toLowerCase();
        if (ea && eb) return ea === eb;
        return undefined;
      },

      methods: [
        {
          type: "oauth",
          label: "Sign in with Google (Colab OOB)",
          labels: {
            zh: "使用 Google 账号登录 (Colab OOB)",
            "zh-TW": "使用 Google 帳號登入 (Colab OOB)",
          },
          authorize: async () => {
            let session;
            try {
              session = createAuthorizeSession(cfg);
            } catch (err) {
              const message = err instanceof Error ? err.message : String(err);
              return { type: "failed", error: truncateText(message, 480) };
            }
            return {
              url: session.url,
              instructions:
                "在浏览器打开上方 Google 登录链接，用你的 Google AI Ultra 账号同意 Colab 权限后，将授权码（或完整回调 URL）粘贴回此窗口。",
              method: "code",
              callback: async (rawCode = "", { signal } = {}) => {
                try {
                  const oauthClient = resolveColabOAuthClient(cfg);
                  const tokens = await exchangeCodeForTokens(
                    rawCode,
                    cfg,
                    signal,
                    session.codeVerifier,
                  );
                  const profile = await fetchUserInfo(tokens.access, cfg.proxyUrl, signal);
                  const email = profile.email || profile.sub;
                  const uid = profile.sub || profile.email;
                  const xdgSlug = computeSlug(uid, email, PROVIDER_ID);
                  const localPort = allocateOrGetPort(dataRoot, xdgSlug, cfg.basePort);
                  const sessionName = computeSessionName(xdgSlug);
                  const paths = getAccountPaths(dataRoot, xdgSlug);
                  ensureAccountLayout(paths);
                  const discoveredProject =
                    cfg.quotaProjectId.trim() ||
                    (await discoverQuotaProject(tokens.access, cfg.proxyUrl, signal));
                  if (discoveredProject) {
                    writeCachedQuotaProject(paths, discoveredProject);
                  }
                  syncAdcFile(paths, tokens.refresh ?? "", oauthClient, discoveredProject || "colab-cli");

                  log(
                    "info",
                    `Signed in Google Colab account ${email} (port=${localPort}, session=${sessionName}, project=${discoveredProject || "none"}).`,
                  );
                  return {
                    type: "success",
                    refresh: tokens.refresh,
                    access: tokens.access,
                    expires: tokens.expires,
                    accountId: email,
                    uid,
                    email,
                    xdgSlug,
                    localPort,
                    sessionName,
                    ...(discoveredProject ? { quotaProjectId: discoveredProject } : {}),
                  };
                } catch (err) {
                  const message = err instanceof Error ? err.message : String(err);
                  return { type: "failed", error: truncateText(message, 480) };
                }
              },
            };
          },
        },
      ],

      async refresh(auth: ColabAuth) {
        if (auth?.type !== "oauth" || !auth.refresh) {
          throw new SignInExpiredError("缺少 OAuth refresh token，请重新登录。");
        }
        const oauthClient = resolveColabOAuthClient(cfg);
        const refreshed = await refreshAccessToken(auth.refresh, cfg);
        const accountKey = input.magpie?.account(PROVIDER_ID) ?? PROVIDER_ID;
        const { identity, paths } = resolveAccountIdentity(auth, accountKey, dataRoot, cfg, oauthClient);
        syncAdcFile(paths, refreshed.refresh ?? auth.refresh, oauthClient, identity.quotaProjectId || "colab-cli");
        return {
          access: refreshed.access,
          expires: refreshed.expires,
          ...(refreshed.refresh ? { refresh: refreshed.refresh } : {}),
        };
      },

      async loader(getAuth) {
        return {
          apiKey: "colab-local",
          baseURL: `http://127.0.0.1:${cfg.basePort}/v1`,
          async fetch(url, init) {
            const auth = await getAuth();
            if (!auth || auth.type !== "oauth" || !auth.refresh) {
              throw new SignInExpiredError("Google Colab 账号未登录。");
            }
            const accountKey = input.magpie?.account(PROVIDER_ID) ?? PROVIDER_ID;
            const { identity, paths } = resolveAccountIdentity(auth, accountKey, dataRoot, cfg);
            const { runtime, release } = runtimeManager.acquireStream(identity, paths);
            const signal = init?.signal ?? undefined;

            try {
              const localPort = await runtimeManager.ensureReady(runtime, auth, signal);
              const parsed = new URL(typeof url === "string" || url instanceof URL ? String(url) : url.url);
              const targetUrl = `http://127.0.0.1:${localPort}${parsed.pathname}${parsed.search}`;

              const reqHeaders = new Headers(init?.headers);
              reqHeaders.delete("x-magpie-effort");

              const upstreamRes = await fetch(targetUrl, {
                ...init,
                headers: reqHeaders,
                signal,
              });
              return wrapStreamingResponse(upstreamRes, release, signal);
            } catch (err) {
              release();
              if (err instanceof HttpStatusError) {
                return makeOpenAiErrorResponse(err.status, err.message, err.code);
              }
              if (err instanceof SignInExpiredError) throw err;
              if (signal?.aborted || (err as { name?: string })?.name === "AbortError") throw err;
              const msg = err instanceof Error ? err.message : String(err);
              return makeOpenAiErrorResponse(503, `Colab GPU runtime error: ${truncateText(msg, 400)}`);
            }
          },
        };
      },

      async usage(getAuth, _provider, opts): Promise<UsageResult> {
        const auth = await getAuth();
        if (!auth || auth.type !== "oauth" || !auth.access) {
          return { error: "Google Colab 账号未登录。", signIn: "expired", windows: [] };
        }
        const accountKey = input.magpie?.account(PROVIDER_ID) ?? PROVIDER_ID;
        const { identity, paths } = resolveAccountIdentity(auth, accountKey, dataRoot, cfg);
        const rt = runtimeManager.getSnapshot(identity, paths);
        const actions = buildCardActions();
        const runtimeDisplay = runtimeManager.formatStatusDisplay(rt);

        const queryCcu = async () => {
          try {
            return await fetchCcuInfo(auth.access, cfg.proxyUrl, opts?.signal);
          } catch (firstErr) {
            if (!(firstErr instanceof SignInExpiredError) || !auth.refresh) throw firstErr;
            const oauthClient = resolveColabOAuthClient(cfg);
            const refreshed = await refreshAccessToken(auth.refresh, cfg, opts?.signal);
            syncAdcFile(paths, refreshed.refresh ?? auth.refresh, oauthClient, identity.quotaProjectId || "colab-cli");
            if (input.client?.auth?.set) {
              await input.client.auth
                .set({
                  path: { id: PROVIDER_ID },
                  body: {
                    ...auth,
                    access: refreshed.access,
                    expires: refreshed.expires,
                    ...(refreshed.refresh ? { refresh: refreshed.refresh } : {}),
                  },
                })
                .catch(() => {});
            }
            return fetchCcuInfo(refreshed.access, cfg.proxyUrl, opts?.signal);
          }
        };

        try {
          const ccu = await queryCcu();
          const cuText = `${ccu.currentBalance.toFixed(1)} CU`;
          const burnText =
            ccu.consumptionRateHourly > 0
              ? `${cuText} (~${ccu.consumptionRateHourly.toFixed(2)} CU/h · ${ccu.assignmentsCount} active)`
              : `${cuText} (0.00 CU/h · ${ccu.assignmentsCount} active)`;

          const windows: UsageWindow[] = [
            { name: "Compute Units", balance: ccu.currentBalance, unit: "CU", display: burnText },
            { name: "GPU Runtime", aside: true, display: runtimeDisplay },
          ];
          return {
            plan: ccu.eligibleGpus.some((g) => /G4/i.test(g)) ? "Colab Ultra/Pro+ (G4)" : "Colab",
            user: identity.email || undefined,
            balance: cuText,
            windows,
            actions,
            signIn: "renewed",
          };
        } catch (err) {
          if (err instanceof SignInExpiredError) {
            return { user: identity.email || undefined, error: err.message, signIn: "expired", windows: [] };
          }
          const msg = err instanceof Error ? err.message : String(err);
          return {
            user: identity.email || undefined,
            windows: [
              { name: "Compute Units", aside: true, display: `CU 查询失败: ${truncateText(msg, 120)}` },
              { name: "GPU Runtime", aside: true, display: runtimeDisplay },
            ],
            actions,
            signIn: "kept",
          };
        }
      },

      async action(getAuth, _provider, { id, signal }): Promise<ActionResult> {
        const auth = await getAuth();
        if (!auth || auth.type !== "oauth" || !auth.refresh) {
          throw new Error("账号未登录。");
        }
        const accountKey = input.magpie?.account(PROVIDER_ID) ?? PROVIDER_ID;
        const { identity, paths } = resolveAccountIdentity(auth, accountKey, dataRoot, cfg);

        if (id === ACTION_RELEASE_GPU) {
          const res = await runtimeManager.releaseAccount(identity, paths, "user-card-action", signal);
          if (!res.ok) throw new Error(`释放 GPU 失败 (${identity.sessionName}): ${res.detail}`);
          return {
            message: `Released GPU runtime (${identity.sessionName}).`,
            messages: {
              zh: `已立即释放 Colab GPU 实例（${identity.sessionName}）。`,
              "zh-TW": `已立即釋放 Colab GPU 執行階段（${identity.sessionName}）。`,
            },
          };
        }

        if (id === ACTION_WARM_START) {
          const res = runtimeManager.startWarmStart(identity, paths, auth);
          if (res.alreadyRunning) {
            return {
              message: `GPU runtime already ${res.stage}.`,
              messages: {
                zh: `GPU 当前状态：${res.stage}，请刷新卡片查看进度。`,
                "zh-TW": `GPU 目前狀態：${res.stage}，請重新整理卡片查看進度。`,
              },
            };
          }
          return {
            message: `Started booting Colab GPU in background; refresh card to monitor progress.`,
            messages: {
              zh: `已在后台开始拉起 Colab GPU 并加载 Qwen4（约 1-2 分钟），可刷新卡片查看进度。`,
              "zh-TW": `已在背景開始拉起 Colab GPU 並載入 Qwen4（約 1-2 分鐘），可重新整理卡片查看進度。`,
            },
          };
        }

        throw new Error(`Unknown card action: ${id}`);
      },
    },
  };
};

export default {
  id: PROVIDER_ID,
  server,
};
