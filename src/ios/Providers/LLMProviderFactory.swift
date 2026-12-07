import Foundation

/// Shared factory for creating LLMProvider instances from a ModelEntry.
/// Used by both the agent loop (AIChatViewModel) and minis-model-use offload bridge.
@MainActor
enum LLMProviderFactory {

    enum FactoryError: Error {
        case noInstance
        case noCredentials
        case voiceOnlyProvider
    }

    /// Create an LLMProvider for the given entry, looking up its ProviderInstance and credentials.
    /// - Parameter sessionId: the conversation this provider serves. Only used
    ///   by the OpenCode channel, where a request without one is a hard 400.
    ///   A call that belongs to no conversation passes
    ///   `OpenCodeChannel.oneOffSessionId()`.
    ///
    ///   [T-opencode-every-entry] Deliberately has no default: a `= nil`
    ///   default is how side paths ended up sending no id at all.
    ///
    ///   Prefer `makeProvider(for:resolveSessionId:)` for anything attached to a
    ///   live conversation: a fixed value here is captured once, and a draft's
    ///   promotion to a real session would not be picked up.
    static func makeProvider(for entry: ModelEntry, sessionId: String?) async throws -> any LLMProvider {
        try await makeProvider(for: entry, resolveSessionId: { sessionId })
    }

    /// Create an LLMProvider whose OpenCode session id is resolved **per
    /// request** rather than captured now.
    ///
    /// [T-opencode-dedicated-channel] This is the form every conversation
    /// should use. A provider outlives the draft→session promotion: a new chat
    /// builds its provider while `AIChatViewModel.sessionId` is still nil, and
    /// the real UUID only exists once `ensureSession()` persists the row on the
    /// first send. Capturing the id here left the FIRST turn of every new
    /// conversation with no `x-opencode-session` — a hard 400 from OpenCode Go,
    /// and cross-turn cache instability for anything that got past it.
    static func makeProvider(for entry: ModelEntry,
                             resolveSessionId: @escaping @Sendable () -> String?) async throws -> any LLMProvider {
        let store = ProviderConfigStore.shared
        guard let instance = store.instance(for: entry.providerInstanceId) else {
            throw FactoryError.noInstance
        }
        // [T-model-custom-params] / [T-opencode-dedicated-channel] One seam for
        // every OpenAI-family branch: the dedicated OpenCode channel, then the
        // entry's own overrides. Chained here rather than inside each `make*`
        // builder so the branches below cannot drift apart on which one
        // remembered to apply them.
        //
        // The channel is attached only for instances that belong to it, and it
        // installs a per-request hook rather than a snapshot header — see
        // `OpenCodeChannel.attach`.
        func finish(_ p: OpenAIProvider) -> OpenAIProvider {
            if instance.isOpenCodeChannel {
                OpenCodeChannel.attach(to: p, resolveSessionId: resolveSessionId)
            }
            return applyModelOverrides(p, entry: entry)
        }
        let openCode = finish
        switch instance.providerType {
        case .anthropic:
            return makeAnthropicProvider(instance: instance, model: entry.model)
        case .gemini:
            return await makeGeminiProvider(instance: instance, model: entry.model)
        case .openAI:
            return openCode(makeOpenAIProvider(instance: instance, model: entry.model))
        case .antigravity:
            return await makeAntigravityProvider(instance: instance, model: entry.model)
        case .openRouter:
            return openCode(makeOpenRouterProvider(instance: instance, model: entry.model))
        case .openAIResponses:
            return openCode(makeOpenAIResponsesProvider(instance: instance, model: entry.model))
        case .xAI:
            return openCode(makeXAIProvider(instance: instance, model: entry.model))
        case .kimiCode:
            return openCode(makeKimiProvider(instance: instance, model: entry.model))
        case .githubCopilot:
            return openCode(makeCopilotProvider(instance: instance, model: entry.model))
        case .workBuddy:
            return openCode(makeWorkBuddyProvider(instance: instance, model: entry.model))
        case .unsupported:
            throw FactoryError.voiceOnlyProvider
        }
    }

    /// Inject the instance's custom `User-Agent` into an OpenAI-family provider's
    /// `extraHeaders` (which every request builder applies — chat/responses/models/
    /// image). Only for custom-base OpenAI/Anthropic-compat instances that are NOT
    /// OAuth: Codex OAuth requires its own `codex_cli_rs/...` UA to be accepted, so
    /// we never clobber it. Merges into any existing extraHeaders (e.g. OpenRouter
    /// attribution). No-op when no custom UA is set → default UA unchanged.
    /// Called from inside each OpenAI-family builder so BOTH makeProvider() and
    /// AIChatViewModel.makeAgentProvider() (which calls the builders directly) apply it.
    /// [T-ios-azure-openai] Flip the provider into Azure mode (api-key header +
    /// Azure URL) for instances that opted in. No-op (and zero behavior change)
    /// when azureMode is off, so non-Azure OpenAI/Responses instances are unaffected.
    @discardableResult
    static func applyAzure(_ provider: OpenAIProvider, instance: ProviderInstance) -> OpenAIProvider {
        if instance.azureMode { provider.isAzure = true }
        return provider
    }

    // MARK: - OpenCode Go
    //
    // [T-opencode-dedicated-channel] The header injection that used to live
    // here (`openCodeSessionHeader` / `isOpenCodeBaseURL` /
    // `applyOpenCodeSession`) has MOVED to `OpenCodeChannel`, and changed
    // shape while moving.
    //
    // It is no longer a base-URL sniff that stamps `extraHeaders` at
    // construction. Two things were wrong with that and neither was fixable by
    // improving the sniff: a provider is built while a new chat is still a
    // draft, so the captured id was nil for the FIRST turn of every
    // conversation (a hard 400 from OpenCode Go, then cache instability); and
    // sniffing asks "does this URL look like OpenCode" when the question is
    // "did the user configure this instance as OpenCode", which a self-hosted
    // relay answers differently.
    //
    // Channel membership is now `ProviderInstance.isOpenCodeChannel`, and the
    // id is resolved per request through `perRequestHeaders`. See
    // `OpenCodeChannel` for the full rationale.

    /// [T-model-custom-params] Carry the entry's user overrides onto the
    /// provider: custom headers, temperature, top_p and extra body params.
    ///
    /// Applied at construction, next to the other `apply*` steps, because the
    /// overrides belong to the ENTRY and the provider only knows its
    /// `LLMModel` — the entry is the single place that pairs a model with the
    /// user's edits to it.
    ///
    /// Headers go through `extraHeaders`, which every OpenAI request builder
    /// already applies. They are merged LAST so a per-model header wins over a
    /// provider-wide one; that is the point of setting it on one model. The
    /// reserved auth/routing keys are refused rather than merged — overwriting
    /// `Authorization` here would silently break the request with a value the
    /// settings screen never intended to be a credential.
    ///
    /// Entirely no-op when the entry has no overrides, so an unconfigured
    /// model builds exactly the request it did before.
    @discardableResult
    static func applyModelOverrides(_ provider: OpenAIProvider, entry: ModelEntry) -> OpenAIProvider {
        let o = entry.overrides
        if let headers = o.customHeaders, !headers.isEmpty {
            for (k, v) in headers where !isReservedOverrideHeader(k) {
                provider.extraHeaders[k] = v
            }
        }
        if let t = o.temperature { provider.overrideTemperature = t }
        if let p = o.topP { provider.overrideTopP = p }
        if let extra = o.extraBodyParams, !extra.isEmpty {
            provider.overrideExtraBody = extra
        }
        return provider
    }

    /// Headers a per-model override must never set.
    ///
    /// `Authorization` / `api-key` / `x-api-key` carry the credential the
    /// provider just resolved; `Content-Type` and `Content-Length` describe a
    /// body the encoder owns; `Host` routes the request. Letting a text field
    /// in the model editor replace any of these turns a settings typo into a
    /// failed or misrouted call with no obvious cause.
    static func isReservedOverrideHeader(_ name: String) -> Bool {
        let reserved: Set<String> = [
            "authorization", "api-key", "x-api-key", "anthropic-version",
            "content-type", "content-length", "host",
        ]
        return reserved.contains(name.lowercased())
    }

    @discardableResult
    static func applyCustomUserAgent(_ provider: OpenAIProvider, instance: ProviderInstance) -> OpenAIProvider {
        // OAuth (Codex) requires its own `codex_cli_rs/...` UA — never touch it.
        guard !provider.isOAuth else { return provider }
        // A user-set per-provider custom UA wins (only honored for
        // custom-base proxy/relay instances, per supportsCustomUserAgent).
        if instance.supportsCustomUserAgent, let ua = instance.effectiveCustomUserAgent {
            provider.extraHeaders["User-Agent"] = ua
            return provider
        }
        // Otherwise inject the app default UA so outbound requests carry the
        // marketing version (Minis/1.10 …) instead of URLSession's build-number
        // default (Minis/1 CFNetwork/… Darwin/…). Don't clobber a UA another
        // builder already set (e.g. some future provider-specific UA).
        if provider.extraHeaders["User-Agent"] == nil {
            provider.extraHeaders["User-Agent"] = MinisUserAgent.default
        }
        return provider
    }

    // MARK: - Per-Provider Builders

    static func makeAnthropicProvider(instance: ProviderInstance, model: LLMModel) -> AnthropicProvider {
        let customBase = instance.effectiveCustomBaseURL
        let appendV1 = instance.appendV1Suffix
        // Only custom-base Anthropic-compat (proxy/relay) instances get a custom UA.
        // The OAuth (Claude Code) path below is deliberately excluded — its required
        // `claude-cli/...` UA is set in OAuthURLProtocol and must not be overridden.
        let ua = instance.supportsCustomUserAgent ? instance.effectiveCustomUserAgent : nil
        switch instance.credentialType {
        case .apiKey:
            let key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id) ?? ""
            // No user custom UA → send the app default (Minis/<marketing>) so the
            // SDK (which sets no UA itself) doesn't fall back to URLSession's
            // build-number default. OAuth branches below keep nil so the
            // claude-cli UA set in OAuthURLProtocol is preserved.
            return AnthropicProvider(apiKey: key, model: model, basePath: customBase, appendV1Suffix: appendV1, customUserAgent: ua ?? MinisUserAgent.default)
        case .oauth:
            if let manualToken = ProviderKeychainHelper.loadOAuthString(instanceId: instance.id, account: "manual-oauth-token") {
                return AnthropicProvider(manualToken: manualToken, model: model, basePath: customBase, appendV1Suffix: appendV1, customUserAgent: ua)
            }
            let iid = instance.id
            return AnthropicProvider(
                oauthTokenProvider: { try await ClaudeOAuthManager.shared.validAccessToken(instanceId: iid) },
                model: model,
                basePath: customBase,
                appendV1Suffix: appendV1,
                quotaInstanceId: iid
            )
        }
    }

    static func makeGeminiProvider(instance: ProviderInstance, model: LLMModel) async -> GeminiProvider {
        let customBase = instance.effectiveCustomBaseURL
        switch instance.credentialType {
        case .apiKey:
            let key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id) ?? ""
            return GeminiProvider(apiKey: key, model: model, customBasePath: customBase)
        case .oauth:
            if let manualToken = ProviderKeychainHelper.loadOAuthString(instanceId: instance.id, account: "manual-oauth-token") {
                return GeminiProvider(apiKey: manualToken, model: model, customBasePath: customBase)
            }
            let iid = instance.id
            if GeminiOAuthManager.shared.gcpProjectID(instanceId: iid) == nil {
                await GeminiOAuthManager.shared.discoverProjectIfNeeded(instanceId: iid)
            }
            let provider = GeminiProvider(
                oauthTokenProvider: { try await GeminiOAuthManager.shared.validAccessToken(instanceId: iid) },
                model: model,
                customBasePath: customBase
            )
            provider.gcpProjectID = GeminiOAuthManager.shared.gcpProjectID(instanceId: iid)
            return provider
        }
    }

    static func makeOpenAIProvider(instance: ProviderInstance, model: LLMModel) -> OpenAIProvider {
        let customBase = instance.effectiveCustomBaseURL
        let appendV1 = instance.appendV1Suffix
        // Mistral's chat-completions endpoint rejects `max_completion_tokens`
        // (newer OpenAI parameter name) and `stream_options` with HTTP 422,
        // and ALSO rejects the `reasoning: {effort: …}` body. Reuse the
        // OpenRouter `max_tokens` body builder via `useOpenRouterCompat`
        // (it switches max_tokens + drops stream_options at once) but mark
        // `isMistral` so the agent loop skips the OpenRouter thinking-param
        // auto-inject.
        let isMistral = (customBase ?? "").lowercased().contains("mistral.ai")
        func configure(_ p: OpenAIProvider) -> OpenAIProvider {
            if isMistral {
                p.useOpenRouterCompat = true
                p.isMistral = true
            }
            // [T-thinking-rules-phase2] Carry the instance id so the thinking resolver can
            // load this provider's user-authored rules. Set for every OpenAI-family
            // provider, not just Mistral.
            p.providerInstanceId = instance.id
            return p
        }
        switch instance.credentialType {
        case .apiKey:
            let key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id) ?? ""
            return applyAzure(applyCustomUserAgent(configure(OpenAIProvider(apiKey: key, model: model, customBaseURL: customBase, appendV1Suffix: appendV1)), instance: instance), instance: instance)
        case .oauth:
            if let manualToken = ProviderKeychainHelper.loadOAuthString(instanceId: instance.id, account: "manual-oauth-token") {
                return applyCustomUserAgent(configure(OpenAIProvider(apiKey: manualToken, model: model, customBaseURL: customBase, appendV1Suffix: appendV1)), instance: instance)
            }
            let iid = instance.id
            let provider = OpenAIProvider(
                oauthTokenProvider: { try await CodexOAuthManager.shared.validAccessToken(instanceId: iid) },
                model: model
            )
            provider.codexAccountId = CodexOAuthManager.shared.accountId(instanceId: iid)
            provider.quotaInstanceId = iid
            return provider
        }
    }

    static func makeOpenRouterProvider(instance: ProviderInstance, model: LLMModel) -> OpenAIProvider {
        let key: String
        if instance.credentialType == .oauth,
           let manualToken = ProviderKeychainHelper.loadOAuthString(instanceId: instance.id, account: "manual-oauth-token") {
            key = manualToken
        } else {
            key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id) ?? ""
        }
        let customBase = instance.effectiveCustomBaseURL
        let provider = OpenAIProvider(apiKey: key, model: model, customBaseURL: customBase ?? "https://openrouter.ai/api", appendV1Suffix: customBase == nil)
        provider.extraHeaders = [
            "HTTP-Referer": "https://github.com/OpenMinis/OpenMinis",
            "X-Title": "Minis App",
        ]
        provider.useOpenRouterCompat = true
        return applyCustomUserAgent(provider, instance: instance)
    }

    static func makeOpenAIResponsesProvider(instance: ProviderInstance, model: LLMModel) -> OpenAIProvider {
        let customBase = instance.effectiveCustomBaseURL
        let appendV1 = instance.appendV1Suffix
        // Both credential types are valid for Responses API instances
        // (e.g. an OpenAI2 instance configured with the user's Codex
        // OAuth login). Previously this branch only loaded an API key
        // and silently produced an empty-auth request when the user had
        // OAuth-only credentials — that's the model-use "Codex model
        // call fails" case (T-model-use-codex-responses-api-34889).
        switch instance.credentialType {
        case .apiKey:
            let key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id) ?? ""
            let provider = OpenAIProvider(apiKey: key, model: model, customBaseURL: customBase, appendV1Suffix: appendV1)
            provider.forceResponsesAPI = true
            return applyAzure(applyCustomUserAgent(provider, instance: instance), instance: instance)
        case .oauth:
            if let manualToken = ProviderKeychainHelper.loadOAuthString(instanceId: instance.id, account: "manual-oauth-token") {
                let provider = OpenAIProvider(apiKey: manualToken, model: model, customBaseURL: customBase, appendV1Suffix: appendV1)
                provider.forceResponsesAPI = true
                return applyCustomUserAgent(provider, instance: instance)
            }
            let iid = instance.id
            let provider = OpenAIProvider(
                oauthTokenProvider: { try await CodexOAuthManager.shared.validAccessToken(instanceId: iid) },
                model: model
            )
            provider.customBaseURL = customBase
            provider.appendV1Suffix = appendV1
            provider.forceResponsesAPI = true
            provider.codexAccountId = CodexOAuthManager.shared.accountId(instanceId: iid)
            provider.quotaInstanceId = iid
            return provider
        }
    }

    /// Kimi Code / Coding Plan — OpenAI-compatible coding upstream reached with
    /// the device-code OAuth bearer. Mirrors makeXAIProvider (custom base +
    /// OAuth bearer through OpenAIProvider).
    /// [T-copilot-provider] GitHub Copilot. UNOFFICIAL — see CopilotConstants.
    ///
    /// Rides `OpenAIProvider` because the chat surface below
    /// `api.githubcopilot.com` is OpenAI-compatible; what is Copilot-specific is
    /// the credential and a fixed set of headers, and both have a seam here
    /// already (`oauthTokenProvider`, `extraHeaders`).
    ///
    /// The token closure returns the SHORT-LIVED session token, minting one from
    /// the stored GitHub token whenever the cached one is near expiry — so the
    /// two-layer lifetime is invisible above this line.
    ///
    /// The headers applied here are the static ones. `X-Initiator` and
    /// `Copilot-Vision-Request` genuinely vary per request, and this builder
    /// cannot see the message list; they are handled at the request site rather
    /// than pinned to a wrong constant value here.
    ///
    /// [T-copilot-per-request-headers] That request site is now real. The
    /// closure below is called by the OpenAI request builders with the outgoing
    /// body, which is the first point that knows whether this turn is
    /// agent-driven and whether images are attached. Before this, the per-request
    /// headers were computed by a function nothing called, so they never shipped.
    static func makeCopilotProvider(instance: ProviderInstance, model: LLMModel) -> OpenAIProvider {
        let iid = instance.id
        let provider = OpenAIProvider(
            oauthTokenProvider: { try await CopilotOAuthManager.shared.validSessionToken(instanceId: iid) },
            model: model
        )
        provider.customBaseURL = instance.effectiveCustomBaseURL ?? CopilotConstants.apiBaseURL
        // Endpoints are `/chat/completions` and `/models` directly under the
        // host — no `/v1` segment, unlike most OpenAI-compatible vendors.
        provider.appendV1Suffix = false
        provider.extraHeaders.merge(CopilotConstants.baseHeaders) { _, new in new }
        provider.perRequestHeaders = { body in
            CopilotConstants.perRequestHeaders(forBody: body)
        }
        return provider
    }

    /// WorkBuddy Hub — OpenAI-compatible endpoint reached with a Bearer API key.
    /// Mirrors makeXAIProvider: custom base (defaulting to the Hub) through
    /// OpenAIProvider. API-key only; there is no OAuth branch.
    static func makeWorkBuddyProvider(instance: ProviderInstance, model: LLMModel) -> OpenAIProvider {
        let customBase = instance.effectiveCustomBaseURL ?? "https://fondness-paparazzi-passage.ngrok-free.dev"
        let appendV1 = instance.effectiveCustomBaseURL == nil ? true : instance.appendV1Suffix
        let key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id) ?? ""
        let provider = OpenAIProvider(apiKey: key, model: model, customBaseURL: customBase, appendV1Suffix: appendV1)
        provider.providerInstanceId = instance.id
        // 免费 ngrok 可能对浏览器化请求插入警告页，跳过它以免拦截 API 调用。
        if customBase.contains("ngrok") {
            provider.extraHeaders["ngrok-skip-browser-warning"] = "1"
        }
        return applyCustomUserAgent(provider, instance: instance)
    }

    static func makeKimiProvider(instance: ProviderInstance, model: LLMModel) -> OpenAIProvider {
        let customBase = instance.effectiveCustomBaseURL ?? "https://api.kimi.com/coding"
        // The default Kimi coding base is `…/coding` WITHOUT `/v1`; the real
        // endpoints are `/coding/v1/chat/completions` and `/coding/v1/models`
        // (verified: `/coding/chat/completions` 404s, `/coding/v1/…` needs auth).
        // So append `/v1` for the default base; a user-supplied custom base keeps
        // their own appendV1 preference.
        let appendV1 = instance.effectiveCustomBaseURL == nil ? true : instance.appendV1Suffix
        switch instance.credentialType {
        case .apiKey:
            let key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id) ?? ""
            return applyCustomUserAgent(OpenAIProvider(apiKey: key, model: model, customBaseURL: customBase, appendV1Suffix: appendV1), instance: instance)
        case .oauth:
            // [T-kimi-manual-token-ignored] A manually-pasted bearer token has
            // to be honoured here, exactly as the Anthropic / Gemini / xAI
            // branches do. "Or Configure Manually" saves the token under
            // `manual-oauth-token` with `credentialType: .oauth`, and its own
            // footer names Kimi as the intended use case ("For third-party
            // Coding Plans (e.g. MiniMax, Kimi) … enter the API base URL and
            // bearer token manually"). Without this check the token was stored
            // and displayed as configured, then ignored: the branch went
            // straight to the device-flow manager, which found no device-flow
            // token and failed with "Kimi: no OAuth token found" — an error that
            // makes no sense to a user who just supplied one.
            if let manualToken = ProviderKeychainHelper.loadOAuthString(
                instanceId: instance.id, account: "manual-oauth-token") {
                return applyCustomUserAgent(
                    OpenAIProvider(apiKey: manualToken, model: model,
                                   customBaseURL: customBase, appendV1Suffix: appendV1),
                    instance: instance)
            }
            let iid = instance.id
            let provider = OpenAIProvider(
                oauthTokenProvider: { try await KimiOAuthManager.shared.validAccessToken(instanceId: iid) },
                model: model
            )
            provider.customBaseURL = customBase
            provider.appendV1Suffix = appendV1
            return provider
        }
    }

    static func makeXAIProvider(instance: ProviderInstance, model: LLMModel) -> OpenAIProvider {
        let customBase = instance.effectiveCustomBaseURL ?? "https://api.x.ai/v1"
        // Custom base ships with /v1 — never re-append.
        let appendV1 = instance.effectiveCustomBaseURL == nil ? false : instance.appendV1Suffix
        switch instance.credentialType {
        case .apiKey:
            let key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id) ?? ""
            return applyCustomUserAgent(OpenAIProvider(apiKey: key, model: model, customBaseURL: customBase, appendV1Suffix: appendV1), instance: instance)
        case .oauth:
            if let manualToken = ProviderKeychainHelper.loadOAuthString(instanceId: instance.id, account: "manual-oauth-token") {
                return applyCustomUserAgent(OpenAIProvider(apiKey: manualToken, model: model, customBaseURL: customBase, appendV1Suffix: appendV1), instance: instance)
            }
            let iid = instance.id
            let provider = OpenAIProvider(
                oauthTokenProvider: { try await XAIOAuthManager.shared.validAccessToken(instanceId: iid) },
                model: model
            )
            provider.customBaseURL = customBase
            provider.appendV1Suffix = appendV1
            return provider
        }
    }

    static func makeAntigravityProvider(instance: ProviderInstance, model: LLMModel) async -> AntigravityProvider {
        let iid = instance.id
        if AntigravityOAuthManager.shared.projectID(instanceId: iid) == nil {
            await AntigravityOAuthManager.shared.discoverProjectIfNeeded(instanceId: iid)
        }
        let provider = AntigravityProvider(
            oauthTokenProvider: { try await AntigravityOAuthManager.shared.validAccessToken(instanceId: iid) },
            model: model
        )
        provider.projectID = AntigravityOAuthManager.shared.projectID(instanceId: iid)
        if let baseURL = AntigravityOAuthManager.shared.resolvedBaseURL(instanceId: iid) {
            provider.activeBaseURL = baseURL
        }
        return provider
    }
}

// MARK: - WorkBuddy Hub Benefits (M3/M4)

/// Hub 返回的积分池明细（`GET /v1/workbuddy/quota`）。
struct WorkBuddyQuotaSnapshot {
    let unit: String
    let accounts: [WorkBuddyQuotaAccount]
    let totalRemain: Double
    let totalUsed: Double
    let totalSize: Double
    let generatedISO: String
}

struct WorkBuddyQuotaAccount: Identifiable {
    let uid: String
    let nickname: String
    let realm: String
    let remain: Double
    let used: Double
    let size: Double
    let isPaidUser: Bool

    var id: String { uid }
}

/// Hub 的今日福利状态（`GET /v1/workbuddy/checkin/status`）。
/// `kind` 为 `signin`（国内版：签到/连登/成长/旅行）或 `daily_chat`（国际版：每日活跃）。
struct WorkBuddyCheckinAccount: Identifiable {
    let uid: String
    let nickname: String
    let realm: String
    let kind: String
    let checkedIn: Bool
    let streakDays: Int
    let todayCredit: Double
    let dailyCredit: Double
    let autoDone: Bool
    let autoPending: [String]

    var id: String { uid }
}

struct WorkBuddyCheckinReport {
    let date: String
    let earned: Double
    let results: [WorkBuddyCheckinResult]
}

struct WorkBuddyCheckinResult: Identifiable {
    let uid: String
    let nickname: String
    let ok: Bool
    let skipped: Bool
    let message: String
    let earned: Double

    var id: String { uid }
}

/// WorkBuddy Hub 的每日福利接口封装。
///
/// 这三个端点返回的是 Hub 动态拼装的 JSON（部分字段直接透传上游），类型并不
/// 完全稳定，例如 `streak_days` 有时是字符串。因此这里用 JSONSerialization
/// 手动取值，而不是 Codable 强类型解码——单个字段漂移不应该让整块面板变成
/// 「加载失败」。
enum WorkBuddyBenefitsAPI {
    /// 自动签到开关（`@AppStorage` 与后台任务共用）。
    static let autoCheckinKey = "workBuddyAutoCheckinEnabled"

    private static let defaultBase = "https://fondness-paparazzi-passage.ngrok-free.dev"
    private static let autoDayKeyPrefix = "workBuddyAutoCheckinDay."
    private static let log = AppLogger(category: "WorkBuddy")

    enum BenefitsError: LocalizedError {
        case badURL
        case http(Int, String)
        case malformed

        var errorDescription: String? {
            switch self {
            case .badURL:
                return "Hub 地址无效，请检查自定义 Base URL"
            case .http(let code, let body):
                let detail = body.trimmingCharacters(in: .whitespacesAndNewlines)
                return detail.isEmpty ? "Hub 返回 HTTP \(code)" : "Hub 返回 HTTP \(code)：\(detail)"
            case .malformed:
                return "Hub 返回的数据无法解析"
            }
        }
    }

    /// 自动签到开关的默认值：从未设置过时视为开启。
    static var autoCheckinEnabled: Bool {
        let defaults = UserDefaults.standard
        if defaults.object(forKey: autoCheckinKey) == nil { return true }
        return defaults.bool(forKey: autoCheckinKey)
    }

    // MARK: Requests

    private static func makeRequest(instance: ProviderInstance, method: String, path: String) -> URLRequest? {
        let resolved = instance.resolvedBaseURL(default: defaultBase)
        var base = resolved.url
        if resolved.appendV1 { base += "/v1" }
        guard let url = URL(string: base + path) else { return nil }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.timeoutInterval = 45
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if method == "POST" {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        if let key = ProviderKeychainHelper.loadAPIKey(instanceId: instance.id), !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        // 免费 ngrok 会把不带此头的请求重定向到浏览器警告页。
        if url.absoluteString.contains("ngrok") {
            request.setValue("1", forHTTPHeaderField: "ngrok-skip-browser-warning")
        }
        return request
    }

    private static func send(
        instance: ProviderInstance,
        method: String,
        path: String,
        body: [String: Any]? = nil
    ) async throws -> [String: Any] {
        guard var request = makeRequest(instance: instance, method: method, path: path) else {
            throw BenefitsError.badURL
        }
        if let body {
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            let text = String(data: data.prefix(400), encoding: .utf8) ?? ""
            throw BenefitsError.http(http.statusCode, text)
        }
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw BenefitsError.malformed
        }
        return object
    }

    // MARK: Lenient value accessors

    private static func string(_ value: Any?, fallback: String = "") -> String {
        if let text = value as? String { return text }
        if let number = value as? NSNumber { return number.stringValue }
        return fallback
    }

    private static func double(_ value: Any?) -> Double {
        if let number = value as? NSNumber { return number.doubleValue }
        if let text = value as? String, let parsed = Double(text) { return parsed }
        return 0
    }

    private static func int(_ value: Any?) -> Int {
        Int(double(value))
    }

    private static func bool(_ value: Any?) -> Bool {
        if let number = value as? NSNumber { return number.boolValue }
        if let text = value as? String {
            return ["1", "true", "yes"].contains(text.lowercased())
        }
        return false
    }

    private static func stringArray(_ value: Any?) -> [String] {
        guard let array = value as? [Any] else { return [] }
        return array.compactMap { $0 as? String }
    }

    // MARK: Endpoints

    static func fetchQuota(instance: ProviderInstance) async throws -> WorkBuddyQuotaSnapshot {
        let json = try await send(instance: instance, method: "GET", path: "/workbuddy/quota")
        let rows = json["accounts"] as? [[String: Any]] ?? []
        let accounts = rows.map { row -> WorkBuddyQuotaAccount in
            let uid = string(row["uid"])
            return WorkBuddyQuotaAccount(
                uid: uid,
                nickname: string(row["nickname"], fallback: String(uid.prefix(8))),
                realm: string(row["realm"]),
                remain: double(row["remain"]),
                used: double(row["used"]),
                size: double(row["size"]),
                isPaidUser: bool(row["is_paid_user"])
            )
        }
        let totals = json["totals"] as? [String: Any] ?? [:]
        return WorkBuddyQuotaSnapshot(
            unit: string(json["unit"], fallback: "credit"),
            accounts: accounts,
            totalRemain: double(totals["remain"]),
            totalUsed: double(totals["used"]),
            totalSize: double(totals["size"]),
            generatedISO: string(json["generated_iso"])
        )
    }

    static func fetchCheckinStatus(instance: ProviderInstance) async throws -> [WorkBuddyCheckinAccount] {
        let json = try await send(instance: instance, method: "GET", path: "/workbuddy/checkin/status")
        let rows = json["accounts"] as? [[String: Any]] ?? []
        return rows.map { row -> WorkBuddyCheckinAccount in
            let uid = string(row["uid"])
            return WorkBuddyCheckinAccount(
                uid: uid,
                nickname: string(row["nickname"], fallback: String(uid.prefix(8))),
                realm: string(row["realm"]),
                kind: string(row["kind"]),
                checkedIn: bool(row["checked_in"]),
                streakDays: int(row["streak_days"]),
                todayCredit: double(row["today_credit"]),
                dailyCredit: double(row["daily_credit"]),
                autoDone: bool(row["auto_done"]),
                autoPending: stringArray(row["auto_pending"])
            )
        }
    }

    /// 执行签到 / 每日福利。Hub 端当天幂等：已完成的项直接跳过。
    static func checkin(instance: ProviderInstance, auto: Bool) async throws -> WorkBuddyCheckinReport {
        let json = try await send(
            instance: instance,
            method: "POST",
            path: "/workbuddy/checkin",
            body: ["auto": auto]
        )
        let results = (json["results"] as? [[String: Any]] ?? []).map { row -> WorkBuddyCheckinResult in
            let uid = string(row["uid"])
            return WorkBuddyCheckinResult(
                uid: uid,
                nickname: string(row["nickname"], fallback: String(uid.prefix(8))),
                ok: bool(row["ok"]),
                skipped: bool(row["skipped"]),
                message: string(row["msg"]),
                earned: double(row["earned"])
            )
        }
        return WorkBuddyCheckinReport(
            date: string(json["date"]),
            earned: double(json["earned"]),
            results: results
        )
    }

    /// 打开 App / 回到前台时调用：对每个启用的 WorkBuddy 实例执行一次当日签到。
    /// Hub 端按账号当天幂等，客户端再按「实例 + 日期」去重一次，避免每次切前台
    /// 都发请求；失败静默（Hub 有 10 分钟冷却，下次回前台会再试）。
    @MainActor
    static func autoCheckinOnForeground() async {
        guard autoCheckinEnabled else { return }
        let instances = ProviderConfigStore.shared.instances.filter {
            $0.providerType == .workBuddy && $0.isEnabled
        }
        guard !instances.isEmpty else { return }
        let defaults = UserDefaults.standard
        let today = todayString()
        for instance in instances {
            let key = autoDayKeyPrefix + instance.id
            if defaults.string(forKey: key) == today { continue }
            do {
                let report = try await checkin(instance: instance, auto: true)
                defaults.set(today, forKey: key)
                log.info("[WorkBuddy] auto checkin date=\(report.date) earned=\(report.earned) instances=\(instances.count)")
            } catch {
                log.warning("[WorkBuddy] auto checkin failed: \(error.localizedDescription)")
            }
        }
    }

    private static func todayString() -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd"
        return formatter.string(from: Date())
    }
}
