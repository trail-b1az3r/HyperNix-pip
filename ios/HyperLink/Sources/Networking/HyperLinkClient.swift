//  HyperLinkClient.swift
//  The one place that knows how to talk to a HyperNix T1 API server.
//
//  Two things here are not boilerplate and are worth reading before
//  changing anything:
//
//  1. **Endpoint failover.** A home server has several addresses — a LAN
//     IP that is fast at home and dead everywhere else, and a Tailscale
//     name that works anywhere and is a little slower. The phone cannot
//     know which network it is on (and asking iOS is unreliable and
//     racy), so the client simply tries the addresses in the order the
//     server ranked them and keeps the first that answers, re-testing
//     from the top when the current one fails. That is why `baseURL` is
//     a computed property over a *list* rather than a stored string.
//
//  2. **Errors are typed from the server's own envelope.** Every T1
//     failure carries a stable `code`; surfacing "MODEL_UNAVAILABLE"
//     as `.serverError(code:message:)` is what lets the chat view say
//     "your PC has no model loaded" instead of "something went wrong".

import Foundation
import Network

enum HyperLinkError: LocalizedError, Sendable {
    case notConfigured
    case noReachableEndpoint([String])
    case unauthorized(String)
    case serverError(code: String, message: String, status: Int)
    case transport(String)
    case decoding(String)

    var errorDescription: String? {
        switch self {
        case .notConfigured:
            return "No server paired yet."
        case let .noReachableEndpoint(tried):
            return tried.isEmpty
                ? "No server address to try."
                : "Could not reach your PC at any known address (\(tried.joined(separator: ", "))). "
                    + "Check it is awake, and that Tailscale is on if you are away from home."
        case let .unauthorized(message):
            return message
        case let .serverError(_, message, _):
            return message
        case let .transport(message):
            return message
        case let .decoding(message):
            return "The server sent something this app could not read: \(message)"
        }
    }

    /// True when re-pairing is the only way forward — the app clears its
    /// stored token and returns to the pairing screen on this.
    ///
    /// Not for AUTH_MISSING_CREDENTIALS. That says no credential came
    /// with the request -- which, for a keyless connection, is every
    /// request -- and the server sends it for "chats need an account or a
    /// key" too. Counting it signed a keyless phone out a moment after it
    /// connected (the usual way to connect over Tailscale): the first
    /// refresh asked for the chat list, got that answer, and unpaired.
    /// Its message says what to do; forgetting the server does not.
    var requiresRepairing: Bool {
        if case let .serverError(code, _, status) = self {
            return status == 401 && code.hasPrefix("AUTH_") && code != "AUTH_MISSING_CREDENTIALS"
        }
        if case .unauthorized = self { return true }
        return false
    }
}

/// Immutable connection settings. Stored in UserDefaults; the token
/// itself lives in the Keychain and is injected at use.
struct ServerConnection: Codable, Equatable, Sendable {
    var endpoints: [String]
    var serverName: String
    var t1Version: String
    /// The hyperNix the server is *running*, which is not the same
    /// question as `t1Version` and was never stored. A server list
    /// showing "1.1.26.9.0.0" was showing the API generation while
    /// labelling it the server's version; somebody checking whether
    /// their PC picked up an upgrade was reading a number that does not
    /// move when it does. Filled from `/version` after connecting, so
    /// it is empty until the first refresh and on servers too old to
    /// have the endpoint.
    var hypernixVersion: String = ""
    /// `/version` says the running process and the installed
    /// distribution disagree — the pip upgrade landed and the server
    /// has not been restarted into it.
    var hypernixStale: Bool = false
    var deviceID: String
    var deviceName: String
    /// The server's identity, pinned when this pairing was made. Not a
    /// secret — it is a public identifier the server hands to any
    /// authenticated caller, like a certificate fingerprint — so it
    /// lives here with the rest of the connection rather than in the
    /// keychain. See `ServerIdentity`.
    var serverFingerprint: String = ""

    static let empty = ServerConnection(
        endpoints: [], serverName: "", t1Version: "", deviceID: "", deviceName: "",
        serverFingerprint: ""
    )

    init(
        endpoints: [String], serverName: String, t1Version: String,
        deviceID: String, deviceName: String, serverFingerprint: String = "",
        hypernixVersion: String = "", hypernixStale: Bool = false
    ) {
        self.endpoints = endpoints
        self.serverName = serverName
        self.t1Version = t1Version
        self.deviceID = deviceID
        self.deviceName = deviceName
        self.serverFingerprint = serverFingerprint
        self.hypernixVersion = hypernixVersion
        self.hypernixStale = hypernixStale
    }

    /// Written out by hand because the synthesised one would not do
    /// this. A property default is used by the *memberwise* initialiser,
    /// not by the decoder: the synthesised `init(from:)` calls
    /// `decode(_:forKey:)` and throws when the key is absent, defaulted
    /// property or not.
    ///
    /// The stored record on every existing install was written before
    /// `serverFingerprint` existed. With the synthesised decoder,
    /// `restore()` would throw, its `try?` would swallow it, and the app
    /// would come up unpaired — every user silently signed out by an
    /// update, with nothing in any log to say why.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        endpoints = try container.decodeIfPresent([String].self, forKey: .endpoints) ?? []
        serverName = try container.decodeIfPresent(String.self, forKey: .serverName) ?? ""
        t1Version = try container.decodeIfPresent(String.self, forKey: .t1Version) ?? ""
        deviceID = try container.decodeIfPresent(String.self, forKey: .deviceID) ?? ""
        deviceName = try container.decodeIfPresent(String.self, forKey: .deviceName) ?? ""
        serverFingerprint = try container.decodeIfPresent(
            String.self, forKey: .serverFingerprint
        ) ?? ""
        // Same reason as `serverFingerprint` above: every record on
        // disk predates these two keys, and a synthesised decoder would
        // throw on the missing key, `restore()`'s `try?` would swallow
        // it, and the update would sign everybody out.
        hypernixVersion = try container.decodeIfPresent(
            String.self, forKey: .hypernixVersion
        ) ?? ""
        hypernixStale = try container.decodeIfPresent(
            Bool.self, forKey: .hypernixStale
        ) ?? false
    }

    /// What to show next to a server's name.
    ///
    /// The hyperNix version when it is known, because that is the one
    /// people upgrade and watch. The T1 API generation otherwise, which
    /// is what there used to be — an unknown version is better shown as
    /// the older fact than as nothing.
    var versionLabel: String {
        if !hypernixVersion.isEmpty {
            return hypernixStale ? "\(hypernixVersion) (restart pending)"
                                 : hypernixVersion
        }
        return t1Version.isEmpty ? "" : "T1 \(t1Version)"
    }

    /// Enough of a record to reconnect with.
    ///
    /// An address is the requirement; a `deviceID` is not. Connecting
    /// with a T2S key produces no device record on the server — the key
    /// *is* the credential — so it leaves `deviceID` empty, and
    /// requiring one here meant a key-based connection failed
    /// `restore()` and the app came up signed out after every restart.
    /// Whether there is a credential is `TokenStore`'s question, and
    /// `restore()` asks it separately.
    var isConfigured: Bool { !endpoints.isEmpty }
}

actor HyperLinkClient {
    private var endpoints: [String]
    private var preferredIndex: Int = 0
    /// Bumped by every `configure`, so a request that was suspended
    /// across one can tell it now belongs to a different setup.
    private var generation: Int = 0
    private var token: String?
    /// Connected to a server in trusted-network mode with no credential.
    ///
    /// A separate flag rather than "send the token if we happen to have
    /// one": that would make a lost token look like a deliberate
    /// keyless connection, and the difference matters when deciding
    /// what the app is allowed to offer. Keyless callers never get admin
    /// rights server-side, so an admin screen must not be shown for one.
    private var keyless: Bool = false
    private let session: URLSession
    /// Used only to race `/health` across every address. Separate and
    /// ephemeral, with a short timeout, so a probe never queues behind a
    /// long-running request and never inherits the 20-second wait.
    private let probeSession: URLSession
    /// Set when the network changes (Wi-Fi to cellular, Tailscale up or
    /// down). The address that worked a moment ago is then a guess, so
    /// the next request races all of them first instead of trusting it.
    private var needsProbe = true
    private let pathMonitor = NWPathMonitor()
    private let decoder = JSONDecoder()
    private let encoder = JSONEncoder()

    /// The app's own version, sent as the User-Agent and recorded on the
    /// device record so `waiter hyperlink devices` can show which build
    /// a phone is running when something misbehaves.
    static let appVersion: String =
        (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "1.0.26"

    init(endpoints: [String] = [], token: String? = nil) {
        self.endpoints = endpoints
        self.token = token

        let config = URLSessionConfiguration.default
        // A home PC on a tailnet across cellular is slower than a CDN
        // and a 70B first token is slower still, so the resource timeout
        // is generous. The *request* timeout stays short: a dead address
        // must be ruled out quickly for failover to be worth having.
        config.timeoutIntervalForRequest = 20
        config.timeoutIntervalForResource = 600
        config.waitsForConnectivity = false
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.allowsExpensiveNetworkAccess = true
        config.allowsConstrainedNetworkAccess = true
        self.session = URLSession(configuration: config)

        let probe = URLSessionConfiguration.ephemeral
        probe.timeoutIntervalForRequest = Self.probeTimeout
        probe.timeoutIntervalForResource = Self.probeTimeout
        probe.waitsForConnectivity = false
        probe.requestCachePolicy = .reloadIgnoringLocalCacheData
        self.probeSession = URLSession(configuration: probe)

        pathMonitor.pathUpdateHandler = { [weak self] _ in
            Task { await self?.networkChanged() }
        }
        pathMonitor.start(queue: DispatchQueue(label: "HyperLinkClient.path"))
    }

    deinit { pathMonitor.cancel() }

    private func networkChanged() { needsProbe = true }

    // MARK: - Configuration

    func configure(endpoints: [String], token: String?, keyless: Bool = false) {
        self.endpoints = endpoints
        self.token = token
        self.keyless = keyless
        self.preferredIndex = 0
        self.generation &+= 1
        self.needsProbe = true
    }

    func setToken(_ token: String?) { self.token = token }

    var currentEndpoint: String? {
        guard !endpoints.isEmpty else { return nil }
        return endpoints[min(preferredIndex, endpoints.count - 1)]
    }

    // MARK: - Request plumbing

    private func makeRequest(
        base: String,
        path: String,
        method: String,
        body: Data?,
        contentType: String?,
        authenticated: Bool,
        timeout: TimeInterval
    ) throws -> URLRequest {
        guard let url = URL(string: base.hasSuffix("/") ? String(base.dropLast()) + path : base + path) else {
            throw HyperLinkError.transport("Not a usable server address: \(base)")
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.httpBody = body
        request.timeoutInterval = timeout
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.setValue("HyperLink-iOS/\(Self.appVersion)", forHTTPHeaderField: "User-Agent")
        if let contentType {
            request.setValue(contentType, forHTTPHeaderField: "Content-Type")
        }
        if authenticated && !keyless {
            guard let token, !token.isEmpty else { throw HyperLinkError.notConfigured }
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    // MARK: - Finding the address that answers

    /// How long a `/health` probe waits for any one address. A tailnet
    /// path through a DERP relay takes a second or two to come up from
    /// cold; five seconds covers that without stalling on a dead LAN.
    static let probeTimeout: TimeInterval = 5

    /// Race `GET /health` on every address at once and return the index of
    /// the first to answer, or nil when none does within `probeTimeout`.
    ///
    /// This replaced trying addresses one after another. Off the home
    /// network the list is typically [ts.net name, 100.x, 192.168.x]: when
    /// MagicDNS was not resolving on the phone, the name failed, the LAN
    /// address waited out its full 20-second timeout, and the request
    /// timed out before the address that worked was ever reached. Racing
    /// them costs one round trip to the fastest address that is alive.
    func probe() async -> Int? {
        let bases = endpoints
        let setup = generation
        guard !bases.isEmpty else { return nil }
        let session = probeSession
        let agent = "HyperLink-iOS/\(Self.appVersion)"
        let winner: Int? = await withTaskGroup(of: Int?.self) { group in
            for (index, base) in bases.enumerated() {
                group.addTask {
                    let trimmed = base.hasSuffix("/") ? String(base.dropLast()) : base
                    guard let url = URL(string: trimmed + "/health") else { return nil }
                    var request = URLRequest(url: url)
                    request.timeoutInterval = Self.probeTimeout
                    request.setValue(agent, forHTTPHeaderField: "User-Agent")
                    guard let (_, response) = try? await session.data(for: request),
                          let http = response as? HTTPURLResponse,
                          (200..<500).contains(http.statusCode)
                    else { return nil }
                    return index
                }
            }
            for await result in group {
                if let result {
                    group.cancelAll()
                    return result
                }
            }
            return nil
        }
        guard generation == setup else { return nil }
        if let winner { preferredIndex = winner }
        needsProbe = false
        return winner
    }

    /// Probe if the network changed since the last request. Cheap when
    /// it did not; used before building a streaming request, which goes
    /// to `currentEndpoint` without passing through `send`.
    func ensureReachableEndpoint() async {
        guard needsProbe, endpoints.count > 1 else { return }
        _ = await probe()
    }

    /// Run a request against the address that answered last, and when it
    /// does not, race every address and retry once on the winner.
    ///
    /// "Answers" means the HTTP layer completed — a 404 is an answer and
    /// stops failover, because the address is clearly a server and
    /// trying the next one would just produce the same 404 more slowly.
    /// Only a transport failure moves on.
    private func send(
        path: String,
        method: String = "GET",
        body: Data? = nil,
        contentType: String? = "application/json",
        authenticated: Bool = true,
        timeout: TimeInterval = 20
    ) async throws -> Data {
        // A copy, taken once. This is an actor, and an actor is
        // re-entrant at every `await`: while one request waited on a dead
        // address, `configure` could swap in a shorter list -- connecting
        // to another server, a new pairing, signing in -- and the code
        // went on indexing the new list with the old one's indices.
        // Index out of range is a crash, not an error.
        let bases = endpoints
        let setup = generation
        guard !bases.isEmpty else { throw HyperLinkError.notConfigured }

        if needsProbe && bases.count > 1 {
            _ = await probe()
            guard generation == setup else { throw CancellationError() }
        }

        var tried: [String] = []
        var lastTransportError: Error?

        /// One attempt. Nil means a transport failure: try elsewhere.
        func attempt(_ index: Int) async throws -> Data? {
            guard generation == setup else { throw CancellationError() }
            let base = bases[index]
            tried.append(base)
            do {
                let request = try makeRequest(
                    base: base, path: path, method: method, body: body,
                    contentType: contentType, authenticated: authenticated,
                    timeout: timeout
                )
                let (data, response) = try await session.data(for: request)
                // An answer from the old setup is not one to keep, and its
                // index means nothing in the new list.
                guard generation == setup else { throw CancellationError() }
                preferredIndex = index
                try Self.check(response: response, data: data)
                return data
            } catch let error as HyperLinkError {
                // A `.transport` failure means this address is not
                // usable (unparseable, wrong scheme) — that is exactly
                // what failover is for. Anything else is an answer from
                // a real server.
                if case .transport = error {
                    lastTransportError = error
                    return nil
                }
                throw error
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                lastTransportError = error        // dead address
                return nil
            }
        }

        let first = preferredIndex % bases.count
        if let data = try await attempt(first) { return data }

        if bases.count > 1 {
            // The address that worked last time did not. Rather than wait
            // out every other one in turn, ask them all at once.
            if let winner = await probe() {
                guard generation == setup else { throw CancellationError() }
                if let data = try await attempt(winner) { return data }
            }
        } else {
            // One address: retry once. The first try over a cold tailnet
            // path often fails while the relay connection comes up.
            if let data = try await attempt(first) { return data }
        }

        if let lastTransportError, bases.count == 1 {
            throw HyperLinkError.transport(lastTransportError.localizedDescription)
        }
        throw HyperLinkError.noReachableEndpoint(tried)
    }

    private static func check(response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else { return }
        guard !(200..<300).contains(http.statusCode) else { return }
        if let envelope = try? JSONDecoder().decode(APIErrorEnvelope.self, from: data) {
            throw HyperLinkError.serverError(
                code: envelope.error.code,
                message: envelope.error.message,
                status: http.statusCode
            )
        }
        if http.statusCode == 401 || http.statusCode == 403 {
            throw HyperLinkError.unauthorized(
                "This device is no longer paired with that server. Pair it again."
            )
        }
        throw HyperLinkError.serverError(
            code: "HTTP_\(http.statusCode)",
            message: "The server returned HTTP \(http.statusCode).",
            status: http.statusCode
        )
    }

    private func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        do {
            return try decoder.decode(type, from: data)
        } catch {
            throw HyperLinkError.decoding(String(describing: error))
        }
    }

    private func get<T: Decodable>(_ path: String, as type: T.Type, timeout: TimeInterval = 20) async throws -> T {
        try decode(type, from: await send(path: path, timeout: timeout))
    }

    private func post<T: Decodable>(
        _ path: String,
        body: some Encodable,
        as type: T.Type,
        authenticated: Bool = true,
        timeout: TimeInterval = 120
    ) async throws -> T {
        let data = try encoder.encode(body)
        return try decode(
            type,
            from: await send(
                path: path, method: "POST", body: data,
                authenticated: authenticated, timeout: timeout
            )
        )
    }

    // MARK: - Pairing (the only unauthenticated calls)

    /// Redeem a pairing code against one specific address.
    ///
    /// Deliberately not routed through `send`: at pairing time there is
    /// exactly one address — the one the user typed — and no token, so
    /// failover has nothing to fail over to and a confusing
    /// "tried 1 address" error would replace a precise one.
    static func pair(
        address: String,
        code: String,
        deviceName: String
    ) async throws -> (PairRedeemResponse, EndpointsResponse?) {
        let base = normalize(address)
        let client = HyperLinkClient(endpoints: [base], token: nil)
        let payload = PairRedeemRequest(
            code: code.uppercased().filter { $0.isLetter || $0.isNumber },
            deviceName: deviceName,
            platform: "ios",
            appVersion: appVersion
        )
        let redeemed: PairRedeemResponse = try await client.post(
            "/hyperlink/pair/redeem", body: payload, as: PairRedeemResponse.self,
            authenticated: false, timeout: 20
        )
        // Now that there is a token, ask the server for its full address
        // list. This is what makes the app work away from home without
        // the user ever typing a Tailscale name.
        await client.setToken(redeemed.deviceToken)
        // Optional on purpose: a phone that redeemed a code has a
        // working credential, and failing the whole pairing because the
        // follow-up address list did not come back would throw away a
        // single-use code over something recoverable.
        let discovered = try? await client.endpoints()
        return (redeemed, discovered)
    }

    /// Connect with a T2S key instead of redeeming a pairing code.
    ///
    /// Pairing needs someone at the PC: it is an admin operation, and a
    /// T2S key is never an admin. That is a problem when the PC is not
    /// to hand, or when a pairing code expired mid-setup — which is the
    /// case this exists for.
    ///
    /// A T2S key is 26 body characters precisely so it can be typed on a
    /// phone, and the server accepts one as a first-class HyperLink
    /// credential. There is no redeem step: the key *is* the credential,
    /// so this verifies it works and asks the server for its address
    /// list, which is the same thing pairing does after redeeming.
    ///
    /// Nothing is uppercased or stripped here, unlike a pairing code. A
    /// T2S key is case-sensitive and contains punctuation; normalising it
    /// would turn a correct key into a wrong one.
    static func connect(
        address: String,
        key: String
    ) async throws -> EndpointsResponse {
        let base = normalize(address)
        let client = HyperLinkClient(endpoints: [base], token: key.trimmingCharacters(in: .whitespacesAndNewlines))
        return try await client.endpoints()
    }

    /// Connect with no credential at all, to a server in trusted-network
    /// mode.
    ///
    /// The server decides, not the app: it answers only if its operator
    /// turned the mode on *and* classifies this connection as loopback,
    /// LAN or tailnet. A public origin is refused however the server is
    /// configured, so this cannot be used to reach a machine over the
    /// internet by leaving the key out.
    ///
    /// Throws `.unauthorized` when the mode is off, which is the common
    /// case and reads correctly in the pairing screen: keyless is
    /// something the person at the PC has to enable first.
    static func connectKeyless(address: String) async throws -> EndpointsResponse {
        let client = HyperLinkClient(endpoints: [normalize(address)], token: nil)
        await client.configure(
            endpoints: [normalize(address)], token: nil, keyless: true
        )
        return try await client.endpoints()
    }

    /// Does this look like a key the server will accept as a credential?
    ///
    /// A shape check only, to catch a paste that lost characters before
    /// it costs a round trip. The server decides whether the key is real.
    static func looksLikeKey(_ candidate: String) -> Bool {
        let text = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        guard text.hasPrefix("T2S_") || text.hasPrefix("T2_") || text.hasPrefix("T1_") else {
            return false
        }
        // Shortest real key: "T2S_" plus a 26-character body, two
        // lowercase, five specials, a slash, a digit and "-<level>".
        return text.count >= 20
    }

    /// `desktop:8000` → `http://desktop:8000`, and strip a trailing slash.
    static func normalize(_ address: String) -> String {
        var text = address.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return text }
        if !text.contains("://") { text = "http://" + text }
        while text.hasSuffix("/") { text.removeLast() }
        // A bare host with no port almost always means the default the
        // server advertises; adding it beats a connection refused on 80.
        if let url = URL(string: text), url.port == nil, url.scheme == "http" {
            text += ":8000"
        }
        return text
    }

    // MARK: - Endpoints, status, identity

    func endpoints() async throws -> EndpointsResponse {
        try await get("/hyperlink/endpoints", as: EndpointsResponse.self, timeout: 10)
    }

    func status() async throws -> ServerStatus {
        try await get("/status", as: ServerStatus.self, timeout: 10)
    }

    /// Other machines on the paired server's tailnet.
    ///
    /// Admin-only server-side, so this throws 403 for an ordinary device
    /// token — which is correct: a phone's credential for one server is
    /// not authority to enumerate every machine its owner runs.
    ///
    /// The timeout is long because the server probes each peer, and a
    /// sleeping laptop costs the probe budget before it is given up on.
    func peers() async throws -> PeersResponse {
        try await get("/hyperlink/peers", as: PeersResponse.self, timeout: 30)
    }

    func whoami() async throws -> DeviceSummary {
        try await get("/hyperlink/devices/me", as: DeviceResponse.self, timeout: 10).device
    }

    /// Sign out: revoke this device's own token, server-side.
    func unpairSelf(deviceID: String) async throws {
        _ = try await send(path: "/hyperlink/devices/\(deviceID)", method: "DELETE", timeout: 15)
    }

    // MARK: - Sessions

    func sessions() async throws -> [ChatSession] {
        try await get("/hyperlink/sessions?limit=100", as: SessionListResponse.self).sessions
    }

    func createSession(title: String = "", modelID: String = "", systemPrompt: String = "") async throws -> ChatSession {
        struct Body: Encodable {
            let title: String
            let model_id: String
            let system_prompt: String
        }
        return try await post(
            "/hyperlink/sessions",
            body: Body(title: title, model_id: modelID, system_prompt: systemPrompt),
            as: SessionResponse.self,
            timeout: 20
        ).session
    }

    func setModel(_ modelID: String, for sessionID: String) async throws -> ChatSession {
        struct Body: Encodable {
            let model_id: String
            let backend: String
        }
        let data = try encoder.encode(Body(model_id: modelID, backend: "lmstudio"))
        let response = try await send(
            path: "/hyperlink/sessions/\(sessionID)", method: "PATCH", body: data, timeout: 20
        )
        return try decode(SessionResponse.self, from: response).session
    }

    /// Rename a conversation.
    ///
    /// The server has taken a title on `PATCH /hyperlink/sessions/{id}`
    /// since HyperLink shipped; nothing on the phone ever sent one, so a
    /// chat kept whichever of its first sixty characters `autotitle`
    /// picked, for ever.
    func rename(_ sessionID: String, to title: String) async throws -> ChatSession {
        struct Body: Encodable { let title: String }
        let data = try encoder.encode(Body(title: title))
        let response = try await send(
            path: "/hyperlink/sessions/\(sessionID)", method: "PATCH", body: data, timeout: 20
        )
        return try decode(SessionResponse.self, from: response).session
    }

    func deleteSession(_ sessionID: String) async throws {
        _ = try await send(path: "/hyperlink/sessions/\(sessionID)", method: "DELETE", timeout: 15)
    }

    func messages(in sessionID: String, afterSeq: Int = 0) async throws -> [ChatMessage] {
        try await get(
            "/hyperlink/sessions/\(sessionID)/messages?after_seq=\(afterSeq)",
            as: MessageListResponse.self
        ).messages
    }

    // MARK: - Signing in to an account (0.72.8)

    struct LoginResult: Decodable, Sendable {
        struct AccountInfo: Decodable, Sendable {
            let account_id: String
            let username: String
        }
        let account: AccountInfo
        let key: String
        let key_id: String
        let owner: String
    }

    /// Sign in once: the server mints a key for the account and returns
    /// it, and that key becomes this app's credential. Chats are then
    /// the account's, on every device that signs in.
    func login(username: String, password: String, deviceName: String) async throws -> LoginResult {
        struct Body: Encodable {
            let username: String
            let password: String
            let device_name: String
        }
        let result = try await post(
            "/hyperlink/login",
            body: Body(username: username, password: password, device_name: deviceName),
            as: LoginResult.self, timeout: 30
        )
        signer = nil
        return result
    }

    // MARK: - The ping before a prompt, and signing it (0.72.8)

    /// Who this credential signs as, learned once per server.
    private var signer: String?

    /// Ping (answered without a model, four seconds at most), then sign.
    /// Nil when there is no credential to sign with — a server that does
    /// not require signatures still takes the prompt.
    func prepareSignature(
        action: String, sessionID: String, content: String, pressedAt: Date
    ) async throws -> PromptSignature? {
        guard let credential = token, !credential.isEmpty else { return nil }
        do {
            if signer == nil {
                signer = try await get("/hyperlink/whoami", as: SigningIdentity.self,
                                       timeout: PromptSigning.pingTimeout).signer
            }
            let me = signer ?? ""
            struct PingBody: Encodable {
                let sent_at: Double
                let chat_session_id: String
                let signature: PromptSignature
            }
            let ping = PromptSigning.sign(
                credential: credential, signer: me, chatSessionID: sessionID,
                action: "ping", signedAt: pressedAt
            )
            let answer = try await post(
                "/hyperlink/ping",
                body: PingBody(sent_at: pressedAt.timeIntervalSince1970, chat_session_id: sessionID,
                               signature: ping),
                as: PingResponse.self, timeout: PromptSigning.pingTimeout
            )
            signer = answer.signer
            return PromptSigning.sign(
                credential: credential, signer: answer.signer, chatSessionID: sessionID,
                serverSessionID: answer.server_session_id, action: action, content: content,
                signedAt: pressedAt
            )
        } catch let error as HyperLinkError {
            if case .serverError(_, _, let status) = error, status == 404 {
                // A server from before 0.72.8: no ping, no signatures.
                return nil
            }
            if case .transport = error {
                throw HyperLinkError.transport(
                    "The server did not answer. Check the connection and send again."
                )
            }
            if case .noReachableEndpoint = error {
                throw HyperLinkError.transport(
                    "None of the server's addresses answered. If you are away from "
                        + "home, check Tailscale is connected on this iPhone."
                )
            }
            throw error
        }
    }

    // MARK: - Chat

    func chat(
        sessionID: String,
        content: String,
        attachmentIDs: [String] = [],
        modelID: String? = nil
    ) async throws -> ChatTurnResponse {
        struct Body: Encodable {
            let content: String
            let attachment_ids: [String]
            let model_id: String?
        }
        return try await post(
            "/hyperlink/sessions/\(sessionID)/chat",
            body: Body(content: content, attachment_ids: attachmentIDs, model_id: modelID),
            as: ChatTurnResponse.self,
            timeout: 600
        )
    }

    /// Build the request for a streaming turn. The stream itself is
    /// driven by `SSEStream`, which needs the `URLRequest` rather than a
    /// decoded result — so this hands one back instead of doing the call.
    func streamingChatRequest(
        sessionID: String,
        content: String,
        attachmentIDs: [String],
        modelID: String?,
        regenerate: Bool = false,
        pressedAt: Date = Date(),
        datasets: [DatasetPick] = [],
        codeSandboxID: String? = nil
    ) async throws -> URLRequest {
        await ensureReachableEndpoint()
        let signature = try await prepareSignature(
            action: regenerate ? "resend" : "send", sessionID: sessionID,
            content: regenerate ? "" : content, pressedAt: pressedAt
        )
        struct Body: Encodable {
            let content: String
            let attachment_ids: [String]
            let model_id: String?
            let stream: Bool
            /// Answer the thread's last message rather than adding one —
            /// what an edit or a resend needs. Sending the text again
            /// would put the same question in the thread twice.
            let regenerate: Bool
            let signature: PromptSignature?
            /// Parts of attached datasets to give the model (0.72.8a3). A
            /// dataset attached without one gets its first rows.
            let datasets: [DatasetPick]
            /// A /code sandbox the model works in for this turn (0.72.8a3).
            let code_sandbox_id: String?
        }
        let body = try encoder.encode(
            Body(content: content, attachment_ids: attachmentIDs, model_id: modelID,
                 stream: true, regenerate: regenerate, signature: signature,
                 datasets: datasets, code_sandbox_id: codeSandboxID)
        )
        // Read after the ping: a probe there may have moved to the address
        // that actually answers.
        guard let base = currentEndpoint else { throw HyperLinkError.notConfigured }
        var request = try makeRequest(
            base: base,
            path: "/hyperlink/sessions/\(sessionID)/chat/stream",
            method: "POST",
            body: body,
            contentType: "application/json",
            authenticated: true,
            timeout: 600
        )
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        return request
    }

    // MARK: - Attachments

    /// Multipart upload, built by hand.
    ///
    /// `URLSession` has no multipart builder and the body is small and
    /// well-specified, so hand-rolling it is less code than a dependency
    /// — but note the exact CRLFs: a `\n` where the spec says `\r\n`
    /// produces a 422 from Starlette that reads like a server bug.
    func upload(data: Data, filename: String, contentType: String, sessionID: String) async throws -> Attachment {
        let boundary = "hyperlink.\(UUID().uuidString)"
        var body = Data()
        func append(_ string: String) { body.append(Data(string.utf8)) }

        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"session_id\"\r\n\r\n")
        append("\(sessionID)\r\n")
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"file\"; filename=\"\(filename)\"\r\n")
        append("Content-Type: \(contentType)\r\n\r\n")
        body.append(data)
        append("\r\n--\(boundary)--\r\n")

        let response = try await send(
            path: "/hyperlink/files",
            method: "POST",
            body: body,
            contentType: "multipart/form-data; boundary=\(boundary)",
            timeout: 300
        )
        return try decode(AttachmentResponse.self, from: response).file
    }

    func attachmentData(_ fileID: String) async throws -> Data {
        try await send(path: "/hyperlink/files/\(fileID)", timeout: 120)
    }

    // MARK: - Models

    /// Every model the server can offer, from every source it has.
    ///
    /// Replaces `bridgeModels()` as the thing the picker shows.
    /// `/bridge/lmstudio/models` asks LM Studio what is loaded, which is
    /// one source of three and the only one that requires a second
    /// application to be running — so a machine with models in
    /// `~/.hypernix/models` and no LM Studio showed an empty list.
    func modelCatalogue() async throws -> ModelCatalogue {
        try await get("/hyperlink/models", as: ModelCatalogue.self, timeout: 30)
    }

    /// The context and usage-or-load rings for one chat (0.72.8).
    func chatRing(_ sessionID: String) async throws -> ChatRing {
        try await get("/hyperlink/sessions/\(sessionID)/ring", as: ChatRing.self, timeout: 10)
    }

    /// Every model loaded right now, on any backend.
    func loadedModels() async throws -> LoadedModelList {
        try await get("/hyperlink/models/loaded", as: LoadedModelList.self, timeout: 20)
    }

    /// What LM Studio specifically has loaded.
    ///
    /// Nothing in the app shows this any more — `modelCatalogue()` is
    /// the list, and it already contains these marked as coming from
    /// the bridge. Kept because it is the only way to ask that narrower
    /// question, and because the answer to "is LM Studio running" is
    /// sometimes the one being asked.
    func bridgeModels() async throws -> BridgeModelsResponse {
        try await get("/bridge/lmstudio/models", as: BridgeModelsResponse.self, timeout: 30)
    }

    // MARK: - Settings

    /// This person's settings, and the bounds this server accepts.
    func preferences() async throws -> PreferencesEnvelope {
        try await get("/hyperlink/preferences", as: PreferencesEnvelope.self, timeout: 20)
    }

    /// Change some settings. Unsent fields are left alone — which is
    /// why this is a PATCH and the patch type is all-optional: a build
    /// that knows about six settings must not blank the four it has
    /// never heard of.
    func savePreferences(_ patch: PreferencesPatch) async throws -> PreferencesEnvelope {
        let data = try await send(
            path: "/hyperlink/preferences", method: "PATCH",
            body: try encoder.encode(patch), timeout: 20
        )
        return try decode(PreferencesEnvelope.self, from: data)
    }

    func resetPreferences() async throws -> PreferencesEnvelope {
        struct Empty: Encodable {}
        return try await post(
            "/hyperlink/preferences/reset", body: Empty(),
            as: PreferencesEnvelope.self, timeout: 20
        )
    }

    /// What could answer a message on this server, and what would now.
    func backends() async throws -> BackendList {
        try await get("/hyperlink/backends", as: BackendList.self, timeout: 20)
    }

    // MARK: - Memory

    func memories(limit: Int = 200) async throws -> MemoryList {
        try await get("/memory/list?limit=\(limit)", as: MemoryList.self, timeout: 20)
    }

    /// What changed since *cursor* (0 the first time). See MemoryMirror.
    func syncMemories(cursor: Int, limit: Int = 200) async throws -> MemorySyncPage {
        try await get("/memory/sync?cursor=\(max(0, cursor))&limit=\(limit)",
                      as: MemorySyncPage.self, timeout: 20)
    }

    @discardableResult
    func rememberFact(_ content: String, category: String = "") async throws -> Bool {
        struct Body: Encodable {
            let content: String
            let category: String
            let source: String
        }
        _ = try await send(
            path: "/memory/create", method: "POST",
            body: try encoder.encode(
                Body(content: content, category: category, source: "manual")
            ),
            timeout: 20
        )
        return true
    }

    @discardableResult
    func editMemory(
        _ memoryID: String, content: String? = nil, pinned: Bool? = nil
    ) async throws -> Bool {
        struct Body: Encodable {
            let memory_id: String
            let content: String?
            let pinned: Bool?
        }
        _ = try await send(
            path: "/memory/edit", method: "POST",
            body: try encoder.encode(
                Body(memory_id: memoryID, content: content, pinned: pinned)
            ),
            timeout: 20
        )
        return true
    }

    /// Each category and how many memories it holds.
    func memoryCategories() async throws -> [MemoryCategory] {
        try await get("/memory/categories", as: MemoryCategoryList.self, timeout: 20).categories
    }

    /// Move a whole category into another (merging when it exists).
    @discardableResult
    func renameMemoryCategory(from old: String, to new: String) async throws -> Int {
        struct Body: Encodable { let from: String; let to: String }
        struct Reply: Decodable { let moved: Int }
        return try await post("/memory/categories/rename", body: Body(from: old, to: new),
                              as: Reply.self, timeout: 20).moved
    }

    /// File memories that are not under a topic under one. Categories a
    /// person chose are left where they are.
    func organiseMemories(dryRun: Bool = false) async throws -> MemoryOrganiseResult {
        struct Body: Encodable { let dry_run: Bool }
        return try await post("/memory/organise", body: Body(dry_run: dryRun),
                              as: MemoryOrganiseResult.self, timeout: 30)
    }

    /// Move one memory to another category.
    func moveMemory(_ memoryID: String, to category: String) async throws {
        struct Body: Encodable { let memory_id: String; let category: String }
        _ = try await send(
            path: "/memory/edit", method: "POST",
            body: try encoder.encode(Body(memory_id: memoryID, category: category)),
            timeout: 20
        )
    }

    // MARK: - Titles and compression

    /// Ask the model to name a chat again from its first exchange.
    func retitle(_ sessionID: String) async throws -> ChatSession {
        struct Empty: Encodable {}
        return try await post("/hyperlink/sessions/\(sessionID)/title", body: Empty(),
                              as: SessionResponse.self, timeout: 120).session
    }

    /// Summarise the older part of a conversation now, rather than when
    /// it next stops fitting. The transcript keeps every message.
    func compress(_ sessionID: String) async throws -> CompactResult {
        struct Body: Encodable { let session_id: String }
        return try await post("/chat/compact/dynamic", body: Body(session_id: sessionID),
                              as: CompactResult.self, timeout: 180)
    }

    // MARK: - Shell

    func shellStatus() async throws -> ShellStatus {
        try await get("/hyperlink/shell", as: ShellStatus.self, timeout: 15)
    }

    func runShell(_ command: String, cwd: String? = nil) async throws -> ShellResult {
        struct Body: Encodable { let command: String; let cwd: String? }
        // The server's own timeout is what bounds the command; this one
        // only has to outlast it.
        return try await post("/hyperlink/shell", body: Body(command: command, cwd: cwd),
                              as: ShellResult.self, timeout: 600)
    }

    func forgetMemory(_ memoryID: String) async throws {
        let escaped = memoryID.addingPercentEncoding(
            withAllowedCharacters: .urlQueryAllowed
        ) ?? memoryID
        struct Empty: Encodable {}
        _ = try await send(
            path: "/memory/delete?memory_id=\(escaped)", method: "POST",
            body: try encoder.encode(Empty()), timeout: 20
        )
    }

    // MARK: - Editing what was said

    /// Rewrite one of your own messages, dropping what came after it.
    ///
    /// The truncation is the feature. Everything below an edited
    /// message was written in reply to the *old* text, and it is also
    /// what gets sent as context on the next turn — so leaving it means
    /// telling the model it said things it never said.
    func editMessage(
        sessionID: String, messageID: String, content: String, truncate: Bool = true,
        pressedAt: Date = Date()
    ) async throws -> MessageEdit {
        struct Body: Encodable {
            let content: String
            let truncate: Bool
            let signature: PromptSignature?
        }
        // An edit is re-signed: same identity, a new time and nonce.
        let signature = try await prepareSignature(
            action: "edit", sessionID: sessionID, content: content, pressedAt: pressedAt
        )
        let data = try await send(
            path: "/hyperlink/sessions/\(sessionID)/messages/\(messageID)",
            method: "PATCH",
            body: try encoder.encode(Body(content: content, truncate: truncate, signature: signature)),
            timeout: 30
        )
        return try decode(MessageEdit.self, from: data)
    }

    /// Remove one message, leaving the rest of the conversation.
    func deleteMessage(sessionID: String, messageID: String) async throws {
        _ = try await send(
            path: "/hyperlink/sessions/\(sessionID)/messages/\(messageID)",
            method: "DELETE",
            timeout: 30
        )
    }

    // MARK: - The runner

    /// What the server is running, where its layers are, and what
    /// backends it can use.
    ///
    /// Readable by any HyperLink caller: knowing which model is
    /// answering is not an administrative secret, and a client that
    /// cannot tell shows the wrong model name.
    func runnerStatus() async throws -> RunnerStatus {
        try await get("/runner/status", as: RunnerStatus.self, timeout: 20)
    }

    /// Where a model's layers would go. Changes nothing.
    func runnerPlan(_ request: RunnerLoadRequest) async throws -> RunnerPlan {
        try await post("/runner/plan", body: request, as: RunnerPlan.self, timeout: 30)
    }

    /// Load a model, replacing whatever was running.
    ///
    /// Switching *is* loading — there is no separate verb, because two
    /// llama.cpp servers on one machine each try to take the VRAM the
    /// other has and the failure lands on the one that was working.
    ///
    /// The timeout is generous because the wait is real: a 70B coming
    /// off a spinning disk takes minutes, and a client that gives up
    /// first leaves a model loading with nothing watching it.
    func runnerLoad(_ request: RunnerLoadRequest) async throws -> RunnerStatus {
        try await post("/runner/load", body: request, as: RunnerStatus.self, timeout: 600)
    }

    /// List a model that is already on the server by symlinking it into
    /// the models folder. *path* is a path on the server: a .gguf, a
    /// folder with one in it, or a hyperNix0x-v2 model folder. Admin only.
    func linkModel(path: String, name: String = "") async throws -> ModelLinkResult {
        struct Body: Encodable { let path: String; let name: String }
        return try await post("/hyperlink/models/link", body: Body(path: path, name: name),
                              as: ModelLinkResult.self, timeout: 30)
    }

    /// Remove a model link. The server removes only a link, never the
    /// model it points at.
    func unlinkModel(name: String) async throws -> ModelLinkResult {
        let escaped = name.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? name
        return try decode(ModelLinkResult.self,
                          from: await send(path: "/hyperlink/models/link/\(escaped)",
                                           method: "DELETE", timeout: 15))
    }

    /// Whether "Move to the HyperNix runner" applies to this caller, and
    /// what LM Studio has loaded. Admins and tailnet devices only.
    func runnerAdoptPreview() async throws -> AdoptPreview {
        try await get("/runner/adopt", as: AdoptPreview.self, timeout: 20)
    }

    /// Unload *modelID* from LM Studio and load the same file on the
    /// runner. If the runner cannot load it, the server puts it back.
    func runnerAdopt(modelID: String?, backend: String = "auto") async throws -> RunnerStatus {
        struct Body: Encodable { let model_id: String?; let backend: String }
        return try await post("/runner/adopt", body: Body(model_id: modelID, backend: backend),
                              as: RunnerStatus.self, timeout: 600)
    }

    /// Stop serving. Unloading nothing is a success, not an error.
    @discardableResult
    func runnerUnload() async throws -> RunnerStatus {
        struct Empty: Encodable {}
        return try await post(
            "/runner/unload", body: Empty(), as: RunnerStatus.self, timeout: 120
        )
    }

    // MARK: - Uptime

    /// What this server is running, and the commands to update it.
    ///
    /// Readable by any caller on purpose: "which version is this and
    /// how do I move it" is the question behind most of the confusing
    /// behaviour people report, and making it an admin secret keeps the
    /// answer from the person who needs it.
    func upgradeAdvice() async throws -> UpgradeAdvice {
        try await get("/hyperlink/upgrade", as: UpgradeAdvice.self, timeout: 20)
    }

    /// What the machine is doing: CPU, memory, swap, disks, GPUs.
    ///
    /// Admin or partial admin server-side — it is a description of
    /// somebody's hardware, so an ordinary phone gets a 403 and the
    /// caller is expected to say so rather than show a blank dashboard.
    func hardware() async throws -> ServerHardware {
        try await get("/hyperlink/hardware", as: ServerHardware.self, timeout: 30)
    }

    /// What the server is running versus what is installed on it.
    ///
    /// Unauthenticated on the server, like /health, so this works even
    /// when a pairing has gone stale — which is one of the moments the
    /// answer matters most.
    func version() async throws -> ServerVersion {
        try await get("/version", as: ServerVersion.self, timeout: 15)
    }

    // MARK: - Maintenance (T1 v1.2.26.12.0.1)

    func maintenancePing() async throws -> MaintenancePing {
        try await get("/maintenance/ping", as: MaintenancePing.self, timeout: 10)
    }

    func maintenanceTimer(_ kind: MaintenanceKind) async throws -> MaintenanceTimerState {
        try await get("/maintenance/\(kind.rawValue)-timer", as: MaintenanceTimerState.self, timeout: 15)
    }

    /// Schedule a restart or an update. `?confirm=true` because the
    /// server treats both as destructive; the app asks the person first.
    func scheduleMaintenance(
        _ kind: MaintenanceKind, inSeconds delay: Int, reason: String
    ) async throws -> MaintenanceTimerState {
        struct Body: Encodable { let delay_seconds: Int; let reason: String }
        return try await post(
            "/maintenance/\(kind.rawValue)-timer?confirm=true",
            body: Body(delay_seconds: delay, reason: reason),
            as: MaintenanceTimerState.self, timeout: 15
        )
    }

    func cancelMaintenance(_ kind: MaintenanceKind) async throws -> MaintenanceTimerState {
        try decode(
            MaintenanceTimerState.self,
            from: await send(
                path: "/maintenance/\(kind.rawValue)-timer?confirm=true",
                method: "DELETE", timeout: 15
            )
        )
    }

    func connections() async throws -> ServerConnections {
        try await get("/util/get-connections", as: ServerConnections.self, timeout: 15)
    }

    func debugLog(after: Int = 0, level: String? = nil, limit: Int = 200) async throws -> DebugLog {
        var path = "/util/debug/log?limit=\(limit)&after=\(after)"
        if let level { path += "&level=\(level)" }
        return try await get(path, as: DebugLog.self, timeout: 15)
    }

    /// How long the server and the machine have been up.
    func uptime() async throws -> ServerUptime {
        try await get("/hyperlink/uptime", as: ServerUptime.self, timeout: 15)
    }

    // MARK: - Stop

    /// Tell the server to stop generating.
    ///
    /// The button used to cancel the phone's read task and nothing else,
    /// so the model finished the whole answer into a socket nobody was
    /// reading. Cancelling locally is still right — it is what makes the
    /// UI respond immediately — but it is half the job, and the missing
    /// half is this call.
    ///
    /// Passing no `generationID` stops whatever is running in this
    /// session, which is what the button means. Passing one is for two
    /// devices open on the same conversation, where "whatever is running
    /// here" would stop the other phone's answer.
    @discardableResult
    func stopGeneration(
        sessionID: String, generationID: String? = nil
    ) async throws -> GenerationStopResult {
        // A query parameter, matching the endpoint: it takes
        // `generation_id` in the query string and no body at all, and a
        // JSON body here would be read as an empty query and silently
        // stop the wrong thing — every generation in the session rather
        // than the named one.
        var path = "/hyperlink/sessions/\(sessionID)/chat/stop"
        if let generationID, !generationID.isEmpty,
           let escaped = generationID.addingPercentEncoding(
               withAllowedCharacters: .urlQueryAllowed
           ) {
            path += "?generation_id=\(escaped)"
        }
        struct Empty: Encodable {}
        return try await post(
            path, body: Empty(), as: GenerationStopResult.self, timeout: 15
        )
    }

    func resolveModel(pageURL: String, fileURL: String, prefer: String) async throws -> ResolvedModel {
        try await post(
            "/hyperlink/models/resolve",
            body: HFResolveRequest(
                pageURL: pageURL, fileURL: fileURL, prefer: prefer, includeVision: true
            ),
            as: ResolvedModel.self,
            timeout: 60
        )
    }

    // MARK: - Sync (0.72.4.post9)

    /// Changes since `cursor`, as a bounded page.
    ///
    /// Loop until `more` is false, carrying `cursor` forward from each
    /// page. Do **not** advance it by the page size: a filtered feed
    /// skips rows, and guessing would skip real changes with them.
    func sync(
        cursor: Int,
        limit: Int = 100,
        sessionID: String? = nil,
        entities: [String]? = nil
    ) async throws -> SyncPage {
        var path = "/hyperlink/sync?cursor=\(cursor)&limit=\(limit)"
        if let sessionID, !sessionID.isEmpty {
            path += "&session_id=\(sessionID)"
        }
        if let entities, !entities.isEmpty {
            path += "&entities=\(entities.joined(separator: ","))"
        }
        return try await get(path, as: SyncPage.self)
    }

    /// Claim an idempotency key before sending a turn.
    ///
    /// The phone cannot tell "the server never saw it" from "the server
    /// saw it and the reply was lost", so it retries — and without a
    /// key that produces two identical messages and two replies, one of
    /// which cost real tokens for nothing. Mint the id **before** the
    /// first attempt and reuse it on every retry.
    func claim(clientMsgID: String) async throws -> SyncClaim {
        try await post(
            "/hyperlink/sync/claim",
            body: SyncClaimRequest(clientMsgID: clientMsgID),
            as: SyncClaim.self,
            timeout: 20
        )
    }

    /// An id for one outbound turn.
    ///
    /// A UUID rather than a counter: a counter resets when the app is
    /// reinstalled, and a reused key would silently return an old
    /// turn's answer instead of sending the new one.
    static func newClientMessageID() -> String {
        "cmsg_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24)
    }

    // MARK: - Push notifications (0.72.4.post9)

    /// Register this device's APNs token.
    ///
    /// Safe to call on every launch — iOS hands the app a token each
    /// time, and the server updates rather than duplicating. The
    /// response carries a fingerprint; the token is never returned.
    func registerPush(
        token: Data,
        bundleID: String,
        environment: String = "production",
        events: [String]? = nil
    ) async throws -> PushRegistration {
        let hex = token.map { String(format: "%02x", $0) }.joined()
        let response: PushRegistrationResponse = try await post(
            "/hyperlink/push",
            body: PushRegisterRequest(
                token: hex, platform: "ios", bundleID: bundleID,
                environment: environment, events: events
            ),
            as: PushRegistrationResponse.self,
            timeout: 20
        )
        return response.registration
    }

    func pushRegistrations(includeDisabled: Bool = false) async throws -> PushRegistrationList {
        try await get(
            "/hyperlink/push?include_disabled=\(includeDisabled)",
            as: PushRegistrationList.self
        )
    }

    /// What this server can notify about.
    ///
    /// Fetched rather than hard-coded, so a server that gains an event
    /// kind can offer it without an App Store release.
    func pushEventCatalogue() async throws -> [String] {
        try await get("/hyperlink/push/events", as: PushEventCatalogue.self).events
    }

    func setPushEvents(
        registrationID: String, events: [String]
    ) async throws -> PushRegistration {
        let data = try encoder.encode(PushEventsRequest(events: events))
        let response: PushRegistrationResponse = try decode(
            PushRegistrationResponse.self,
            from: await send(
                path: "/hyperlink/push/\(registrationID)", method: "PATCH",
                body: data, timeout: 20
            )
        )
        return response.registration
    }

    func unregisterPush(registrationID: String) async throws {
        _ = try await send(
            path: "/hyperlink/push/\(registrationID)", method: "DELETE", timeout: 20
        )
    }

    // MARK: - Search (0.72.4.post9)

    /// Search this account's sessions and messages.
    ///
    /// Check `capped` before presenting the result as complete: the
    /// server bounds its scan, and a silent partial answer is what
    /// makes someone conclude a conversation is gone.
    func search(
        _ query: String,
        limit: Int = 25,
        sessionID: String? = nil,
        includeArchived: Bool = false,
        roles: [String]? = nil
    ) async throws -> SearchResults {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            // The server rejects an empty `q` with a 422. Answering
            // locally keeps an empty search box from producing an error
            // banner on every keystroke.
            return SearchResults(hits: [], scanned: 0, capped: false, terms: [])
        }
        let escaped = trimmed.addingPercentEncoding(
            withAllowedCharacters: .urlQueryAllowed
        ) ?? trimmed
        var path = "/hyperlink/search?q=\(escaped)&limit=\(limit)"
        if let sessionID, !sessionID.isEmpty {
            path += "&session_id=\(sessionID)"
        }
        if includeArchived {
            path += "&include_archived=true"
        }
        if let roles, !roles.isEmpty {
            path += "&roles=\(roles.joined(separator: ","))"
        }
        return try await get(path, as: SearchResults.self, timeout: 30)
    }
}
