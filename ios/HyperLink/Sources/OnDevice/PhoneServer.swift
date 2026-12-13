//  PhoneServer.swift
//  HyperLink as a server: the model loaded on this iPhone, answered over
//  the network.
//
//  WHAT IT SERVES
//
//  An OpenAI-shaped API, because that is what every client already
//  speaks (HyperNix's own `--openai-base`, curl, other apps):
//
//    GET  /health                  no token needed; says whether a model is loaded
//    GET  /maintenance/ping        same as on a T1 server
//    GET  /v1/models               the loaded model
//    POST /v1/chat/completions     answers, streamed (SSE) or whole
//
//  Every route but the two above needs `Authorization: Bearer <token>`.
//  The token is made fresh each time serving starts and shown on the
//  screen, so a phone left serving on a café's Wi-Fi is not an open
//  model for the room.
//
//  WHAT IT CANNOT DO
//
//  iOS suspends an app soon after it leaves the screen, and the listener
//  with it. So serving keeps the screen awake (idle timer off) and stops
//  answering when the app is put away. That is the platform, not a bug
//  to fix: there is no background mode for "be a server".
//
//  Plain HTTP on the local network or a tailnet. Tailscale encrypts the
//  link itself; on Wi-Fi the token is the only guard.

import Foundation
import Network
import UIKit

@MainActor
final class PhoneServer: ObservableObject {
    enum State: Equatable {
        case stopped
        case starting
        case serving(port: UInt16)
        case failed(String)
    }

    @Published private(set) var state: State = .stopped
    @Published private(set) var token = ""
    @Published private(set) var addresses: [String] = []
    @Published private(set) var requestsServed = 0

    static let defaultPort: UInt16 = 8765

    private let inference: LocalInference
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "hyperlink.phone-server")

    init(inference: LocalInference) {
        self.inference = inference
    }

    var isServing: Bool {
        if case .serving = state { return true }
        return false
    }

    func start(port: UInt16 = PhoneServer.defaultPort) {
        guard listener == nil else { return }
        token = Self.makeToken()
        state = .starting
        do {
            let parameters = NWParameters.tcp
            parameters.allowLocalEndpointReuse = true
            let listener = try NWListener(using: parameters, on: NWEndpoint.Port(rawValue: port)!)
            listener.stateUpdateHandler = { [weak self] newState in
                Task { @MainActor in self?.listenerChanged(newState, port: port) }
            }
            listener.newConnectionHandler = { [weak self] connection in
                guard let self else { connection.cancel(); return }
                Task { @MainActor in self.accept(connection) }
            }
            listener.start(queue: queue)
            self.listener = listener
        } catch {
            state = .failed(error.localizedDescription)
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
        state = .stopped
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private func listenerChanged(_ newState: NWListener.State, port: UInt16) {
        switch newState {
        case .ready:
            state = .serving(port: listener?.port?.rawValue ?? port)
            addresses = Self.localAddresses()
            UIApplication.shared.isIdleTimerDisabled = true
        case .failed(let error):
            listener?.cancel()
            listener = nil
            state = .failed(error.localizedDescription)
            UIApplication.shared.isIdleTimerDisabled = false
        case .cancelled:
            if case .failed = state {} else { state = .stopped }
        default:
            break
        }
    }

    // MARK: - One request per connection

    private func accept(_ connection: NWConnection) {
        connection.start(queue: queue)
        Task {
            let request = await HTTPRequest.read(from: connection)
            guard let request else { connection.cancel(); return }
            await self.handle(request, on: connection)
        }
    }

    private func handle(_ request: HTTPRequest, on connection: NWConnection) async {
        requestsServed += 1
        let open: Set<String> = ["/health", "/maintenance/ping"]
        if !open.contains(request.path) && request.bearer != token {
            await respond(connection, status: 401, json: ["error": ["message": "Missing or wrong bearer token."]])
            return
        }
        let modelName = inference.loaded?.displayName
        switch (request.method, request.path) {
        case ("GET", "/health"):
            await respond(connection, status: 200, json: [
                "status": "ok", "host": "hyperlink-iphone",
                "model_loaded": modelName != nil, "model": modelName.map { $0 as Any } ?? NSNull(),
            ])
        case ("GET", "/maintenance/ping"):
            await respond(connection, status: 200, json: [
                "ok": true, "time": ISO8601DateFormatter().string(from: Date()),
            ])
        case ("GET", "/v1/models"):
            let data: [[String: Any]] = modelName.map {
                [["id": $0, "object": "model", "owned_by": "hyperlink-iphone"]]
            } ?? []
            await respond(connection, status: 200, json: ["object": "list", "data": data])
        case ("POST", "/v1/chat/completions"):
            await chatCompletions(request, on: connection, model: modelName)
        default:
            await respond(connection, status: 404, json: ["error": ["message": "No such route: \(request.path)"]])
        }
    }

    private func chatCompletions(_ request: HTTPRequest, on connection: NWConnection, model: String?) async {
        guard let model else {
            await respond(connection, status: 503, json: ["error": ["message":
                "No model is loaded on the iPhone. Load one in HyperLink's On iPhone tab."]])
            return
        }
        guard let body = try? JSONSerialization.jsonObject(with: request.body) as? [String: Any],
              let messages = body["messages"] as? [[String: Any]], !messages.isEmpty
        else {
            await respond(connection, status: 400, json: ["error": ["message": "Expected a JSON body with messages."]])
            return
        }
        let prompt = Self.prompt(from: messages)
        let stream = body["stream"] as? Bool ?? false
        let id = "chatcmpl-\(UUID().uuidString.prefix(12))"
        let created = Int(Date().timeIntervalSince1970)
        let tokens = inference.generate(prompt: prompt)

        if stream {
            await send(connection, Data("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n".utf8), close: false)
            do {
                for try await token in tokens where !token.text.isEmpty {
                    let chunk: [String: Any] = [
                        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [["index": 0, "delta": ["content": token.text], "finish_reason": NSNull()]],
                    ]
                    await send(connection, Self.sse(chunk), close: false)
                }
                let done: [String: Any] = [
                    "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [["index": 0, "delta": [:], "finish_reason": "stop"]],
                ]
                await send(connection, Self.sse(done) + Data("data: [DONE]\n\n".utf8), close: true)
            } catch {
                await send(connection, Self.sse(["error": ["message": error.localizedDescription]]), close: true)
            }
            return
        }

        do {
            var text = ""
            for try await token in tokens { text += token.text }
            await respond(connection, status: 200, json: [
                "id": id, "object": "chat.completion", "created": created, "model": model,
                "choices": [["index": 0, "message": ["role": "assistant", "content": text],
                             "finish_reason": "stop"]],
            ])
        } catch {
            await respond(connection, status: 500, json: ["error": ["message": error.localizedDescription]])
        }
    }

    // MARK: - Helpers

    /// The runner takes one prompt and the system prompt from settings.
    /// A single user turn goes in as it is; a longer conversation goes in
    /// as a labelled transcript ending on the turn to answer.
    nonisolated static func prompt(from messages: [[String: Any]]) -> String {
        let turns = messages.compactMap { message -> (String, String)? in
            guard let role = message["role"] as? String else { return nil }
            if let text = message["content"] as? String { return (role, text) }
            if let parts = message["content"] as? [[String: Any]] {
                return (role, parts.compactMap { $0["text"] as? String }.joined(separator: "\n"))
            }
            return nil
        }
        if turns.count == 1 { return turns[0].1 }
        var lines = turns.map { role, text in "\(role.capitalized): \(text)" }
        lines.append("Assistant:")
        return lines.joined(separator: "\n\n")
    }

    nonisolated static func sse(_ object: [String: Any]) -> Data {
        let json = (try? JSONSerialization.data(withJSONObject: object)) ?? Data("{}".utf8)
        return Data("data: ".utf8) + json + Data("\n\n".utf8)
    }

    private func respond(_ connection: NWConnection, status: Int, json: [String: Any]) async {
        let body = (try? JSONSerialization.data(withJSONObject: json)) ?? Data("{}".utf8)
        let reason = [200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
                      500: "Internal Server Error", 503: "Service Unavailable"][status] ?? "OK"
        let head = "HTTP/1.1 \(status) \(reason)\r\nContent-Type: application/json\r\n"
            + "Content-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        await send(connection, Data(head.utf8) + body, close: true)
    }

    private func send(_ connection: NWConnection, _ data: Data, close: Bool) async {
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            connection.send(content: data, isComplete: close, completion: .contentProcessed { _ in
                if close { connection.cancel() }
                done.resume()
            })
        }
    }

    nonisolated static func makeToken() -> String {
        let alphabet = Array("abcdefghjkmnpqrstuvwxyz23456789")
        return String((0..<24).map { _ in alphabet.randomElement()! })
    }

    /// IPv4 addresses a client can use: Wi-Fi (en*) and Tailscale (utun,
    /// 100.64.0.0/10). Loopback and link-local are left out.
    nonisolated static func localAddresses() -> [String] {
        var found: [String] = []
        var head: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&head) == 0, let first = head else { return [] }
        defer { freeifaddrs(head) }
        var cursor: UnsafeMutablePointer<ifaddrs>? = first
        while let entry = cursor {
            defer { cursor = entry.pointee.ifa_next }
            guard let addr = entry.pointee.ifa_addr, addr.pointee.sa_family == UInt8(AF_INET) else { continue }
            let name = String(cString: entry.pointee.ifa_name)
            guard name.hasPrefix("en") || name.hasPrefix("utun") else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            guard getnameinfo(addr, socklen_t(addr.pointee.sa_len), &host, socklen_t(host.count),
                              nil, 0, NI_NUMERICHOST) == 0 else { continue }
            let ip = String(cString: host)
            if ip.hasPrefix("169.254.") || ip.hasPrefix("127.") { continue }
            if name.hasPrefix("utun") && !ip.hasPrefix("100.") { continue }
            found.append(ip)
        }
        return Array(Set(found)).sorted()
    }
}

/// Just enough HTTP/1.1 to read one request: the head, then
/// Content-Length bytes of body. No keep-alive, no chunked uploads.
struct HTTPRequest: Sendable {
    let method: String
    let path: String
    let headers: [String: String]
    let body: Data

    var bearer: String? {
        guard let value = headers["authorization"], value.lowercased().hasPrefix("bearer ") else { return nil }
        return String(value.dropFirst(7)).trimmingCharacters(in: .whitespaces)
    }

    static let maxBytes = 4 << 20

    static func read(from connection: NWConnection) async -> HTTPRequest? {
        var buffer = Data()
        let separator = Data("\r\n\r\n".utf8)
        while buffer.range(of: separator) == nil {
            guard buffer.count < maxBytes, let chunk = await receive(connection) else { return nil }
            buffer.append(chunk)
        }
        let split = buffer.range(of: separator)!
        guard let head = String(data: buffer[..<split.lowerBound], encoding: .utf8) else { return nil }
        var lines = head.components(separatedBy: "\r\n")
        let start = lines.removeFirst().split(separator: " ")
        guard start.count >= 2 else { return nil }
        var headers: [String: String] = [:]
        for line in lines {
            guard let colon = line.firstIndex(of: ":") else { continue }
            headers[line[..<colon].lowercased()] = line[line.index(after: colon)...]
                .trimmingCharacters(in: .whitespaces)
        }
        var body = Data(buffer[split.upperBound...])
        let length = min(Int(headers["content-length"] ?? "0") ?? 0, maxBytes)
        while body.count < length {
            guard let chunk = await receive(connection) else { return nil }
            body.append(chunk)
        }
        let target = String(start[1])
        let path = target.split(separator: "?", maxSplits: 1).first.map(String.init) ?? target
        return HTTPRequest(method: String(start[0]), path: path, headers: headers, body: body.prefix(length))
    }

    private static func receive(_ connection: NWConnection) async -> Data? {
        await withCheckedContinuation { done in
            connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, isComplete, error in
                if let data, !data.isEmpty { done.resume(returning: data) }
                else if error != nil || isComplete { done.resume(returning: nil) }
                else { done.resume(returning: Data()) }
            }
        }
    }
}
