import Foundation

// `/maintenance/*` and `/util/*`, T1 v1.2.26.12.0.1.

enum MaintenanceKind: String, CaseIterable, Identifiable, Sendable {
    case reboot
    case update

    var id: String { rawValue }
    var title: String { self == .reboot ? "Restart the server" : "Update and restart" }
    var systemImage: String { self == .reboot ? "arrow.clockwise.circle" : "arrow.down.circle" }
}

struct MaintenanceTimer: Decodable, Equatable, Sendable {
    let kind: String
    let dueAt: Double
    let scheduledAt: Double
    let secondsLeft: Double
    let scheduledBy: String
    let reason: String

    var due: Date { Date(timeIntervalSince1970: dueAt) }

    enum CodingKeys: String, CodingKey {
        case kind, reason
        case dueAt = "due_at"
        case scheduledAt = "scheduled_at"
        case secondsLeft = "seconds_left"
        case scheduledBy = "scheduled_by"
    }
}

struct MaintenancePing: Decodable, Sendable {
    let pong: Bool
    let serverTime: Double
    let t1Version: String
    let version: String
    let uptimeSeconds: Double
    let pending: [MaintenanceTimer]

    enum CodingKeys: String, CodingKey {
        case pong, version, pending
        case serverTime = "server_time"
        case t1Version = "t1_version"
        case uptimeSeconds = "uptime_seconds"
    }
}

struct MaintenanceTimerState: Decodable, Sendable {
    let kind: String
    let timer: MaintenanceTimer?
    let action: String
    let available: Bool
    let unavailableReason: String
    let lastResult: String

    enum CodingKeys: String, CodingKey {
        case kind, timer, action, available
        case unavailableReason = "unavailable_reason"
        case lastResult = "last_result"
    }
}

struct ServerConnectionEntry: Decodable, Identifiable, Sendable {
    let address: String
    let lastSeen: Double
    let idleSeconds: Double
    let requests: Int
    let inFlight: Int
    let lastPath: String
    let userAgent: String

    var id: String { address }

    enum CodingKeys: String, CodingKey {
        case address, requests
        case lastSeen = "last_seen"
        case idleSeconds = "idle_seconds"
        case inFlight = "in_flight"
        case lastPath = "last_path"
        case userAgent = "user_agent"
    }
}

struct PairedDeviceActivity: Decodable, Identifiable, Sendable {
    let deviceID: String
    let name: String
    let platform: String
    let appVersion: String
    let lastSeen: Double?
    let lastAddress: String

    var id: String { deviceID }

    enum CodingKeys: String, CodingKey {
        case name, platform
        case deviceID = "device_id"
        case appVersion = "app_version"
        case lastSeen = "last_seen"
        case lastAddress = "last_address"
    }
}

struct ServerConnections: Decodable, Sendable {
    let clients: [ServerConnectionEntry]
    let devices: [PairedDeviceActivity]
    let inFlight: Int
    let generationCount: Int

    enum CodingKeys: String, CodingKey {
        case clients, devices, generations
        case inFlight = "in_flight"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        clients = try c.decode([ServerConnectionEntry].self, forKey: .clients)
        devices = try c.decode([PairedDeviceActivity].self, forKey: .devices)
        inFlight = try c.decode(Int.self, forKey: .inFlight)
        // Each is a free-form dict; only the count is shown.
        struct Any_: Decodable {}
        generationCount = (try? c.decode([Any_].self, forKey: .generations).count) ?? 0
    }
}

struct DebugLogEntry: Decodable, Identifiable, Sendable {
    let seq: Int
    let time: Double
    let level: String
    let logger: String
    let message: String

    var id: Int { seq }
}

struct DebugLog: Decodable, Sendable {
    let entries: [DebugLogEntry]
    let capacity: Int
    let lastSeq: Int

    enum CodingKeys: String, CodingKey {
        case entries, capacity
        case lastSeq = "last_seq"
    }
}
