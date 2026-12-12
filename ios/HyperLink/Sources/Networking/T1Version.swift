import Foundation

/// A T1 API version, parsed the way the server parses it.
///
/// Mirrors `hypernix.t1api.version.T1Version`: six numbers,
/// `api.major.year.month.feature.fix`, written either short
/// (`1.2.26.12.0.1`) or long (`1.2.2026.12.0.1`). Both spellings of one
/// version compare equal. `api.major` is the *generation*: within one,
/// the API only adds, so an older server in the same generation simply
/// lacks the newer endpoints.
struct T1Version: Comparable, Hashable, Sendable, CustomStringConvertible {
    let api: Int
    let major: Int
    let year: Int      // four digits, always
    let month: Int
    let feature: Int
    let fix: Int

    /// The generation this build of HyperLink is written against.
    static let supportedGeneration = "1.2"
    /// The release that added `/maintenance/*` and `/util/*`.
    static let maintenance = T1Version(api: 1, major: 2, year: 2026, month: 12, feature: 0, fix: 1)

    init(api: Int, major: Int, year: Int, month: Int, feature: Int, fix: Int) {
        self.api = api
        self.major = major
        self.year = year < 100 ? 2000 + year : year
        self.month = month
        self.feature = feature
        self.fix = fix
    }

    /// Accepts "1.2.26.12.0.1", "1.2.2026.12.0.1", "v1.2.26.12.0.1",
    /// "t1 v1.2.26.12.0.1". Nil for anything else, including empty.
    init?(_ text: String) {
        var trimmed = text.trimmingCharacters(in: .whitespaces).lowercased()
        if trimmed.hasPrefix("t1") { trimmed = String(trimmed.dropFirst(2)).trimmingCharacters(in: .whitespaces) }
        if trimmed.hasPrefix("v") { trimmed.removeFirst() }
        let parts = trimmed.split(separator: ".").map { Int($0) }
        guard parts.count == 6, parts.allSatisfy({ $0 != nil && $0! >= 0 }) else { return nil }
        let n = parts.map { $0! }
        self.init(api: n[0], major: n[1], year: n[2], month: n[3], feature: n[4], fix: n[5])
    }

    var generation: String { "\(api).\(major)" }
    var short: String { "\(api).\(major).\(year % 100).\(month).\(feature).\(fix)" }
    var description: String { short }

    private var key: [Int] { [api, major, year, month, feature, fix] }
    static func < (lhs: T1Version, rhs: T1Version) -> Bool { lhs.key.lexicographicallyPrecedes(rhs.key) }

    /// Whether a server running *self* can be used by this app.
    enum Compatibility: Equatable {
        case supported
        /// Older generation: endpoints this app relies on were removed or
        /// changed. Update the server.
        case serverTooOld
        /// Newer generation than this app knows. Update HyperLink.
        case serverTooNew
    }

    var compatibility: Compatibility {
        let supported = T1Version.maintenance
        if api != supported.api { return api < supported.api ? .serverTooOld : .serverTooNew }
        if major != supported.major { return major < supported.major ? .serverTooOld : .serverTooNew }
        return .supported
    }

    /// The server has `/maintenance/*` and `/util/*`.
    var hasMaintenance: Bool { self >= T1Version.maintenance }
}
