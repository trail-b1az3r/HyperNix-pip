import Foundation

/// Why a server address cannot work, decided before a request is sent.
///
/// Two of the addresses a person will naturally try are unreachable by
/// construction, and iOS reports both in words that describe Apple's
/// policy rather than the situation:
///
/// - `127.0.0.1:8000` — on a phone that is *the phone*. The request goes
///   out, finds nothing, and comes back "Could not connect to the
///   server", which reads like the PC is down.
/// - any public host over `http://` — refused by App Transport Security,
///   correctly.
///
/// A Tailscale address (`100.109.195.71:8000`, or one in
/// `fd7a:115c:a1e0::/48`) used to be a third. iOS 17 and later match ATS
/// exception keys against IP literals and CIDR ranges, not only names,
/// so Info.plist now excepts Tailscale's ranges directly and a bare
/// tailnet IP works. Before 1.2.26.12.0.1 this check refused it, and a
/// phone whose MagicDNS was not resolving had no working address at all.
enum AddressAdvice: Equatable {
    /// Send it. Nothing here will stop the request.
    case ok
    /// Do not send it — it cannot succeed, for the stated reason.
    case refuse(reason: String, fix: String)

    var isRefusal: Bool {
        if case .refuse = self { return true }
        return false
    }

    /// The message to show, or nil when there is nothing to say.
    var message: String? {
        if case let .refuse(reason, fix) = self { return reason + "\n\n" + fix }
        return nil
    }
}

enum AddressCheck {
    /// Hosts that name the device the app is running on.
    private static let loopbackNames: Set<String> = ["localhost", "::1", "[::1]"]

    /// Judge *address* the way it will be spelled on the wire.
    ///
    /// Takes the already-normalized form so that this and the request
    /// agree about the scheme and port — checking the raw text and
    /// sending the normalized one is how a validator ends up passing an
    /// address the request then fails on.
    static func advice(for address: String) -> AddressAdvice {
        let normalized = HyperLinkClient.normalize(address)
        guard let url = URL(string: normalized), let host = url.host else { return .ok }
        let scheme = (url.scheme ?? "http").lowercased()
        let bare = host.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[]"))

        if isLoopback(bare) {
            return .refuse(
                reason: "\(host) is this iPhone, not your computer. Nothing on the "
                    + "phone is listening there, so the connection fails no matter "
                    + "what the PC is doing.",
                fix: "On the computer running HyperNix, run `waiter hyperlink pair`. "
                    + "It prints an address this phone can actually reach — a "
                    + "192.168.x.y one on your home network, or a Tailscale name "
                    + "ending in .ts.net that also works away from home."
            )
        }

        // https is never blocked, whatever the host is.
        guard scheme == "http" else { return .ok }

        if isIPv4Literal(bare) || bare.contains(":") {
            if isPrivateIPv4(bare) { return .ok }  // NSAllowsLocalNetworking
            // Info.plist excepts 100.64.0.0/10 and fd7a:115c:a1e0::/48.
            if isTailscaleIPv4(bare) || isTailscaleIPv6(bare) { return .ok }
            return .refuse(
                reason: "iOS will not make a plain-HTTP request to the public address "
                    + "\(host). App Transport Security allows insecure HTTP only on "
                    + "your local network and over Tailscale.",
                fix: "Use https://, or reach the machine over Tailscale by its "
                    + ".ts.net name."
            )
        }

        // A hostname. Local and tailnet names are exempted in Info.plist.
        if bare.hasSuffix(".local") || bare == "local" { return .ok }
        if bare == "ts.net" || bare.hasSuffix(".ts.net") { return .ok }

        return .refuse(
            reason: "iOS will not make a plain-HTTP request to \(host). App Transport "
                + "Security allows insecure HTTP only on your local network, to "
                + ".local names, and to .ts.net names.",
            fix: "Use https://, or reach the machine over Tailscale by its .ts.net "
                + "name — `waiter hyperlink pair` prints it."
        )
    }

    // MARK: - Address shapes

    static func isLoopback(_ host: String) -> Bool {
        if loopbackNames.contains(host) { return true }
        guard let octets = ipv4Octets(host) else { return false }
        return octets[0] == 127
    }

    /// RFC 1918 plus link-local — what `NSAllowsLocalNetworking` exempts.
    static func isPrivateIPv4(_ host: String) -> Bool {
        guard let o = ipv4Octets(host) else { return false }
        if o[0] == 10 { return true }
        if o[0] == 172 && (16...31).contains(o[1]) { return true }
        if o[0] == 192 && o[1] == 168 { return true }
        if o[0] == 169 && o[1] == 254 { return true }
        return false
    }

    /// 100.64.0.0/10 — the shared address space Tailscale assigns.
    /// Deliberately *not* folded into `isPrivateIPv4`: it is not RFC 1918
    /// and `NSAllowsLocalNetworking` does not cover it. It works because
    /// Info.plist names the range in `NSExceptionDomains`.
    static func isTailscaleIPv4(_ host: String) -> Bool {
        guard let o = ipv4Octets(host) else { return false }
        return o[0] == 100 && (64...127).contains(o[1])
    }

    /// fd7a:115c:a1e0::/48 — Tailscale's IPv6 range, also excepted.
    static func isTailscaleIPv6(_ host: String) -> Bool {
        host.lowercased().hasPrefix("fd7a:115c:a1e0:")
    }

    static func isIPv4Literal(_ host: String) -> Bool { ipv4Octets(host) != nil }

    private static func ipv4Octets(_ host: String) -> [Int]? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        var octets: [Int] = []
        for part in parts {
            guard let value = Int(part), (0...255).contains(value), !part.isEmpty else {
                return nil
            }
            octets.append(value)
        }
        return octets
    }
}

/// Turn a failure that already happened into something actionable.
///
/// The pre-flight check above catches what it can see. This catches what
/// only the network can tell us, and exists for the same reason: the
/// system's own wording describes a policy or an errno, not a situation
/// anyone can act on.
enum FailureAdvice {
    static func explain(_ error: Error, address: String) -> String {
        let text = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
        let host = URL(string: HyperLinkClient.normalize(address))?.host ?? address

        if text.contains("App Transport Security") {
            // Reached here rather than pre-flight, so the address looked
            // permissible and was not. Say what ATS actually allows.
            return "iOS blocked this request before it left the phone: plain HTTP is "
                + "allowed only on your local network, to .local names, and over "
                + "Tailscale (.ts.net names and 100.x addresses).\n\nUse the "
                + "machine's .ts.net name or Tailscale IP, or put the server "
                + "behind https://.\n\n(\(text))"
        }

        let nsError = error as NSError
        let refused = nsError.code == NSURLErrorCannotConnectToHost
            || text.localizedCaseInsensitiveContains("could not connect")
            || text.localizedCaseInsensitiveContains("connection refused")
        if refused {
            return "Nothing answered at \(host).\n\nCheck the server is running — "
                + "`hypernix-t1 status` on the PC — and that the address and port "
                + "match what `waiter hyperlink pair` printed."
        }

        if nsError.code == NSURLErrorTimedOut {
            return "\(host) did not answer in time.\n\nIf that is a Tailscale address, "
                + "check Tailscale is connected on this iPhone and both machines are "
                + "on the tailnet (`tailscale status`). On a home network, check the "
                + "phone and the PC are on the same Wi-Fi."
        }

        if nsError.code == NSURLErrorCannotFindHost {
            return "\(host) could not be resolved.\n\nFor a Tailscale name, MagicDNS "
                + "has to be on. For a .local name, both machines need to be on the "
                + "same network."
        }

        return text
    }
}
