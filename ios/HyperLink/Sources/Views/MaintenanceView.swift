//  MaintenanceView.swift
//  Ping, restart and update timers, who is connected, and the server log.
//
//  Backed by /maintenance/* and /util/*, added in T1 v1.2.26.12.0.1. The
//  Settings row that opens this only appears on a server that new.
//
//  Restart and update are *timers*, never "now": whoever else is talking
//  to the server sees the countdown on their own phone, and whoever set
//  it can change their mind. "Restart" restarts the HyperNix server
//  process; the computer itself is not rebooted. Scheduling needs an
//  admin credential, and the server says so if this one is not.

import SwiftUI

struct MaintenanceView: View {
    @Environment(AppState.self) private var state
    @Environment(\.hyperLinkTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var ping: MaintenancePing?
    @State private var roundTrip: TimeInterval?
    @State private var pingError: String?
    @State private var timers: [MaintenanceKind: MaintenanceTimerState] = [:]
    @State private var connections: ServerConnections?
    @State private var connectionsError: String?
    @State private var confirming: MaintenanceKind?
    @State private var delayMinutes = 2
    @State private var actionError: String?
    @State private var busy = false

    var body: some View {
        List {
            pingSection
            ForEach(MaintenanceKind.allCases) { kind in
                timerSection(kind)
            }
            connectionsSection
            Section {
                NavigationLink {
                    DebugLogView()
                } label: {
                    Label("Server log", systemImage: "doc.text.magnifyingglass")
                }
            } footer: {
                Text("The newest lines the server has logged. Needs an admin credential.")
            }
        }
        .navigationTitle("Maintenance")
        .refreshable { await load() }
        .task { await load() }
        // Counts down the timers without asking the server every second.
        .task(id: timers.values.contains { $0.timer != nil }) {
            while !Task.isCancelled && timers.values.contains(where: { $0.timer != nil }) {
                try? await Task.sleep(for: .seconds(15))
                await loadTimers()
            }
        }
        .confirmationDialog(
            confirming?.title ?? "",
            isPresented: Binding(get: { confirming != nil }, set: { if !$0 { confirming = nil } }),
            titleVisibility: .visible,
            presenting: confirming
        ) { kind in
            Button("\(kind == .reboot ? "Restart" : "Update") in \(delayMinutes) min", role: .destructive) {
                Task { await schedule(kind) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { kind in
            Text(timers[kind]?.action ?? "")
        }
        .alert("Could not do that", isPresented: Binding(
            get: { actionError != nil }, set: { if !$0 { actionError = nil } }
        )) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(actionError ?? "")
        }
    }

    // MARK: - Sections

    private var pingSection: some View {
        Section("Ping") {
            if let ping {
                LabeledContent("Round trip") {
                    Text(roundTrip.map { String(format: "%.0f ms", $0 * 1000) } ?? "—")
                        .monospacedDigit()
                        .contentTransition(.numericText())
                }
                LabeledContent("Clock difference") {
                    let drift = ping.serverTime - Date().timeIntervalSince1970
                    Text(abs(drift) < 1 ? "in sync" : String(format: "%+.1f s", drift))
                        .monospacedDigit()
                }
                LabeledContent("T1 API", value: "v" + ping.t1Version)
                LabeledContent("Server up for", value: Duration.seconds(ping.uptimeSeconds)
                    .formatted(.units(allowed: [.days, .hours, .minutes], width: .abbreviated)))
            } else if let pingError {
                Label(pingError, systemImage: "wifi.exclamationmark")
                    .foregroundStyle(.secondary)
            } else {
                ProgressView()
            }
            Button {
                Task { await runPing() }
            } label: {
                Label("Ping again", systemImage: "dot.radiowaves.left.and.right")
            }
        }
    }

    @ViewBuilder
    private func timerSection(_ kind: MaintenanceKind) -> some View {
        let current = timers[kind]
        Section {
            if let timer = current?.timer {
                HStack {
                    Label {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(timerInterval: Date()...max(Date(), timer.due), countsDown: true)
                                .font(.title3.monospacedDigit().weight(.semibold))
                            Text("Set by \(timer.scheduledBy)"
                                 + (timer.reason.isEmpty ? "" : ": \(timer.reason)"))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    } icon: {
                        Image(systemName: kind.systemImage).symbolEffect(.pulse)
                    }
                    Spacer()
                    Button("Cancel", role: .destructive) {
                        Task { await cancel(kind) }
                    }
                    .buttonStyle(.bordered)
                    .disabled(busy)
                }
            } else if let current, !current.available {
                Label(current.unavailableReason, systemImage: "nosign")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                Stepper(value: $delayMinutes, in: 1...240) {
                    LabeledContent("In", value: "\(delayMinutes) min")
                }
                Button {
                    confirming = kind
                } label: {
                    Label(kind.title, systemImage: kind.systemImage)
                }
                .disabled(busy || current == nil)
            }
            if let last = current?.lastResult, !last.isEmpty {
                LabeledContent("Last time", value: last)
                    .font(.caption)
            }
        } header: {
            Text(kind == .reboot ? "Restart" : "Update")
        } footer: {
            if let action = current?.action { Text(action) }
        }
    }

    private var connectionsSection: some View {
        Section {
            if let connections {
                LabeledContent("Requests in flight", value: "\(connections.inFlight)")
                LabeledContent("Generating now", value: "\(connections.generationCount)")
                ForEach(connections.clients) { peer in
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(peer.address).font(.body.monospaced())
                            Spacer()
                            if peer.inFlight > 0 {
                                Text("active").font(.caption.weight(.semibold))
                                    .foregroundStyle(theme.good)
                            } else {
                                Text(idle(peer.idleSeconds)).font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Text(route(peer.address) + " · \(peer.requests) requests")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                if !connections.devices.isEmpty {
                    DisclosureGroup("Paired devices (\(connections.devices.count))") {
                        ForEach(connections.devices) { device in
                            LabeledContent(device.name) {
                                Text(device.lastSeen.map { idle(Date().timeIntervalSince1970 - $0) } ?? "never")
                            }
                        }
                    }
                }
            } else if let connectionsError {
                Text(connectionsError).font(.callout).foregroundStyle(.secondary)
            } else {
                ProgressView()
            }
        } header: {
            Text("Connections")
        } footer: {
            Text("Addresses that reached the server in the last 15 minutes.")
        }
    }

    // MARK: - Loading

    private func load() async {
        async let p: Void = runPing()
        async let t: Void = loadTimers()
        async let c: Void = loadConnections()
        _ = await (p, t, c)
    }

    private func runPing() async {
        let start = Date()
        do {
            let answer = try await state.maintenancePing()
            roundTrip = Date().timeIntervalSince(start)
            withAnimation(Motion.respecting(reduceMotion, Motion.snappy)) { ping = answer }
            pingError = nil
        } catch {
            pingError = describe(error)
        }
    }

    private func loadTimers() async {
        for kind in MaintenanceKind.allCases {
            if let found = try? await state.maintenanceTimer(kind) {
                withAnimation(Motion.respecting(reduceMotion, Motion.standard)) { timers[kind] = found }
            }
        }
    }

    private func loadConnections() async {
        do {
            connections = try await state.serverConnections()
            connectionsError = nil
        } catch {
            connectionsError = describe(error)
        }
    }

    private func schedule(_ kind: MaintenanceKind) async {
        busy = true
        defer { busy = false }
        do {
            let updated = try await state.scheduleMaintenance(
                kind, inSeconds: delayMinutes * 60, reason: "from HyperLink"
            )
            withAnimation(Motion.respecting(reduceMotion, Motion.snappy)) { timers[kind] = updated }
        } catch {
            actionError = describe(error)
        }
    }

    private func cancel(_ kind: MaintenanceKind) async {
        busy = true
        defer { busy = false }
        do {
            let updated = try await state.cancelMaintenance(kind)
            withAnimation(Motion.respecting(reduceMotion, Motion.snappy)) { timers[kind] = updated }
        } catch {
            actionError = describe(error)
        }
    }

    // MARK: - Words

    private func describe(_ error: Error) -> String {
        (error as? HyperLinkError)?.errorDescription ?? error.localizedDescription
    }

    private func idle(_ seconds: Double) -> String {
        seconds < 60 ? "just now" : Duration.seconds(seconds)
            .formatted(.units(allowed: [.hours, .minutes], width: .abbreviated)) + " ago"
    }

    private func route(_ address: String) -> String {
        if AddressCheck.isTailscaleIPv4(address) || AddressCheck.isTailscaleIPv6(address) {
            return "Tailscale"
        }
        if AddressCheck.isPrivateIPv4(address) { return "Home network" }
        if AddressCheck.isLoopback(address) || address == "::1" { return "This computer" }
        return "Internet"
    }
}

/// The server's own log, newest at the bottom, polled while open.
struct DebugLogView: View {
    @Environment(AppState.self) private var state
    @Environment(\.hyperLinkTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var entries: [DebugLogEntry] = []
    @State private var lastSeq = 0
    @State private var level = "info"
    @State private var error: String?

    private static let levels = ["debug", "info", "warning", "error"]

    var body: some View {
        ScrollViewReader { proxy in
            List {
                if let error {
                    ContentUnavailableView {
                        Label("Not available to you", systemImage: "lock")
                    } description: {
                        Text(error)
                    }
                }
                ForEach(entries) { entry in
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(entry.level)
                                .font(.caption2.weight(.bold))
                                .foregroundStyle(color(entry.level))
                            Text(entry.logger).font(.caption2).foregroundStyle(.secondary)
                            Spacer()
                            Text(Date(timeIntervalSince1970: entry.time), format: .dateTime.hour().minute().second())
                                .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        Text(entry.message)
                            .font(.caption.monospaced())
                            .textSelection(.enabled)
                    }
                    .id(entry.seq)
                }
            }
            .onChange(of: entries.last?.seq) { _, seq in
                if let seq { withAnimation(Motion.respecting(reduceMotion, Motion.standard)) { proxy.scrollTo(seq, anchor: .bottom) } }
            }
        }
        .navigationTitle("Server log")
        .toolbar {
            Picker("Level", selection: $level) {
                ForEach(Self.levels, id: \.self) { Text($0.capitalized) }
            }
            .pickerStyle(.menu)
        }
        .task(id: level) {
            entries = []
            lastSeq = 0
            while !Task.isCancelled {
                await poll()
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    private func poll() async {
        do {
            let page = try await state.debugLog(after: lastSeq, level: level)
            if !page.entries.isEmpty {
                entries.append(contentsOf: page.entries)
                if entries.count > 500 { entries.removeFirst(entries.count - 500) }
            }
            lastSeq = max(lastSeq, page.entries.last?.seq ?? lastSeq)
            error = nil
        } catch {
            self.error = (error as? HyperLinkError)?.errorDescription ?? error.localizedDescription
        }
    }

    private func color(_ level: String) -> Color {
        switch level {
        case "ERROR", "CRITICAL": return theme.bad
        case "WARNING": return .orange
        default: return .secondary
        }
    }
}
