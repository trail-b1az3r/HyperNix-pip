//  SettingsView.swift
//  Which PC this phone is talking to, and how to stop.
//
//  "Which PC" is now a choice rather than a fact: up to
//  `SavedServers.maxServers` of them, switched from `ServersView`.

import SwiftUI

struct SettingsView: View {
    /// Read by ResponseActivityController before it starts one.
    @AppStorage(ResponseActivityController.enabledKey) private var liveActivities = true
    @Environment(AppState.self) private var state
    @Environment(ThemeStore.self) private var themes
    @State private var confirmingUnpair = false
    @State private var showingSignIn = false
    /// Mirrors `AdminCredentialStore.persistsAcrossLaunches`. Held in
    /// view state only as a switch position — the credential itself
    /// never reaches a view.
    @State private var keepAdminCredentials = AdminCredentialStore.persistsAcrossLaunches

    /// What the runner row says on its right-hand side. Never blank: a
    /// row with nothing next to it reads as broken rather than idle.
    /// Which backend a message would reach, in words.
    private var answeringWith: String {
        let active = state.backends.active
        if active.isEmpty { return "nothing yet" }
        return state.backends.backends
            .first { $0.name == active }?.label ?? active
    }

    private var runnerSummary: String {
        guard state.runnerAvailable else { return "not available" }
        guard let model = state.runner.model else { return "nothing loaded" }
        return shortModelName(model.modelID)
    }

    var body: some View {
        List {
            Section("Paired with") {
                LabeledContent("Server", value: state.connection.serverName.isEmpty ? "—" : state.connection.serverName)
                LabeledContent("This device", value: state.connection.deviceName)
                if state.isKeyless {
                    Label(
                        "Connected without a key, because this network is trusted by the PC. Administrator actions are not available.",
                        systemImage: "lock.open"
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
                LabeledContent("T1 API", value: state.serverT1Version.map { "v\($0.short)" } ?? "—")
                switch state.serverCompatibility {
                case .supported:
                    EmptyView()
                case .serverTooOld:
                    Label(
                        "This server runs an older T1 API than HyperLink \(T1Version.supportedGeneration) "
                            + "expects. Some screens will not work until it is updated.",
                        systemImage: "exclamationmark.triangle"
                    )
                    .font(.caption)
                    .foregroundStyle(.orange)
                case .serverTooNew:
                    Label(
                        "This server runs a newer T1 API than this version of HyperLink "
                            + "knows. Update HyperLink.",
                        systemImage: "exclamationmark.triangle"
                    )
                    .font(.caption)
                    .foregroundStyle(.orange)
                }
                if let status = state.serverStatus {
                    LabeledContent("HyperNix", value: status.hypernixVersion)
                    // The number above is whatever the server process
                    // imported when it started, which is the honest
                    // answer to "what is running" and looks simply wrong
                    // to somebody who upgraded an hour ago. When /version
                    // reports the installed copy differing, say so here
                    // rather than leaving a stale-looking number alone.
                    if let built = state.serverVersion, built.stale,
                       !built.hypernixInstalled.isEmpty {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(built.hypernixInstalled) is installed")
                                .font(.caption)
                            Text(
                                "The server is still running "
                                + "\(built.hypernix). Restart it to pick the "
                                + "upgrade up."
                            )
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        }
                    }
                    LabeledContent(
                        "Models registered", value: "\(status.modelCount)"
                    )
                    // "44" next to an empty picker is two true numbers
                    // and no way to reconcile them. The registry counts
                    // what is registered; the picker refuses the
                    // installer's placeholders, correctly. Saying how
                    // many of the 44 are placeholders is what joins them.
                    if let examples = status.exampleModelCount, examples > 0 {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(examples == status.modelCount
                                 ? "All of them are installer placeholders"
                                 : "\(examples) are installer placeholders")
                                .font(.caption)
                            Text(
                                "Placeholders cannot answer anything. Run "
                                + "`hypernix-t1 index` to register real models, "
                                + "then set T1_ENABLE_EXAMPLE_MODELS=0."
                            )
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        }
                    }
                    LabeledContent(
                        "LM Studio bridge",
                        value: status.lmstudioBridgeEnabled ? "on" : "off"
                    )
                }
                if let uptime = state.uptime {
                    // Worth a line because it answers a question people
                    // actually ask: a conversation that lost its context
                    // or a pairing that stopped working is usually a PC
                    // that rebooted, and nothing here used to say so.
                    LabeledContent("Server up for", value: uptime.serverDescription)
                    LabeledContent("Machine up for", value: uptime.machineDescription)
                }
            }

            Section {
                NavigationLink {
                    ServersView()
                } label: {
                    HStack {
                        Text("Servers")
                        Spacer()
                        Text("\(state.savedServers.count)")
                            .foregroundStyle(.secondary)
                    }
                }
            } footer: {
                Text(
                    "HyperLink remembers up to \(SavedServers.maxServers) machines "
                    + "and switches between them without re-pairing."
                )
            }

            Section {
                // What would actually answer a message right now. Worth
                // a line because the two failures look identical from
                // here and need opposite fixes: "no models on this
                // server" is solved by downloading one, "a model is
                // loaded but nothing is serving it" by turning
                // something on.
                LabeledContent("Answering with", value: answeringWith)
                NavigationLink {
                    RunnerView()
                } label: {
                    HStack {
                        Label("Runner", systemImage: "bolt")
                        Spacer()
                        Text(runnerSummary)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
                NavigationLink {
                    HardwareView()
                } label: {
                    Label("Hardware", systemImage: "gauge.with.dots.needle.67percent")
                }
                NavigationLink {
                    ServerUpdateView()
                } label: {
                    Label("Update the server", systemImage: "arrow.up.square")
                }
                if state.serverHasMaintenance {
                    NavigationLink {
                        MaintenanceView()
                    } label: {
                        Label("Maintenance", systemImage: "wrench.and.screwdriver")
                    }
                }
                NavigationLink {
                    ShellView()
                } label: {
                    Label("Shell", systemImage: "terminal")
                }
            } header: {
                Text("This machine")
            } footer: {
                Text(
                    "Load and unload models without touching the PC, see what its "
                    + "hardware is doing, and get the exact update commands for "
                    + "the Python it is actually running under."
                )
            }

            Section {
                if state.signedInAccount.isEmpty {
                    Button {
                        showingSignIn = true
                    } label: {
                        Label("Sign in to an account", systemImage: "person.crop.circle")
                    }
                } else {
                    LabeledContent("Account", value: state.signedInAccount)
                }
            } header: {
                Text("Account")
            } footer: {
                Text("Sign in once and your chats, memories and settings belong to the account — "
                     + "on every device that signs in, and after a reinstall.")
            }

            Section("Appearance") {
                NavigationLink {
                    ThemePickerView()
                } label: {
                    HStack {
                        Text("Theme")
                        Spacer()
                        Text(themes.theme.name)
                            .foregroundStyle(.secondary)
                        // The accent as a dot, so the current theme is
                        // legible from the settings list without opening
                        // the picker.
                        Circle()
                            .fill(themes.theme.accent)
                            .frame(width: 11, height: 11)
                            .accessibilityHidden(true)
                    }
                }
            }

            Section {
                ForEach(state.connection.endpoints, id: \.self) { endpoint in
                    HStack {
                        Text(endpoint)
                            .font(.system(.caption, design: .monospaced))
                            .lineLimit(1)
                        Spacer()
                        if endpoint.contains(".ts.net") || endpoint.contains("://100.") {
                            Image(systemName: "globe")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .accessibilityLabel("works away from home")
                        }
                    }
                }
            } header: {
                Text("Addresses tried, in order")
            } footer: {
                Text("The app uses whichever answers first. A globe marks the ones that keep working when you leave the house.")
            }

            Section {
                if state.connection.serverFingerprint.isEmpty {
                    Text("This server has not told the app its identity. Update it to HyperNix 0.72.4 or newer.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                } else {
                    Text(ServerIdentity.display(state.connection.serverFingerprint))
                        .font(.system(.caption, design: .monospaced))
                        .textSelection(.enabled)
                }
            } header: {
                Text("Server identity")
            } footer: {
                Text("Pinned when you paired. HyperLink checks it every time it reconnects, because an address can end up pointing at a different machine — and a machine can call itself anything it likes.")
            }

            if let warning = state.identityWarning {
                Section {
                    Label(warning, systemImage: "exclamationmark.shield")
                        .font(.callout)
                        .foregroundStyle(.red)
                    Button(role: .destructive) {
                        confirmingUnpair = true
                    } label: {
                        Text("Unpair and start again")
                    }
                }
            }

            Section {
                Toggle("Show replies on the Lock Screen", isOn: $liveActivities)
            } header: {
                Text("Live Activities")
            } footer: {
                Text("While a reply is being written, the Lock Screen and Dynamic Island show its progress and tell you when it is ready. Private chats show no text.")
            }

            Section {
                Toggle("Keep admin credentials", isOn: $keepAdminCredentials)
            } header: {
                Text("Administration")
            } footer: {
                Text(keepAdminCredentials
                     ? "An admin credential stays in the keychain until you unpair. Anyone who unlocks this phone can use it to administer your machine."
                     : "An admin credential is forgotten when HyperLink restarts. You will be asked for it again next time.")
            }

            if let error = state.connectionError {
                Section {
                    Label(error, systemImage: "wifi.exclamationmark")
                        .font(.callout)
                        .foregroundStyle(.orange)
                }
            }

            Section {
                Button {
                    Task { await state.refreshAll() }
                } label: {
                    Label("Check the connection", systemImage: "arrow.clockwise")
                }
                Button(role: .destructive) {
                    confirmingUnpair = true
                } label: {
                    Label("Unpair this device", systemImage: "minus.circle")
                }
            }
        }
        .navigationTitle("Server")
        .onChange(of: keepAdminCredentials) { _, keep in
            // Setting it to false deletes what is stored, immediately.
            // A switch that says "do not keep this" and leaves the
            // credential there until tomorrow is worse than no switch,
            // because it is believed.
            AdminCredentialStore.persistsAcrossLaunches = keep
        }
        .sheet(isPresented: $showingSignIn) {
            SignInSheet()
        }
        .confirmationDialog(
            "Unpair this device?",
            isPresented: $confirmingUnpair,
            titleVisibility: .visible
        ) {
            Button("Unpair", role: .destructive) { Task { await state.unpair() } }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Your conversations stay on the PC. You will need a new pairing code to connect again.")
        }
    }
}


/// Sign in to an account on the paired server (0.72.8): the account's key
/// replaces this device's credential, so chats belong to the account.
struct SignInSheet: View {
    @Environment(AppState.self) private var state
    @Environment(\.dismiss) private var dismiss
    @State private var username = ""
    @State private var password = ""
    @State private var working = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Username", text: $username)
                        .textContentType(.username)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    SecureField("Password", text: $password)
                        .textContentType(.password)
                } footer: {
                    Text("The account on this server, made at its /accounts/register page. "
                         + "Signing in replaces this device's key or pairing with the account's own key.")
                }
                if let error = state.connectionError {
                    Section { Text(error).foregroundStyle(.red) }
                }
            }
            .navigationTitle("Sign in")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(working ? "Signing in…" : "Sign in") {
                        working = true
                        Task {
                            let ok = await state.signIn(username: username, password: password)
                            working = false
                            password = ""
                            if ok { dismiss() }
                        }
                    }
                    .disabled(working || username.isEmpty || password.isEmpty)
                }
            }
        }
    }
}
