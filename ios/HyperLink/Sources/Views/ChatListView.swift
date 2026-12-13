//  ChatListView.swift
//  The conversations, newest first. They live on the PC, so this is the
//  same list the desktop client sees.

import SwiftUI

struct ChatListView: View {
    @Environment(AppState.self) private var state
    /// The stack is owned here rather than by the tab, because "New
    /// chat" has to push the conversation it just created — and a
    /// NavigationStack one level up has no path this view can append to.
    @State private var path: [String] = []
    /// The chat being renamed, which is also what presents the sheet.
    /// An item-based sheet rather than a bool plus a separate "which
    /// one" -- those two can disagree, and the bug is a sheet that
    /// renames the wrong conversation.
    @State private var renaming: ChatSession?
    @Environment(\.hyperLinkTheme) private var theme

    var body: some View {
        NavigationStack(path: $path) {
            listBody
        }
    }

    @Environment(\.scenePhase) private var scenePhase

    private var server: String { state.currentServerID }
    private var hiddenIDs: Set<String> { state.privateChats.hiddenIDs(server: server) }
    private var visible: [ChatSession] { state.sessions.filter { !hiddenIDs.contains($0.sessionID) } }
    private var hiddenSessions: [ChatSession] { state.sessions.filter { hiddenIDs.contains($0.sessionID) } }

    private var listBody: some View {
        List {
            header
            if let problem = state.chatListError {
                problemSection(problem)
            }
            if visible.isEmpty && hiddenSessions.isEmpty && !state.isLoadingSessions
                && !state.keylessChatsRefused {
                ContentUnavailableView {
                    Label("No conversations", systemImage: "bubble.left.and.bubble.right")
                } description: {
                    Text("Start one — it is stored on your PC, so you can pick it up on any device.")
                } actions: {
                    Button("New chat") { Task { await startChat() } }
                }
            }
            ForEach(dayGroups(visible), id: \.title) { group in
                Section {
                    ForEach(group.sessions) { session in
                        row(session, hidden: false)
                    }
                } header: {
                    Text(group.title)
                        .font(.footnote.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .textCase(nil)
                }
            }
            if !hiddenSessions.isEmpty {
                privateSection
            }
            // Room under the last row for the floating button.
            Color.clear.frame(height: 72)
                .listRowBackground(Color.clear)
                .listRowSeparator(.hidden)
        }
        .listStyle(.plain)
        .onBackdrop()
        .overlay(alignment: .bottomTrailing) {
            FloatingActionButton(systemImage: "square.and.pencil", label: "New chat") {
                Task { await startChat() }
            }
            .padding(.trailing, 20)
            .padding(.bottom, 16)
        }
        .navigationTitle("Chats")
        .navigationDestination(for: String.self) { sessionID in
            ChatView(sessionID: sessionID)
        }
        .sheet(item: $renaming) { session in
            RenameChatSheet(
                sessionID: session.sessionID, currentTitle: session.title
            )
        }
        .refreshable { await state.refreshSessions() }
        .overlay {
            if state.isLoadingSessions && state.sessions.isEmpty {
                ProgressView()
            }
        }
        // Private stays private only while the phone is in the person's
        // hand: leaving the app locks it again.
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { state.privateChats.lock() }
        }
        // The Live Activity's tap (hyperlink://chat/<id>), passed on by
        // AppState.openDeepLink. Only pushed when the chat is in the list,
        // so a stale link lands on the list rather than an empty chat.
        .onChange(of: state.pendingDeepLinkSessionID, initial: true) { _, id in
            guard let id else { return }
            state.pendingDeepLinkSessionID = nil
            guard state.sessions.contains(where: { $0.sessionID == id }),
                  !hiddenIDs.contains(id) else { return }
            if path.last != id { path = [id] }
        }
        .onChange(of: state.sessions) { _, sessions in
            guard !state.isLoadingSessions, !sessions.isEmpty else { return }
            state.privateChats.prune(existing: Set(sessions.map(\.sessionID)), server: server)
        }
    }

    /// Why the list could not load or "New chat" did nothing (0.72.8.post1).
    /// A keyless connection gets the way out too: since 0.72.8 the server
    /// keeps chats for an account or a key, and keyless has neither.
    private func problemSection(_ problem: String) -> some View {
        Section {
            Label(problem, systemImage: "exclamationmark.triangle")
                .font(.callout)
                .foregroundStyle(.secondary)
            if state.keylessChatsRefused {
                Button {
                    Task { await state.unpair() }
                } label: {
                    Label("Pair with a code or sign in", systemImage: "key")
                }
            }
        }
    }

    @ViewBuilder
    private var privateSection: some View {
        Section {
            if state.privateChats.isUnlocked {
                ForEach(hiddenSessions) { session in
                    row(session, hidden: true)
                }
            } else {
                Button {
                    Task { await state.privateChats.unlock() }
                } label: {
                    Label(
                        "\(hiddenSessions.count) private chat\(hiddenSessions.count == 1 ? "" : "s")",
                        systemImage: "lock.fill"
                    )
                }
                if let failure = state.privateChats.lastFailure {
                    Text(failure).font(.caption).foregroundStyle(.secondary)
                }
            }
        } header: {
            HStack {
                Text("Private")
                Spacer()
                if state.privateChats.isUnlocked {
                    Button("Lock") { state.privateChats.lock() }
                        .font(.caption)
                }
            }
        } footer: {
            Text("Hidden on this iPhone only, behind Face ID. The chat is still on your PC.")
        }
    }

    /// The greeting, the server it is talking to, and how many chats.
    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            ConnectionPill()
            Text(visible.isEmpty ? "Nothing here yet" : "\(visible.count) conversation\(visible.count == 1 ? "" : "s")")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        .padding(.vertical, 4)
        .listRowBackground(Color.clear)
        .listRowSeparator(.hidden)
    }

    private struct DayGroup { let title: String; let sessions: [ChatSession] }

    /// Today, Yesterday, This week, Earlier — in that order, empty ones left out.
    private func dayGroups(_ sessions: [ChatSession]) -> [DayGroup] {
        let calendar = Calendar.current
        let now = Date()
        func bucket(_ s: ChatSession) -> Int {
            let date = Date(timeIntervalSince1970: s.updatedAt)
            if calendar.isDateInToday(date) { return 0 }
            if calendar.isDateInYesterday(date) { return 1 }
            if let week = calendar.date(byAdding: .day, value: -7, to: now), date > week { return 2 }
            return 3
        }
        let titles = ["Today", "Yesterday", "This week", "Earlier"]
        let grouped = Dictionary(grouping: sessions, by: bucket)
        return (0..<4).compactMap { index in
            grouped[index].map { DayGroup(title: titles[index], sessions: $0) }
        }
    }

    private func row(_ session: ChatSession, hidden: Bool) -> some View {
        NavigationLink(value: session.sessionID) {
            HStack(spacing: 12) {
                ModelAvatar(modelID: session.modelID, size: 42)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        if hidden {
                            Image(systemName: "lock.open").font(.caption).foregroundStyle(.secondary)
                        }
                        Text(session.title)
                            .font(.body.weight(.semibold))
                            .lineLimit(1)
                        Spacer(minLength: 4)
                        Text(relativeTime(session.updatedAt))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    HStack(spacing: 6) {
                        if !session.modelID.isEmpty {
                            Text(shortModelName(session.modelID))
                                .lineLimit(1)
                        }
                        Text("·")
                        Text("\(session.messageCount) message\(session.messageCount == 1 ? "" : "s")")
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 12)
            .padding(.horizontal, 14)
        }
        .contentCard(cornerRadius: 18)
        .listRowBackground(Color.clear)
        .listRowSeparator(.hidden)
        .listRowInsets(EdgeInsets(top: 4, leading: 16, bottom: 4, trailing: 16))
        .swipeActions(edge: .trailing) {
            Button(role: .destructive) {
                Task { await state.delete(session.sessionID) }
            } label: {
                Label("Delete", systemImage: "trash")
            }
            Button {
                renaming = session
            } label: {
                Label("Rename", systemImage: "pencil")
            }
            .tint(theme.accent)
        }
        .swipeActions(edge: .leading) {
            privacyButton(session, hidden: hidden)
                .tint(.indigo)
        }
        // And by long-press, because a swipe is not discoverable
        // and renaming is the one thing here somebody goes
        // looking for.
        .contextMenu {
            Button {
                renaming = session
            } label: {
                Label("Rename", systemImage: "pencil")
            }
            Button {
                Task { await state.retitle(session.sessionID) }
            } label: {
                Label("Rename with AI", systemImage: "sparkles")
            }
            privacyButton(session, hidden: hidden)
            Button(role: .destructive) {
                Task { await state.delete(session.sessionID) }
            } label: {
                Label("Delete", systemImage: "trash")
            }
        }
    }

    private func privacyButton(_ session: ChatSession, hidden: Bool) -> some View {
        Button {
            if hidden {
                state.privateChats.unhide(session.sessionID, server: server)
            } else {
                state.privateChats.hide(session.sessionID, server: server)
            }
        } label: {
            Label(hidden ? "Unhide" : "Hide with Face ID", systemImage: hidden ? "eye" : "eye.slash")
        }
    }

    private func startChat() async {
        guard let session = await state.newSession() else { return }
        path.append(session.sessionID)
    }
}

/// `lmstudio-community/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf` is unreadable
/// in a list row; the last path component is the part that identifies it.
func shortModelName(_ modelID: String) -> String {
    modelID.split(separator: "/").last.map(String.init) ?? modelID
}

func relativeTime(_ timestamp: Double) -> String {
    let formatter = RelativeDateTimeFormatter()
    formatter.unitsStyle = .abbreviated
    return formatter.localizedString(for: Date(timeIntervalSince1970: timestamp), relativeTo: Date())
}
