//  ResponseActivityController.swift
//  Starts, updates and ends the "your reply is ready" Live Activity.
//
//  Driven from AppState.runTurn. Updates are local: an open-source build
//  has no APNs key, so nothing can update the activity once iOS suspends
//  the app (about 30 seconds after it leaves the screen). When that
//  happens the activity says the reply is still being written on the PC
//  and goes stale after two minutes, rather than claiming progress it
//  cannot see. Opening the app reconciles it.

import Foundation
import SwiftUI

#if canImport(ActivityKit) && !targetEnvironment(macCatalyst)
import ActivityKit
import UIKit

@MainActor
final class ResponseActivityController {
    static let shared = ResponseActivityController()

    /// The Settings toggle. On unless turned off.
    static let enabledKey = "hyperlink.liveActivities"

    private var activity: Activity<ResponseActivityAttributes>?
    private var lastUpdate = Date.distantPast
    private var pending: ResponseActivityAttributes.ContentState?

    /// Updates are throttled: ActivityKit budgets them, and a token-rate
    /// stream would spend the budget in seconds.
    private let minimumInterval: TimeInterval = 1.5
    /// How long a "writing" state stays believable without a new update.
    private let staleAfter: TimeInterval = 120

    var isEnabled: Bool {
        (UserDefaults.standard.object(forKey: Self.enabledKey) as? Bool ?? true)
            && ActivityAuthorizationInfo().areActivitiesEnabled
    }

    func begin(sessionID: String, title: String, serverName: String) {
        endNow()
        guard isEnabled else { return }
        let attributes = ResponseActivityAttributes(
            sessionID: sessionID,
            chatTitle: title.isEmpty ? "New chat" : title,
            serverName: serverName,
            startedAt: Date()
        )
        let state = ResponseActivityAttributes.ContentState(
            phase: .thinking, preview: "", characters: 0, updatedAt: Date()
        )
        activity = try? Activity.request(
            attributes: attributes,
            content: ActivityContent(state: state, staleDate: Date().addingTimeInterval(staleAfter)),
            pushType: nil
        )
        lastUpdate = Date()
    }

    /// The reply so far. Cheap to call on every token.
    func progress(text: String, isPrivate: Bool) {
        guard activity != nil else { return }
        pending = .init(
            phase: .writing,
            preview: isPrivate ? "" : Self.tail(of: text),
            characters: text.count,
            updatedAt: Date()
        )
        guard Date().timeIntervalSince(lastUpdate) >= minimumInterval else { return }
        flush()
    }

    func ready(text: String, isPrivate: Bool) {
        finish(phase: .ready, text: isPrivate ? "" : text, characters: text.count, alert: true)
    }

    func failed(message: String) {
        finish(phase: .failed, text: message, characters: 0, alert: true)
    }

    /// The stream broke but the server is likely still writing.
    func interrupted() {
        guard let activity else { return }
        let state = ResponseActivityAttributes.ContentState(
            phase: .interrupted,
            preview: activity.content.state.preview,
            characters: activity.content.state.characters,
            updatedAt: Date()
        )
        Task { await activity.update(ActivityContent(state: state, staleDate: nil)) }
    }

    /// Stopped by the person, or superseded: no "ready" to announce.
    func endNow() {
        guard let activity else { return }
        self.activity = nil
        pending = nil
        Task { await activity.end(nil, dismissalPolicy: .immediate) }
    }

    /// The app came to the front. Whatever the activity was telling the
    /// Lock Screen, the person is now looking at the real thing.
    func appBecameActive(stillStreaming: Bool) {
        if !stillStreaming { endNow() }
        // Leftovers from a previous launch (the app was killed mid-reply).
        for stray in Activity<ResponseActivityAttributes>.activities where stray.id != activity?.id {
            Task { await stray.end(nil, dismissalPolicy: .immediate) }
        }
    }

    // MARK: - Internals

    private func flush() {
        guard let activity, let state = pending else { return }
        pending = nil
        lastUpdate = Date()
        Task {
            await activity.update(
                ActivityContent(state: state, staleDate: Date().addingTimeInterval(staleAfter))
            )
        }
    }

    private func finish(
        phase: ResponseActivityAttributes.ContentState.Phase,
        text: String, characters: Int, alert: Bool
    ) {
        guard let activity else { return }
        self.activity = nil
        pending = nil
        let state = ResponseActivityAttributes.ContentState(
            phase: phase, preview: Self.tail(of: text), characters: characters, updatedAt: Date()
        )
        let inForeground = UIApplication.shared.applicationState == .active
        Task {
            if alert && !inForeground {
                // Lights the screen and expands the Dynamic Island once.
                await activity.update(
                    ActivityContent(state: state, staleDate: nil),
                    alertConfiguration: AlertConfiguration(
                        title: phase == .ready ? "Reply ready" : "Reply failed",
                        body: "\(activity.attributes.chatTitle)",
                        sound: .default
                    )
                )
            }
            // Looking at the app already: nothing to leave on the Lock
            // Screen. Otherwise it stays until opened, up to four hours.
            await activity.end(
                ActivityContent(state: state, staleDate: nil),
                dismissalPolicy: inForeground ? .immediate : .default
            )
        }
    }

    /// The last ~140 characters, cut at a word, on one paragraph.
    static func tail(of text: String) -> String {
        let flat = text.replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard flat.count > 140 else { return flat }
        let cut = flat.suffix(140)
        if let space = cut.firstIndex(of: " ") {
            return "…" + cut[cut.index(after: space)...]
        }
        return "…" + cut
    }
}

#else

/// Mac Catalyst and anything else without ActivityKit: every call is a
/// no-op, so callers need no conditional compilation of their own.
@MainActor
final class ResponseActivityController {
    static let shared = ResponseActivityController()
    static let enabledKey = "hyperlink.liveActivities"
    var isEnabled: Bool { false }
    func begin(sessionID: String, title: String, serverName: String) {}
    func progress(text: String, isPrivate: Bool) {}
    func ready(text: String, isPrivate: Bool) {}
    func failed(message: String) {}
    func interrupted() {}
    func endNow() {}
    func appBecameActive(stillStreaming: Bool) {}
}

#endif
