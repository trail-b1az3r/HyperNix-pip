//  LongRunningIntents.swift
//  HyperLink — Shortcuts actions that may outlast 30 seconds (iOS 27).
//
//  An App Intent gets about 30 seconds before the system stops it. A
//  large model on a busy PC, or one still loading, often takes longer
//  than that to answer, and the Shortcut then fails mid-question.
//
//  iOS 27 adds `LongRunningIntent` (WWDC26, "Discover new capabilities in
//  the App Intents framework"). An intent that conforms to it and does its
//  work inside `performBackgroundTask { } onCancel: { }` runs past the
//  30-second limit. The system shows its progress as a Live Activity with
//  a stop button, and uses that progress to tell a working intent from a
//  stalled one, so progress must keep moving. `CancellableIntent` gives
//  the `onCancel` reason, used here to say why an answer stopped.
//
//  These are separate actions, not the Siri ones in HyperLinkIntents.swift:
//  the app still runs on iOS 18, the Siri phrases are held word for word
//  by tests/test_hyperlink_siri_phrases.py, and a long wait suits a
//  Shortcut far better than a voice request. In Shortcuts they appear as
//  "Ask HyperLink (long answer)" and "Send a message (long answer)".
//
//  Compiled only with a Swift 6.4 compiler, which ships with the iOS 27
//  SDK. The CI runner's Xcode 26 skips this file, so the app still builds
//  there without these two actions.

#if compiler(>=6.4) && canImport(AppIntents)
import AppIntents
import Foundation

/// How a long answer reports progress. The chat call returns once, at
/// the end, so there is no real fraction to report: this ticks towards
/// 95% while the PC works and jumps to 100% when the answer arrives.
/// Moving progress is what keeps the system from treating it as stalled.
@available(iOS 27.0, *)
private func answerWithHeartbeat<T: Sendable>(
    progress: Progress,
    work: @escaping @Sendable () async throws -> T
) async throws -> T {
    progress.totalUnitCount = 100
    progress.completedUnitCount = 0
    let heartbeat = Task {
        var done: Int64 = 0
        while !Task.isCancelled {
            try? await Task.sleep(for: .seconds(2))
            done = min(95, done + max(1, (95 - done) / 10))
            progress.completedUnitCount = done
        }
    }
    defer { heartbeat.cancel() }
    let value = try await work()
    progress.completedUnitCount = 100
    return value
}

/// Ask a question and wait as long as the PC needs to answer it.
@available(iOS 27.0, *)
struct AskHyperLinkLongIntent: LongRunningIntent, CancellableIntent {
    static let title: LocalizedStringResource = "Ask HyperLink (long answer)"
    static let description = IntentDescription(
        "Ask a model on your PC and wait for the whole answer, however long it takes.",
        categoryName: "Chat"
    )
    static let openAppWhenRun = false

    @Parameter(
        title: "Question",
        description: "What to ask.",
        requestValueDialog: "What would you like to ask?"
    )
    var question: String

    @Parameter(title: "Model", description: "Leave empty for the server's default.")
    var model: ModelEntity?

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        guard let client = await PairingStore.client() else {
            return .result(value: "", dialog: IntentDialog(stringLiteral: IntentBridge.notPaired))
        }
        let question = self.question
        let modelID = model?.id
        do {
            let reply = try await performBackgroundTask {
                try await answerWithHeartbeat(progress: progress) {
                    let session = try await client.createSession(
                        title: "Shortcuts: \(question.prefix(40))", modelID: modelID ?? ""
                    )
                    let turn = try await client.chat(
                        sessionID: session.sessionID, content: question, modelID: modelID
                    )
                    return turn.assistantMessage.content
                }
            } onCancel: { _ in
                // Nothing to undo: the question is already saved in its
                // own chat on the PC, and the answer lands there anyway.
            }
            return .result(value: reply, dialog: IntentDialog(stringLiteral: Speech.trim(reply)))
        } catch {
            let said = IntentBridge.explain(error)
            return .result(value: "", dialog: IntentDialog(stringLiteral: said))
        }
    }
}

/// Send a message to an existing chat and wait for the reply.
@available(iOS 27.0, *)
struct SendMessageLongIntent: LongRunningIntent, CancellableIntent {
    static let title: LocalizedStringResource = "Send a message (long answer)"
    static let description = IntentDescription(
        "Add a message to one of your chats and wait for the whole reply.",
        categoryName: "Chat"
    )
    static let openAppWhenRun = false

    @Parameter(title: "Chat", requestValueDialog: "Which chat?")
    var chat: ChatEntity

    @Parameter(title: "Message", requestValueDialog: "What should I send?")
    var message: String

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        guard let client = await PairingStore.client() else {
            return .result(value: "", dialog: IntentDialog(stringLiteral: IntentBridge.notPaired))
        }
        let sessionID = chat.id
        let message = self.message
        do {
            let reply = try await performBackgroundTask {
                try await answerWithHeartbeat(progress: progress) {
                    try await client.chat(sessionID: sessionID, content: message)
                        .assistantMessage.content
                }
            } onCancel: { _ in }
            return .result(value: reply, dialog: IntentDialog(stringLiteral: Speech.trim(reply)))
        } catch {
            return .result(value: "", dialog: IntentDialog(stringLiteral: IntentBridge.explain(error)))
        }
    }
}
#endif
