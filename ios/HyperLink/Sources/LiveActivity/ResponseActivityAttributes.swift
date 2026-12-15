//  ResponseActivityAttributes.swift
//  What a "your reply is ready" Live Activity carries.
//
//  Compiled into both the app and the HyperLinkWidgets extension:
//  ActivityKit matches the attributes type by name and shape on both
//  sides, so there is exactly one definition. Keep it small: an
//  activity's state is capped at 4 KB.

#if canImport(ActivityKit) && !targetEnvironment(macCatalyst)
import ActivityKit
import Foundation

struct ResponseActivityAttributes: ActivityAttributes {
    struct ContentState: Codable, Hashable {
        enum Phase: String, Codable, Hashable {
            /// Sent; nothing has come back yet.
            case thinking
            /// Text is arriving.
            case writing
            /// The reply is finished.
            case ready
            /// The server reported a failure.
            case failed
            /// The phone lost the stream (it was suspended, or the
            /// network dropped). The server keeps writing and saves the
            /// reply; it is there when the app opens.
            case interrupted
        }

        var phase: Phase
        /// The end of the reply so far, a couple of lines at most. Empty
        /// for a private chat, whose contents never leave the app.
        var preview: String
        /// How much has arrived, for a sense of progress.
        var characters: Int
        var updatedAt: Date
    }

    var sessionID: String
    /// "Private chat" for a chat hidden behind Face ID.
    var chatTitle: String
    var serverName: String
    var startedAt: Date

    /// What tapping the activity opens.
    var deepLink: URL? { URL(string: "hyperlink://chat/\(sessionID)") }
}
#endif
