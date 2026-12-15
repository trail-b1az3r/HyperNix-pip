//  ResponseLiveActivity.swift
//  Lock Screen and Dynamic Island for a reply in progress.
//
//  Everything shown comes from ResponseActivityAttributes, which the app
//  updates locally while it streams (there is no push server). If the
//  phone suspends the app mid-reply the last update goes stale after two
//  minutes, and the activity says to open HyperLink, where the reply the
//  server kept is waiting. Tapping anywhere opens hyperlink://chat/<id>.

import ActivityKit
import SwiftUI
import WidgetKit

struct ResponseLiveActivity: Widget {
    var body: some WidgetConfiguration {
        ActivityConfiguration(for: ResponseActivityAttributes.self) { context in
            LockScreenView(context: context)
                .widgetURL(context.attributes.deepLink)
                .activityBackgroundTint(nil)
        } dynamicIsland: { context in
            DynamicIsland {
                DynamicIslandExpandedRegion(.leading) {
                    PhaseIcon(phase: context.state.phase, stale: context.isStale)
                        .font(.title2)
                }
                DynamicIslandExpandedRegion(.trailing) {
                    ElapsedLabel(context: context)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                DynamicIslandExpandedRegion(.center) {
                    Text(context.attributes.chatTitle)
                        .font(.headline)
                        .lineLimit(1)
                }
                DynamicIslandExpandedRegion(.bottom) {
                    Text(Copy.detail(context.state, stale: context.isStale))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } compactLeading: {
                PhaseIcon(phase: context.state.phase, stale: context.isStale)
            } compactTrailing: {
                Text(Copy.short(context.state.phase, stale: context.isStale))
                    .font(.caption2.weight(.semibold))
            } minimal: {
                PhaseIcon(phase: context.state.phase, stale: context.isStale)
            }
            .widgetURL(context.attributes.deepLink)
            .keylineTint(.accentColor)
        }
    }
}

private struct LockScreenView: View {
    let context: ActivityViewContext<ResponseActivityAttributes>

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            PhaseIcon(phase: context.state.phase, stale: context.isStale)
                .font(.title2)
                .frame(width: 32)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(context.attributes.chatTitle)
                        .font(.headline)
                        .lineLimit(1)
                    Spacer()
                    ElapsedLabel(context: context)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Text(Copy.headline(context.state.phase, stale: context.isStale))
                    .font(.subheadline.weight(.semibold))
                Text(Copy.detail(context.state, stale: context.isStale))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                Text(context.attributes.serverName)
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
        }
        .padding()
    }
}

/// A running clock while the reply is being written; nothing once it
/// has ended, when the time stops meaning anything.
private struct ElapsedLabel: View {
    let context: ActivityViewContext<ResponseActivityAttributes>

    var body: some View {
        switch context.state.phase {
        case .thinking, .writing:
            Text(context.attributes.startedAt, style: .timer)
                .multilineTextAlignment(.trailing)
                .frame(maxWidth: 56, alignment: .trailing)
        default:
            EmptyView()
        }
    }
}

private struct PhaseIcon: View {
    let phase: ResponseActivityAttributes.ContentState.Phase
    let stale: Bool

    var body: some View {
        Group {
            switch (phase, stale) {
            case (.ready, _):
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
            case (.failed, _):
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            case (.interrupted, _), (_, true):
                Image(systemName: "arrow.up.forward.app").foregroundStyle(.secondary)
            case (.thinking, _):
                Image(systemName: "ellipsis.bubble.fill").foregroundStyle(Color.accentColor)
            case (.writing, _):
                Image(systemName: "text.bubble.fill").foregroundStyle(Color.accentColor)
            }
        }
        .accessibilityHidden(true)
    }
}

private enum Copy {
    typealias State = ResponseActivityAttributes.ContentState

    static func short(_ phase: State.Phase, stale: Bool) -> String {
        if stale && (phase == .thinking || phase == .writing) { return "Open" }
        switch phase {
        case .thinking: return "…"
        case .writing: return "Writing"
        case .ready: return "Ready"
        case .failed: return "Failed"
        case .interrupted: return "Open"
        }
    }

    static func headline(_ phase: State.Phase, stale: Bool) -> String {
        if stale && (phase == .thinking || phase == .writing) {
            return "Still writing on your computer"
        }
        switch phase {
        case .thinking: return "Thinking"
        case .writing: return "Writing a reply"
        case .ready: return "Your reply is ready"
        case .failed: return "The reply failed"
        case .interrupted: return "Still writing on your computer"
        }
    }

    static func detail(_ state: State, stale: Bool) -> String {
        if stale || state.phase == .interrupted {
            return "Open HyperLink to see the reply."
        }
        if !state.preview.isEmpty { return state.preview }
        switch state.phase {
        case .ready: return "Tap to read it."
        case .failed: return "Tap to see what went wrong."
        default: return "\(state.characters) characters so far"
        }
    }
}
