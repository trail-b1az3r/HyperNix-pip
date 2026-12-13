//  Backdrop.swift
//  The 1.2 look: a slow colour field behind every screen, cards for the
//  content and Liquid Glass only for the controls that float over it.
//
//  Glass needs something to refract. Over the old flat system background
//  the floating composer read as a grey slab, so each screen now sits on
//  a soft mesh drawn from the theme's own colours. Content (chat rows,
//  settings rows) goes on cards, which are material, never glass: glass
//  is for the functional layer, and glass on glass flattens.

import SwiftUI

/// The theme's colour field, behind a whole screen.
struct AmbientBackdrop: View {
    @Environment(\.hyperLinkTheme) private var theme
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let base: Color = scheme == .dark ? .black : Color(.systemGroupedBackground)
        let strength = scheme == .dark ? 0.32 : 0.20
        MeshGradient(
            width: 3, height: 3,
            points: [
                [0, 0], [0.5, 0], [1, 0],
                [0, 0.5], [0.55, 0.45], [1, 0.5],
                [0, 1], [0.5, 1], [1, 1],
            ],
            colors: [
                theme.accent.opacity(strength), base, theme.userBubble.opacity(strength * 0.8),
                base, base, base,
                theme.assistantBubble.opacity(strength * 0.6), base, theme.accent.opacity(strength * 0.7),
            ]
        )
        .background(base)
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }
}

/// Puts a screen on the backdrop and lets lists and forms show it.
struct OnBackdrop: ViewModifier {
    func body(content: Content) -> some View {
        content
            .scrollContentBackground(.hidden)
            .background { AmbientBackdrop() }
    }
}

/// A content card: a row of a list, a block of a screen.
struct ContentCard: ViewModifier {
    var cornerRadius: CGFloat = 20
    var highlighted = false
    @Environment(\.hyperLinkTheme) private var theme

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        content
            .background(.regularMaterial, in: shape)
            .overlay(
                shape.strokeBorder(
                    highlighted ? theme.accent.opacity(0.55) : Color.primary.opacity(0.06),
                    lineWidth: highlighted ? 1 : 0.5
                )
            )
    }
}

/// A round glass button that floats over content (new chat, scroll down).
struct FloatingActionButton: View {
    let systemImage: String
    let label: String
    let action: () -> Void
    @Environment(\.hyperLinkTheme) private var theme

    var body: some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.title2.weight(.semibold))
                .foregroundStyle(theme.userBubbleText)
                .frame(width: 60, height: 60)
                .contentShape(Circle())
        }
        .buttonStyle(PressableStyle())
        .modifier(TintedGlassCircle(tint: theme.userBubble))
        .accessibilityLabel(label)
    }
}

/// Tinted, interactive glass on iOS 26; a solid tinted circle before it.
private struct TintedGlassCircle: ViewModifier {
    let tint: Color

    func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, macCatalyst 26.0, *) {
            content.glassEffect(.regular.tint(tint).interactive(), in: Circle())
        } else {
            fallback(content)
        }
        #else
        fallback(content)
        #endif
    }

    private func fallback(_ content: Content) -> some View {
        content
            .background(tint, in: Circle())
            .shadow(color: tint.opacity(0.35), radius: 14, y: 6)
    }
}

/// A model's monogram, coloured from its name so each model keeps its
/// colour across the app.
struct ModelAvatar: View {
    let modelID: String
    var size: CGFloat = 40
    @Environment(\.hyperLinkTheme) private var theme

    private var initials: String {
        let name = shortModelName(modelID)
        let letters = name.split(whereSeparator: { !$0.isLetter && !$0.isNumber })
            .prefix(2).compactMap(\.first)
        return letters.isEmpty ? "AI" : String(letters).uppercased()
    }

    private var hue: Double {
        let sum = modelID.unicodeScalars.reduce(0) { ($0 &* 31 &+ Int($1.value)) & 0xFFFF }
        return Double(sum % 360) / 360
    }

    var body: some View {
        ZStack {
            Circle().fill(
                LinearGradient(
                    colors: modelID.isEmpty
                        ? [theme.accent, theme.accent.opacity(0.7)]
                        : [Color(hue: hue, saturation: 0.55, brightness: 0.85),
                           Color(hue: hue + 0.08, saturation: 0.65, brightness: 0.65)],
                    startPoint: .topLeading, endPoint: .bottomTrailing
                )
            )
            Text(initials)
                .font(.system(size: size * 0.36, weight: .bold, design: .rounded))
                .foregroundStyle(.white)
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

/// The server's name and whether it answers, as a small pill.
struct ConnectionPill: View {
    @Environment(AppState.self) private var state
    @Environment(\.hyperLinkTheme) private var theme

    private var online: Bool { state.connectionError == nil && state.serverStatus != nil }

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(online ? theme.good : theme.bad)
                .frame(width: 8, height: 8)
            Text(state.connection.serverName.isEmpty ? "Server" : state.connection.serverName)
                .lineLimit(1)
            if let version = state.serverT1Version {
                Text("T1 \(version.description)")
                    .foregroundStyle(.secondary)
            }
        }
        .font(.caption.weight(.medium))
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.thinMaterial, in: Capsule())
        .accessibilityElement(children: .combine)
        .accessibilityLabel(online ? "Connected to \(state.connection.serverName)" : "Not connected")
    }
}

extension View {
    func onBackdrop() -> some View { modifier(OnBackdrop()) }
    func contentCard(cornerRadius: CGFloat = 20, highlighted: Bool = false) -> some View {
        modifier(ContentCard(cornerRadius: cornerRadius, highlighted: highlighted))
    }
}
