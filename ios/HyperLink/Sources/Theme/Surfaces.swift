//  Surfaces.swift
//  The 1.2.26.12 refresh: a floating composer, a blur-in for new
//  messages and a typing indicator, in one place like Motion.swift.
//
//  Liquid Glass (iOS 26) where the SDK and the OS have it, and the
//  system material otherwise. `compiler(>=6.2)` is Xcode 26, the first
//  SDK that declares `glassEffect`; the ios workflow builds with the
//  newest Xcode on the runner, and an older one still compiles this,
//  just with the material. Glass is never stacked on glass and never
//  given opacity below 1, which flattens it.

import SwiftUI

/// A capsule or rounded surface that floats over the conversation.
struct FloatingSurface: ViewModifier {
    var cornerRadius: CGFloat = 24

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        #if compiler(>=6.2)
        if #available(iOS 26.0, macCatalyst 26.0, *) {
            content.glassEffect(.regular, in: shape)
        } else {
            fallback(content, shape)
        }
        #else
        fallback(content, shape)
        #endif
    }

    private func fallback(_ content: Content, _ shape: RoundedRectangle) -> some View {
        content
            .background(.ultraThinMaterial, in: shape)
            .overlay(shape.strokeBorder(.separator.opacity(0.5), lineWidth: 0.5))
            .shadow(color: .black.opacity(0.08), radius: 12, y: 4)
    }
}

/// Three dots that rise in turn while the model has not written yet.
/// Animates only offset and opacity, so it costs no layout. With Reduce
/// Motion the dots fade together instead of moving.
struct TypingDots: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var phase = false

    var body: some View {
        HStack(spacing: 5) {
            ForEach(0..<3, id: \.self) { index in
                Circle()
                    .frame(width: 7, height: 7)
                    .foregroundStyle(.secondary)
                    .offset(y: reduceMotion ? 0 : (phase ? -3 : 3))
                    .opacity(phase ? 1 : 0.35)
                    .animation(
                        .easeInOut(duration: 0.5)
                            .repeatForever(autoreverses: true)
                            .delay(reduceMotion ? 0 : Double(index) * 0.15),
                        value: phase
                    )
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(.quaternary.opacity(0.6), in: Capsule())
        .onAppear { phase = true }
        .accessibilityElement()
        .accessibilityLabel("Thinking")
    }
}

/// A press that gives under the finger. Scale only, so it never moves
/// the layout around it.
struct PressableStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.9 : 1)
            .animation(Motion.snappy, value: configuration.isPressed)
    }
}

/// Blur to sharp: the 1.2.26.12 arrival for a new message.
private struct BlurModifier: ViewModifier {
    let radius: CGFloat
    func body(content: Content) -> some View { content.blur(radius: radius) }
}

extension AnyTransition {
    static var blurIn: AnyTransition {
        .modifier(active: BlurModifier(radius: 6), identity: BlurModifier(radius: 0))
    }
}

extension View {
    func floatingSurface(cornerRadius: CGFloat = 24) -> some View {
        modifier(FloatingSurface(cornerRadius: cornerRadius))
    }
}
