//  RootView.swift
//  Pairing screen, or the app. Nothing in between.

import SwiftUI

struct RootView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        Group {
            if state.isPaired {
                MainTabView()
            } else {
                PairingView()
            }
        }
        // Animating the swap makes signing out and pairing read as one
        // app changing state rather than two screens fighting.
        .animation(Motion.deliberate, value: state.isPaired)
    }
}

enum MainTab: Hashable {
    case chats, models, server, onDevice, you
}

struct MainTabView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        TabView(selection: $state.selectedTab) {
            // ChatListView brings its own NavigationStack — see the
            // comment on its `path`.
            Tab("Chats", systemImage: "bubble.left.and.bubble.right", value: MainTab.chats) {
                ChatListView()
            }

            Tab("Models", systemImage: "cpu", value: MainTab.models) {
                NavigationStack {
                    ModelsView()
                        .onBackdrop()
                }
            }

            Tab("Server", systemImage: "desktopcomputer", value: MainTab.server) {
                NavigationStack {
                    SettingsView()
                        .onBackdrop()
                }
            }

            // Models on the phone itself. A tab of its own rather than a
            // row under "Models", which lists what the *PC* can serve —
            // mixing the two would make it unclear which device a model
            // is about to be downloaded to.
            Tab("On iPhone", systemImage: "iphone.gen3", value: MainTab.onDevice) {
                NavigationStack {
                    OnDeviceModelsView()
                        .onBackdrop()
                }
            }

            // Separate from "Server" on purpose: that tab is about the
            // machine, this one is about the person. Burying a bio and
            // a system prompt under a screen titled "Server" is how
            // nobody finds them.
            Tab("You", systemImage: "person.crop.circle", value: MainTab.you) {
                NavigationStack {
                    MySettingsView()
                        .onBackdrop()
                }
            }
        }
        // iOS 18 shows a floating tab bar on iPad that can become a
        // sidebar; iOS 26 makes the iPhone tab bar shrink while reading.
        .tabViewStyle(.sidebarAdaptable)
        .modifier(MinimizingTabBar())
        .task { await state.refreshAll() }
    }
}

/// The tab bar shrinks to a small Liquid Glass pill while a chat is
/// scrolled, on iOS 26 and later. Nothing earlier has the API.
private struct MinimizingTabBar: ViewModifier {
    func body(content: Content) -> some View {
        // `compiler(>=6.2)` is Xcode 26, the first SDK with the API; the
        // ios workflow takes the newest Xcode on the runner, and an older
        // one still builds, just without the shrinking bar.
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            content.tabBarMinimizeBehavior(.onScrollDown)
        } else {
            content
        }
        #else
        content
        #endif
    }
}
