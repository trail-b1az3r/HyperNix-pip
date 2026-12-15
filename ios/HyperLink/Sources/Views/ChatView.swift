//  ChatView.swift
//  One conversation: bubbles, attachments, and the live stream.

import PhotosUI
import SwiftUI
// For `UIImage`, which the camera hands back. SwiftUI does not re-export
// UIKit, so this is not redundant however much it looks it.
import UIKit
import UniformTypeIdentifiers

struct ChatView: View {
    let sessionID: String

    @Environment(AppState.self) private var state
    @State private var draft = ""
    /// The context and usage-or-load rings beside the composer (0.72.8).
    @State private var ring: ChatRing?
    @State private var pendingAttachments: [Attachment] = []
    @State private var photoItems: [PhotosPickerItem] = []
    /// What compressing did, shown once.
    @State private var compressNote: String?
    @State private var showingFileImporter = false
    @State private var showingCodeImporter = false
    @State private var showingPhotoPicker = false
    @State private var showingCamera = false
    @State private var showingModelPicker = false
    @State private var showingRename = false
    @State private var isUploading = false
    /// `(done, total)` while several photos are going up. Shown instead
    /// of a bare spinner: picking eight photos over a Tailscale relay
    /// takes long enough that "is this working" is a real question.
    @State private var uploadProgress: (done: Int, total: Int)?
    /// The message being edited, if any. Only ever one of yours: the
    /// assistant's words are a record of what happened, and rewriting
    /// them would make the transcript fiction — and the next turn's
    /// context along with it.
    @State private var editing: ChatMessage?
    @State private var deleting: ChatMessage?
    /// The one message whose swipe actions are showing, if any.
    @State private var openSwipeID: String?
    /// A resend that would remove more than the reply it replaces, held
    /// while the person confirms it.
    @State private var resending: ChatMessage?

    private var session: ChatSession? {
        state.sessions.first { $0.sessionID == sessionID }
    }

    /// Which loaded model this chat is using: the one it picked, or the
    /// default when it picked none.
    private var activeLoadedModel: String {
        let picked = session?.modelID ?? ""
        if !picked.isEmpty { return picked }
        return state.loadedModels.first(where: { $0.isDefault })?.modelID ?? ""
    }

    var body: some View {
        // The composer floats over the thread (1.2.26.12), so messages
        // scroll under it and the glass has something to refract.
        messageList
            .safeAreaInset(edge: .bottom, spacing: 0) {
                VStack(spacing: 0) {
                    if let error = state.lastError {
                        errorBanner(error)
                    }
                    composer
                }
            }
        .background { AmbientBackdrop() }
        .navigationTitle(session?.title ?? "Chat")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            // Title and model together, so which model is answering is
            // never more than a glance away.
            ToolbarItem(placement: .principal) {
                HStack(spacing: 8) {
                    ModelAvatar(modelID: activeLoadedModel, size: 26)
                    VStack(alignment: .leading, spacing: 0) {
                        Text(session?.title ?? "Chat")
                            .font(.subheadline.weight(.semibold))
                            .lineLimit(1)
                        if !activeLoadedModel.isEmpty {
                            Text(shortModelName(activeLoadedModel))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                    }
                }
                .accessibilityElement(children: .combine)
            }
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Button {
                        showingRename = true
                    } label: {
                        Label("Rename", systemImage: "pencil")
                    }
                    Button {
                        Task { await state.retitle(sessionID) }
                    } label: {
                        Label("Rename with AI", systemImage: "sparkles")
                    }
                    Button {
                        showingModelPicker = true
                    } label: {
                        Label("Model", systemImage: "cpu")
                    }
                    if state.loadedModels.count > 1 {
                        // Several models loaded: switch between them here,
                        // without opening the full list.
                        Menu {
                            ForEach(state.loadedModels) { model in
                                Button {
                                    Task { await state.setModel(model.modelID, for: sessionID) }
                                } label: {
                                    if model.modelID == activeLoadedModel {
                                        Label(shortModelName(model.modelID), systemImage: "checkmark")
                                    } else {
                                        Text(shortModelName(model.modelID))
                                    }
                                }
                            }
                        } label: {
                            Label("Loaded models", systemImage: "square.stack.3d.up")
                        }
                    }
                    Button {
                        Task { await compress() }
                    } label: {
                        Label("Compress conversation", systemImage: "rectangle.compress.vertical")
                    }
                    .disabled(state.isSending)
                } label: {
                    Label("More", systemImage: "ellipsis.circle")
                }
            }
        }
        .alert(
            "Conversation compressed",
            isPresented: Binding(get: { compressNote != nil }, set: { if !$0 { compressNote = nil } })
        ) {
            Button("OK", role: .cancel) { compressNote = nil }
        } message: {
            Text(compressNote ?? "")
        }
        .task { await state.refreshModels() }
        .sheet(isPresented: $showingModelPicker) {
            ModelPickerSheet(sessionID: sessionID, currentModel: session?.modelID ?? "")
        }
        .sheet(isPresented: $showingRename) {
            RenameChatSheet(
                sessionID: sessionID, currentTitle: session?.title ?? ""
            )
        }
        .sheet(item: $editing) { message in
            EditMessageSheet(message: message)
        }
        .confirmationDialog(
            "Delete this message?",
            isPresented: Binding(
                get: { deleting != nil },
                set: { if !$0 { deleting = nil } }
            ),
            titleVisibility: .visible
        ) {
            Button("Delete", role: .destructive) {
                guard let message = deleting else { return }
                deleting = nil
                Task { await state.deleteMessage(message.messageID) }
            }
            Button("Cancel", role: .cancel) { deleting = nil }
        } message: {
            // Unlike an edit, which truncates: deleting is usually about
            // removing something that should not be stored, and taking
            // the thread with it would make people keep the secret.
            Text("The rest of the conversation stays. This removes it on the PC too.")
        }
        .confirmationDialog(
            "Resend this message?",
            isPresented: Binding(
                get: { resending != nil },
                set: { if !$0 { resending = nil } }
            ),
            titleVisibility: .visible
        ) {
            Button("Resend", role: .destructive) {
                guard let message = resending else { return }
                resending = nil
                Task { await state.resendMessage(message) }
            }
            Button("Cancel", role: .cancel) { resending = nil }
        } message: {
            if let message = resending {
                let later = state.editWouldRemove(message.messageID)
                Text("The \(later) messages after it go, because they answered it. "
                     + "It is then asked again.")
            }
        }
        .photosPicker(
            isPresented: $showingPhotoPicker,
            selection: $photoItems,
            // Capped rather than unlimited. The picker will happily
            // hand back a whole camera roll, and every one of these is
            // uploaded over whatever link the phone has to the PC.
            maxSelectionCount: Self.maxPhotosAtOnce,
            // Videos as well: the server takes any attachment, and
            // "photo or video" is what the menu row promises.
            matching: .any(of: [.images, .videos])
        )
        .fileImporter(
            isPresented: $showingCodeImporter,
            // Narrowed on purpose. A "code or text" picker that shows
            // every file on the phone is the "File" row again with a
            // different name.
            allowedContentTypes: [.sourceCode, .plainText, .json, .yaml, .xml, .propertyList],
            allowsMultipleSelection: false
        ) { result in
            Task { await attachFile(result) }
        }
        .fullScreenCover(isPresented: $showingCamera) {
            CameraCapture { image in
                Task { await attachCameraImage(image) }
            }
        }
        .task(id: sessionID) { await state.open(sessionID) }
        .onChange(of: photoItems) { _, items in
            guard !items.isEmpty else { return }
            Task { await attachPhotos(items) }
        }
        .fileImporter(
            isPresented: $showingFileImporter,
            allowedContentTypes: [.item],
            allowsMultipleSelection: false
        ) { result in
            Task { await attachFile(result) }
        }
    }

    // MARK: - Messages

    private var messageList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    if shown.isEmpty && !state.isSending && state.streamingText.isEmpty {
                        emptyState
                    }
                    // The system prompt is part of the conversation on
                    // the server but is not something to read as a
                    // message, so it is filtered out here rather than
                    // omitted server-side (where the model needs it).
                    ForEach(Array(shown.enumerated()), id: \.element.id) { index, message in
                        if message.isCompactionSummary {
                            CompactionMarker(message: message)
                                .id(message.messageID)
                        } else {
                            MessageBubble(message: message, showsTail: tailAfter(index))
                                .swipeToReveal(
                                    id: message.messageID,
                                    actions: swipeActions(for: message),
                                    openRowID: $openSwipeID
                                )
                                .id(message.messageID)
                                .messageArrival()
                                // Long press rather than a permanent edit
                                // button: a control on every bubble is a
                                // control in the way of reading, which is
                                // what this screen is mostly for.
                                .contextMenu {
                                    Button {
                                        UIPasteboard.general.string = message.content
                                    } label: {
                                        Label("Copy", systemImage: "doc.on.doc")
                                    }
                                    if message.isUser {
                                        Button {
                                            editing = message
                                        } label: {
                                            Label("Edit", systemImage: "pencil")
                                        }
                                        Button {
                                            requestResend(message)
                                        } label: {
                                            Label("Resend", systemImage: "arrow.clockwise")
                                        }
                                    }
                                    Button(role: .destructive) {
                                        deleting = message
                                    } label: {
                                        Label("Delete", systemImage: "trash")
                                    }
                                }
                        }
                    }
                    if !state.streamingText.isEmpty {
                        MessageBubble(
                            message: .local(
                                role: "assistant",
                                content: state.streamingText,
                                sessionID: sessionID
                            ),
                            isStreaming: true
                        )
                        .id("streaming")
                        .messageArrival()
                    } else if state.isSending {
                        HStack {
                            TypingDots()
                            Spacer()
                        }
                        .id("streaming")
                        .messageArrival()
                    }
                }
                .padding()
                // One place decides how this app moves — see Motion.swift.
                // Views that each pick their own spring produce an app
                // where two things doing the same thing move differently.
                .animation(Motion.standard, value: state.messages.count)
                .animation(Motion.token, value: state.streamingText)
            }
            .onChange(of: state.messages.count) { _, _ in scrollToEnd(proxy) }
            .onChange(of: state.streamingText) { _, _ in scrollToEnd(proxy) }
        }
    }

    /// A new conversation: who is answering, and a few ways to start.
    private var emptyState: some View {
        VStack(spacing: 16) {
            ModelAvatar(modelID: activeLoadedModel, size: 64)
            VStack(spacing: 4) {
                Text("Ask anything")
                    .font(.title2.weight(.bold))
                Text(activeLoadedModel.isEmpty
                     ? "Pick a model from the menu, then start typing."
                     : "\(shortModelName(activeLoadedModel)) on \(state.connection.serverName)")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            VStack(spacing: 8) {
                ForEach(Self.starters, id: \.self) { starter in
                    Button {
                        draft = starter
                    } label: {
                        HStack {
                            Text(starter)
                                .font(.callout)
                                .multilineTextAlignment(.leading)
                            Spacer()
                            Image(systemName: "arrow.up.left")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 12)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .contentCard(cornerRadius: 14)
                }
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 48)
        .transition(.opacity)
    }

    private static let starters = [
        "Explain this like I'm new to it",
        "Help me write a short message",
        "Summarise what I paste next",
    ]

    private func scrollToEnd(_ proxy: ScrollViewProxy) {
        // Anchor on the streaming bubble while one exists, otherwise the
        // last real message. Without the explicit anchor the view sticks
        // a few lines short of the bottom as text grows.
        withAnimation(.easeOut(duration: 0.15)) {
            if !state.streamingText.isEmpty || state.isSending {
                proxy.scrollTo("streaming", anchor: .bottom)
            } else if let last = state.messages.last {
                proxy.scrollTo(last.messageID, anchor: .bottom)
            }
        }
    }

    private func errorBanner(_ error: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
            Text(error).font(.caption)
            Spacer()
            Button("Dismiss") { state.lastError = nil }.font(.caption)
        }
        .padding(10)
        .background(Color.orange.opacity(0.15))
        .foregroundStyle(.primary)
    }

    // MARK: - Composer

    private var composer: some View {
        VStack(spacing: 8) {
            if !pendingAttachments.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(pendingAttachments) { attachment in
                            AttachmentChip(attachment: attachment) {
                                pendingAttachments.removeAll { $0.fileID == attachment.fileID }
                            }
                        }
                    }
                    .padding(.horizontal)
                }
            }

            HStack(alignment: .bottom, spacing: 8) {
                // One menu rather than a one-item menu beside a bare
                // photo button. The old shape offered two of the four
                // things people attach and gave no hint that the other
                // two were possible -- a document from Files, and the
                // camera, were both reachable by the server and by
                // nothing on screen.
                Menu {
                    // Only for a model that can look at them. A photo sent
                    // to a text model either fails on the message format
                    // or, worse, gets an answer about a picture it never
                    // saw. Unknown is offered, with a warning, because
                    // hiding it would be guessing too.
                    if imagesSupported != false {
                        Button {
                            showingPhotoPicker = true
                        } label: {
                            Label("Photo or video", systemImage: "photo.on.rectangle")
                        }
                        Button {
                            showingCamera = true
                        } label: {
                            Label("Take a photo", systemImage: "camera")
                        }
                        if imagesSupported == nil {
                            Text("This model may not see images")
                        }
                    } else {
                        Label("This model can't see images", systemImage: "eye.slash")
                            .foregroundStyle(.secondary)
                    }
                    Divider()
                    Button {
                        showingFileImporter = true
                    } label: {
                        Label("File", systemImage: "doc")
                    }
                    Button {
                        showingCodeImporter = true
                    } label: {
                        Label("Code or text", systemImage: "chevron.left.forwardslash.chevron.right")
                    }
                } label: {
                    Image(systemName: "paperclip").font(.title3)
                        .accessibilityLabel("Attach")
                }
                .disabled(isUploading || state.isSending)

                UsageRing(ring: ring)
                    .task(id: "\(sessionID)-\(state.isSending)") { await pollRing() }

                TextField("Message", text: $draft, axis: .vertical)
                    .lineLimit(1...6)
                    .padding(.vertical, 6)

                Button {
                    send()
                } label: {
                    Image(systemName: state.isSending ? "stop.circle.fill" : "arrow.up.circle.fill")
                        .font(.title)
                        .contentTransition(.symbolEffect(.replace))
                }
                .buttonStyle(PressableStyle())
                .sensoryFeedback(.impact(weight: .light), trigger: state.isSending)
                .disabled(!state.isSending && draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && pendingAttachments.isEmpty)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .floatingSurface()
            .padding(.horizontal, 10)
            .padding(.bottom, 8)

            if isUploading {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    if let progress = uploadProgress, progress.total > 1 {
                        Text("Uploading \(progress.done + 1) of \(progress.total)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.bottom, 4)
            }
        }
    }

    /// Every five seconds while the chat is on screen; SwiftUI cancels
    /// the task when it goes, and restarts it after each send.
    private func pollRing() async {
        while !Task.isCancelled {
            if !state.isSending { ring = await state.chatRing(sessionID) }
            try? await Task.sleep(for: .seconds(5))
        }
    }

    private func send() {
        if state.isSending {
            state.cancelStreaming()
            return
        }
        let text = draft
        let ids = pendingAttachments.map(\.fileID)
        draft = ""
        pendingAttachments = []
        let model = (session?.modelID).flatMap { $0.isEmpty ? nil : $0 }
        state.send(text: text, attachmentIDs: ids, modelID: model)
    }

    // MARK: - Swipe actions

    /// What swiping left on *message* offers.
    ///
    /// Yours: edit it, or ask it again as it is. The model's: retry,
    /// which resends the message it was answering. Nothing while a reply
    /// is streaming — a resend then would race the answer arriving — and
    /// nothing on the optimistic bubble that has not reached the server.
    private func swipeActions(for message: ChatMessage) -> [SwipeAction] {
        guard !state.isSending, message.seq >= 0 else { return [] }
        if message.isUser {
            return [
                SwipeAction(title: "Edit", systemImage: "pencil", tint: .blue) {
                    editing = message
                },
                SwipeAction(title: "Resend", systemImage: "arrow.clockwise", tint: .indigo) {
                    requestResend(message)
                },
            ]
        }
        guard let prompt = promptFor(message) else { return [] }
        return [
            SwipeAction(title: "Retry", systemImage: "arrow.clockwise", tint: .indigo) {
                requestResend(prompt)
            },
        ]
    }

    /// The message of yours that *reply* was answering.
    private func promptFor(_ reply: ChatMessage) -> ChatMessage? {
        let visible = state.messages.filter { !$0.isSystem }
        guard let index = visible.firstIndex(where: { $0.messageID == reply.messageID })
        else { return nil }
        return visible[..<index].last(where: { $0.isUser })
    }

    /// Resend, confirming first when it would remove more than the one
    /// reply it replaces. Replacing that reply is the point of asking
    /// again; losing a conversation's worth after it is not something
    /// to do on a swipe without saying so.
    private func requestResend(_ message: ChatMessage) {
        if state.editWouldRemove(message.messageID) > 1 {
            resending = message
        } else {
            Task { await state.resendMessage(message) }
        }
    }

    // MARK: - Attachments

    /// The thread as it is drawn: system messages are the model's, not the
    /// reader's — except a compaction summary, which is shown as a marker.
    private var shown: [ChatMessage] {
        state.messages.filter { !$0.isSystem || $0.isCompactionSummary }
    }

    /// Whether the bubble at `index` ends a run from its speaker. The
    /// streaming bubble, when there is one, continues the assistant's.
    private func tailAfter(_ index: Int) -> Bool {
        let list = shown
        let message = list[index]
        guard index + 1 < list.count else {
            return !(message.isAssistant && (!state.streamingText.isEmpty || state.isSending))
        }
        let next = list[index + 1]
        return next.isCompactionSummary || next.role != message.role
    }

    private var imagesSupported: Bool? {
        state.modelSupportsImages(session?.modelID ?? "")
    }

    private func compress() async {
        guard let result = await state.compress(sessionID) else { return }
        if result.applied {
            let how = result.summarisedBy == "model" ? "the model's summary" : "quotes from them"
            compressNote = "\(result.messagesCompacted) older messages are now sent as \(how). "
                + "They are all still here to read."
        } else {
            compressNote = "Nothing to compress yet — the conversation is short enough as it is."
        }
    }

    /// Most photos one pick can attach.
    ///
    /// The picker is happy to return a whole camera roll. Every item
    /// here is read into memory and pushed over the link to the PC,
    /// which on a Tailscale relay is neither fast nor free, so the
    /// limit is what somebody plausibly means by "these photos".
    static let maxPhotosAtOnce = 12

    private func attachPhotos(_ items: [PhotosPickerItem]) async {
        isUploading = true
        defer {
            isUploading = false
            uploadProgress = nil
            // Cleared so picking the *same* photos again still fires
            // `onChange`; SwiftUI compares the new selection with the
            // old one and a repeat pick would otherwise do nothing.
            photoItems = []
        }

        var failed = 0
        for (index, item) in items.enumerated() {
            uploadProgress = (done: index, total: items.count)
            guard let data = try? await item.loadTransferable(type: Data.self) else {
                failed += 1
                continue
            }
            // The picker does not reliably give a filename; the extension is
            // cosmetic here anyway because the server sniffs the real type
            // from the bytes.
            let name = item.itemIdentifier.map { "photo-\($0.prefix(8)).jpg" }
                ?? "photo-\(index + 1).jpg"
            if let attachment = await state.upload(
                data: data, filename: name, contentType: "image/jpeg"
            ) {
                // Appended as each finishes, so the order matches the
                // order they were picked in.
                pendingAttachments.append(attachment)
            } else {
                failed += 1
            }
        }

        // One message at the end rather than one per failure, and the
        // ones that worked are kept: losing seven good uploads because
        // the eighth could not be read is not a better outcome.
        if failed == items.count {
            state.lastError = items.count == 1
                ? "That photo could not be attached."
                : "None of those \(items.count) photos could be attached."
        } else if failed > 0 {
            state.lastError = "\(failed) of \(items.count) photos could not be attached; the rest are ready."
        }
    }

    private func attachCameraImage(_ image: UIImage) async {
        isUploading = true
        defer { isUploading = false }
        // 0.85 rather than 1.0: a full-quality capture from a modern
        // phone is several megabytes, and this is going over whatever
        // link the phone has to the PC -- often a Tailscale relay. The
        // difference is invisible to a model reading the picture.
        guard let data = image.jpegData(compressionQuality: 0.85) else {
            state.lastError = "That photo could not be encoded."
            return
        }
        let name = "camera-\(Int(Date().timeIntervalSince1970)).jpg"
        if let attachment = await state.upload(
            data: data, filename: name, contentType: "image/jpeg"
        ) {
            pendingAttachments.append(attachment)
        }
    }

    private func attachFile(_ result: Result<[URL], Error>) async {
        guard case let .success(urls) = result, let url = urls.first else { return }
        isUploading = true
        defer { isUploading = false }

        // A document-picker URL is security-scoped: without the
        // start/stop pair the read fails for anything outside the app's
        // own container, which is every file worth attaching.
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }

        guard let data = try? Data(contentsOf: url) else {
            state.lastError = "That file could not be read."
            return
        }
        let type = UTType(filenameExtension: url.pathExtension)?.preferredMIMEType ?? "application/octet-stream"
        if let attachment = await state.upload(data: data, filename: url.lastPathComponent, contentType: type) {
            pendingAttachments.append(attachment)
        }
    }
}

struct AttachmentChip: View {
    let attachment: Attachment
    let onRemove: () -> Void

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: attachment.isImage ? "photo" : (attachment.isText ? "doc.text" : "doc"))
            Text(attachment.filename).lineLimit(1).font(.caption)
            Button(action: onRemove) {
                Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.secondary.opacity(0.15), in: Capsule())
    }
}


/// Two rings beside the composer (0.72.8). Inner: how much of the
/// model's context the next turn uses. Outer: the person's usage
/// allowance when their key and the server have one, otherwise GPU load,
/// or CPU load when the model runs on the CPU.
struct UsageRing: View {
    let ring: ChatRing?

    var body: some View {
        ZStack {
            Circle().stroke(.quaternary, lineWidth: 3.5)
            Circle()
                .trim(from: 0, to: fraction(ring?.outer))
                .stroke(color(for: ring?.outer, fallback: .green), style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
                .rotationEffect(.degrees(-90))
            Circle().stroke(.quaternary, lineWidth: 3.5).padding(5)
            Circle()
                .trim(from: 0, to: fraction(ring?.inner))
                .stroke(color(for: ring?.inner, fallback: .accentColor), style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .padding(5)
        }
        .frame(width: 30, height: 30)
        .animation(.easeInOut(duration: 0.4), value: ring)
        .opacity(ring == nil ? 0.35 : 1)
        .accessibilityElement()
        .accessibilityLabel(label)
        .help(label)
    }

    private func fraction(_ layer: RingLayer?) -> CGFloat {
        CGFloat(min(1, max(0, layer?.fraction ?? 0)))
    }

    private func color(for layer: RingLayer?, fallback: Color) -> Color {
        guard let layer else { return fallback }
        if layer.fraction >= 0.9 { return .red }
        if layer.kind == "gpu" || layer.kind == "cpu" { return .orange }
        return fallback
    }

    private var label: String {
        guard let ring else { return "Context and usage are not available" }
        let outer = ring.outer.kind == "usage" ? "Usage" : "Load"
        return "Context: \(ring.inner.label). \(outer): \(ring.outer.label)."
    }
}
