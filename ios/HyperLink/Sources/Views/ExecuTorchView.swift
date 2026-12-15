//  ExecuTorchView.swift
//  The ExecuTorch screen: import .pte models, run them, fine-tune them.
//  See OnDevice/ExecuTorchEngine.swift for what each kind of file is.

import SwiftUI
import UniformTypeIdentifiers

struct ExecuTorchView: View {
    @State private var models: [URL] = []
    @State private var importing = false
    @State private var error: String?

    var body: some View {
        List {
            if !ExecuTorchSupport.isBuiltIn {
                Section {
                    Label(ExecuTorchError.notBuiltIn.errorDescription ?? "",
                          systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
            }
            Section {
                if models.isEmpty {
                    Text("Import a .pte with its tokenizer to run it, or a trainable .pte "
                         + "with its .json and a .tokens file to fine-tune it.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                ForEach(models, id: \.self) { model in
                    row(model)
                }
                .onDelete(perform: delete)
            } header: {
                Text("Models")
            } footer: {
                Text("Make a trainable model and its data on your PC with "
                     + "python -m hypernix.hyperlink.executorch_export.")
            }
        }
        .navigationTitle("ExecuTorch")
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button { importing = true } label: {
                    Label("Import files", systemImage: "square.and.arrow.down")
                }
            }
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.data, .json],
                      allowsMultipleSelection: true) { result in
            do {
                for url in try result.get() { try ExecuTorchFiles.importFile(url) }
            } catch {
                self.error = error.localizedDescription
            }
            refresh()
        }
        .onAppear(perform: refresh)
        .alert("ExecuTorch", isPresented: Binding(
            get: { error != nil }, set: { if !$0 { error = nil } }
        )) {
            Button("OK", role: .cancel) { error = nil }
        } message: {
            Text(error ?? "")
        }
    }

    @ViewBuilder
    private func row(_ model: URL) -> some View {
        let name = model.deletingPathExtension().lastPathComponent
        if let info = ExecuTorchFiles.trainable(model) {
            NavigationLink {
                FineTuneView(model: model, info: info)
            } label: {
                LabeledContent(name, value: "Fine-tune · \(info.numParams.formatted()) weights")
            }
        } else {
            NavigationLink {
                ExecuTorchChatView(model: model)
            } label: {
                LabeledContent(name, value: ExecuTorchFiles.tokenizer(for: model) == nil
                               ? "No tokenizer" : "Run")
            }
        }
    }

    private func refresh() { models = ExecuTorchFiles.models }

    private func delete(_ offsets: IndexSet) {
        for index in offsets {
            let model = models[index]
            for ext in ["pte", "json", "weights"] {
                try? FileManager.default.removeItem(
                    at: model.deletingPathExtension().appendingPathExtension(ext)
                )
            }
        }
        refresh()
    }
}

/// Run a model: a prompt in, tokens out as they come.
struct ExecuTorchChatView: View {
    let model: URL

    @State private var runner = ExecuTorchTextRunner()
    @State private var loaded = false
    @State private var prompt = ""
    @State private var output = ""
    @State private var running: Task<Void, Never>?
    @State private var temperature: Double = 0.8
    @State private var error: String?

    var body: some View {
        Form {
            Section {
                TextField("Prompt", text: $prompt, axis: .vertical)
                    .lineLimit(2...6)
                HStack {
                    Text("Temperature")
                    Slider(value: $temperature, in: 0...1.5)
                    Text(temperature, format: .number.precision(.fractionLength(1)))
                        .monospacedDigit()
                }
                if running == nil {
                    Button("Generate", action: start)
                        .disabled(prompt.isEmpty || !ExecuTorchSupport.canRunText)
                } else {
                    Button("Stop", role: .destructive) { runner.stop() }
                }
            }
            if !output.isEmpty {
                Section("Reply") {
                    Text(output).textSelection(.enabled)
                }
            }
            if let error {
                Section { Text(error).foregroundStyle(.red) }
            }
        }
        .navigationTitle(model.deletingPathExtension().lastPathComponent)
        .onDisappear { runner.stop() }
    }

    private func start() {
        output = ""
        error = nil
        let prompt = prompt
        let temperature = temperature
        running = Task {
            defer { running = nil }
            do {
                if !loaded {
                    guard let tokenizer = ExecuTorchFiles.tokenizer(for: model) else {
                        throw ExecuTorchError.noTokenizer(model.lastPathComponent)
                    }
                    try await runner.load(model: model, tokenizer: tokenizer)
                    loaded = true
                }
                for try await token in runner.generate(
                    prompt, temperature: temperature, sequenceLength: 2048
                ) {
                    output += token
                }
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}

/// Basic fine-tuning of a trainable .pte on a .tokens file.
struct FineTuneView: View {
    let model: URL
    let info: TrainableInfo

    @State private var data: URL?
    @State private var steps = 100
    @State private var learningRate = 0.01
    @State private var resume = true
    @State private var losses: [Float] = []
    @State private var step = 0
    @State private var trainer: ExecuTorchTrainer?
    @State private var running: Task<Void, Never>?
    @State private var saved: URL?
    @State private var error: String?

    var body: some View {
        Form {
            Section {
                LabeledContent("Weights", value: info.numParams.formatted())
                LabeledContent("Tokens per step", value: "\(info.seqLen)")
                LabeledContent("Vocabulary", value: info.vocabSize.formatted())
            }
            Section {
                Picker("Data", selection: $data) {
                    Text("Choose a .tokens file").tag(URL?.none)
                    ForEach(ExecuTorchFiles.tokenFiles, id: \.self) { url in
                        Text(url.lastPathComponent).tag(URL?.some(url))
                    }
                }
                Stepper("Steps: \(steps)", value: $steps, in: 10...10_000, step: 10)
                Stepper(
                    "Learning rate: \(learningRate.formatted(.number.precision(.significantDigits(2))))",
                    onIncrement: { learningRate = min(learningRate * 2, 1) },
                    onDecrement: { learningRate = max(learningRate / 2, 1e-6) }
                )
                Toggle("Start from saved weights", isOn: $resume)
            } footer: {
                Text("Plain SGD on next-token loss. The phone stays awake only while this screen is open.")
            }
            Section {
                if running == nil {
                    Button("Train", action: start).disabled(data == nil || !ExecuTorchSupport.isBuiltIn)
                } else {
                    Button("Stop", role: .destructive) {
                        Task { await trainer?.stop() }
                    }
                }
                if step > 0 {
                    ProgressView(value: Double(step), total: Double(max(steps, 1)))
                    if let last = losses.last {
                        LabeledContent("Loss", value: last.formatted(.number.precision(.fractionLength(3))))
                    }
                    if let first = losses.first {
                        LabeledContent("First loss", value: first.formatted(.number.precision(.fractionLength(3))))
                    }
                }
                if let saved {
                    ShareLink(item: saved) {
                        Label("Share \(saved.lastPathComponent)", systemImage: "square.and.arrow.up")
                    }
                }
            }
            if let error {
                Section { Text(error).foregroundStyle(.red) }
            }
        }
        .navigationTitle("Fine-tune \(info.name)")
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
            if let trainer { Task { await trainer.stop() } }
        }
    }

    private func start() {
        guard let data else { return }
        error = nil
        losses = []
        step = 0
        let trainer = ExecuTorchTrainer(model: model, info: info)
        self.trainer = trainer
        let steps = steps
        let rate = Float(learningRate)
        let resume = resume
        UIApplication.shared.isIdleTimerDisabled = true
        running = Task {
            defer {
                running = nil
                UIApplication.shared.isIdleTimerDisabled = false
            }
            do {
                let tokens = try ExecuTorchFiles.readTokens(data)
                try await trainer.load(resume: resume)
                try await trainer.train(tokens: tokens, steps: steps, learningRate: rate) { progress in
                    await MainActor.run {
                        step = progress.step
                        losses.append(progress.loss)
                    }
                }
                saved = try await trainer.save()
            } catch {
                self.error = error.localizedDescription
                if step > 0 { saved = try? await trainer.save() }
            }
        }
    }
}
