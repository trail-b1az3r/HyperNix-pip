//  ExecuTorchEngine.swift
//  ExecuTorch, built into the app: running .pte models and basic
//  fine-tuning on the phone.
//
//  The ExecuTorch Swift package (pytorch/executorch, swiftpm-1.6.0) is a
//  dependency of the iPhone and iPad build in project.yml. Mac Catalyst
//  leaves it out, so everything that touches it sits behind
//  `canImport`, and the Mac build shows a screen that says so.
//
//  RUNNING: a .pte exported with ExecuTorch's own LLM export, plus its
//  tokenizer file, runs through ExecuTorchLLM's TextRunner.
//
//  FINE-TUNING: a .pte made by
//  `python -m hypernix.hyperlink.executorch_export trainable`, which has
//  three methods and keeps no weights between calls:
//      init_params() -> (*params)
//      forward(ids, *params) -> logits
//      train_step(ids, targets, lr, *params) -> (loss, *params)
//  The app holds the weights, so it can save them, resume from them and
//  hand them back to the PC (`read_weights` in the same module). The
//  prebuilt Swift package has no training extension; this needs none.
//
//  None of this has been compiled in the environment it was written in
//  (there is no Xcode there). The ios workflow builds it.

import Foundation

#if canImport(ExecuTorch)
import ExecuTorch
#endif
#if canImport(ExecuTorchLLM)
import ExecuTorchLLM
#endif

enum ExecuTorchSupport {
    /// Whether this build links ExecuTorch at all.
    static var isBuiltIn: Bool {
        #if canImport(ExecuTorch)
        return true
        #else
        return false
        #endif
    }

    /// Whether it can run language models (ExecuTorchLLM's TextRunner).
    static var canRunText: Bool {
        #if canImport(ExecuTorchLLM)
        return true
        #else
        return false
        #endif
    }
}

enum ExecuTorchError: LocalizedError {
    case notBuiltIn
    case noTokenizer(String)
    case notTrainable(String)
    case badOutput(String)
    case badFile(String)

    var errorDescription: String? {
        switch self {
        case .notBuiltIn:
            return "This build has no ExecuTorch. It is built into the iPhone and iPad app, not the Mac one."
        case .noTokenizer(let name):
            return "No tokenizer next to \(name). Import its tokenizer file (tokenizer.model, "
                + "tokenizer.json or tokenizer.bin) too."
        case .notTrainable(let name):
            return "\(name) has no training sidecar (.json). Export it with "
                + "hypernix.hyperlink.executorch_export trainable."
        case .badOutput(let detail):
            return "The model returned something unexpected: \(detail)"
        case .badFile(let detail):
            return detail
        }
    }
}

/// What `executorch_export.py` writes beside a trainable .pte.
struct TrainableInfo: Codable, Sendable, Equatable {
    struct Param: Codable, Sendable, Equatable {
        let name: String
        let shape: [Int]
        var count: Int { shape.reduce(1, *) }
    }

    static let format = "hypernix-executorch-trainable/1"

    let format: String
    let name: String
    let seqLen: Int
    let vocabSize: Int
    let numParams: Int
    let params: [Param]

    enum CodingKeys: String, CodingKey {
        case format, name, params
        case seqLen = "seq_len"
        case vocabSize = "vocab_size"
        case numParams = "num_params"
    }
}

/// The files ExecuTorch works with: Documents/ExecuTorch.
enum ExecuTorchFiles {
    static var folder: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("ExecuTorch", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func files(withExtension ext: String) -> [URL] {
        let all = (try? FileManager.default.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: nil
        )) ?? []
        return all.filter { $0.pathExtension.lowercased() == ext }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    static var models: [URL] { files(withExtension: "pte") }
    static var tokenFiles: [URL] { files(withExtension: "tokens") }

    /// The model's own tokenizer (`name.model` or `name.bin` beside
    /// `name.pte`), or a shared `tokenizer.*` in the folder, in that order.
    /// `name.json` is not one: that is a trainable model's sidecar.
    static func tokenizer(for pte: URL) -> URL? {
        let stem = pte.deletingPathExtension()
        var candidates = ["model", "bin"].map { stem.appendingPathExtension($0) }
        candidates += ["tokenizer.model", "tokenizer.json", "tokenizer.bin"]
            .map { folder.appendingPathComponent($0) }
        return candidates.first { FileManager.default.fileExists(atPath: $0.path) }
    }

    static func trainable(_ pte: URL) -> TrainableInfo? {
        let json = pte.deletingPathExtension().appendingPathExtension("json")
        guard let data = try? Data(contentsOf: json),
              let info = try? JSONDecoder().decode(TrainableInfo.self, from: data),
              info.format == TrainableInfo.format
        else { return nil }
        return info
    }

    static func weights(for pte: URL) -> URL {
        pte.deletingPathExtension().appendingPathExtension("weights")
    }

    /// Copy a file the user picked into the folder, replacing one of the
    /// same name.
    @discardableResult
    static func importFile(_ url: URL) throws -> URL {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let dest = folder.appendingPathComponent(url.lastPathComponent)
        if FileManager.default.fileExists(atPath: dest.path) {
            try FileManager.default.removeItem(at: dest)
        }
        try FileManager.default.copyItem(at: url, to: dest)
        return dest
    }

    /// Token ids written by `write_tokens`: little-endian int32.
    static func readTokens(_ url: URL) throws -> [Int] {
        let data = try Data(contentsOf: url)
        guard data.count % 4 == 0 else {
            throw ExecuTorchError.badFile("\(url.lastPathComponent) is not a list of int32 token ids.")
        }
        return data.withUnsafeBytes { raw in
            (0..<(data.count / 4)).map {
                Int(Int32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: Int32.self)))
            }
        }
    }
}

/// Runs an ExecuTorch-exported language model with its tokenizer.
///
/// TextRunner's `generate` blocks until it finishes, so it runs on its
/// own queue and `stop()` is callable from anywhere while it does.
final class ExecuTorchTextRunner: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.hypernix.hyperlink.executorch.text")
    #if canImport(ExecuTorchLLM)
    private var runner: TextRunner?
    #endif

    func load(model: URL, tokenizer: URL) async throws {
        #if canImport(ExecuTorchLLM)
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    let runner = TextRunner(
                        modelPath: model.path, tokenizerPath: tokenizer.path, specialTokens: []
                    )
                    try runner.load()
                    self.runner = runner
                    done.resume()
                } catch {
                    done.resume(throwing: error)
                }
            }
        }
        #else
        throw ExecuTorchError.notBuiltIn
        #endif
    }

    func generate(
        _ prompt: String, temperature: Double, sequenceLength: Int
    ) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            #if canImport(ExecuTorchLLM)
            queue.async {
                guard let runner = self.runner else {
                    continuation.finish(throwing: LocalRunnerError.noModel)
                    return
                }
                do {
                    try runner.generate(prompt, Config {
                        $0.temperature = temperature
                        $0.sequenceLength = sequenceLength
                    }) { token in
                        continuation.yield(token)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            #else
            continuation.finish(throwing: ExecuTorchError.notBuiltIn)
            #endif
        }
    }

    func stop() {
        #if canImport(ExecuTorchLLM)
        runner?.stop()
        #endif
    }

    func reset() {
        #if canImport(ExecuTorchLLM)
        queue.async { self.runner?.reset() }
        #endif
    }
}

/// Basic fine-tuning: plain SGD on next-token loss, one window at a time.
actor ExecuTorchTrainer {
    struct Progress: Sendable {
        let step: Int
        let of: Int
        let loss: Float
    }

    let model: URL
    let info: TrainableInfo
    private var stopped = false

    #if canImport(ExecuTorch)
    private var module: Module?
    private var params: [Tensor<Float>] = []
    #endif

    init(model: URL, info: TrainableInfo) {
        self.model = model
        self.info = info
    }

    /// Load the program and the starting weights: the ones saved last
    /// time if `resume` and there are some, the exported ones otherwise.
    func load(resume: Bool) throws {
        #if canImport(ExecuTorch)
        let module = Module(filePath: model.path)
        try module.load("init_params")
        try module.load("train_step")
        let saved = ExecuTorchFiles.weights(for: model)
        if resume, FileManager.default.fileExists(atPath: saved.path) {
            params = try Self.readWeights(saved, info: info)
        } else {
            let outputs = try module.execute("init_params", [Value]())
            params = try outputs.map { try Self.floatTensor($0) }
        }
        guard params.count == info.params.count else {
            throw ExecuTorchError.badOutput(
                "\(params.count) weight tensors, the sidecar lists \(info.params.count)"
            )
        }
        self.module = module
        #else
        throw ExecuTorchError.notBuiltIn
        #endif
    }

    func stop() { stopped = true }

    /// Train over `tokens`, `steps` windows of `seq_len + 1` tokens taken
    /// in order and wrapped around. Calls `report` after every step.
    func train(
        tokens: [Int], steps: Int, learningRate: Float,
        report: @Sendable (Progress) async -> Void
    ) async throws {
        #if canImport(ExecuTorch)
        guard let module else { throw LocalRunnerError.noModel }
        let window = info.seqLen + 1
        guard tokens.count >= window else {
            throw ExecuTorchError.badFile(
                "The data has \(tokens.count) tokens; one training step needs \(window)."
            )
        }
        if let bad = tokens.first(where: { $0 < 0 || $0 >= info.vocabSize }) {
            throw ExecuTorchError.badFile(
                "Token id \(bad) is outside this model's vocabulary of \(info.vocabSize). "
                    + "Tokenize the data with this model's tokenizer."
            )
        }
        stopped = false
        var start = 0
        for step in 1...max(steps, 1) {
            if stopped || Task.isCancelled { break }
            if start + window > tokens.count { start = 0 }
            let slice = Array(tokens[start..<(start + window)])
            start += info.seqLen
            let ids = Tensor<Int>(Array(slice.dropLast()), shape: [1, info.seqLen])
            let targets = Tensor<Int>(Array(slice.dropFirst()), shape: [1, info.seqLen])
            var inputs: [Value] = [Value(ids), Value(targets), Value(Tensor<Float>(learningRate))]
            inputs += params.map { Value($0) }
            let outputs = try module.execute("train_step", inputs)
            guard outputs.count == params.count + 1 else {
                throw ExecuTorchError.badOutput("train_step gave \(outputs.count) outputs")
            }
            let loss = try Self.floatTensor(outputs[0]).scalars().first ?? .nan
            // Copied out: an output can live in memory the next call
            // reuses, and it is passed straight back in as an input.
            params = try outputs.dropFirst().map { try Self.floatTensor($0) }
            await report(Progress(step: step, of: steps, loss: loss))
            if !loss.isFinite {
                throw ExecuTorchError.badOutput("the loss is \(loss); try a smaller learning rate")
            }
        }
        #else
        throw ExecuTorchError.notBuiltIn
        #endif
    }

    /// Every parameter, flat, little-endian float32, in sidecar order —
    /// what `read_weights` on the PC reads.
    @discardableResult
    func save() throws -> URL {
        #if canImport(ExecuTorch)
        var data = Data()
        data.reserveCapacity(info.numParams * 4)
        for tensor in params {
            for value in try tensor.scalars() {
                withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) }
            }
        }
        let url = ExecuTorchFiles.weights(for: model)
        try data.write(to: url, options: .atomic)
        return url
        #else
        throw ExecuTorchError.notBuiltIn
        #endif
    }

    #if canImport(ExecuTorch)
    private static func floatTensor(_ value: Value) throws -> Tensor<Float> {
        guard let tensor: Tensor<Float> = value.tensor() else {
            throw ExecuTorchError.badOutput("an output that is not a float tensor")
        }
        return Tensor<Float>(try tensor.scalars(), shape: tensor.shape)
    }

    private static func readWeights(_ url: URL, info: TrainableInfo) throws -> [Tensor<Float>] {
        let data = try Data(contentsOf: url)
        guard data.count == info.numParams * 4 else {
            throw ExecuTorchError.badFile(
                "\(url.lastPathComponent) holds \(data.count / 4) weights; the model has \(info.numParams)."
            )
        }
        var offset = 0
        return data.withUnsafeBytes { raw in
            info.params.map { param in
                let values = (0..<param.count).map { i in
                    Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(
                        fromByteOffset: (offset + i) * 4, as: UInt32.self
                    )))
                }
                offset += param.count
                return Tensor<Float>(values, shape: param.shape)
            }
        }
    }
    #endif
}
