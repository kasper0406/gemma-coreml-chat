/// Chat view model: orchestrates tokenization, eager prefill, and generation.
///
/// Bridges the UI (SwiftUI) with the inference engine and eager prefill manager.

import Combine
import CoreML
import Foundation
import GemmaCore
import Observation
import UIKit

/// App-wide loading state.
enum AppState: Equatable {
    case loadingModel
    case warmingUp(completed: Int, total: Int)
    case ready
    case error(String)
}

@Observable
@MainActor
final class ChatViewModel {
    // MARK: - Published State

    var messages: [ChatMessage] = []
    var inputText: String = "" {
        didSet { inputTextDidChange() }
    }
    var isGenerating: Bool = false
    var streamingText: String = ""
    var appState: AppState = .loadingModel
    var prefillStatus: PrefillStatus = .idle
    var contextTokenCount: Int = 0
    var generatedTokenCount: Int = 0

    // MARK: - Settings

    var temperature: Float = 1.0
    var topP: Float = 0.9
    var maxNewTokens: Int = 256
    var systemPrompt: String? = "You are a helpful assistant running on an iPhone. Keep your answers concise and to the point — the user is reading on a small screen in a chat interface."

    // MARK: - Private

    private var model: CoreMLModel?
    private var tokenizer: GemmaTokenizer?
    private var engine: InferenceEngine?
    private var eagerPrefill: EagerPrefillManager?
    private var generateTask: Task<Void, Never>?
    private var prefillDebounceTask: Task<Void, Never>?
    private var generationID: UInt64 = 0
    private var memoryWarningObserver: (any NSObjectProtocol)?
    private let genContext = GenerationContext()

    private func handleMemoryWarning() {
        Log.info("[Memory] Received memory warning")
        prefillDebounceTask?.cancel()
        prefillDebounceTask = nil
        if isGenerating {
            cancelGeneration()
            messages.append(ChatMessage(
                role: .system,
                content: "⚠️ Generation stopped due to low memory."
            ))
        }
        // Drop both KV caches we own: the eager-prefill one and the cross-turn
        // one. Each is tens of MB at long contexts and both are pure caches —
        // the next turn just re-prefills.
        Task { await eagerPrefill?.reset() }
        genContext.reset()
        // TODO: also evict cached `MLModel` functions, which dwarf the KV
        // caches. Not done here because `CoreMLModel.getFunction` is a
        // synchronous `fatalError`-on-miss lookup: evicting while the detached
        // generate task is between `ensureLoaded` and `decode` crashes the app.
        // Doing this safely needs `getFunction` to fail recoverably (or an
        // eviction barrier that waits for in-flight predictions) first.
    }

    /// Largest materialized size to keep resident on device.
    ///
    /// Every retained size is a separate set of `MLModel`s; loading every
    /// exported size OOMs on iPhone. A chat turn
    /// plus `maxNewTokens` fits comfortably inside 2048 tokens, and a longer
    /// conversation drops its oldest turns to keep `maxNewTokens` free.
    private static let deviceMaxContextSize = 2048

    /// Whether to skip prefill functions entirely and prefill via per-token
    /// decode. Halves the resident `MLModel` count, which `CoreMLModel.load`
    /// documents as the only way the model fits on iPhone 12 Pro / 6 GB
    /// devices. Roomier devices keep the (much faster) real prefill kernel.
    private static var useDecodeOnly: Bool {
        let gigabytes = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        return gigabytes < 7.0
    }

    // MARK: - Model Loading

    func loadModel() async {
        appState = .loadingModel

        do {
            guard let resourceURL = Bundle.main.resourceURL else {
                throw GemmaTokenizerError.missingResources
            }
            let tok = try await GemmaTokenizer(from: resourceURL)
            tokenizer = tok

            guard let modelURL = Bundle.main.url(forResource: "gemma4-e2b", withExtension: "mlpackage") else {
                throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: "gemma4-e2b.mlpackage"])
            }

            #if targetEnvironment(simulator)
            let units: MLComputeUnits = .cpuOnly
            #else
            // Materialized (concrete-shape) models are ANE-compatible — that is
            // the whole point of the materialization pass — so let CoreML use it.
            let units: MLComputeUnits = .all
            #endif

            let decodeOnly = Self.useDecodeOnly
            Log.info("[Model] Loading with maxContextSize=\(Self.deviceMaxContextSize), decodeOnly=\(decodeOnly)")
            let coreml = try await CoreMLModel.load(
                from: modelURL,
                computeUnits: units,
                maxContextSize: Self.deviceMaxContextSize,
                decodeOnly: decodeOnly
            )
            model = coreml

            // First-run warm-up: if the ANE / E5RT cache has never been
            // populated for this model + compute units, compile all function
            // pairs up front with a progress UI rather than letting the user
            // hit multi-minute stalls partway through a chat.
            if !coreml.isWarmed {
                appState = .warmingUp(completed: 0, total: 1)
                await coreml.warmSynchronously { [weak self] done, total in
                    Task { @MainActor in
                        self?.appState = .warmingUp(completed: done, total: total)
                    }
                }
            }

            let eng = InferenceEngine(model: coreml, temperature: temperature, topP: topP)
            engine = eng

            eagerPrefill = EagerPrefillManager(
                engine: eng,
                tokenizer: tok,
                model: coreml,
                promptBudget: eng.promptBudget(reservingForReply: maxNewTokens)
            )

            // Listen for memory warnings once (view model lives for app lifetime)
            if memoryWarningObserver == nil {
                memoryWarningObserver = NotificationCenter.default.addObserver(
                    forName: UIApplication.didReceiveMemoryWarningNotification,
                    object: nil,
                    queue: .main
                ) { [weak self] _ in
                    guard let self else { return }
                    Task { @MainActor in
                        self.handleMemoryWarning()
                    }
                }
            }

            appState = .ready
        } catch {
            appState = .error(error.localizedDescription)
        }
    }

    // MARK: - Chat

    func sendMessage() {
        let text = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !isGenerating else { return }

        // Handle commands
        if text.hasPrefix("/") {
            handleCommand(text)
            return
        }

        inputText = ""
        messages.append(ChatMessage(role: .user, content: text))
        startGeneration(userText: text)
    }

    func cancelGeneration() {
        generationID &+= 1
        generateTask?.cancel()
        generateTask = nil
        isGenerating = false
        if !streamingText.isEmpty {
            messages.append(ChatMessage(role: .assistant, content: streamingText))
            streamingText = ""
        }
        genContext.reset()
        Task { await eagerPrefill?.reset() }
    }

    func resetConversation() {
        generationID &+= 1
        generateTask?.cancel()
        generateTask = nil
        prefillDebounceTask?.cancel()
        prefillDebounceTask = nil
        messages.removeAll()
        streamingText = ""
        contextTokenCount = 0
        generatedTokenCount = 0
        prefillStatus = .idle
        isGenerating = false
        genContext.reset()
        Task { await eagerPrefill?.reset() }
    }

    // MARK: - Private: Generation

    private func startGeneration(userText: String) {
        guard let engine, let eagerPrefill, let tokenizer else { return }

        generationID &+= 1
        let myID = generationID
        isGenerating = true
        streamingText = ""
        generatedTokenCount = 0

        // Cancel any pending eager-prefill debounce to prevent a stale
        // textChanged from running concurrently with generation.
        prefillDebounceTask?.cancel()
        prefillDebounceTask = nil

        generateTask = Task { [weak self] in
            guard let self else { return }

            var genIDs: [Int32] = []
            var textStream = TextStream(tokenizer: tokenizer)
            var failure: Error?
            do {
                // Get prefill state (finishes any pending eager prefill)
                let history = messages.filter { $0.role != .system }
                let (promptIDs, kvState, prefillOffset) = try await eagerPrefill.finishPrefill(
                    finalText: userText,
                    history: Array(history.dropLast()),  // history without the just-added user msg
                    systemPrompt: systemPrompt
                )
                guard !Task.isCancelled, self.generationID == myID else { return }

                contextTokenCount = promptIDs.count

                // Run generation
                let stream = engine.generate(
                    promptIDs: promptIDs,
                    maxNewTokens: maxNewTokens,
                    existingKVState: prefillOffset > 0 ? kvState : nil,
                    prefillOffset: prefillOffset,
                    context: genContext
                )

                for try await tokenID in stream {
                    guard !Task.isCancelled, self.generationID == myID else { break }

                    if GemmaConfig.stopTokenIDs.contains(tokenID) { break }
                    genIDs.append(tokenID)
                    streamingText += textStream.push(tokenID)
                    generatedTokenCount = genIDs.count
                }
            } catch is CancellationError {
                return
            } catch {
                failure = error
            }
            guard !Task.isCancelled, self.generationID == myID else { return }

            // However generation ended, show what the stream still held.
            streamingText += textStream.finish()

            if let failure {
                messages.append(ChatMessage(
                    role: .system,
                    content: "Error: \(failure.localizedDescription)"
                ))
            } else {
                // Finalize
                let reply = tokenizer.decode(genIDs.map { Int($0) })
                messages.append(ChatMessage(role: .assistant, content: reply))
                streamingText = ""

                // Seed eager prefill with post-generation KV state for next turn
                await eagerPrefill.seedFromGeneration(genContext)
            }

            if self.generationID == myID {
                isGenerating = false
            }
        }
    }

    // MARK: - Private: Eager Prefill

    private func inputTextDidChange() {
        // Debounce: wait 150ms after last keystroke before tokenizing + prefilling
        prefillDebounceTask?.cancel()
        guard !isGenerating, appState == .ready else { return }

        prefillDebounceTask = Task { [weak self] in
            guard let self else { return }
            try? await Task.sleep(for: .milliseconds(150))
            if Task.isCancelled { return }

            guard let eagerPrefill else { return }
            let text = inputText
            let history = messages.filter { $0.role != .system }

            await eagerPrefill.textChanged(
                currentText: text,
                history: history,
                systemPrompt: systemPrompt
            )

            let status = await eagerPrefill.status
            guard !Task.isCancelled, !isGenerating else { return }
            prefillStatus = status
        }
    }

    // MARK: - Private: Commands

    private func handleCommand(_ text: String) {
        let cmd = text.lowercased()
        switch cmd {
        case "/reset":
            resetConversation()
            messages.append(ChatMessage(role: .system, content: "History cleared."))
        case "/quit", "/exit":
            // No-op in iOS (user closes app)
            break
        case "/help":
            messages.append(ChatMessage(role: .system, content: """
                Commands:
                  /reset — clear conversation history
                  /help  — show this message
                """))
        default:
            messages.append(ChatMessage(
                role: .system,
                content: "Unknown command: \(text). Try /help"
            ))
        }
        inputText = ""
    }
}
