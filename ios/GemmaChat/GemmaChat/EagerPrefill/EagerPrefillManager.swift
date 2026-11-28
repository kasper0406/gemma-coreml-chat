/// Eager prefill manager: prefills prompt chunks in the background as the user types.
///
/// When the tokenized input crosses a chunk boundary, the newly-complete chunk
/// is prefilled immediately, so by the time the user taps Send, most or all
/// prefill work is already done. The chunk width is whatever the loaded model
/// declares (``CoreMLModel/chunkSize``), never a constant of our own.
///
/// Thread safety: this is a Swift actor, so all state mutation is serialized.

import CoreML
import Foundation
import GemmaCore

/// Observable state for the UI to display prefill progress.
enum PrefillStatus: Sendable, Equatable {
    case idle
    case prefilling(completed: Int, total: Int)
    case ready(chunks: Int)
    case error(String)
}

actor EagerPrefillManager {
    private let engine: InferenceEngine
    private let tokenizer: GemmaTokenizer
    private let model: CoreMLModel
    /// Prompt tokens a conversation may use before its oldest turns are
    /// dropped (``GemmaTokenizer/encodeChatPrompt(history:systemPrompt:budget:)``).
    private let promptBudget: Int

    /// Tokens that have been prefilled so far.
    private var prefillTokens: [Int] = []
    /// How many complete chunks have been prefilled.
    private var completedChunks: Int = 0
    /// Current KV cache state after the last completed chunk, or nil when idle.
    private var kvState: KVCacheState?
    /// Monotonic counter incremented on every reset, seed, or handoff so
    /// suspended `prefillNewChunks` work discards stale results after `await`.
    private var epoch: UInt64 = 0
    /// Epoch of the currently running `prefillNewChunks` call, if it still
    /// belongs to the active epoch.
    private var activePrefillEpoch: UInt64?
    /// Callers of `finishPrefill` waiting for the current epoch's prefill.
    private var prefillWaiters: [CheckedContinuation<Void, Never>] = []

    /// Current status for UI display.
    private(set) var status: PrefillStatus = .idle

    init(engine: InferenceEngine, tokenizer: GemmaTokenizer, model: CoreMLModel, promptBudget: Int) {
        self.engine = engine
        self.tokenizer = tokenizer
        self.model = model
        self.promptBudget = promptBudget
    }

    private var isPrefilling: Bool {
        activePrefillEpoch == epoch
    }

    /// Tokens per prefill call, as the loaded artifact declares it. Never
    /// assume a value here: a decode-only build prefills one token at a time,
    /// a full build a whole chunk.
    private var chunkSize: Int { model.chunkSize }

    /// Most tokens we may eagerly prefill: whole chunks only, and never past
    /// what the loaded model can hold.
    ///
    /// `KVCacheSizePolicy` clamps to the largest size actually loaded, so
    /// without this cap a long prompt would size the cache to that clamped
    /// value and then chunk right past the end of it.
    private var maxEagerTokens: Int {
        (model.effectiveMaxSeqLen / chunkSize) * chunkSize
    }

    /// Called when the user's input text changes.
    /// Tokenizes the full prompt and prefills any newly-complete chunks.
    ///
    /// - Parameters:
    ///   - currentText: The user's current input text
    ///   - history: Conversation history (for chat template)
    ///   - systemPrompt: Optional system prompt
    func textChanged(
        currentText: String,
        history: [ChatMessage],
        systemPrompt: String? = nil
    ) async {
        guard !isPrefilling, !currentText.isEmpty else { return }

        // Build the full prompt with current text
        var fullHistory = history
        fullHistory.append(ChatMessage(role: .user, content: currentText))

        let newTokens = tokenizer.encodeChatPrompt(
            history: fullHistory,
            systemPrompt: systemPrompt,
            budget: promptBudget
        )

        // Check if existing prefill is still valid
        let prefillBoundary = completedChunks * chunkSize
        if prefillBoundary > 0 {
            let isValid = kvState != nil
                && newTokens.count >= prefillBoundary
                && newTokens.prefix(prefillBoundary).elementsEqual(prefillTokens.prefix(prefillBoundary))
            if !isValid {
                Log.info("[Perf] Prefix changed — resetting eager prefill")
                reset()
            }
        }

        // Only eagerly prefill tokens that cannot change on the next keystroke:
        // exclude the closing chat-template suffix (`<turn|>\n<|turn>model\n`)
        // and any trailing BPE token that could merge with further typing.
        // Without this, decode-only mode (`chunkSize == 1`) prefills the closing
        // suffix on every typing pause and wipes the entire KV cache on the next
        // character; chunked mode hits the same bug near chunk boundaries.
        let stableCount = stablePrefixCount(
            tokens: newTokens,
            currentText: currentText,
            history: history,
            systemPrompt: systemPrompt
        )
        let eagerTokens = min(stableCount, maxEagerTokens)
        if eagerTokens < stableCount {
            Log.info("[Perf] Eager prefill capped at \(eagerTokens)/\(stableCount) stable tokens (model max \(model.effectiveMaxSeqLen))")
        }
        let totalChunks = eagerTokens / chunkSize
        if totalChunks > completedChunks {
            await prefillNewChunks(tokens: newTokens, upToChunk: totalChunks)
        }
    }

    /// Complete any remaining partial chunk and return state for decode.
    ///
    /// Called when the user taps Send. Prefills the last (possibly partial) chunk
    /// and returns everything the inference engine needs to start decoding.
    ///
    /// - Parameters:
    ///   - finalText: The submitted message text
    ///   - history: Full conversation history including this message
    ///   - systemPrompt: Optional system prompt
    /// - Returns: Tuple of (promptIDs, kvState, prefillOffset) for the inference engine
    func finishPrefill(
        finalText: String,
        history: [ChatMessage],
        systemPrompt: String? = nil
    ) async throws -> (promptIDs: [Int32], kvState: KVCacheState, prefillOffset: Int) {
        // Wait for any in-flight prefill in the current epoch to complete
        if isPrefilling {
            Log.info("[Perf] finishPrefill: waiting for in-flight eager prefill...")
        }
        while isPrefilling {
            try Task.checkCancellation()
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                prefillWaiters.append(continuation)
            }
        }
        try Task.checkCancellation()

        // Tokenize the final prompt
        var fullHistory = history
        fullHistory.append(ChatMessage(role: .user, content: finalText))
        let finalTokens = tokenizer.encodeChatPrompt(
            history: fullHistory,
            systemPrompt: systemPrompt,
            budget: promptBudget
        )
        let promptIDs = finalTokens.map { Int32($0) }

        // Check if our prefill is still valid for the final tokens
        let prefillBoundary = completedChunks * chunkSize
        let isValid = prefillBoundary > 0
            && kvState != nil
            && finalTokens.count >= prefillBoundary
            && finalTokens.prefix(prefillBoundary).elementsEqual(prefillTokens.prefix(prefillBoundary))

        if isValid, completedChunks > 0, let kv = kvState {
            // Prefill is still valid — engine only needs to process remaining chunks
            Log.info("[Perf] finishPrefill: reusing \(completedChunks) eager chunks (\(prefillBoundary)/\(finalTokens.count) tokens)")
            status = .ready(chunks: completedChunks)
            let result = (promptIDs, kv, prefillBoundary)
            // Release internal state — the engine now owns the KV cache
            clearInternalState()
            return result
        } else {
            // Prefill invalidated — engine does full prefill
            Log.info("[Perf] finishPrefill: eager prefill invalid, full re-prefill (\(finalTokens.count) tokens)")
            status = .idle
            clearInternalState()
            return (
                promptIDs,
                try model.makeEmptyKVState(),
                0
            )
        }
    }

    /// Reset all prefill state (e.g., on /reset or new conversation).
    func reset() {
        clearInternalState()
        status = .idle
    }

    /// Seed the manager with KV state from a completed generation.
    ///
    /// After `generate()` finishes, call this instead of `reset()` so that the
    /// next turn's eager prefill (and `finishPrefill`) can skip tokens that are
    /// already in the KV cache.
    func seedFromGeneration(_ context: GenerationContext) {
        let cached = context.cachedTokens
        guard let kv = context.kvState, !cached.isEmpty else {
            reset()
            return
        }
        epoch &+= 1
        prefillTokens = cached.map { Int($0) }
        completedChunks = cached.count / chunkSize
        kvState = kv
        activePrefillEpoch = nil
        status = completedChunks > 0 ? .ready(chunks: completedChunks) : .idle
        resumePrefillWaiters()
        Log.info("[KV] Seeded eager prefill with \(cached.count) tokens (\(completedChunks) complete chunks)")
    }

    /// Release KV cache memory and advance the epoch without changing status.
    private func clearInternalState() {
        epoch &+= 1
        prefillTokens = []
        completedChunks = 0
        kvState = nil
        activePrefillEpoch = nil
        resumePrefillWaiters()
    }

    private func resumePrefillWaiters() {
        let waiters = prefillWaiters
        prefillWaiters.removeAll()
        for waiter in waiters {
            waiter.resume()
        }
    }

    // MARK: - Private

    /// Longest prefix of `tokens` that stays identical when another letter or
    /// space is appended to `currentText`, excluding both the closing chat
    /// template suffix and any unfinished trailing BPE token.
    private func stablePrefixCount(
        tokens: [Int],
        currentText: String,
        history: [ChatMessage],
        systemPrompt: String?
    ) -> Int {
        var count = tokens.count
        for probe in ["a", " "] {
            var probeHistory = history
            probeHistory.append(ChatMessage(role: .user, content: currentText + probe))
            let probeTokens = tokenizer.encodeChatPrompt(
                history: probeHistory,
                systemPrompt: systemPrompt,
                budget: promptBudget
            )
            let limit = min(count, probeTokens.count)
            var common = 0
            while common < limit && tokens[common] == probeTokens[common] {
                common += 1
            }
            count = common
        }
        return count
    }

    /// Prefill chunks from completedChunks to upToChunk.
    private func prefillNewChunks(tokens: [Int], upToChunk: Int) async {
        guard upToChunk > completedChunks else { return }
        let myEpoch = epoch
        activePrefillEpoch = myEpoch
        defer {
            if activePrefillEpoch == myEpoch {
                activePrefillEpoch = nil
                resumePrefillWaiters()
            }
        }

        let startChunk = completedChunks
        let totalToProcess = upToChunk - startChunk
        Log.info("[Perf] Eager prefill: \(totalToProcess) chunks (\(startChunk)..<\(upToChunk))")
        let batchStart = CFAbsoluteTimeGetCurrent()

        do {
            // Size/grow the caches to fit all chunks we're about to process,
            // via the model's own bucketing policy so the cache shape and the
            // resolved `prefill_<N>` function agree. The pair has to be loaded
            // first: a cache's state buffers are made from its own handle.
            let roundedSize = model.cacheSizePolicy.size(forNeeded: upToChunk * chunkSize)
            try await model.ensureLoaded(forGlobalCacheSize: roundedSize)
            guard epoch == myEpoch else { return }

            let workingKV: KVCacheState
            if startChunk == 0 {
                workingKV = try model.makeEmptyKVState(size: roundedSize)
            } else {
                guard let existing = kvState else { return }
                workingKV = try await model.grownToFit(existing, needed: roundedSize)
                guard epoch == myEpoch else { return }
            }
            kvState = workingKV

            for chunkIdx in startChunk..<upToChunk {
                guard epoch == myEpoch else { return }
                if Task.isCancelled { break }
                let chunkStart = CFAbsoluteTimeGetCurrent()
                let start = chunkIdx * chunkSize
                let chunkTokens = Array(tokens[start..<(start + chunkSize)])
                    .map { Int32($0) }

                status = .prefilling(completed: chunkIdx, total: upToChunk)

                _ = try await engine.prefillSingleChunk(
                    chunkTokens: chunkTokens,
                    startPosition: start,
                    kvState: workingKV
                )
                guard epoch == myEpoch else { return }

                completedChunks = chunkIdx + 1
                prefillTokens = tokens

                let chunkTime = CFAbsoluteTimeGetCurrent() - chunkStart
                let chunkNum = chunkIdx - startChunk + 1
                Log.info("[Perf] Eager chunk \(chunkNum)/\(totalToProcess) (pos=\(start)): \(String(format: "%.2f", chunkTime))s")
            }
            guard epoch == myEpoch else { return }
            let totalTime = CFAbsoluteTimeGetCurrent() - batchStart
            Log.info("[Perf] Eager prefill done: \(completedChunks - startChunk)/\(totalToProcess) chunks in \(String(format: "%.1f", totalTime))s")
            status = completedChunks > 0 ? .ready(chunks: completedChunks) : .idle
        } catch is CancellationError {
            if epoch == myEpoch {
                status = completedChunks > 0 ? .ready(chunks: completedChunks) : .idle
            }
        } catch {
            if epoch == myEpoch {
                clearInternalState()
                status = .error(error.localizedDescription)
            }
        }
    }
}
