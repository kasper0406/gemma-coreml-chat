/// Chunked prefill + single-token decode inference engine.
///
/// Returns an `AsyncThrowingStream<Int32, Error>` of generated token IDs.
///
/// Chunk size is never assumed: it comes from ``CoreMLModel/chunkSize``, which
/// the model reads off its own prefill signature (and pins to 1 for
/// decode-only artifacts, which prefill by looping decode).

import CoreML
import Foundation
import Synchronization

/// Errors raised during inference.
public enum InferenceError: Error, LocalizedError {
    case emptyPrompt
    /// The prompt is longer than ``InferenceEngine/maxPromptTokens``.
    case promptTooLong(tokens: Int, limit: Int)

    public var errorDescription: String? {
        switch self {
        case .emptyPrompt:
            "Cannot run inference on an empty prompt"
        case .promptTooLong(let tokens, let limit):
            "The prompt is \(tokens) tokens, more than the \(limit) that fit in the context — shorten the message or raise the context size"
        }
    }
}

/// Captures post-generation KV state for reuse across turns.
///
/// Pass the same instance to successive ``InferenceEngine/generate`` calls to
/// skip re-prefilling tokens that are already in the KV cache. The captured
/// ``KVCacheState`` is the live cache — the same object the generation decoded
/// into — so `cachedTokens` and it must be dropped together; that is what
/// ``reset()`` is for.
public final class GenerationContext: Sendable {
    private struct State: Sendable {
        var cachedTokens: [Int32] = []
        var kvState: KVCacheState?
        var epoch: UInt64 = 0
    }

    private let state = Mutex(State())

    /// Token sequence currently represented in the KV cache (prompt + generated).
    public var cachedTokens: [Int32] {
        state.withLock { $0.cachedTokens }
    }

    /// KV cache state after the last generation.
    public var kvState: KVCacheState? {
        state.withLock { $0.kvState }
    }

    public init() {}

    /// Atomically read `cachedTokens` and `kvState` together so a concurrent
    /// generation or reset cannot expose a mismatched pair.
    public func snapshot() -> (cachedTokens: [Int32], kvState: KVCacheState?) {
        state.withLock { ($0.cachedTokens, $0.kvState) }
    }

    /// Discard cached state (e.g., on conversation reset). The next generation
    /// allocates a fresh cache.
    public func reset() {
        state.withLock {
            $0.epoch &+= 1
            $0.cachedTokens = []
            $0.kvState = nil
        }
    }

    /// Claim the context for a new generation, clearing any prior state before
    /// its cache is mutated in place and returning an epoch token.
    func beginGeneration() -> UInt64 {
        state.withLock {
            $0.epoch &+= 1
            $0.cachedTokens = []
            $0.kvState = nil
            return $0.epoch
        }
    }

    /// Store post-generation state if no reset or newer generation has
    /// superseded `epoch`.
    func commit(cachedTokens: [Int32], kvState: KVCacheState, epoch: UInt64) {
        state.withLock {
            guard $0.epoch == epoch else { return }
            $0.cachedTokens = cachedTokens
            $0.kvState = kvState
        }
    }
}

public struct InferenceEngine: Sendable {
    public let model: CoreMLModel
    public let temperature: Float
    public let topP: Float

    /// Cache rows reserved beyond the prompt when the decode loop sizes its
    /// cache up front.
    ///
    /// Reserving the full `maxNewTokens` (1024 in the CLI) pushes a
    /// 1100-token conversation from the 2048-row pair into the 4096-row one
    /// before a single token is generated: an extra multi-GB function load, and
    /// every decode step then attends over a cache twice as long as the
    /// conversation. A couple of hundred rows of slack covers a typical reply
    /// without crossing a boundary; a longer generation grows mid-loop instead,
    /// which costs one state migration (``CoreMLModel/grownToFit(_:needed:)``)
    /// and is the right trade for the reply that actually needs the room.
    private static let decodeCacheHeadroom = 256

    public init(model: CoreMLModel, temperature: Float = 1.0, topP: Float = 0.9) {
        self.model = model
        self.temperature = temperature
        self.topP = topP
    }

    /// Run full generation: chunked prefill of prompt, then decode loop.
    ///
    /// - Parameters:
    ///   - promptIDs: Token IDs for the full prompt (from chat template)
    ///   - maxNewTokens: Maximum tokens to generate
    ///   - existingKVState: Optional pre-populated KV state (from eager prefill or prior turn)
    ///   - prefillOffset: If using existingKVState, how many tokens were already prefilled
    ///   - context: Optional context for capturing post-generation KV state (enables cross-turn reuse)
    ///   - respectStopTokens: When false, generation runs to `maxNewTokens` even if a stop token
    ///     is sampled (benchmarks need a fixed number of decode steps)
    /// - Returns: AsyncStream yielding generated token IDs (including EOS)
    public func generate(
        promptIDs: [Int32],
        maxNewTokens: Int = 256,
        existingKVState: KVCacheState? = nil,
        prefillOffset: Int = 0,
        context: GenerationContext? = nil,
        respectStopTokens: Bool = true
    ) -> AsyncThrowingStream<Int32, Error> {
        let epoch = context?.beginGeneration()
        return AsyncThrowingStream { continuation in
            let task = Task { [self] in
                do {
                    try Task.checkCancellation()
                    let genStart = CFAbsoluteTimeGetCurrent()
                    // Never cut the prompt here: a suffix loses the chat
                    // template's framing. Callers fit the conversation with
                    // `GemmaTokenizer.encodeChatPrompt(history:systemPrompt:budget:)`.
                    let ids = promptIDs
                    guard !ids.isEmpty else {
                        throw InferenceError.emptyPrompt
                    }
                    guard ids.count <= maxPromptTokens else {
                        throw InferenceError.promptTooLong(tokens: ids.count, limit: maxPromptTokens)
                    }
                    let nReal = ids.count
                    let chunkSize = model.chunkSize
                    let nChunks = (nReal + chunkSize - 1) / chunkSize
                    Log.info("[Perf] Prompt: \(nReal) tokens, \(nChunks) chunks of \(chunkSize), prefillOffset=\(prefillOffset)")

                    // --- Chunked Prefill ---
                    let prefillStart = CFAbsoluteTimeGetCurrent()
                    var currentKV: KVCacheState
                    var currentLogits: MLMultiArray

                    if let existing = existingKVState, prefillOffset > 0 {
                        let (prefillLogits, prefillKV) = try await self.continuePrefill(
                            ids: ids,
                            fromOffset: prefillOffset,
                            kvState: existing
                        )
                        currentKV = prefillKV

                        if let prefillLogits {
                            currentLogits = prefillLogits
                        } else {
                            try Task.checkCancellation()
                            // All chunks were already prefilled. Run a single
                            // decode step with the last token to get logits.
                            currentLogits = try model.decode(
                                token: ids[nReal - 1],
                                position: Int32(nReal - 1),
                                kvState: currentKV
                            )
                        }
                    } else {
                        (currentLogits, currentKV) = try await self.fullPrefill(ids: ids)
                    }
                    try Task.checkCancellation()
                    let prefillTime = CFAbsoluteTimeGetCurrent() - prefillStart
                    Log.info("[Perf] Prefill done: \(String(format: "%.2f", prefillTime))s")

                    // --- Decode Loop ---
                    let maxSteps = max(0, min(maxNewTokens, model.effectiveMaxSeqLen - nReal))

                    // Size the cache once for the prompt plus a modest amount
                    // of generation (see `decodeCacheHeadroom`) instead of
                    // per step: every grow migrates the whole cache into a
                    // fresh MLState, so the steady state wants to be a no-op.
                    let targetCacheSize = min(
                        nReal + min(maxSteps, Self.decodeCacheHeadroom),
                        model.effectiveMaxSeqLen
                    )
                    currentKV = try await model.grownToFit(currentKV, needed: targetCacheSize)
                    try Task.checkCancellation()

                    var totalSampleTime = 0.0
                    var totalDecodeTime = 0.0
                    var decodeSteps = 0
                    var generatedIDs: [Int32] = []
                    var committedContext = false

                    for step in 0..<maxSteps {
                        if Task.isCancelled { break }
                        let sampleStart = CFAbsoluteTimeGetCurrent()
                        let nextID = Sampling.sampleNextToken(
                            logits: currentLogits,
                            temperature: temperature,
                            topP: topP
                        )
                        let sampleTime = CFAbsoluteTimeGetCurrent() - sampleStart
                        totalSampleTime += sampleTime

                        if respectStopTokens && GemmaConfig.stopTokenIDs.contains(nextID) {
                            // Commit before yielding the stop token: consumers
                            // immediately `break` out of the stream on stop
                            // tokens (firing `onTermination`) and read `context`.
                            if !Task.isCancelled, let epoch {
                                context?.commit(
                                    cachedTokens: Array(ids.prefix(nReal)) + generatedIDs,
                                    kvState: currentKV,
                                    epoch: epoch
                                )
                            }
                            committedContext = true
                            continuation.yield(nextID)
                            break
                        }

                        continuation.yield(nextID)
                        if Task.isCancelled { break }

                        let position = Int32(nReal + step)
                        currentKV = try await model.grownToFit(
                            currentKV, needed: Int(position) + 1
                        )
                        if Task.isCancelled { break }

                        // Safety: the cache size is clamped to what the model
                        // actually loaded, so a long conversation can reach
                        // past it rather than growing again.
                        if Int(position) >= currentKV.size {
                            Log.info("[Safety] Position \(position) >= cache size \(currentKV.size) — stopping generation")
                            break
                        }

                        let decStart = CFAbsoluteTimeGetCurrent()
                        // autoreleasepool: force prompt release of CoreML prediction
                        // temporaries (MLFeatureProvider, internal IOSurface-backed
                        // buffers) that are otherwise held until the task yields.
                        currentLogits = try autoreleasepool {
                            try model.decode(
                                token: nextID,
                                position: position,
                                kvState: currentKV
                            )
                        }
                        let decTime = CFAbsoluteTimeGetCurrent() - decStart
                        totalDecodeTime += decTime
                        decodeSteps += 1
                        generatedIDs.append(nextID)

                        if step < 3 {
                            Log.info("[Perf] Step \(step): sample=\(String(format: "%.3f", sampleTime))s, decode=\(String(format: "%.3f", decTime))s")
                        } else if (step + 1) % 10 == 0 {
                            let avgSample = totalSampleTime / Double(step + 1)
                            let avgDecode = totalDecodeTime / Double(decodeSteps)
                            Log.info("[Perf] Step \(step): avg sample=\(String(format: "%.3f", avgSample))s, avg decode=\(String(format: "%.3f", avgDecode))s")
                        }
                    }

                    let totalTime = CFAbsoluteTimeGetCurrent() - genStart
                    let tokPerSec = decodeSteps > 0 ? Double(decodeSteps) / totalDecodeTime : 0
                    Log.info("[Perf] Done: \(decodeSteps) tokens in \(String(format: "%.1f", totalTime))s (prefill=\(String(format: "%.1f", prefillTime))s, decode=\(String(format: "%.1f", totalDecodeTime))s, sample=\(String(format: "%.2f", totalSampleTime))s) \(String(format: "%.2f", tokPerSec)) tok/s")

                    // Save state for cross-turn KV reuse unless cancelled
                    if !committedContext, !Task.isCancelled, let epoch {
                        context?.commit(
                            cachedTokens: Array(ids.prefix(nReal)) + generatedIDs,
                            kvState: currentKV,
                            epoch: epoch
                        )
                    }
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch {
                    // `beginGeneration()` already cleared `context` for our
                    // epoch, so a failed run never leaves a half-written cache
                    // exposed — and never clobbers a newer generation's context.
                    Log.info("Inference error: \(error)")
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in
                task.cancel()
            }
        }
    }

    /// Run full prefill from scratch into a fresh KV cache.
    public func fullPrefill(ids: [Int32]) async throws -> (logits: MLMultiArray, kvState: KVCacheState) {
        let chunkSize = model.chunkSize
        let paddedLen = ((ids.count + chunkSize - 1) / chunkSize) * chunkSize

        // One bucketing policy for everyone — see `KVCacheSizePolicy`.
        let size = model.cacheSizePolicy.size(forNeeded: paddedLen)
        try await model.ensureLoaded(forGlobalCacheSize: size)

        // A full prefill starts from position 0, so it needs a *fresh* cache:
        // any surviving sliding K/V would be read back as valid once
        // the sliding ring is repopulated.
        let emptyKV = try model.makeEmptyKVState(size: size)
        let (logits, kv) = try await continuePrefill(ids: ids, fromOffset: 0, kvState: emptyKV)
        guard let logits else {
            throw InferenceError.emptyPrompt
        }
        return (logits, kv)
    }

    /// Continue prefill from a given offset with an existing KV cache.
    ///
    /// Returns the logits of the last *real* prompt token (nil when `fromOffset`
    /// already covers the whole prompt) and the cache to keep decoding with —
    /// a different object from `kvState` when the prompt forced a grow.
    public func continuePrefill(
        ids: [Int32],
        fromOffset: Int,
        kvState: KVCacheState
    ) async throws -> (logits: MLMultiArray?, kvState: KVCacheState) {
        guard !ids.isEmpty else {
            throw InferenceError.emptyPrompt
        }
        let chunkSize = model.chunkSize
        let nReal = ids.count
        let nChunks = (nReal + chunkSize - 1) / chunkSize
        let startChunk = max(0, fromOffset) / chunkSize

        // Reusing a cache when chunk 0 must be re-run anyway (`0 < fromOffset < chunkSize`)
        // saves no work, and reusing a cache whose sliding ring already evicted
        // history before `resumePos` would silently drop sliding attention context.
        // Fall back to a fresh full prefill in either case.
        if fromOffset != 0 {
            let resumePos = startChunk < nChunks ? startChunk * chunkSize : nReal - 1
            let resumeStep = startChunk < nChunks ? chunkSize : 1
            if fromOffset < 0 || startChunk == 0 || !kvState.canResume(at: resumePos, stepTokens: resumeStep) {
                Log.info("[KV] Cannot reuse cache at offset \(fromOffset) (resumePos=\(resumePos)) — falling back to full prefill")
                return try await fullPrefill(ids: ids)
            }
        }

        let paddedLen = nChunks * chunkSize
        let padded = ids + [Int32](repeating: GemmaConfig.padTokenID,
                                   count: paddedLen - nReal)

        let currentKV = try await model.grownToFit(kvState, needed: paddedLen)
        // The cache only guarantees its decode function is loaded; prefill for
        // the same size may still be cold when nothing had to grow.
        try await model.ensureLoaded(forGlobalCacheSize: currentKV.size)

        var lastLogits: MLMultiArray? = nil
        let chunksToProcess = nChunks - startChunk

        for chunkIdx in startChunk..<nChunks {
            try Task.checkCancellation()
            let chunkStart = CFAbsoluteTimeGetCurrent()
            let start = chunkIdx * chunkSize
            let chunkTokens = Array(padded[start..<(start + chunkSize)])
            // Only the last real token's row is ever wanted, and only the final
            // chunk is padded, so every earlier chunk wants its last row.
            let realInChunk = min(nReal - start, chunkSize)

            lastLogits = try model.prefill(
                tokens: chunkTokens,
                startPosition: Int32(start),
                logitsRow: realInChunk - 1,
                kvState: currentKV
            )

            let chunkTime = CFAbsoluteTimeGetCurrent() - chunkStart
            let chunkNum = chunkIdx - startChunk + 1
            Log.info("[Perf] Prefill chunk \(chunkNum)/\(chunksToProcess) (pos=\(start)): \(String(format: "%.2f", chunkTime))s")
        }

        return (lastLogits, currentKV)
    }

    /// Run prefill for a single full chunk. Used by eager prefill.
    ///
    /// Returns the logits of the chunk's last token. The caller is responsible
    /// for sizing `kvState` to fit `startPosition + chunkTokens.count`;
    /// ``CoreMLModel/prefill(tokens:startPosition:logitsRow:kvState:)`` rejects
    /// a chunk that would run past the end.
    public func prefillSingleChunk(
        chunkTokens: [Int32],
        startPosition: Int,
        kvState: KVCacheState
    ) async throws -> MLMultiArray {
        precondition(chunkTokens.count == model.chunkSize)
        try await model.ensureLoaded(forGlobalCacheSize: kvState.size)
        return try model.prefill(
            tokens: chunkTokens,
            startPosition: Int32(startPosition),
            logitsRow: chunkTokens.count - 1,
            kvState: kvState
        )
    }

    /// Most prompt tokens the model takes: the padded prompt has to fit its
    /// largest loaded cache, with a position left to decode the reply's
    /// first token into.
    public var maxPromptTokens: Int {
        min(model.effectiveMaxSeqLen / model.chunkSize * model.chunkSize, model.effectiveMaxSeqLen - 1)
    }

    /// Prompt tokens a conversation may fill before its oldest turns are
    /// dropped (``GemmaTokenizer/encodeChatPrompt(history:systemPrompt:budget:)``):
    /// ``maxPromptTokens`` less room for a `reply`-token answer, but never
    /// less than half of it — a reply budget as long as the context would
    /// otherwise leave no history at all.
    public func promptBudget(reservingForReply reply: Int) -> Int {
        maxPromptTokens - min(reply, maxPromptTokens / 2)
    }
}
