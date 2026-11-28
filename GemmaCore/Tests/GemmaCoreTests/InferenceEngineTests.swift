/// Regression tests for `InferenceEngine` cancellation, `GenerationContext`
/// synchronization, and sliding-ring bounds during partial-prefix KV reuse.

import CoreML
import Foundation
import XCTest

@testable import GemmaCore

final class InferenceEngineTests: XCTestCase {
    private static func loadModel(decodeOnly: Bool = false) async throws -> CoreMLModel {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "TinyModel", withExtension: "mlpackage"))
        let model = try await CoreMLModel.load(
            from: url, computeUnits: .cpuOnly, decodeOnly: decodeOnly, backgroundPreload: false
        )
        for size in model.materializedSizes {
            try await model.ensureLoaded(forGlobalCacheSize: size)
        }
        return model
    }

    private static func floats(_ logits: MLMultiArray) -> [Float] {
        logits.withUnsafeBufferPointer(ofType: Float16.self) { $0.map(Float.init) }
    }

    // MARK: - Cancellation & GenerationContext

    /// Breaking out of `generate`'s stream must cancel the producer task
    /// promptly via `onTermination` and must not commit partial state into
    /// `GenerationContext`.
    func testCancellationPropagatesAndDoesNotCommitPartialContext() async throws {
        let model = try await Self.loadModel()
        let engine = InferenceEngine(model: model, temperature: 0)
        let context = GenerationContext()

        // Seed context with a completed turn so we also verify cancellation
        // does not leave stale pre-run state attached to a mutated cache.
        let turn1: [Int32] = [2, 3, 4, 5]
        for try await _ in engine.generate(
            promptIDs: turn1, maxNewTokens: 2, context: context, respectStopTokens: false
        ) {}
        let seededKV = try XCTUnwrap(context.kvState)
        XCTAssertEqual(context.cachedTokens.count, 6)

        // Start a long generation reusing `seededKV` and break after 2 tokens.
        let turn2: [Int32] = [2, 3, 4, 5, 6, 7, 2, 3]
        var received: [Int32] = []
        for try await token in engine.generate(
            promptIDs: turn2,
            maxNewTokens: 200,
            existingKVState: seededKV,
            prefillOffset: 4,
            context: context,
            respectStopTokens: false
        ) {
            received.append(token)
            if received.count == 2 { break }
        }
        XCTAssertEqual(received.count, 2)

        // Give the cancelled task a moment to finish unwinding.
        try await Task.sleep(for: .milliseconds(100))

        // Context must stay clean — neither the stale turn-1 state nor a
        // partial turn-2 state may be committed.
        let (cached, kv) = context.snapshot()
        XCTAssertTrue(cached.isEmpty)
        XCTAssertNil(kv)

        // The ring's highest written position proves the producer stopped
        // shortly after token 2 rather than running all 200 decode steps.
        let maxPos = seededKV.ring.max() ?? -1
        XCTAssertLessThan(Int(maxPos), turn2.count + 20, "cancelled inference kept decoding in the background")
    }

    /// Cancelling an outer `Task` consuming `generate` stops generation without
    /// throwing a spurious error or polluting `GenerationContext`.
    func testCancellingConsumerTaskStopsGenerationCleanly() async throws {
        let model = try await Self.loadModel()
        let engine = InferenceEngine(model: model, temperature: 0)
        let context = GenerationContext()
        let prompt: [Int32] = [2, 3, 4, 5]

        let consumer = Task {
            var count = 0
            for try await _ in engine.generate(
                promptIDs: prompt, maxNewTokens: 200, context: context, respectStopTokens: false
            ) {
                count += 1
                if count == 3 {
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            }
            return count
        }

        let count = try await consumer.value
        XCTAssertGreaterThanOrEqual(count, 3)
        XCTAssertLessThan(count, 50)
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertNil(context.kvState)
        XCTAssertTrue(context.cachedTokens.isEmpty)
    }

    /// `GenerationContext` commits atomically with epoch guards: a `reset()`
    /// or newer generation invalidates stale commits, and concurrent readers
    /// never see a torn `(cachedTokens, kvState)` pair.
    func testGenerationContextEpochAndThreadSafety() async throws {
        let model = try await Self.loadModel()
        let kv1 = try model.makeEmptyKVState()
        let kv2 = try model.makeEmptyKVState()
        let context = GenerationContext()

        let epoch1 = context.beginGeneration()
        context.reset()
        // Stale commit after reset is ignored.
        context.commit(cachedTokens: [1, 2, 3], kvState: kv1, epoch: epoch1)
        XCTAssertNil(context.kvState)
        XCTAssertTrue(context.cachedTokens.isEmpty)

        // Newer generation supersedes an older epoch.
        let epoch2 = context.beginGeneration()
        let epoch3 = context.beginGeneration()
        context.commit(cachedTokens: [4, 5], kvState: kv1, epoch: epoch2)
        XCTAssertNil(context.kvState)
        context.commit(cachedTokens: [6, 7, 8], kvState: kv2, epoch: epoch3)
        let (tokens, kv) = context.snapshot()
        XCTAssertEqual(tokens, [6, 7, 8])
        XCTAssertTrue(kv === kv2)

        // Concurrent writers and readers must always observe a consistent pair.
        DispatchQueue.concurrentPerform(iterations: 200) { i in
            switch i % 3 {
            case 0:
                let e = context.beginGeneration()
                context.commit(cachedTokens: [Int32(i)], kvState: kv1, epoch: e)
            case 1:
                context.reset()
            default:
                let (c, s) = context.snapshot()
                XCTAssertEqual(c.isEmpty, s == nil)
            }
        }
    }

    /// When generation terminates on a stop token and the consumer immediately
    /// `break`s out of the stream (firing `onTermination`), `GenerationContext`
    /// must already contain the committed KV state without sleeping or racing.
    func testStopTokenCommitsContextBeforeConsumerBreaks() async throws {
        let model = try await Self.loadModel()
        // High temperature over TinyModel's 8-token vocab makes EOS (`1`)
        // nearly uniform (~1/8 per step), so generation hits it within a few steps.
        let engine = InferenceEngine(model: model, temperature: 10.0, topP: 1.0)
        let prompt: [Int32] = [2, 3, 4, 5]
        let context = GenerationContext()

        var nonStop: [Int32] = []
        var sawStop = false
        for try await token in engine.generate(promptIDs: prompt, maxNewTokens: 200, context: context) {
            if GemmaConfig.stopTokenIDs.contains(token) {
                sawStop = true
                break  // Mirrors ChatViewModel / GemmaChatCLI, firing onTermination immediately.
            }
            nonStop.append(token)
        }
        XCTAssertTrue(sawStop, "expected TinyModel to emit EOS within 200 steps")
        // Immediately after breaking — with no sleep — context must already be committed.
        let (cached, kv) = context.snapshot()
        XCTAssertNotNil(kv)
        XCTAssertEqual(cached, prompt + nonStop)
    }

    /// Empty prompts throw `InferenceError.emptyPrompt` even when an existing
    /// KV cache and positive `prefillOffset` are passed, and negative
    /// `maxNewTokens` does not trap.
    func testEmptyPromptAndNegativeMaxNewTokens() async throws {
        let model = try await Self.loadModel()
        let engine = InferenceEngine(model: model, temperature: 0)
        let existing = try model.makeEmptyKVState()

        do {
            for try await _ in engine.generate(
                promptIDs: [], maxNewTokens: 4, existingKVState: existing, prefillOffset: 4
            ) {}
            XCTFail("expected InferenceError.emptyPrompt")
        } catch InferenceError.emptyPrompt {
            // expected
        }

        let context = GenerationContext()
        var out: [Int32] = []
        for try await id in engine.generate(
            promptIDs: [2, 3, 4, 5], maxNewTokens: -5, context: context, respectStopTokens: false
        ) {
            out.append(id)
        }
        XCTAssertTrue(out.isEmpty)
        XCTAssertEqual(context.cachedTokens, [2, 3, 4, 5])
        XCTAssertNotNil(context.kvState)
    }

    // MARK: - Sliding-ring bounds on partial-prefix KV reuse

    /// Unit-test `KVCacheState.canResume(at:stepTokens:window:)` with Gemma 4's
    /// ring geometry (window 512, ring 640, chunk 128).
    func testCanResumeBoundsWithGemmaRingGeometry() async throws {
        let model = try await Self.loadModel()
        let dummyCaches = try model.makeEmptyKVState().caches
        let kv = KVCacheState(size: 2048, caches: dummyCaches, ringLength: 640)

        // Empty ring cannot resume at any positive position.
        XCTAssertTrue(kv.canResume(at: 0, stepTokens: 128, window: 512))
        XCTAssertFalse(kv.canResume(at: 128, stepTokens: 128, window: 512))

        // Populate positions 0..<641 (position 640 evicts slot 0).
        kv.markRing(start: 0, count: 641)
        // Resuming at 512 needs 1..<512 (window=512): position 0 is outside the window.
        XCTAssertTrue(kv.canResume(at: 512, stepTokens: 128, window: 512))
        // Resuming at 128 needs 0..<128: position 0 was evicted!
        XCTAssertFalse(kv.canResume(at: 128, stepTokens: 128, window: 512))

        // Populate position 641 (evicts slot 1, which position 512 still needs).
        kv.markRing(start: 641, count: 1)
        XCTAssertFalse(kv.canResume(at: 512, stepTokens: 128, window: 512))

        // Populate up to 767 (normal turn ending inside chunk 5): resuming at
        // chunk 5 (pos 640) needs 129..<640, all still intact.
        kv.markRing(start: 642, count: 767 - 642)
        XCTAssertTrue(kv.canResume(at: 640, stepTokens: 128, window: 512))
        // Position beyond cache size is rejected.
        XCTAssertFalse(kv.canResume(at: 2049, stepTokens: 1, window: 512))
    }

    /// Partial-prefix reuse whose sliding-ring history has been evicted must
    /// fall back to a fresh full prefill and match `fullPrefill` bit-for-bit,
    /// in both chunked and decode-only modes.
    func testContinuePrefillFallsBackWhenSlidingHistoryEvicted() async throws {
        for decodeOnly in [false, true] {
            let model = try await Self.loadModel(decodeOnly: decodeOnly)
            let engine = InferenceEngine(model: model, temperature: 0)

            // Populate 12 positions (TinyModel ringLength = 6, so positions 0..<6 are evicted).
            let longPrompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5]
            let (_, staleKV) = try await engine.fullPrefill(ids: longPrompt)

            // Diverge at position 4: positions 0..<4 match, but ring slots for
            // prior sliding history were overwritten by positions 6..<12.
            let newPrompt: [Int32] = [1, 2, 3, 4, 7, 7, 6, 6]
            let (expectedLogits, _) = try await engine.fullPrefill(ids: newPrompt)
            let (gotLogits, gotKV) = try await engine.continuePrefill(
                ids: newPrompt, fromOffset: 4, kvState: staleKV
            )

            XCTAssertFalse(gotKV === staleKV, "decodeOnly=\(decodeOnly): evicted history must trigger fresh cache")
            let unwrapped = try XCTUnwrap(gotLogits)
            XCTAssertEqual(
                Self.floats(unwrapped), Self.floats(expectedLogits),
                "decodeOnly=\(decodeOnly): fallback logits must match fullPrefill"
            )

            // Also check exact-length reuse (`startChunk >= nChunks`) when the
            // ring has wrapped past `nReal - 1`.
            let shortPrompt: [Int32] = [1, 2, 3, 4]
            let (shortExpected, _) = try await engine.fullPrefill(ids: shortPrompt)
            let (shortGot, shortKV) = try await engine.continuePrefill(
                ids: shortPrompt, fromOffset: 4, kvState: staleKV
            )
            XCTAssertFalse(shortKV === staleKV, "decodeOnly=\(decodeOnly): exact-length evicted reuse must recompute")
            XCTAssertEqual(
                Self.floats(try XCTUnwrap(shortGot)), Self.floats(shortExpected),
                "decodeOnly=\(decodeOnly): exact-length fallback must match fullPrefill"
            )
        }
    }

    /// Valid prefix reuse whose sliding history is still intact reuses the
    /// existing `KVCacheState` in place and matches `fullPrefill` bit-for-bit;
    /// a sub-chunk offset (`0 < fromOffset < chunkSize`) falls back cleanly.
    func testContinuePrefillReusesIntactHistoryAndRejectsSubChunkOffset() async throws {
        let model = try await Self.loadModel(decodeOnly: false)
        XCTAssertEqual(model.chunkSize, 4)
        let engine = InferenceEngine(model: model, temperature: 0)

        let prefix: [Int32] = [1, 2, 3, 4, 5, 6, 7, 2]
        let (_, existingKV) = try await engine.fullPrefill(ids: prefix)

        let extended = prefix + [3, 4, 5, 6]
        let (expectedLogits, _) = try await engine.fullPrefill(ids: extended)
        let (reusedLogits, reusedKV) = try await engine.continuePrefill(
            ids: extended, fromOffset: prefix.count, kvState: existingKV
        )
        XCTAssertTrue(reusedKV === existingKV, "intact sliding history should reuse the cache in place")
        XCTAssertEqual(Self.floats(try XCTUnwrap(reusedLogits)), Self.floats(expectedLogits))

        // Offset smaller than one chunk cannot reuse chunk 0 and must allocate fresh state.
        let (subExpected, _) = try await engine.fullPrefill(ids: [1, 2, 7, 7])
        let (subGot, subKV) = try await engine.continuePrefill(
            ids: [1, 2, 7, 7], fromOffset: 2, kvState: existingKV
        )
        XCTAssertFalse(subKV === existingKV)
        XCTAssertEqual(Self.floats(try XCTUnwrap(subGot)), Self.floats(subExpected))
    }
}
