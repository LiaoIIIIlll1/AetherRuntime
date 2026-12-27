import AetherAccelerate
import AetherANE
import AetherCore
import AetherMetal
import Foundation

#if canImport(CoreVideo)
import CoreVideo
#endif

public enum AetherRuntimeError: Error, Sendable {
    case engineCreationFailed
    case modelLoadFailed(Int32)
    case tokenizerLoadFailed
    case jetsamAbortImminent
    case executionFailed(Int32)
}

public struct AetherSessionConfig: Sendable {
    public var weightsURL: URL
    public var tokenizerURL: URL?
    public var aneVisionModelURL: URL?
    public var anePrefillModelURL: URL?
    public var aneDecodeModelURL: URL?
    public var maxKVPages: UInt32
    public var preferMetalGPU: Bool

    public init(
        weightsURL: URL,
        tokenizerURL: URL? = nil,
        aneVisionModelURL: URL? = nil,
        anePrefillModelURL: URL? = nil,
        aneDecodeModelURL: URL? = nil,
        maxKVPages: UInt32 = 256,
        preferMetalGPU: Bool = true
    ) {
        self.weightsURL = weightsURL
        self.tokenizerURL = tokenizerURL
        self.aneVisionModelURL = aneVisionModelURL
        self.anePrefillModelURL = anePrefillModelURL
        self.aneDecodeModelURL = aneDecodeModelURL
        self.maxKVPages = maxKVPages
        self.preferMetalGPU = preferMetalGPU
    }
}

public struct GeneratedToken: Sendable {
    public let id: UInt32
    public let text: String
    public let backend: String
    public let routingReason: String
    public let pacingDelayMs: UInt32
    public let kvMemoryBytes: UInt64
    public let kvQ8Pages: UInt32
    public let availableMemoryBytes: UInt64
    public let thermalState: UInt32
    public let tokensPerSecond: Double
    public let speculativeAccepted: Bool
}

public struct GenerationOptions: Sendable {
    public var maxNewTokens: Int
    public var eosTokenId: UInt32?
    public var temperature: Float
    public var topP: Float
    public var topK: UInt32
    public var repetitionPenalty: Float
    public var seed: UInt64
    public var jsonMode: Bool
    public var speculativeDraftTokens: UInt32

    public init(
        maxNewTokens: Int = 256,
        eosTokenId: UInt32? = nil,
        temperature: Float = 0.7,
        topP: Float = 0.9,
        topK: UInt32 = 40,
        repetitionPenalty: Float = 1.05,
        seed: UInt64 = 42,
        jsonMode: Bool = false,
        speculativeDraftTokens: UInt32 = 0
    ) {
        self.maxNewTokens = maxNewTokens
        self.eosTokenId = eosTokenId
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.repetitionPenalty = repetitionPenalty
        self.seed = seed
        self.jsonMode = jsonMode
        self.speculativeDraftTokens = speculativeDraftTokens
    }
}

/// ARC-managed Sendable wrapper around C ABI opaque handles so `actor` isolation
/// remains 100% compliant with Swift 6 strict concurrency (no nonisolated `OpaquePointer` access in `deinit`).
private final class ManagedCHandle: @unchecked Sendable {
    let ptr: OpaquePointer
    private let destroyer: @Sendable (OpaquePointer) -> Void

    init(_ ptr: OpaquePointer, destroyer: @escaping @Sendable (OpaquePointer) -> Void) {
        self.ptr = ptr
        self.destroyer = destroyer
    }

    deinit {
        destroyer(ptr)
    }
}

/// High-level Swift Concurrency actor orchestrating AetherRuntime's full heterogeneous iPhone stack:
/// - `AetherCore` (C++20): 16 KB mmap weights, BPE Tokenizer, JSON Grammar FSM, Speculative Drafting,
///   Paged KV-Cache governance, and HeterogeneousScheduler
/// - `AetherANE` (Core ML + iOS 18 MLState): VLM Vision Encoder + Chunked Prefill → KV Handoff
/// - `AetherMetal`: Single-CommandBuffer GPU Decode Executor (`AetherMetalExecutor`)
/// - `AetherAccelerate`: Background-safe CPU/AMX fallback & vectorized sampling
@available(iOS 18.0, macOS 15.0, *)
public actor AetherSession {
    private let engineBox: ManagedCHandle
    private let tokenizerBox: ManagedCHandle?
    private let grammarBox: ManagedCHandle
    private let telemetry = SystemTelemetryMonitor()
    private let config: AetherSessionConfig

    private var handle: OpaquePointer { engineBox.ptr }
    private var tokenizerHandle: OpaquePointer? { tokenizerBox?.ptr }
    private var grammarHandle: OpaquePointer { grammarBox.ptr }

    #if canImport(Metal)
    private var metalExecutor: AetherMetalExecutor?
    #endif

    #if canImport(CoreML) && canImport(CoreVideo)
    private var aneBackend: AetherANEBackend?
    #endif

    public init(config: AetherSessionConfig) async throws {
        self.config = config

        var hasANEVision = false
        var hasANEPrefill = false
        var hasANEDecode = false
        #if canImport(CoreML) && canImport(CoreVideo)
        if config.aneVisionModelURL != nil || config.anePrefillModelURL != nil || config.aneDecodeModelURL != nil {
            let ane = AetherANEBackend()
            try await ane.loadModels(
                visionURL: config.aneVisionModelURL,
                prefillURL: config.anePrefillModelURL,
                decodeURL: config.aneDecodeModelURL
            )
            hasANEVision = ane.hasVisionModel
            hasANEPrefill = ane.hasPrefillModel
            hasANEDecode = ane.hasDecodeModel
            self.aneBackend = ane
        }
        #endif

        var hasMetal = false
        #if canImport(Metal)
        let metalBackend = config.preferMetalGPU ? (try? AetherMetalBackend()) : nil
        hasMetal = (metalBackend != nil)
        #endif

        var caps = AetherDeviceCapsC(
            has_ane_vision: hasANEVision,
            has_ane_prefill: hasANEPrefill,
            has_ane_decode: hasANEDecode,
            has_metal_gpu: hasMetal,
            preferred_ane_chunk_size: 128,
            total_ram_bytes: ProcessInfo.processInfo.physicalMemory
        )
        guard let rawHandle = aether_engine_create(&caps) else {
            throw AetherRuntimeError.engineCreationFailed
        }
        let engBox = ManagedCHandle(rawHandle) { aether_engine_destroy($0) }

        let loadStatus = config.weightsURL.path.withCString { cPath in
            aether_engine_load_model(rawHandle, cPath, config.maxKVPages)
        }
        guard loadStatus == 0 else {
            throw AetherRuntimeError.modelLoadFailed(loadStatus)
        }
        self.engineBox = engBox

        if let tokURL = config.tokenizerURL {
            guard let tokH = tokURL.path.withCString({ aether_tokenizer_load_json($0) }) else {
                throw AetherRuntimeError.tokenizerLoadFailed
            }
            self.tokenizerBox = ManagedCHandle(tokH) { aether_tokenizer_destroy($0) }
        } else {
            self.tokenizerBox = nil
        }

        guard let gramH = aether_grammar_json_create() else {
            throw AetherRuntimeError.engineCreationFailed
        }
        self.grammarBox = ManagedCHandle(gramH) { aether_grammar_json_destroy($0) }

        // Wire single-CommandBuffer Metal GPU Executor directly to the 16 KB mmap weight buffer.
        #if canImport(Metal)
        if let metalBackend {
            var modelCfg = AetherModelConfigC()
            aether_engine_get_config(rawHandle, &modelCfg)
            // Metal Decode kernels accelerate Q4_0 (4) and LUT4 (5) models directly.
            if modelCfg.weight_dtype == 4 || modelCfg.weight_dtype == 5 {
                self.metalExecutor = try? AetherMetalExecutor(
                    backend: metalBackend,
                    engineHandle: rawHandle,
                    maxPages: min(config.maxKVPages, 256)
                )
            }
        }
        #endif
    }

    public func reset() {
        _ = aether_engine_reset(handle)
        aether_grammar_json_reset(grammarHandle)
        #if canImport(Metal)
        metalExecutor?.reset()
        #endif
        #if canImport(CoreML) && canImport(CoreVideo)
        aneBackend?.resetState()
        #endif
    }

    /// Encodes UTF-8 text into token IDs using the loaded HuggingFace BPE tokenizer.
    public func encode(text: String, addBOS: Bool = true) -> [UInt32] {
        guard let tokenizerHandle else { return [] }
        let needed = text.withCString { cStr in
            aether_tokenizer_encode(tokenizerHandle, cStr, addBOS, nil, 0)
        }
        guard needed > 0 else { return [] }
        var ids = [UInt32](repeating: 0, count: needed)
        _ = text.withCString { cStr in
            ids.withUnsafeMutableBufferPointer { buf in
                aether_tokenizer_encode(tokenizerHandle, cStr, addBOS, buf.baseAddress, buf.count)
            }
        }
        return ids
    }

    /// Decodes a single token ID into UTF-8 text.
    public func decode(tokenId: UInt32) -> String {
        guard let tokenizerHandle else { return "" }
        var buf = [CChar](repeating: 0, count: 256)
        _ = buf.withUnsafeMutableBufferPointer { ptr in
            aether_tokenizer_decode_token(tokenizerHandle, tokenId, ptr.baseAddress, ptr.count)
        }
        return String(cString: buf)
    }

    /// Text-in, streaming text-out generation supporting JSON Grammar Mode and Speculative Drafting.
    public func generate(
        prompt: String,
        options: GenerationOptions = .init()
    ) -> AsyncThrowingStream<GeneratedToken, Error> {
        let tokens = encode(text: prompt, addBOS: true)
        var resolvedOptions = options
        if resolvedOptions.eosTokenId == nil, let tok = tokenizerHandle {
            resolvedOptions.eosTokenId = aether_tokenizer_eos_id(tok)
        }
        return generate(promptTokens: tokens, options: resolvedOptions)
    }

    /// Token-level streaming generation with heterogeneous ANE / Metal / CPU routing,
    /// thermal pacing, Jetsam KV governance, JSON grammar masking, and Prompt Lookup Speculation.
    public func generate(
        promptTokens: [UInt32],
        options: GenerationOptions = .init()
    ) -> AsyncThrowingStream<GeneratedToken, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await self.runGenerationLoop(
                        promptTokens: promptTokens,
                        options: options,
                        continuation: continuation
                    )
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    private func runGenerationLoop(
        promptTokens: [UInt32],
        options: GenerationOptions,
        continuation: AsyncThrowingStream<GeneratedToken, Error>.Continuation
    ) async throws {
        guard !promptTokens.isEmpty else { return }

        if options.jsonMode {
            aether_grammar_json_reset(grammarHandle)
        }

        let vocabSize = Int(aether_engine_vocab_size(handle))
        var logits = [Float](repeating: 0, count: vocabSize)
        var history = promptTokens
        var rngState = options.seed
        var samplingC = AetherSamplingC(
            temperature: options.temperature,
            top_p: options.topP,
            top_k: options.topK,
            repetition_penalty: options.repetitionPenalty,
            seed: options.seed
        )

        var lastPlan = AetherExecutionPlanC()
        var lastSnap = telemetry.capture()

        // 1. Prefill Phase
        for token in promptTokens {
            try Task.checkCancellation()
            lastSnap = telemetry.capture()
            try await stepSingleToken(
                tokenId: token,
                phase: 1, // Prefill
                batchHint: UInt32(promptTokens.count),
                snapshot: lastSnap,
                logits: &logits,
                planOut: &lastPlan
            )
        }

        // 2. Autoregressive Decode Phase (with optional JSON Grammar + Prompt Lookup Speculation)
        let decodeStart = Date()
        var emittedCount = 0

        while emittedCount < options.maxNewTokens {
            try Task.checkCancellation()

            // Optional JSON Grammar Masking directly on FP32 logits before sampling
            if options.jsonMode, let tokH = tokenizerHandle {
                _ = logits.withUnsafeMutableBufferPointer { buf in
                    aether_grammar_json_mask_logits(grammarHandle, tokH, buf.baseAddress, UInt32(vocabSize))
                }
            }

            // Optional Zero-RAM Prompt Lookup Speculative Drafting (when not in strict JSON mode)
            var speculativeDraft: [UInt32] = []
            if options.speculativeDraftTokens > 0 && !options.jsonMode {
                var draftBuf = [UInt32](repeating: 0, count: Int(options.speculativeDraftTokens))
                let proposed = history.withUnsafeBufferPointer { hBuf in
                    draftBuf.withUnsafeMutableBufferPointer { dBuf in
                        aether_speculative_propose_lookup(
                            hBuf.baseAddress,
                            hBuf.count,
                            options.speculativeDraftTokens,
                            dBuf.baseAddress
                        )
                    }
                }
                if proposed > 0 {
                    speculativeDraft = Array(draftBuf.prefix(proposed))
                }
            }

            let nextToken: UInt32 = logits.withUnsafeBufferPointer { logitBuf in
                history.withUnsafeBufferPointer { histBuf in
                    aether_engine_sample(
                        handle,
                        logitBuf.baseAddress,
                        vocabSize,
                        histBuf.baseAddress,
                        histBuf.count,
                        &samplingC,
                        &rngState
                    )
                }
            }

            let acceptedDraft = (!speculativeDraft.isEmpty && speculativeDraft[0] == nextToken)
            if options.jsonMode, let tokH = tokenizerHandle {
                _ = aether_grammar_json_accept_token(grammarHandle, tokH, nextToken)
            }

            emittedCount += 1
            let elapsed = max(0.001, Date().timeIntervalSince(decodeStart))
            var kvStats = AetherKVStatsC()
            aether_engine_kv_stats(handle, &kvStats)

            continuation.yield(GeneratedToken(
                id: nextToken,
                text: decode(tokenId: nextToken),
                backend: Self.backendName(lastPlan.backend),
                routingReason: Self.extractReason(lastPlan),
                pacingDelayMs: lastPlan.pacing_delay_ms,
                kvMemoryBytes: kvStats.memory_bytes,
                kvQ8Pages: kvStats.q8_pages,
                availableMemoryBytes: lastSnap.availableMemoryBytes,
                thermalState: lastSnap.thermalState,
                tokensPerSecond: Double(emittedCount) / elapsed,
                speculativeAccepted: acceptedDraft
            ))

            if let eos = options.eosTokenId, nextToken == eos {
                break
            }
            if options.jsonMode && aether_grammar_json_is_complete(grammarHandle) {
                break
            }

            history.append(nextToken)

            lastSnap = telemetry.capture()
            try await stepSingleToken(
                tokenId: nextToken,
                phase: 2, // Decode
                batchHint: 1,
                snapshot: lastSnap,
                logits: &logits,
                planOut: &lastPlan
            )
        }
    }

    private func stepSingleToken(
        tokenId: UInt32,
        phase: UInt32,
        batchHint: UInt32,
        snapshot: TelemetrySnapshot,
        logits: inout [Float],
        planOut: inout AetherExecutionPlanC
    ) async throws {
        var telC = snapshot.toC()
        aether_engine_plan(handle, phase, batchHint, &telC, &planOut)

        if planOut.kv_action == 3 {
            throw AetherRuntimeError.jetsamAbortImminent
        }

        // Dispatch on Metal GPU when scheduler selects MetalGPU (1) and GPU executor is active
        #if canImport(Metal)
        if planOut.backend == 1, let gpu = metalExecutor {
            logits = try gpu.forwardToken(tokenId: tokenId)
            if planOut.pacing_delay_ms > 0 {
                try await Task.sleep(nanoseconds: UInt64(planOut.pacing_delay_ms) * 1_000_000)
            }
            return
        }
        #endif

        // Governed C++20 CPU / Accelerate reference path (also used safely when iOS is backgrounded)
        let vocabSize = logits.count
        let status = logits.withUnsafeMutableBufferPointer { buf in
            aether_engine_forward_token(
                handle,
                tokenId,
                phase,
                batchHint,
                &telC,
                buf.baseAddress,
                vocabSize,
                &planOut
            )
        }
        if status == 2 { throw AetherRuntimeError.jetsamAbortImminent }
        if status != 0 { throw AetherRuntimeError.executionFailed(status) }

        if planOut.pacing_delay_ms > 0 {
            try await Task.sleep(nanoseconds: UInt64(planOut.pacing_delay_ms) * 1_000_000)
        }
    }

    private static func backendName(_ raw: UInt32) -> String {
        switch raw {
        case 0: return "ANE"
        case 1: return "MetalGPU"
        default: return "AccelerateCPU"
        }
    }

    private static func extractReason(_ plan: AetherExecutionPlanC) -> String {
        withUnsafeBytes(of: plan.reason) { raw in
            let bytes = raw.prefix { $0 != 0 }
            return String(decoding: bytes, as: UTF8.self)
        }
    }
}
