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
    case jetsamAbortImminent
    case executionFailed(Int32)
}

public struct AetherSessionConfig: Sendable {
    public var weightsURL: URL
    public var aneVisionModelURL: URL?
    public var anePrefillModelURL: URL?
    public var aneDecodeModelURL: URL?
    public var maxKVPages: UInt32

    public init(
        weightsURL: URL,
        aneVisionModelURL: URL? = nil,
        anePrefillModelURL: URL? = nil,
        aneDecodeModelURL: URL? = nil,
        maxKVPages: UInt32 = 256
    ) {
        self.weightsURL = weightsURL
        self.aneVisionModelURL = aneVisionModelURL
        self.anePrefillModelURL = anePrefillModelURL
        self.aneDecodeModelURL = aneDecodeModelURL
        self.maxKVPages = maxKVPages
    }
}

public struct GeneratedToken: Sendable {
    public let id: UInt32
    public let backend: String
    public let routingReason: String
    public let pacingDelayMs: UInt32
    public let kvMemoryBytes: UInt64
    public let kvQ8Pages: UInt32
}

public struct GenerationOptions: Sendable {
    public var maxNewTokens: Int
    public var eosTokenId: UInt32?
    public var temperature: Float
    public var topP: Float
    public var topK: UInt32
    public var repetitionPenalty: Float
    public var seed: UInt64

    public init(
        maxNewTokens: Int = 256,
        eosTokenId: UInt32? = nil,
        temperature: Float = 0.7,
        topP: Float = 0.9,
        topK: UInt32 = 40,
        repetitionPenalty: Float = 1.05,
        seed: UInt64 = 42
    ) {
        self.maxNewTokens = maxNewTokens
        self.eosTokenId = eosTokenId
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.repetitionPenalty = repetitionPenalty
        self.seed = seed
    }
}

/// High-level Swift Concurrency actor orchestrating AetherRuntime's heterogeneous iPhone stack:
/// - `AetherCore` (C++20): 16 KB mmap weights, Paged KV-Cache governance, HeterogeneousScheduler
/// - `AetherANE` (Core ML + MLState): VLM vision encoding & chunked prefill
/// - `AetherMetal`: Zero-copy `MTLBuffer` weights + custom SIMD-group Q4_0/LUT4 & Paged Attention
/// - `AetherAccelerate`: Background-safe CPU/AMX fallback & vectorized sampling
@available(iOS 18.0, macOS 15.0, *)
public actor AetherSession {
    private let handle: OpaquePointer
    private let telemetry = SystemTelemetryMonitor()
    private let config: AetherSessionConfig

    #if canImport(Metal)
    private var metalBackend: AetherMetalBackend?
    private var zeroCopyWeightBuffer: AnyObject?
    #endif

    #if canImport(CoreML) && canImport(CoreVideo)
    private var aneBackend: AetherANEBackend?
    #endif

    public init(config: AetherSessionConfig) async throws {
        self.config = config

        var hasMetal = false
        #if canImport(Metal)
        if let metal = try? AetherMetalBackend() {
            self.metalBackend = metal
            hasMetal = true
        }
        #endif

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
        self.handle = rawHandle

        let loadStatus = config.weightsURL.path.withCString { cPath in
            aether_engine_load_model(rawHandle, cPath, config.maxKVPages)
        }
        guard loadStatus == 0 else {
            aether_engine_destroy(rawHandle)
            throw AetherRuntimeError.modelLoadFailed(loadStatus)
        }

        // Bind the 16 KB page-aligned mmap region directly to Metal with zero memory copy.
        #if canImport(Metal)
        if let metal = self.metalBackend,
           let basePtr = aether_engine_mapped_base(rawHandle) {
            let byteLen = Int(aether_engine_mapped_size(rawHandle))
            self.zeroCopyWeightBuffer = try? metal.wrapZeroCopyMmapWeights(
                baseAddress: basePtr,
                byteLength: byteLen
            )
        }
        #endif
    }

    deinit {
        aether_engine_destroy(handle)
    }

    public func reset() {
        _ = aether_engine_reset(handle)
        #if canImport(CoreML) && canImport(CoreVideo)
        aneBackend?.resetState()
        #endif
    }

    /// Streams autoregressive tokens with live heterogeneous routing, thermal pacing,
    /// and automatic Jetsam KV-Cache compression / Attention-Sink eviction.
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

        // 1. Prefill Phase (prompt ingestion governed by HeterogeneousScheduler)
        for token in promptTokens {
            try Task.checkCancellation()
            var telC = telemetry.capture().toC()
            let status = logits.withUnsafeMutableBufferPointer { buf in
                aether_engine_forward_token(
                    handle,
                    token,
                    1, // WorkloadPhase.Prefill
                    UInt32(promptTokens.count),
                    &telC,
                    buf.baseAddress,
                    vocabSize,
                    &lastPlan
                )
            }
            if status == 2 { throw AetherRuntimeError.jetsamAbortImminent }
            if status != 0 { throw AetherRuntimeError.executionFailed(status) }

            if lastPlan.pacing_delay_ms > 0 {
                try await Task.sleep(nanoseconds: UInt64(lastPlan.pacing_delay_ms) * 1_000_000)
            }
        }

        // 2. Autoregressive Decode Phase
        for _ in 0..<options.maxNewTokens {
            try Task.checkCancellation()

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

            var kvStats = AetherKVStatsC()
            aether_engine_kv_stats(handle, &kvStats)

            let emitted = GeneratedToken(
                id: nextToken,
                backend: Self.backendName(lastPlan.backend),
                routingReason: Self.extractReason(lastPlan),
                pacingDelayMs: lastPlan.pacing_delay_ms,
                kvMemoryBytes: kvStats.memory_bytes,
                kvQ8Pages: kvStats.q8_pages
            )
            continuation.yield(emitted)

            if let eos = options.eosTokenId, nextToken == eos {
                break
            }
            history.append(nextToken)

            var telC = telemetry.capture().toC()
            let status = logits.withUnsafeMutableBufferPointer { buf in
                aether_engine_forward_token(
                    handle,
                    nextToken,
                    2, // WorkloadPhase.Decode
                    1,
                    &telC,
                    buf.baseAddress,
                    vocabSize,
                    &lastPlan
                )
            }
            if status == 2 { throw AetherRuntimeError.jetsamAbortImminent }
            if status != 0 { throw AetherRuntimeError.executionFailed(status) }

            if lastPlan.pacing_delay_ms > 0 {
                try await Task.sleep(nanoseconds: UInt64(lastPlan.pacing_delay_ms) * 1_000_000)
            }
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
