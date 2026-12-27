#if canImport(CoreML) && canImport(CoreVideo)
import CoreML
import CoreVideo
import Foundation
import IOSurface

public enum AetherANEError: Error, Sendable {
    case modelNotLoaded(String)
    case ioSurfaceCreationFailed
    case pixelBufferCreationFailed(CVReturn)
    case missingOutputFeature(String)
    case invalidTensorShape
}

/// Zero-copy `IOSurface` tensor container shared between Apple Neural Engine (Core ML)
/// and Metal GPU without copying bytes across Unified Memory.
public final class SharedIOSurfaceTensor: @unchecked Sendable {
    public let surface: IOSurfaceRef
    public let pixelBuffer: CVPixelBuffer
    public let byteLength: Int

    public init(elementCount: Int, bytesPerElement: Int = 2) throws {
        let rawBytes = max(16_384, elementCount * bytesPerElement)
        let alignedBytes = (rawBytes + 16_383) & ~16_383
        self.byteLength = alignedBytes

        let props: [CFString: Any] = [
            kIOSurfaceWidth: alignedBytes / bytesPerElement,
            kIOSurfaceHeight: 1,
            kIOSurfaceBytesPerElement: bytesPerElement,
            kIOSurfaceBytesPerRow: alignedBytes,
            kIOSurfaceAllocSize: alignedBytes,
            kIOSurfacePixelFormat: kCVPixelFormatType_OneComponent16Half,
        ]
        guard let surf = IOSurfaceCreate(props as CFDictionary) else {
            throw AetherANEError.ioSurfaceCreationFailed
        }
        self.surface = surf

        var unmanagedPB: Unmanaged<CVPixelBuffer>?
        let status = CVPixelBufferCreateWithIOSurface(
            kCFAllocatorDefault,
            surf,
            nil,
            &unmanagedPB
        )
        guard status == kCVReturnSuccess, let pb = unmanagedPB?.takeRetainedValue() else {
            throw AetherANEError.pixelBufferCreationFailed(status)
        }
        self.pixelBuffer = pb
    }
}

/// Apple Neural Engine (ANE) execution backend powered by Core ML + iOS 18 `MLState`.
///
/// Designed for Apple Silicon workloads where ANE delivers 3x–5x higher TOPS/W than GPU:
/// 1. VLM Vision Encoder (ViT / SigLIP) with fixed image resolution
/// 2. Chunked Prompt Prefill (e.g., 128-token chunks) writing directly into stateful `MLState` KV-Cache
/// 3. Optional thermal-survival stateful Decode when GPU is throttled or Low Power Mode is active
@available(iOS 18.0, macOS 15.0, *)
public final class AetherANEBackend: @unchecked Sendable {
    private var visionModel: MLModel?
    private var prefillModel: MLModel?
    private var decodeModel: MLModel?
    private var kvState: MLState?

    public var hasVisionModel: Bool { visionModel != nil }
    public var hasPrefillModel: Bool { prefillModel != nil }
    public var hasDecodeModel: Bool { decodeModel != nil }

    public init() {}

    /// Loads compiled `.mlmodelc` or `.mlpackage` bundles pinned to `.cpuAndNeuralEngine`
    /// so ANE executes compute-heavy layers while GPU remains cool and idle for interactive decode.
    public func loadModels(
        visionURL: URL? = nil,
        prefillURL: URL? = nil,
        decodeURL: URL? = nil
    ) async throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        config.allowLowPrecisionAccumulationOnGPU = true

        if let visionURL {
            self.visionModel = try await MLModel.load(contentsOf: visionURL, configuration: config)
        }
        if let prefillURL {
            let model = try await MLModel.load(contentsOf: prefillURL, configuration: config)
            self.prefillModel = model
            self.kvState = model.makeState()
        }
        if let decodeURL {
            let model = try await MLModel.load(contentsOf: decodeURL, configuration: config)
            self.decodeModel = model
            if self.kvState == nil {
                self.kvState = model.makeState()
            }
        }
    }

    public func resetState() {
        if let prefillModel {
            self.kvState = prefillModel.makeState()
        } else if let decodeModel {
            self.kvState = decodeModel.makeState()
        }
    }

    /// Runs the VLM Vision Encoder on ANE, consuming a `CVPixelBuffer` (camera/photo) and returning
    /// visual token embeddings (`MLMultiArray`) ready to be injected into the LLM prefill stream.
    public func encodeVision(pixelBuffer: CVPixelBuffer) async throws -> MLMultiArray {
        guard let visionModel else {
            throw AetherANEError.modelNotLoaded("vision")
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: pixelBuffer),
        ])
        let output = try await visionModel.prediction(from: provider)
        guard let embeddings = output.featureValue(for: "visual_embeddings")?.multiArrayValue else {
            throw AetherANEError.missingOutputFeature("visual_embeddings")
        }
        return embeddings
    }

    /// Runs a fixed-chunk prompt prefill step on ANE with iOS 18 stateful `MLState` KV-Cache.
    /// Fixed chunk lengths (e.g., 128 tokens) eliminate ANE recompilation stalls.
    public func runChunkedPrefill(
        tokenIds: [Int32],
        causalMask: MLMultiArray,
        chunkSize: Int
    ) async throws -> MLMultiArray {
        guard let prefillModel, let state = kvState else {
            throw AetherANEError.modelNotLoaded("prefill")
        }

        let inputIds = try MLMultiArray(shape: [1, NSNumber(value: chunkSize)], dataType: .int32)
        let ptr = inputIds.dataPointer.bindMemory(to: Int32.self, capacity: chunkSize)
        for i in 0..<chunkSize {
            ptr[i] = i < tokenIds.count ? tokenIds[i] : 0
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: inputIds),
            "causal_mask": MLFeatureValue(multiArray: causalMask),
        ])
        let output = try await prefillModel.prediction(from: provider, using: state)
        guard let logits = output.featureValue(for: "logits")?.multiArrayValue else {
            throw AetherANEError.missingOutputFeature("logits")
        }
        return logits
    }

    /// Runs a low-power autoregressive decode step (`M = 1`) on ANE using shared `MLState`.
    /// Activated automatically by `HeterogeneousScheduler` under `.serious` / `.critical` thermals
    /// or iOS Low Power Mode.
    public func runStatefulDecode(
        tokenId: Int32,
        causalMask: MLMultiArray
    ) async throws -> MLMultiArray {
        guard let decodeModel, let state = kvState else {
            throw AetherANEError.modelNotLoaded("decode")
        }

        let inputIds = try MLMultiArray(shape: [1, 1], dataType: .int32)
        inputIds.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = tokenId

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: inputIds),
            "causal_mask": MLFeatureValue(multiArray: causalMask),
        ])
        let output = try await decodeModel.prediction(from: provider, using: state)
        guard let logits = output.featureValue(for: "logits")?.multiArrayValue else {
            throw AetherANEError.missingOutputFeature("logits")
        }
        return logits
    }

    /// Reads the FP16 K/V buffers stored inside iOS 18 `MLState` so `AetherMetalExecutor`
    /// can import ANE Chunked Prefill KV states into its Paged GPU KV Pool for peak-speed Decode.
    public func exportKVStateToMetal(
        kStateName: String = "k_cache",
        vStateName: String = "v_cache",
        handler: (_ kPtr: UnsafePointer<UInt16>, _ vPtr: UnsafePointer<UInt16>) -> Void
    ) throws {
        guard let state = kvState else {
            throw AetherANEError.modelNotLoaded("kvState")
        }
        state.withMultiArray(for: kStateName) { kArray in
            state.withMultiArray(for: vStateName) { vArray in
                let kPtr = kArray.dataPointer.assumingMemoryBound(to: UInt16.self)
                let vPtr = vArray.dataPointer.assumingMemoryBound(to: UInt16.self)
                handler(kPtr, vPtr)
            }
        }
    }
}
#endif
