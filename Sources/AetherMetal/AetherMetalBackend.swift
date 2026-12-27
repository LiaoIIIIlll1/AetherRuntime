#if canImport(Metal)
import Foundation
import IOSurface
import Metal
import AetherCore

public enum AetherMetalError: Error, Sendable {
    case metalUnavailable
    case commandQueueCreationFailed
    case shaderLibraryNotFound
    case pipelineCreationFailed(String)
    case unalignedZeroCopyPointer
    case bufferAllocationFailed
    case missingTensor(String)
    case commandBufferExecutionFailed(String)
}

/// Binary-aligned uniform structures matching `Sources/AetherMetal/Shaders/AetherCommon.metal`.
public struct MetalGemvParams {
    public var rows: UInt32
    public var cols: UInt32
    public var blocksPerRow: UInt32
}

public struct MetalGemmParams {
    public var m: UInt32
    public var n: UInt32
    public var k: UInt32
    public var blocksPerRow: UInt32
}

public struct MetalEmbedParams {
    public var tokenId: UInt32
    public var hiddenSize: UInt32
    public var isFP16: UInt32
}

public struct MetalResidualAddParams {
    public var count: UInt32
}

public struct MetalRMSNormParams {
    public var dim: UInt32
    public var eps: Float
    public var fuseResidual: UInt32
}

public struct MetalRoPEParams {
    public var numHeads: UInt32
    public var headDim: UInt32
    public var position: UInt32
    public var ropeTheta: Float
}

public struct MetalSwiGLUParams {
    public var count: UInt32
}

public struct MetalKVWriteParams {
    public var layerIdx: UInt32
    public var numLayers: UInt32
    public var pageSize: UInt32
    public var kvDim: UInt32
    public var tokenPos: UInt32
}

public struct MetalPagedAttnParams {
    public var numQHeads: UInt32
    public var numKVHeads: UInt32
    public var headDim: UInt32
    public var numLayers: UInt32
    public var layerIdx: UInt32
    public var pageSize: UInt32
    public var seqLen: UInt32
    public var invSqrtHeadDim: Float
}

public struct MetalFlashPrefillParams {
    public var numQHeads: UInt32
    public var numKVHeads: UInt32
    public var headDim: UInt32
    public var numLayers: UInt32
    public var layerIdx: UInt32
    public var pageSize: UInt32
    public var startPos: UInt32
    public var chunkLen: UInt32
    public var invSqrtHeadDim: Float
}

/// Apple Silicon Metal GPU backend supporting:
/// - Zero-copy binding of 16 KB page-aligned mmap `.aeth` weight buffers (`makeBuffer(bytesNoCopy:)`)
/// - Zero-copy `IOSurface` tensor sharing with Core ML / ANE
/// - Single-command-buffer fused Decode (Q4_0 / LUT4 / FP16 GEMV, RMSNorm, RoPE, Paged GQA, SwiGLU)
/// - Hardware `simdgroup_matrix` tiled Prefill GEMM & FlashAttention-2 Prefill
public final class AetherMetalBackend: @unchecked Sendable {
    public static let applePageSize: Int = 16_384

    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue

    private let gemvQ4Pipeline: MTLComputePipelineState
    private let gemvLUT4Pipeline: MTLComputePipelineState
    private let gemvF16ToF32Pipeline: MTLComputePipelineState
    private let gemvQ4ToF32Pipeline: MTLComputePipelineState
    private let gemmQ4TiledPipeline: MTLComputePipelineState
    private let rmsNormPipeline: MTLComputePipelineState
    private let ropePipeline: MTLComputePipelineState
    private let swigluPipeline: MTLComputePipelineState
    private let embedLookupPipeline: MTLComputePipelineState
    private let residualAddPipeline: MTLComputePipelineState
    private let kvWritePipeline: MTLComputePipelineState
    private let pagedAttnPipeline: MTLComputePipelineState
    private let flashPrefillPipeline: MTLComputePipelineState

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let dev = device else {
            throw AetherMetalError.metalUnavailable
        }
        guard let queue = dev.makeCommandQueue() else {
            throw AetherMetalError.commandQueueCreationFailed
        }
        self.device = dev
        self.commandQueue = queue

        let library = try Self.loadShaderLibrary(device: dev)
        self.gemvQ4Pipeline = try Self.makePipeline(device: dev, library: library, name: "gemv_q4_0_f16")
        self.gemvLUT4Pipeline = try Self.makePipeline(device: dev, library: library, name: "gemv_lut4_f16")
        self.gemvF16ToF32Pipeline = try Self.makePipeline(device: dev, library: library, name: "gemv_f16_to_f32")
        self.gemvQ4ToF32Pipeline = try Self.makePipeline(device: dev, library: library, name: "gemv_q4_0_to_f32")
        self.gemmQ4TiledPipeline = try Self.makePipeline(device: dev, library: library, name: "gemm_q4_0_f16_tiled")
        self.rmsNormPipeline = try Self.makePipeline(device: dev, library: library, name: "rmsnorm_residual_f16")
        self.ropePipeline = try Self.makePipeline(device: dev, library: library, name: "rope_neox_f16")
        self.swigluPipeline = try Self.makePipeline(device: dev, library: library, name: "swiglu_f16")
        self.embedLookupPipeline = try Self.makePipeline(device: dev, library: library, name: "embed_lookup_f16")
        self.residualAddPipeline = try Self.makePipeline(device: dev, library: library, name: "residual_add_f16")
        self.kvWritePipeline = try Self.makePipeline(device: dev, library: library, name: "kv_cache_write_fp16")
        self.pagedAttnPipeline = try Self.makePipeline(device: dev, library: library, name: "paged_attention_decode_gqa_mixed")
        self.flashPrefillPipeline = try Self.makePipeline(device: dev, library: library, name: "flash_attention_prefill_gqa_f16")
    }

    private static func loadShaderLibrary(device: MTLDevice) throws -> MTLLibrary {
        if let bundled = try? device.makeDefaultLibrary(bundle: .module) {
            return bundled
        }
        // Fallback for `swift test` CLI builds where SPM copies raw `.metal` files into Bundle.module
        let shaderNames = ["AetherCommon", "QuantizedGEMV", "FusedOps", "PagedAttention", "PrefillGEMM"]
        var combinedSource = ""
        for name in shaderNames {
            if let url = Bundle.module.url(forResource: name, withExtension: "metal")
                ?? Bundle.module.url(forResource: name, withExtension: "metal", subdirectory: "Shaders"),
               let src = try? String(contentsOf: url, encoding: .utf8)
            {
                let stripped = src.replacingOccurrences(of: "#include \"AetherCommon.metal\"", with: "")
                combinedSource += "\n// --- \(name).metal ---\n" + stripped
            }
        }
        if !combinedSource.isEmpty {
            let options = MTLCompileOptions()
            options.fastMathEnabled = true
            return try device.makeLibrary(source: combinedSource, options: options)
        }
        if let fallback = device.makeDefaultLibrary() {
            return fallback
        }
        throw AetherMetalError.shaderLibraryNotFound
    }

    private static func makePipeline(
        device: MTLDevice,
        library: MTLLibrary,
        name: String
    ) throws -> MTLComputePipelineState {
        guard let fn = library.makeFunction(name: name) else {
            throw AetherMetalError.pipelineCreationFailed("Missing Metal function: \(name)")
        }
        do {
            return try device.makeComputePipelineState(function: fn)
        } catch {
            throw AetherMetalError.pipelineCreationFailed("\(name): \(error)")
        }
    }

    /// Zero-copy binds a 16 KB page-aligned read-only mmap weight region directly into Metal
    /// Unified Memory (`storageModeShared`) without increasing app dirty Jetsam footprint.
    public func wrapZeroCopyMmapWeights(
        baseAddress: UnsafeRawPointer,
        byteLength: Int
    ) throws -> MTLBuffer {
        let addr = Int(bitPattern: baseAddress)
        if addr % Self.applePageSize == 0, byteLength % Self.applePageSize == 0,
           let zeroCopy = device.makeBuffer(
               bytesNoCopy: UnsafeMutableRawPointer(mutating: baseAddress),
               length: byteLength,
               options: [.storageModeShared, .hazardTrackingModeUntracked],
               deallocator: nil
           )
        {
            return zeroCopy
        }
        // Fallback on non-16KB host platforms (e.g., x86_64 macOS CI runners with 4KB mmap base)
        guard let copied = device.makeBuffer(
            bytes: baseAddress,
            length: byteLength,
            options: [.storageModeShared]
        ) else {
            throw AetherMetalError.bufferAllocationFailed
        }
        return copied
    }

    /// Wraps an `IOSurface`-backed shared activation buffer as a zero-copy `MTLBuffer`.
    public func wrapIOSurfaceBuffer(_ surface: IOSurfaceRef) throws -> MTLBuffer {
        IOSurfaceLock(surface, [], nil)
        let basePtr = IOSurfaceGetBaseAddress(surface)
        let allocSize = IOSurfaceGetAllocSize(surface)
        let alignedSize = (allocSize + Self.applePageSize - 1) & ~(Self.applePageSize - 1)
        IOSurfaceUnlock(surface, [], nil)

        guard let buffer = device.makeBuffer(
            bytesNoCopy: basePtr,
            length: alignedSize,
            options: [.storageModeShared],
            deallocator: nil
        ) else {
            throw AetherMetalError.bufferAllocationFailed
        }
        return buffer
    }

    public func encodeEmbedLookup(
        encoder: MTLComputeCommandEncoder,
        weights: MTLBuffer,
        weightsOffset: Int,
        outputHidden: MTLBuffer,
        tokenId: UInt32,
        hiddenSize: UInt32,
        isFP16: Bool
    ) {
        var params = MetalEmbedParams(
            tokenId: tokenId,
            hiddenSize: hiddenSize,
            isFP16: isFP16 ? 1 : 0
        )
        encoder.setComputePipelineState(embedLookupPipeline)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(outputHidden, offset: 0, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<MetalEmbedParams>.stride, index: 2)
        encoder.dispatchThreads(
            MTLSize(width: Int(hiddenSize), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, Int(hiddenSize)), height: 1, depth: 1)
        )
    }

    public func encodeResidualAdd(
        encoder: MTLComputeCommandEncoder,
        hidden: MTLBuffer,
        delta: MTLBuffer,
        count: UInt32
    ) {
        var params = MetalResidualAddParams(count: count)
        encoder.setComputePipelineState(residualAddPipeline)
        encoder.setBuffer(hidden, offset: 0, index: 0)
        encoder.setBuffer(delta, offset: 0, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<MetalResidualAddParams>.stride, index: 2)
        encoder.dispatchThreads(
            MTLSize(width: Int(count), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, Int(count)), height: 1, depth: 1)
        )
    }

    public func encodeGemvQ4(
        encoder: MTLComputeCommandEncoder,
        weights: MTLBuffer,
        weightsOffset: Int = 0,
        inputX: MTLBuffer,
        outputY: MTLBuffer,
        rows: UInt32,
        cols: UInt32
    ) {
        var params = MetalGemvParams(rows: rows, cols: cols, blocksPerRow: (cols + 31) / 32)
        encoder.setComputePipelineState(gemvQ4Pipeline)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(inputX, offset: 0, index: 1)
        encoder.setBuffer(outputY, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MetalGemvParams>.stride, index: 3)

        let simdgroupsPerTG = 4
        let rowsPerTG = simdgroupsPerTG * 2
        let numTGs = (Int(rows) + rowsPerTG - 1) / rowsPerTG
        encoder.dispatchThreadgroups(
            MTLSize(width: max(1, numTGs), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroupsPerTG * 32, height: 1, depth: 1)
        )
    }

    public func encodeGemvLUT4(
        encoder: MTLComputeCommandEncoder,
        weights: MTLBuffer,
        weightsOffset: Int = 0,
        inputX: MTLBuffer,
        outputY: MTLBuffer,
        rows: UInt32,
        cols: UInt32
    ) {
        var params = MetalGemvParams(rows: rows, cols: cols, blocksPerRow: (cols + 127) / 128)
        encoder.setComputePipelineState(gemvLUT4Pipeline)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(inputX, offset: 0, index: 1)
        encoder.setBuffer(outputY, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MetalGemvParams>.stride, index: 3)

        let simdgroupsPerTG = 4
        let numTGs = (Int(rows) + simdgroupsPerTG - 1) / simdgroupsPerTG
        encoder.dispatchThreadgroups(
            MTLSize(width: max(1, numTGs), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroupsPerTG * 32, height: 1, depth: 1)
        )
    }

    public func encodeLMHeadToF32(
        encoder: MTLComputeCommandEncoder,
        weights: MTLBuffer,
        weightsOffset: Int,
        weightDType: UInt32,
        inputX: MTLBuffer,
        outputLogitsF32: MTLBuffer,
        vocabSize: UInt32,
        hiddenSize: UInt32
    ) {
        let isQ4 = (weightDType == 4)
        var params = MetalGemvParams(
            rows: vocabSize,
            cols: hiddenSize,
            blocksPerRow: (hiddenSize + 31) / 32
        )
        encoder.setComputePipelineState(isQ4 ? gemvQ4ToF32Pipeline : gemvF16ToF32Pipeline)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(inputX, offset: 0, index: 1)
        encoder.setBuffer(outputLogitsF32, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MetalGemvParams>.stride, index: 3)

        let simdgroupsPerTG = 4
        let numTGs = (Int(vocabSize) + simdgroupsPerTG - 1) / simdgroupsPerTG
        encoder.dispatchThreadgroups(
            MTLSize(width: max(1, numTGs), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroupsPerTG * 32, height: 1, depth: 1)
        )
    }

    public func encodeGemmQ4Tiled(
        encoder: MTLComputeCommandEncoder,
        inputA: MTLBuffer,
        weightsQ4: MTLBuffer,
        weightsOffset: Int,
        outputC: MTLBuffer,
        m: UInt32,
        n: UInt32,
        k: UInt32
    ) {
        var params = MetalGemmParams(m: m, n: n, k: k, blocksPerRow: (k + 31) / 32)
        encoder.setComputePipelineState(gemmQ4TiledPipeline)
        encoder.setBuffer(inputA, offset: 0, index: 0)
        encoder.setBuffer(weightsQ4, offset: weightsOffset, index: 1)
        encoder.setBuffer(outputC, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MetalGemmParams>.stride, index: 3)

        let gridX = (Int(n) + 15) / 16
        let gridY = (Int(m) + 15) / 16
        encoder.dispatchThreadgroups(
            MTLSize(width: max(1, gridX), height: max(1, gridY), depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public func encodeRMSNorm(
        encoder: MTLComputeCommandEncoder,
        hidden: MTLBuffer,
        residual: MTLBuffer,
        weight: MTLBuffer,
        weightOffset: Int = 0,
        output: MTLBuffer,
        dim: UInt32,
        eps: Float,
        fuseResidual: Bool
    ) {
        var params = MetalRMSNormParams(dim: dim, eps: eps, fuseResidual: fuseResidual ? 1 : 0)
        encoder.setComputePipelineState(rmsNormPipeline)
        encoder.setBuffer(hidden, offset: 0, index: 0)
        encoder.setBuffer(residual, offset: 0, index: 1)
        encoder.setBuffer(weight, offset: weightOffset, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<MetalRMSNormParams>.stride, index: 4)

        let threads = min(1024, max(32, ((Int(dim) + 31) / 32) * 32))
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1)
        )
    }

    public func encodeRoPE(
        encoder: MTLComputeCommandEncoder,
        tensor: MTLBuffer,
        numHeads: UInt32,
        headDim: UInt32,
        position: UInt32,
        ropeTheta: Float
    ) {
        var params = MetalRoPEParams(
            numHeads: numHeads,
            headDim: headDim,
            position: position,
            ropeTheta: ropeTheta
        )
        encoder.setComputePipelineState(ropePipeline)
        encoder.setBuffer(tensor, offset: 0, index: 0)
        encoder.setBytes(&params, length: MemoryLayout<MetalRoPEParams>.stride, index: 1)

        let halfDim = max(1, Int(headDim / 2))
        encoder.dispatchThreads(
            MTLSize(width: halfDim, height: Int(numHeads), depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(32, halfDim), height: 1, depth: 1)
        )
    }

    public func encodeSwiGLU(
        encoder: MTLComputeCommandEncoder,
        gate: MTLBuffer,
        up: MTLBuffer,
        output: MTLBuffer,
        count: UInt32
    ) {
        var params = MetalSwiGLUParams(count: count)
        encoder.setComputePipelineState(swigluPipeline)
        encoder.setBuffer(gate, offset: 0, index: 0)
        encoder.setBuffer(up, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MetalSwiGLUParams>.stride, index: 3)

        encoder.dispatchThreads(
            MTLSize(width: Int(count), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, Int(count)), height: 1, depth: 1)
        )
    }

    public func encodeKVWrite(
        encoder: MTLComputeCommandEncoder,
        kIn: MTLBuffer,
        vIn: MTLBuffer,
        kPoolFP16: MTLBuffer,
        vPoolFP16: MTLBuffer,
        pageTable: MTLBuffer,
        params: MetalKVWriteParams
    ) {
        var mutableParams = params
        encoder.setComputePipelineState(kvWritePipeline)
        encoder.setBuffer(kIn, offset: 0, index: 0)
        encoder.setBuffer(vIn, offset: 0, index: 1)
        encoder.setBuffer(kPoolFP16, offset: 0, index: 2)
        encoder.setBuffer(vPoolFP16, offset: 0, index: 3)
        encoder.setBuffer(pageTable, offset: 0, index: 4)
        encoder.setBytes(&mutableParams, length: MemoryLayout<MetalKVWriteParams>.stride, index: 5)

        encoder.dispatchThreads(
            MTLSize(width: Int(params.kvDim), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, Int(params.kvDim)), height: 1, depth: 1)
        )
    }

    public func encodePagedAttention(
        encoder: MTLComputeCommandEncoder,
        query: MTLBuffer,
        kPoolFP16: MTLBuffer,
        vPoolFP16: MTLBuffer,
        kPoolQ8: MTLBuffer,
        vPoolQ8: MTLBuffer,
        pageTable: MTLBuffer,
        pageIsQ8: MTLBuffer,
        output: MTLBuffer,
        params: MetalPagedAttnParams
    ) {
        var mutableParams = params
        encoder.setComputePipelineState(pagedAttnPipeline)
        encoder.setBuffer(query, offset: 0, index: 0)
        encoder.setBuffer(kPoolFP16, offset: 0, index: 1)
        encoder.setBuffer(vPoolFP16, offset: 0, index: 2)
        encoder.setBuffer(kPoolQ8, offset: 0, index: 3)
        encoder.setBuffer(vPoolQ8, offset: 0, index: 4)
        encoder.setBuffer(pageTable, offset: 0, index: 5)
        encoder.setBuffer(pageIsQ8, offset: 0, index: 6)
        encoder.setBuffer(output, offset: 0, index: 7)
        encoder.setBytes(&mutableParams, length: MemoryLayout<MetalPagedAttnParams>.stride, index: 8)

        encoder.dispatchThreadgroups(
            MTLSize(width: Int(params.numQHeads), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    public func encodeFlashPrefill(
        encoder: MTLComputeCommandEncoder,
        qChunk: MTLBuffer,
        kPoolFP16: MTLBuffer,
        vPoolFP16: MTLBuffer,
        pageTable: MTLBuffer,
        outputChunk: MTLBuffer,
        params: MetalFlashPrefillParams
    ) {
        var mutableParams = params
        encoder.setComputePipelineState(flashPrefillPipeline)
        encoder.setBuffer(qChunk, offset: 0, index: 0)
        encoder.setBuffer(kPoolFP16, offset: 0, index: 1)
        encoder.setBuffer(vPoolFP16, offset: 0, index: 2)
        encoder.setBuffer(pageTable, offset: 0, index: 3)
        encoder.setBuffer(outputChunk, offset: 0, index: 4)
        encoder.setBytes(&mutableParams, length: MemoryLayout<MetalFlashPrefillParams>.stride, index: 5)

        encoder.dispatchThreadgroups(
            MTLSize(width: Int(params.numQHeads), height: Int(params.chunkLen), depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }
}
#endif
