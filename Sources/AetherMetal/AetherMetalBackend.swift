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
    case commandBufferExecutionFailed(String)
}

/// Binary-aligned uniform structures matching `Sources/AetherMetal/Shaders/AetherCommon.metal`.
public struct MetalGemvParams {
    public var rows: UInt32
    public var cols: UInt32
    public var blocksPerRow: UInt32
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

/// Apple Silicon Metal GPU backend supporting:
/// - Zero-copy binding of 16 KB page-aligned mmap `.aeth` weight buffers (`makeBuffer(bytesNoCopy:)`)
/// - Zero-copy `IOSurface` tensor sharing with Core ML / ANE
/// - Single-command-buffer fused Decode dispatch (Q4_0 / LUT4 GEMV, RMSNorm, RoPE, Paged GQA, SwiGLU)
public final class AetherMetalBackend: @unchecked Sendable {
    public static let applePageSize: Int = 16_384

    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue

    private let gemvQ4Pipeline: MTLComputePipelineState
    private let gemvLUT4Pipeline: MTLComputePipelineState
    private let rmsNormPipeline: MTLComputePipelineState
    private let ropePipeline: MTLComputePipelineState
    private let swigluPipeline: MTLComputePipelineState
    private let pagedAttnPipeline: MTLComputePipelineState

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
        self.rmsNormPipeline = try Self.makePipeline(device: dev, library: library, name: "rmsnorm_residual_f16")
        self.ropePipeline = try Self.makePipeline(device: dev, library: library, name: "rope_neox_f16")
        self.swigluPipeline = try Self.makePipeline(device: dev, library: library, name: "swiglu_f16")
        self.pagedAttnPipeline = try Self.makePipeline(device: dev, library: library, name: "paged_attention_decode_gqa_mixed")
    }

    private static func loadShaderLibrary(device: MTLDevice) throws -> MTLLibrary {
        if let bundled = try? device.makeDefaultLibrary(bundle: .module) {
            return bundled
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
        guard addr % Self.applePageSize == 0, byteLength % Self.applePageSize == 0 else {
            throw AetherMetalError.unalignedZeroCopyPointer
        }
        guard let buffer = device.makeBuffer(
            bytesNoCopy: UnsafeMutableRawPointer(mutating: baseAddress),
            length: byteLength,
            options: [.storageModeShared, .hazardTrackingModeUntracked],
            deallocator: nil
        ) else {
            throw AetherMetalError.bufferAllocationFailed
        }
        return buffer
    }

    /// Wraps an `IOSurface`-backed shared activation buffer (e.g., VLM visual tokens or ANE
    /// prefill hidden states) as a zero-copy `MTLBuffer` on Apple Silicon Unified Memory.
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

    /// Encodes a high-bandwidth SIMD-group Q4_0 GEMV (`y = W_q4 * x`) into an active compute encoder.
    public func encodeGemvQ4(
        encoder: MTLComputeCommandEncoder,
        weights: MTLBuffer,
        weightsOffset: Int = 0,
        inputX: MTLBuffer,
        outputY: MTLBuffer,
        rows: UInt32,
        cols: UInt32
    ) {
        var params = MetalGemvParams(
            rows: rows,
            cols: cols,
            blocksPerRow: (cols + 31) / 32
        )
        encoder.setComputePipelineState(gemvQ4Pipeline)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(inputX, offset: 0, index: 1)
        encoder.setBuffer(outputY, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MetalGemvParams>.stride, index: 3)

        // 4 SIMD-groups (128 threads) per threadgroup; each SIMD-group computes 2 rows = 8 rows/TG.
        let simdgroupsPerTG = 4
        let rowsPerTG = simdgroupsPerTG * 2
        let numTGs = (Int(rows) + rowsPerTG - 1) / rowsPerTG
        encoder.dispatchThreadgroups(
            MTLSize(width: max(1, numTGs), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroupsPerTG * 32, height: 1, depth: 1)
        )
    }

    /// Encodes a Core ML / ANE parity LUT4 palettized GEMV (`y = W_lut4 * x`).
    public func encodeGemvLUT4(
        encoder: MTLComputeCommandEncoder,
        weights: MTLBuffer,
        weightsOffset: Int = 0,
        inputX: MTLBuffer,
        outputY: MTLBuffer,
        rows: UInt32,
        cols: UInt32
    ) {
        var params = MetalGemvParams(
            rows: rows,
            cols: cols,
            blocksPerRow: (cols + 127) / 128
        )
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

    /// Encodes fused Residual Add + RMSNorm in a single threadgroup reduction pass.
    public func encodeRMSNorm(
        encoder: MTLComputeCommandEncoder,
        hidden: MTLBuffer,
        residual: MTLBuffer,
        weight: MTLBuffer,
        output: MTLBuffer,
        dim: UInt32,
        eps: Float,
        fuseResidual: Bool
    ) {
        var params = MetalRMSNormParams(dim: dim, eps: eps, fuseResidual: fuseResidual ? 1 : 0)
        encoder.setComputePipelineState(rmsNormPipeline)
        encoder.setBuffer(hidden, offset: 0, index: 0)
        encoder.setBuffer(residual, offset: 0, index: 1)
        encoder.setBuffer(weight, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<MetalRMSNormParams>.stride, index: 4)

        let threads = min(1024, max(32, ((Int(dim) + 31) / 32) * 32))
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1)
        )
    }

    /// Encodes in-place NeoX Rotary Positional Embedding.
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

    /// Encodes fused SwiGLU (`silu(gate) * up`).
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

    /// Encodes mixed-precision (FP16 & Q8_0) Paged GQA FlashDecoding attention.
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

        // One 32-thread SIMD-group per Query Head (zero threadgroup barriers in token loop).
        encoder.dispatchThreadgroups(
            MTLSize(width: Int(params.numQHeads), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }
}
#endif
