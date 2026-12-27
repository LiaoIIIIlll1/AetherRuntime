#if canImport(Metal)
import AetherCore
import Foundation
import Metal

/// End-to-end Apple Silicon Metal Transformer Executor.
///
/// Executes an entire autoregressive Decode step (`numLayers` × RMSNorm → QKV → RoPE →
/// Paged KV Write → Mixed-Precision GQA FlashDecoding → O → Fused Residual+RMSNorm →
/// Gate/Up → SwiGLU → Down → Final RMSNorm → LM Head) inside **ONE `MTLCommandBuffer`
/// and ONE `MTLComputeCommandEncoder`** over zero-copy 16 KB `mmap` weights.
public final class AetherMetalExecutor: @unchecked Sendable {
    private struct TensorSlice {
        let offset: Int
        let dtype: UInt32
    }

    private struct LayerSlices {
        let attnNorm: TensorSlice
        let wq: TensorSlice
        let wk: TensorSlice
        let wv: TensorSlice
        let wo: TensorSlice
        let ffnNorm: TensorSlice
        let wGate: TensorSlice
        let wUp: TensorSlice
        let wDown: TensorSlice
    }

    public let backend: AetherMetalBackend
    public let config: AetherModelConfigC
    public let pageSize: UInt32 = 16
    public let maxPages: UInt32

    private let weightsBuffer: MTLBuffer
    private let tokEmbeddings: TensorSlice
    private let finalNorm: TensorSlice
    private let lmHead: TensorSlice
    private let layers: [LayerSlices]

    // Unified Memory (MTLStorageModeShared) Paged KV-Cache Pool
    private let kPoolFP16: MTLBuffer
    private let vPoolFP16: MTLBuffer
    private let kPoolQ8: MTLBuffer
    private let vPoolQ8: MTLBuffer
    private let pageTableBuf: MTLBuffer
    private let pageIsQ8Buf: MTLBuffer

    private var pageTable: [UInt32] = []
    private var freePages: [UInt32] = []
    private var pageIsQ8: [UInt8]
    public private(set) var cachedTokens: UInt32 = 0
    public private(set) var totalSeenTokens: UInt32 = 0

    // Pre-allocated zero-allocation decode scratch buffers
    private let hiddenBuf: MTLBuffer
    private let normBuf: MTLBuffer
    private let qBuf: MTLBuffer
    private let kBuf: MTLBuffer
    private let vBuf: MTLBuffer
    private let attnOutBuf: MTLBuffer
    private let projBuf: MTLBuffer
    private let gateBuf: MTLBuffer
    private let upBuf: MTLBuffer
    private let ffnActBuf: MTLBuffer
    private let logitsF32Buf: MTLBuffer

    public init(
        backend: AetherMetalBackend,
        engineHandle: OpaquePointer,
        maxPages: UInt32 = 128
    ) throws {
        self.backend = backend
        self.maxPages = maxPages

        var cfg = AetherModelConfigC()
        aether_engine_get_config(engineHandle, &cfg)
        self.config = cfg

        guard let basePtr = aether_engine_mapped_base(engineHandle) else {
            throw AetherMetalError.bufferAllocationFailed
        }
        let byteLen = Int(aether_engine_mapped_size(engineHandle))
        self.weightsBuffer = try backend.wrapZeroCopyMmapWeights(baseAddress: basePtr, byteLength: byteLen)

        func slice(_ name: String) throws -> TensorSlice {
            var info = AetherTensorInfoC()
            let st = name.withCString { aether_engine_get_tensor_info(engineHandle, $0, &info) }
            guard st == 0 else { throw AetherMetalError.missingTensor(name) }
            return TensorSlice(offset: Int(info.data_offset), dtype: info.dtype)
        }

        self.tokEmbeddings = try slice("tok_embeddings.weight")
        self.finalNorm = try slice("norm.weight")
        self.lmHead = try slice("output.weight")

        var builtLayers: [LayerSlices] = []
        builtLayers.reserveCapacity(Int(cfg.num_layers))
        for l in 0..<Int(cfg.num_layers) {
            let p = "layers.\(l)."
            builtLayers.append(LayerSlices(
                attnNorm: try slice(p + "attention_norm.weight"),
                wq: try slice(p + "attention.wq.weight"),
                wk: try slice(p + "attention.wk.weight"),
                wv: try slice(p + "attention.wv.weight"),
                wo: try slice(p + "attention.wo.weight"),
                ffnNorm: try slice(p + "ffn_norm.weight"),
                wGate: try slice(p + "feed_forward.w1.weight"),
                wUp: try slice(p + "feed_forward.w3.weight"),
                wDown: try slice(p + "feed_forward.w2.weight")
            ))
        }
        self.layers = builtLayers

        let dev = backend.device
        func makeBuf(_ bytes: Int) throws -> MTLBuffer {
            guard let buf = dev.makeBuffer(length: max(64, bytes), options: .storageModeShared) else {
                throw AetherMetalError.bufferAllocationFailed
            }
            return buf
        }

        let kvDim = Int(cfg.num_kv_heads * cfg.head_dim)
        let fp16KVBytes = Int(maxPages) * Int(cfg.num_layers) * Int(pageSize) * kvDim * 2
        let bph = (Int(cfg.head_dim) + 31) / 32
        let q8KVBytes = Int(maxPages) * Int(cfg.num_layers) * Int(pageSize) * Int(cfg.num_kv_heads) * bph * 34

        self.kPoolFP16 = try makeBuf(fp16KVBytes)
        self.vPoolFP16 = try makeBuf(fp16KVBytes)
        self.kPoolQ8 = try makeBuf(q8KVBytes)
        self.vPoolQ8 = try makeBuf(q8KVBytes)
        self.pageTableBuf = try makeBuf(Int(maxPages) * MemoryLayout<UInt32>.stride)
        self.pageIsQ8Buf = try makeBuf(Int(maxPages))
        self.pageIsQ8 = [UInt8](repeating: 0, count: Int(maxPages))

        self.freePages = Array((0..<maxPages).reversed())

        let hBytes = Int(cfg.hidden_size) * 2
        let kvBytes = kvDim * 2
        let iBytes = Int(cfg.intermediate_size) * 2
        self.hiddenBuf = try makeBuf(hBytes)
        self.normBuf = try makeBuf(hBytes)
        self.qBuf = try makeBuf(hBytes)
        self.kBuf = try makeBuf(kvBytes)
        self.vBuf = try makeBuf(kvBytes)
        self.attnOutBuf = try makeBuf(hBytes)
        self.projBuf = try makeBuf(hBytes)
        self.gateBuf = try makeBuf(iBytes)
        self.upBuf = try makeBuf(iBytes)
        self.ffnActBuf = try makeBuf(iBytes)
        self.logitsF32Buf = try makeBuf(Int(cfg.vocab_size) * MemoryLayout<Float>.stride)
    }

    public func reset() {
        pageTable.removeAll(keepingCapacity: true)
        freePages = Array((0..<maxPages).reversed())
        for i in 0..<pageIsQ8.count { pageIsQ8[i] = 0 }
        cachedTokens = 0
        totalSeenTokens = 0
        syncPageTablesToGPU()
    }

    /// Rewinds the GPU Paged KV-Cache by `count` tokens (used by Speculative Decoding).
    public func rollbackTokens(_ count: UInt32) {
        guard count > 0, count <= cachedTokens else { return }
        cachedTokens -= count
        totalSeenTokens = totalSeenTokens >= count ? (totalSeenTokens - count) : 0

        let reqPages = cachedTokens == 0 ? 0 : Int((cachedTokens + pageSize - 1) / pageSize)
        while pageTable.count > reqPages {
            let phys = pageTable.removeLast()
            pageIsQ8[Int(phys)] = 0
            freePages.append(phys)
        }
        syncPageTablesToGPU()
    }

    /// Imports contiguous FP16 K/V tensors produced by ANE Core ML `MLState` chunked prefill
    /// (`[numLayers, numKVHeads, numTokens, headDim]`) directly into Metal's Paged KV Pool
    /// so subsequent autoregressive Decode executes seamlessly on Metal GPU.
    public func importKVFromANE(
        kFP16: UnsafePointer<UInt16>,
        vFP16: UnsafePointer<UInt16>,
        numTokens: Int
    ) {
        let numLayers = Int(config.num_layers)
        let numKVHeads = Int(config.num_kv_heads)
        let headDim = Int(config.head_dim)
        let kvDim = numKVHeads * headDim
        let pSize = Int(pageSize)
        let pageStride = numLayers * pSize * kvDim
        let layerStride = pSize * kvDim

        let kDst = kPoolFP16.contents().bindMemory(to: UInt16.self, capacity: Int(maxPages) * pageStride)
        let vDst = vPoolFP16.contents().bindMemory(to: UInt16.self, capacity: Int(maxPages) * pageStride)

        for t in 0..<numTokens {
            ensurePageForNextToken()
            let logicalPage = Int(cachedTokens / pageSize)
            let slot = Int(cachedTokens % pageSize)
            let phys = Int(pageTable[logicalPage])

            for l in 0..<numLayers {
                for h in 0..<numKVHeads {
                    let srcBase = ((l * numKVHeads + h) * numTokens + t) * headDim
                    let dstBase = phys * pageStride + l * layerStride + slot * kvDim + h * headDim
                    kDst.advanced(by: dstBase).update(from: kFP16.advanced(by: srcBase), count: headDim)
                    vDst.advanced(by: dstBase).update(from: vFP16.advanced(by: srcBase), count: headDim)
                }
            }
            cachedTokens += 1
            totalSeenTokens += 1
        }
        syncPageTablesToGPU()
    }

    /// Runs a complete single-token Decode step from `tokenId` -> FP32 `logits` inside ONE
    /// `MTLCommandBuffer` and ONE `MTLComputeCommandEncoder` (zero intermediate CPU syncs).
    public func forwardToken(tokenId: UInt32) throws -> [Float] {
        ensurePageForNextToken()
        syncPageTablesToGPU()

        guard let cmdBuf = backend.commandQueue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder()
        else {
            throw AetherMetalError.commandBufferExecutionFailed("Failed to create CommandBuffer/Encoder")
        }

        // 1. Zero-copy Embedding Lookup directly from mmap weight buffer
        backend.encodeEmbedLookup(
            encoder: enc,
            weights: weightsBuffer,
            weightsOffset: tokEmbeddings.offset,
            outputHidden: hiddenBuf,
            tokenId: tokenId,
            hiddenSize: config.hidden_size,
            isFP16: tokEmbeddings.dtype == 1
        )

        encodeTransformerLayersAndHead(encoder: enc)
        enc.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if let err = cmdBuf.error {
            throw AetherMetalError.commandBufferExecutionFailed(err.localizedDescription)
        }

        cachedTokens += 1
        totalSeenTokens += 1

        let vocab = Int(config.vocab_size)
        let ptr = logitsF32Buf.contents().bindMemory(to: Float.self, capacity: vocab)
        return Array(UnsafeBufferPointer(start: ptr, count: vocab))
    }

    /// Injects an external FP16 visual/multimodal embedding (e.g. from ANE Vision Encoder)
    /// into the single-CommandBuffer Metal Transformer pipeline.
    public func forwardEmbeddingFP16(_ embedding: [UInt16]) throws -> [Float] {
        precondition(embedding.count == Int(config.hidden_size))
        ensurePageForNextToken()
        syncPageTablesToGPU()

        embedding.withUnsafeBytes { raw in
            hiddenBuf.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }

        guard let cmdBuf = backend.commandQueue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder()
        else {
            throw AetherMetalError.commandBufferExecutionFailed("Failed to create CommandBuffer/Encoder")
        }

        encodeTransformerLayersAndHead(encoder: enc)
        enc.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if let err = cmdBuf.error {
            throw AetherMetalError.commandBufferExecutionFailed(err.localizedDescription)
        }

        cachedTokens += 1
        totalSeenTokens += 1

        let vocab = Int(config.vocab_size)
        let ptr = logitsF32Buf.contents().bindMemory(to: Float.self, capacity: vocab)
        return Array(UnsafeBufferPointer(start: ptr, count: vocab))
    }

    private func encodeTransformerLayersAndHead(encoder enc: MTLComputeCommandEncoder) {
        let kvDim = config.num_kv_heads * config.head_dim
        let seqLenAfterWrite = cachedTokens + 1
        let invSqrtD = 1.0 / sqrtf(Float(config.head_dim))

        func encodeLinear(_ slice: TensorSlice, input: MTLBuffer, output: MTLBuffer, rows: UInt32, cols: UInt32) {
            if slice.dtype == 5 { // LUT4
                backend.encodeGemvLUT4(
                    encoder: enc,
                    weights: weightsBuffer,
                    weightsOffset: slice.offset,
                    inputX: input,
                    outputY: output,
                    rows: rows,
                    cols: cols
                )
            } else { // Q4_0
                backend.encodeGemvQ4(
                    encoder: enc,
                    weights: weightsBuffer,
                    weightsOffset: slice.offset,
                    inputX: input,
                    outputY: output,
                    rows: rows,
                    cols: cols
                )
            }
        }

        for (layerIdx, lw) in layers.enumerated() {
            // Pre-Attention RMSNorm
            backend.encodeRMSNorm(
                encoder: enc,
                hidden: hiddenBuf,
                residual: projBuf,
                weight: weightsBuffer,
                weightOffset: lw.attnNorm.offset,
                output: normBuf,
                dim: config.hidden_size,
                eps: config.rms_norm_eps,
                fuseResidual: false
            )

            // Q, K, V projections
            encodeLinear(lw.wq, input: normBuf, output: qBuf, rows: config.hidden_size, cols: config.hidden_size)
            encodeLinear(lw.wk, input: normBuf, output: kBuf, rows: kvDim, cols: config.hidden_size)
            encodeLinear(lw.wv, input: normBuf, output: vBuf, rows: kvDim, cols: config.hidden_size)

            // In-place NeoX RoPE on Q and K
            backend.encodeRoPE(
                encoder: enc,
                tensor: qBuf,
                numHeads: config.num_attention_heads,
                headDim: config.head_dim,
                position: totalSeenTokens,
                ropeTheta: config.rope_theta
            )
            backend.encodeRoPE(
                encoder: enc,
                tensor: kBuf,
                numHeads: config.num_kv_heads,
                headDim: config.head_dim,
                position: totalSeenTokens,
                ropeTheta: config.rope_theta
            )

            // Write K & V into Paged KV Pool
            backend.encodeKVWrite(
                encoder: enc,
                kIn: kBuf,
                vIn: vBuf,
                kPoolFP16: kPoolFP16,
                vPoolFP16: vPoolFP16,
                pageTable: pageTableBuf,
                params: MetalKVWriteParams(
                    layerIdx: UInt32(layerIdx),
                    numLayers: config.num_layers,
                    pageSize: pageSize,
                    kvDim: kvDim,
                    tokenPos: cachedTokens
                )
            )

            // Mixed-Precision Paged GQA FlashDecoding Attention
            backend.encodePagedAttention(
                encoder: enc,
                query: qBuf,
                kPoolFP16: kPoolFP16,
                vPoolFP16: vPoolFP16,
                kPoolQ8: kPoolQ8,
                vPoolQ8: vPoolQ8,
                pageTable: pageTableBuf,
                pageIsQ8: pageIsQ8Buf,
                output: attnOutBuf,
                params: MetalPagedAttnParams(
                    numQHeads: config.num_attention_heads,
                    numKVHeads: config.num_kv_heads,
                    headDim: config.head_dim,
                    numLayers: config.num_layers,
                    layerIdx: UInt32(layerIdx),
                    pageSize: pageSize,
                    seqLen: seqLenAfterWrite,
                    invSqrtHeadDim: invSqrtD
                )
            )

            // O projection -> Fused Residual Add + Post-Attention RMSNorm
            encodeLinear(lw.wo, input: attnOutBuf, output: projBuf, rows: config.hidden_size, cols: config.hidden_size)
            backend.encodeRMSNorm(
                encoder: enc,
                hidden: hiddenBuf,
                residual: projBuf,
                weight: weightsBuffer,
                weightOffset: lw.ffnNorm.offset,
                output: normBuf,
                dim: config.hidden_size,
                eps: config.rms_norm_eps,
                fuseResidual: true
            )

            // SwiGLU FFN: down(silu(gate(x)) * up(x)) + residual
            encodeLinear(lw.wGate, input: normBuf, output: gateBuf, rows: config.intermediate_size, cols: config.hidden_size)
            encodeLinear(lw.wUp, input: normBuf, output: upBuf, rows: config.intermediate_size, cols: config.hidden_size)
            backend.encodeSwiGLU(
                encoder: enc,
                gate: gateBuf,
                up: upBuf,
                output: ffnActBuf,
                count: config.intermediate_size
            )
            encodeLinear(lw.wDown, input: ffnActBuf, output: projBuf, rows: config.hidden_size, cols: config.intermediate_size)
            backend.encodeResidualAdd(
                encoder: enc,
                hidden: hiddenBuf,
                delta: projBuf,
                count: config.hidden_size
            )
        }

        // Final RMSNorm + LM Head -> FP32 Logits
        backend.encodeRMSNorm(
            encoder: enc,
            hidden: hiddenBuf,
            residual: projBuf,
            weight: weightsBuffer,
            weightOffset: finalNorm.offset,
            output: normBuf,
            dim: config.hidden_size,
            eps: config.rms_norm_eps,
            fuseResidual: false
        )
        backend.encodeLMHeadToF32(
            encoder: enc,
            weights: weightsBuffer,
            weightsOffset: lmHead.offset,
            weightDType: lmHead.dtype,
            inputX: normBuf,
            outputLogitsF32: logitsF32Buf,
            vocabSize: config.vocab_size,
            hiddenSize: config.hidden_size
        )
    }

    private func ensurePageForNextToken() {
        let logicalPage = Int(cachedTokens / pageSize)
        if logicalPage < pageTable.count { return }
        if freePages.isEmpty {
            // Sliding-window eviction keeping page 0 (Attention Sink) + recent pages
            if pageTable.count > 2 {
                let evictedPhys = pageTable.remove(at: 1)
                pageIsQ8[Int(evictedPhys)] = 0
                freePages.append(evictedPhys)
                cachedTokens = cachedTokens >= pageSize ? (cachedTokens - pageSize) : 0
            } else {
                return
            }
        }
        let phys = freePages.removeLast()
        pageIsQ8[Int(phys)] = 0
        pageTable.append(phys)
    }

    private func syncPageTablesToGPU() {
        if !pageTable.isEmpty {
            pageTable.withUnsafeBytes { raw in
                pageTableBuf.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
        }
        pageIsQ8.withUnsafeBytes { raw in
            pageIsQ8Buf.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }
    }
}
#endif
