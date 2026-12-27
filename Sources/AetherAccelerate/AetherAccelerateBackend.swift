#if canImport(Accelerate)
import Accelerate
import Foundation

/// Apple CPU / AMX execution utilities powered by `Accelerate` (`vDSP`).
/// Used for:
/// 1. Ultra-low-latency logits normalization & softmax (avoids GPU dispatch latency on 32K–128K vocab)
/// 2. Background-safe execution when iOS forbids Metal GPU submissions
public enum AetherAccelerateBackend {

    /// Vectorized RMSNorm on CPU/AMX via `vDSP`.
    public static func rmsNorm(
        input: UnsafePointer<Float>,
        weight: UnsafePointer<Float>,
        output: UnsafeMutablePointer<Float>,
        count: Int,
        eps: Float
    ) {
        var sumSq: Float = 0
        vDSP_svesq(input, 1, &sumSq, vDSP_Length(count))
        var invRms = 1.0 / sqrtf(sumSq / Float(count) + eps)
        vDSP_vsmul(input, 1, &invRms, output, 1, vDSP_Length(count))
        vDSP_vmul(output, 1, weight, 1, output, 1, vDSP_Length(count))
    }

    /// Numerically stable in-place softmax over logits using `vDSP` + `vvexpf`.
    public static func softmaxInPlace(_ logits: inout [Float], temperature: Float = 1.0) {
        guard !logits.isEmpty else { return }
        let n = logits.count
        if temperature > 0 && abs(temperature - 1.0) > 1e-5 {
            var invT = 1.0 / temperature
            logits.withUnsafeMutableBufferPointer { buf in
                vDSP_vsmul(buf.baseAddress!, 1, &invT, buf.baseAddress!, 1, vDSP_Length(n))
            }
        }

        var maxVal: Float = -.greatestFiniteMagnitude
        vDSP_maxv(logits, 1, &maxVal, vDSP_Length(n))
        var negMax = -maxVal

        logits.withUnsafeMutableBufferPointer { buf in
            vDSP_vsadd(buf.baseAddress!, 1, &negMax, buf.baseAddress!, 1, vDSP_Length(n))
            var count32 = Int32(n)
            vvexpf(buf.baseAddress!, buf.baseAddress!, &count32)
            var sum: Float = 0
            vDSP_sve(buf.baseAddress!, 1, &sum, vDSP_Length(n))
            if sum > 0 {
                var invSum = 1.0 / sum
                vDSP_vsmul(buf.baseAddress!, 1, &invSum, buf.baseAddress!, 1, vDSP_Length(n))
            }
        }
    }

    /// Vectorized dot product via `vDSP_dotpr`.
    public static func dotProduct(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var result: Float = 0
        vDSP_dotpr(a, 1, b, 1, &result, vDSP_Length(a.count))
        return result
    }
}
#endif
