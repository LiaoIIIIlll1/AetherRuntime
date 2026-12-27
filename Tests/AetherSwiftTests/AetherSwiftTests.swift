import AetherCore
import AetherMetal
import AetherSwift
import Foundation
import XCTest
#if canImport(Metal)
import Metal
#endif

final class AetherSwiftTests: XCTestCase {
    func testSchedulerCInteropRouting() {
        var caps = AetherDeviceCapsC(
            has_ane_vision: true,
            has_ane_prefill: true,
            has_ane_decode: false,
            has_metal_gpu: true,
            preferred_ane_chunk_size: 128,
            total_ram_bytes: 8 * 1024 * 1024 * 1024
        )
        guard let engine = aether_engine_create(&caps) else {
            XCTFail("Failed to create AetherEngineHandle")
            return
        }
        defer { aether_engine_destroy(engine) }

        var tel = AetherTelemetryC(
            available_memory_bytes: 2 * 1024 * 1024 * 1024,
            thermal_state: 0,
            memory_pressure: 0,
            low_power_mode: false,
            is_foreground: true,
            active_kv_pages: 10,
            max_kv_pages: 128
        )
        var plan = AetherExecutionPlanC()

        // Prefill (128 tokens) -> ANE (0)
        aether_engine_plan(engine, 1, 128, &tel, &plan)
        XCTAssertEqual(plan.backend, 0)
        XCTAssertEqual(plan.chunk_size, 128)

        // Decode Nominal Foreground -> MetalGPU (1)
        aether_engine_plan(engine, 2, 1, &tel, &plan)
        XCTAssertEqual(plan.backend, 1)
        XCTAssertEqual(plan.pacing_delay_ms, 0)

        // Background -> AccelerateCPU (2) (never Metal in iOS background!)
        tel.is_foreground = false
        aether_engine_plan(engine, 2, 1, &tel, &plan)
        XCTAssertEqual(plan.backend, 2)
    }

    func testPromptLookupSpeculativeDraftingCInterop() {
        let history: [UInt32] = [10, 20, 30, 40, 50, 99, 10, 20, 30]
        var draft = [UInt32](repeating: 0, count: 4)
        let count = history.withUnsafeBufferPointer { hBuf in
            draft.withUnsafeMutableBufferPointer { dBuf in
                aether_speculative_propose_lookup(hBuf.baseAddress, hBuf.count, 4, dBuf.baseAddress)
            }
        }
        XCTAssertGreaterThanOrEqual(count, 2)
        XCTAssertEqual(draft[0], 40)
        XCTAssertEqual(draft[1], 50)
    }

    func testTelemetryMonitorCapture() {
        let monitor = SystemTelemetryMonitor()
        let snap = monitor.capture()
        XCTAssertGreaterThan(snap.availableMemoryBytes, 0)
        XCTAssertTrue(snap.isForeground)
    }

    #if canImport(Metal)
    func testMetalBackendShaderCompilation() throws {
        // On Apple Silicon macOS runners with a Metal device, verify every `.metal` compute
        // shader compiles and builds its MTLComputePipelineState without error.
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("No Metal GPU device available on this runner")
        }
        let backend = try AetherMetalBackend()
        XCTAssertFalse(backend.device.name.isEmpty)
    }
    #endif
}
