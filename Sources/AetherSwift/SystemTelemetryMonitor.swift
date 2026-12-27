import AetherCore
import Foundation
#if os(iOS)
import UIKit
import os
#endif

/// Snapshot of live iPhone hardware telemetry fed into `HeterogeneousScheduler`.
public struct TelemetrySnapshot: Sendable {
    public var availableMemoryBytes: UInt64
    public var thermalState: UInt32       // 0=Nominal, 1=Fair, 2=Serious, 3=Critical
    public var memoryPressure: UInt32     // 0=Normal, 1=Warning, 2=Critical
    public var isLowPowerMode: Bool
    public var isForeground: Bool

    public func toC(activeKVPages: UInt32 = 0, maxKVPages: UInt32 = 256) -> AetherTelemetryC {
        AetherTelemetryC(
            available_memory_bytes: availableMemoryBytes,
            thermal_state: thermalState,
            memory_pressure: memoryPressure,
            low_power_mode: isLowPowerMode,
            is_foreground: isForeground,
            active_kv_pages: activeKVPages,
            max_kv_pages: maxKVPages
        )
    }
}

/// Monitors live iOS Jetsam headroom (`os_proc_available_memory`), thermal throttling state,
/// Low Power Mode, memory-pressure kernel events, and app foreground/background lifecycle.
public final class SystemTelemetryMonitor: @unchecked Sendable {
    private let lock = NSLock()
    private var memoryPressureLevel: UInt32 = 0
    private var foregroundFlag: Bool = true
    private var pressureSource: DispatchSourceMemoryPressure?

    public init() {
        setupMemoryPressureSource()
        setupLifecycleObservers()
    }

    deinit {
        pressureSource?.cancel()
    }

    private func setupMemoryPressureSource() {
        #if os(iOS) || os(macOS)
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.normal, .warning, .critical],
            queue: DispatchQueue.global(qos: .utility)
        )
        source.setEventHandler { [weak self] in
            guard let self, let event = self.pressureSource?.data else { return }
            let level: UInt32
            if event.contains(.critical) {
                level = 2
            } else if event.contains(.warning) {
                level = 1
            } else {
                level = 0
            }
            self.lock.lock()
            self.memoryPressureLevel = level
            self.lock.unlock()
        }
        source.resume()
        self.pressureSource = source
        #endif
    }

    private func setupLifecycleObservers() {
        #if os(iOS)
        NotificationCenter.default.addObserver(
            forName: UIApplication.didEnterBackgroundNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.setForeground(false)
        }
        NotificationCenter.default.addObserver(
            forName: UIApplication.willEnterForegroundNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.setForeground(true)
        }
        #endif
    }

    public func setForeground(_ isForeground: Bool) {
        lock.lock()
        foregroundFlag = isForeground
        lock.unlock()
    }

    /// Captures a lock-minimal live snapshot for the next Prefill chunk or Decode step.
    public func capture() -> TelemetrySnapshot {
        let info = ProcessInfo.processInfo

        let thermal: UInt32
        switch info.thermalState {
        case .nominal: thermal = 0
        case .fair: thermal = 1
        case .serious: thermal = 2
        case .critical: thermal = 3
        @unknown default: thermal = 1
        }

        let availMem: UInt64
        #if os(iOS)
        availMem = UInt64(os_proc_available_memory())
        #else
        // On macOS development hosts, approximate generous available headroom.
        availMem = info.physicalMemory / 2
        #endif

        lock.lock()
        let pressure = memoryPressureLevel
        let fg = foregroundFlag
        lock.unlock()

        return TelemetrySnapshot(
            availableMemoryBytes: availMem,
            thermalState: thermal,
            memoryPressure: pressure,
            isLowPowerMode: info.isLowPowerModeEnabled,
            isForeground: fg
        )
    }
}
