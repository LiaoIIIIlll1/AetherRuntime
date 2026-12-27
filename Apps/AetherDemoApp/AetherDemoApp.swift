#if os(iOS) || os(macOS)
import SwiftUI

/// Entry point for the AetherRuntime iOS 18+ Live Telemetry & Benchmark Demo App.
/// Add this folder to an Xcode iOS App target that depends on the local `AetherRuntime` Swift Package.
@available(iOS 18.0, macOS 15.0, *)
@main
struct AetherDemoApp: App {
    var body: some Scene {
        WindowGroup {
            TelemetryHUDView()
                .preferredColorScheme(.dark)
        }
    }
}
#endif
