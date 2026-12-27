// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AetherRuntime",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(
            name: "AetherRuntime",
            targets: ["AetherSwift", "AetherMetal", "AetherANE", "AetherAccelerate"]
        ),
        .library(
            name: "AetherCore",
            targets: ["AetherCore"]
        ),
    ],
    targets: [
        // Portable C++20 runtime: quantization, Paged KV-Cache, scheduler, 16KB mmap loader, C ABI.
        .target(
            name: "AetherCore",
            path: "Sources/AetherCore",
            sources: ["src"],
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("include"),
                .unsafeFlags(["-O3"]),
            ]
        ),

        // Apple Metal GPU backend + custom SIMD-group Q4_0 / LUT4 / Paged FlashDecoding shaders.
        .target(
            name: "AetherMetal",
            dependencies: ["AetherCore"],
            path: "Sources/AetherMetal",
            resources: [
                .process("Shaders"),
            ],
            linkerSettings: [
                .linkedFramework("Metal", .when(platforms: [.iOS, .macOS])),
                .linkedFramework("IOSurface", .when(platforms: [.iOS, .macOS])),
            ]
        ),

        // Apple Neural Engine (Core ML + iOS 18 MLState) backend for VLM Vision + Chunked Prefill.
        .target(
            name: "AetherANE",
            dependencies: ["AetherCore"],
            path: "Sources/AetherANE",
            linkerSettings: [
                .linkedFramework("CoreML", .when(platforms: [.iOS, .macOS])),
                .linkedFramework("CoreVideo", .when(platforms: [.iOS, .macOS])),
                .linkedFramework("IOSurface", .when(platforms: [.iOS, .macOS])),
            ]
        ),

        // Apple CPU / AMX fallback (Accelerate / vDSP) for background execution & fast sampling.
        .target(
            name: "AetherAccelerate",
            dependencies: ["AetherCore"],
            path: "Sources/AetherAccelerate",
            linkerSettings: [
                .linkedFramework("Accelerate", .when(platforms: [.iOS, .macOS])),
            ]
        ),

        // Public Swift Concurrency orchestrator, telemetry monitor, and streaming session API.
        .target(
            name: "AetherSwift",
            dependencies: [
                "AetherCore",
                "AetherMetal",
                "AetherANE",
                "AetherAccelerate",
            ],
            path: "Sources/AetherSwift"
        ),

        // Swift + Metal + C++20 integration tests (executed on macOS CI & Xcode).
        .testTarget(
            name: "AetherSwiftTests",
            dependencies: ["AetherSwift", "AetherMetal", "AetherCore"],
            path: "Tests/AetherSwiftTests"
        ),
    ],
    cxxLanguageStandard: .cxx20
)
