#if os(iOS) || os(macOS)
import AetherSwift
import Foundation
import Observation

@available(iOS 18.0, macOS 15.0, *)
@MainActor
@Observable
public final class InferenceViewModel {
    public struct ChatMessage: Identifiable, Sendable {
        public let id = UUID()
        public let isUser: Bool
        public var text: String
    }

    // Chat & controls
    public var messages: [ChatMessage] = []
    public var promptInput: String = ""
    public var isGenerating: Bool = false
    public var jsonModeEnabled: Bool = false
    public var speculativeEnabled: Bool = true
    public var statusMessage: String = "Load a .aeth model bundle to begin"

    // Live Apple Silicon Telemetry HUD metrics
    public var activeBackend: String = "Idle"
    public var routingReason: String = "awaiting_prompt"
    public var ttftMs: Double = 0
    public var tokensPerSecond: Double = 0
    public var throughputHistory: [Double] = []
    public var availableMemoryMB: Double = 0
    public var kvMemoryKB: Double = 0
    public var kvQ8Pages: UInt32 = 0
    public var thermalState: UInt32 = 0
    public var pacingDelayMs: UInt32 = 0
    public var speculativeHits: Int = 0
    public var totalTokensGenerated: Int = 0

    private var session: AetherSession?
    private var generationTask: Task<Void, Never>?

    public init() {}

    public func loadModel(
        weightsURL: URL,
        tokenizerURL: URL?,
        anePrefillURL: URL? = nil,
        aneVisionURL: URL? = nil
    ) async {
        statusMessage = "Mapping 16 KB aligned .aeth weights..."
        do {
            let cfg = AetherSessionConfig(
                weightsURL: weightsURL,
                tokenizerURL: tokenizerURL,
                aneVisionModelURL: aneVisionURL,
                anePrefillModelURL: anePrefillURL,
                maxKVPages: 256,
                preferMetalGPU: true
            )
            self.session = try await AetherSession(config: cfg)
            statusMessage = "Ready (\(weightsURL.lastPathComponent))"
        } catch {
            statusMessage = "Load failed: \(error.localizedDescription)"
        }
    }

    public func sendPrompt() {
        let trimmed = promptInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let session, !isGenerating else { return }

        promptInput = ""
        messages.append(ChatMessage(isUser: true, text: trimmed))
        messages.append(ChatMessage(isUser: false, text: ""))
        let assistantIdx = messages.count - 1

        isGenerating = true
        throughputHistory.removeAll(keepingCapacity: true)
        speculativeHits = 0
        totalTokensGenerated = 0
        ttftMs = 0

        let opts = GenerationOptions(
            maxNewTokens: 256,
            temperature: jsonModeEnabled ? 0.2 : 0.7,
            topP: 0.9,
            topK: 40,
            jsonMode: jsonModeEnabled,
            speculativeDraftTokens: speculativeEnabled ? 4 : 0
        )

        generationTask = Task {
            let start = Date()
            var firstTokenRecorded = false
            do {
                let stream = await session.generate(prompt: trimmed, options: opts)
                for try await tok in stream {
                    if !firstTokenRecorded {
                        ttftMs = Date().timeIntervalSince(start) * 1000.0
                        firstTokenRecorded = true
                    }
                    messages[assistantIdx].text += tok.text.isEmpty ? "[\(tok.id)]" : tok.text
                    activeBackend = tok.backend
                    routingReason = tok.routingReason
                    tokensPerSecond = tok.tokensPerSecond
                    throughputHistory.append(tok.tokensPerSecond)
                    if throughputHistory.count > 48 {
                        throughputHistory.removeFirst()
                    }
                    availableMemoryMB = Double(tok.availableMemoryBytes) / (1024.0 * 1024.0)
                    kvMemoryKB = Double(tok.kvMemoryBytes) / 1024.0
                    kvQ8Pages = tok.kvQ8Pages
                    thermalState = tok.thermalState
                    pacingDelayMs = tok.pacingDelayMs
                    totalTokensGenerated += 1
                    if tok.speculativeAccepted {
                        speculativeHits += 1
                    }
                }
            } catch {
                messages[assistantIdx].text += "\n[Error: \(error.localizedDescription)]"
            }
            isGenerating = false
        }
    }

    public func stopGeneration() {
        generationTask?.cancel()
        isGenerating = false
    }

    public func resetSession() async {
        stopGeneration()
        await session?.reset()
        messages.removeAll()
        kvMemoryKB = 0
        kvQ8Pages = 0
        throughputHistory.removeAll()
    }

    public var thermalLabel: String {
        switch thermalState {
        case 0: return "Nominal"
        case 1: return "Fair"
        case 2: return "Serious"
        default: return "Critical"
        }
    }

    public var speculativeHitRatePercent: Double {
        guard totalTokensGenerated > 0 else { return 0 }
        return (Double(speculativeHits) / Double(totalTokensGenerated)) * 100.0
    }
}
#endif
