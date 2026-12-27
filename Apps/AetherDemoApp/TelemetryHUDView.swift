#if os(iOS) || os(macOS)
import SwiftUI

@available(iOS 18.0, macOS 15.0, *)
public struct TelemetryHUDView: View {
    @State private var vm = InferenceViewModel()

    public init() {}

    public var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                telemetryHeaderCard
                controlTogglesRow
                chatTranscript
                composerBar
            }
            .padding()
            .background(Color(red: 0.05, green: 0.06, blue: 0.09).ignoresSafeArea())
            .navigationTitle("AetherRuntime HUD")
            .toolbar {
                ToolbarItem(placement: .automatic) {
                    Button("Reset") {
                        Task { await vm.resetSession() }
                    }
                    .disabled(vm.isGenerating)
                }
            }
        }
    }

    private var telemetryHeaderCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                backendBadge
                thermalBadge
                Spacer()
                Text(String(format: "%.1f tok/s", vm.tokensPerSecond))
                    .font(.system(.title3, design: .monospaced).bold())
                    .foregroundStyle(.cyan)
            }

            // Real-time Decode Throughput Sparkline
            Canvas { ctx, size in
                let pts = vm.throughputHistory
                guard pts.count >= 2 else { return }
                let maxVal = max(pts.max() ?? 1.0, 1.0)
                var path = Path()
                for (i, val) in pts.enumerated() {
                    let x = size.width * CGFloat(i) / CGFloat(pts.count - 1)
                    let y = size.height * (1.0 - CGFloat(val / maxVal))
                    if i == 0 { path.move(to: CGPoint(x: x, y: y)) }
                    else { path.addLine(to: CGPoint(x: x, y: y)) }
                }
                ctx.stroke(path, with: .color(.cyan), lineWidth: 2)
            }
            .frame(height: 36)
            .background(Color.white.opacity(0.04))
            .clipShape(RoundedRectangle(cornerRadius: 8))

            HStack(spacing: 14) {
                metricCell(title: "TTFT", value: String(format: "%.0f ms", vm.ttftMs))
                metricCell(title: "Jetsam Free", value: String(format: "%.0f MB", vm.availableMemoryMB))
                metricCell(title: "KV Pool", value: String(format: "%.0f KB (Q8:%u)", vm.kvMemoryKB, vm.kvQ8Pages))
                metricCell(title: "Spec Hit", value: String(format: "%.0f%%", vm.speculativeHitRatePercent))
            }

            HStack {
                Text("Route: \(vm.routingReason)")
                    .font(.system(.caption2, design: .monospaced))
                    .foregroundStyle(.secondary)
                Spacer()
                if vm.pacingDelayMs > 0 {
                    Text("Pacing: \(vm.pacingDelayMs)ms")
                        .font(.system(.caption2, design: .monospaced))
                        .foregroundStyle(.orange)
                }
            }
        }
        .padding(14)
        .background(Color.white.opacity(0.06))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(Color.white.opacity(0.12), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 14))
    }

    private var backendBadge: some View {
        let color: Color = switch vm.activeBackend {
        case "ANE": .purple
        case "MetalGPU": .cyan
        case "AccelerateCPU": .orange
        default: .gray
        }
        return Text(vm.activeBackend)
            .font(.system(.caption, design: .monospaced).bold())
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(color.opacity(0.22))
            .foregroundStyle(color)
            .clipShape(Capsule())
    }

    private var thermalBadge: some View {
        let color: Color = switch vm.thermalState {
        case 0: .green
        case 1: .yellow
        case 2: .orange
        default: .red
        }
        return Text("Thermal: \(vm.thermalLabel)")
            .font(.system(.caption, design: .monospaced))
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(color.opacity(0.18))
            .foregroundStyle(color)
            .clipShape(Capsule())
    }

    private func metricCell(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(.caption, design: .monospaced).bold())
                .foregroundStyle(.white)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var controlTogglesRow: some View {
        HStack {
            Toggle("JSON Mode", isOn: $vm.jsonModeEnabled)
                .toggleStyle(.button)
                .tint(.mint)
            Toggle("Speculative (4x)", isOn: $vm.speculativeEnabled)
                .toggleStyle(.button)
                .tint(.purple)
            Spacer()
            Text(vm.statusMessage)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
    }

    private var chatTranscript: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 10) {
                ForEach(vm.messages) { msg in
                    HStack {
                        if msg.isUser { Spacer(minLength: 36) }
                        Text(msg.text)
                            .font(.system(msg.isUser ? .body : .callout, design: vm.jsonModeEnabled && !msg.isUser ? .monospaced : .default))
                            .padding(12)
                            .background(msg.isUser ? Color.cyan.opacity(0.22) : Color.white.opacity(0.08))
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                        if !msg.isUser { Spacer(minLength: 36) }
                    }
                }
            }
        }
    }

    private var composerBar: some View {
        HStack(spacing: 8) {
            TextField("Ask on-device AetherRuntime...", text: $vm.promptInput)
                .textFieldStyle(.roundedBorder)
                .disabled(vm.isGenerating)

            if vm.isGenerating {
                Button("Stop", role: .destructive) { vm.stopGeneration() }
                    .buttonStyle(.borderedProminent)
            } else {
                Button("Send") { vm.sendPrompt() }
                    .buttonStyle(.borderedProminent)
                    .tint(.cyan)
            }
        }
    }
}
#endif
