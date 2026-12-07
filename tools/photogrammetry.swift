import Foundation
import RealityKit

let a = CommandLine.arguments
let input = URL(fileURLWithPath: a[1], isDirectory: true)
let output = URL(fileURLWithPath: a[2])
let detail: PhotogrammetrySession.Request.Detail = a.count > 3 ? (["preview": .preview, "reduced": .reduced, "medium": .medium, "full": .full, "raw": .raw][a[3]] ?? .medium) : .medium
var cfg = PhotogrammetrySession.Configuration()
cfg.sampleOrdering = .sequential
cfg.featureSensitivity = a.count > 4 && a[4] == "high" ? .high : .normal
cfg.isObjectMaskingEnabled = !(a.count > 5 && a[5] == "nomask")
let t0 = Date()
let session = try PhotogrammetrySession(input: input, configuration: cfg)
let task = Task {
    for try await out in session.outputs {
        switch out {
        case .requestProgress(_, let f): if Int(f * 100) % 20 == 0 { print(String(format: "progress %.0f%%", f * 100)) }
        case .requestComplete(_, let r): print("complete \(r)")
        case .requestError(_, let e): print("ERROR \(e)")
        case .processingComplete: print(String(format: "done in %.1fs", Date().timeIntervalSince(t0))); exit(0)
        case .inputComplete: print("input complete")
        case .invalidSample(let id, let reason): print("invalid \(id) \(reason)")
        case .skippedSample(let id): print("skipped \(id)")
        case .automaticDownsampling: print("downsampling")
        case .processingCancelled: print("cancelled"); exit(1)
        default: break
        }
    }
}
try session.process(requests: [.modelFile(url: output, detail: detail)])
RunLoop.main.run()
