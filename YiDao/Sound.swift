import AVFoundation
import UIKit

/// 音效和震动。`-mute YES` 时全关（跑测试用）。
@MainActor
final class Sound {
    private var players: [String: AVAudioPlayer] = [:]
    private let muted = Args.flag("-mute")
    private let haptic = UIImpactFeedbackGenerator(style: .rigid)

    init() {
        guard !muted else { return }
        try? AVAudioSession.sharedInstance().setCategory(.ambient)
        try? AVAudioSession.sharedInstance().setActive(true)
        for n in ["sword_thrust", "sword_hit", "sword_hit_heavy", "sword_summon"] {
            guard let u = Bundle.main.url(forResource: n, withExtension: "caf"), let p = try? AVAudioPlayer(contentsOf: u) else { continue }
            p.prepareToPlay()
            players[n] = p
        }
    }

    func play(_ name: String, volume: Float = 1) {
        guard !muted, let p = players[name] else { return }
        p.currentTime = 0
        p.volume = volume
        p.play()
    }

    func thump() {
        guard !muted else { return }
        haptic.impactOccurred()
    }
}
