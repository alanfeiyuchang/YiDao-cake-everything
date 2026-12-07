import SwiftUI

@main
struct YiDaoApp: App {
    @State private var game: Game?
    @State private var benched = false

    init() {
        setvbuf(stdout, nil, _IONBF, 0)
    }

    var body: some Scene {
        WindowGroup {
            Group {
                if let game {
                    ContentView(game: game, hud: game.hud)
                } else {
                    Color.black.ignoresSafeArea()
                }
            }
            .preferredColorScheme(.dark)
            .onAppear {
                // `-mlBench YES`：只测生成模型的速度（见 GenBench.swift），不开相机。
                if Args.flag("-mlBench") {
                    if !benched { benched = true; DispatchQueue.global(qos: .userInitiated).async { GenBench.run() } }
                    return
                }
                if game == nil { game = Game() }
            }
        }
    }
}

/// 启动参数：`-名字 值`。
enum Args {
    static let all = ProcessInfo.processInfo.arguments

    static func string(_ name: String) -> String? {
        guard let i = all.firstIndex(of: name), i + 1 < all.count else { return nil }
        return all[i + 1]
    }

    static func flag(_ name: String) -> Bool {
        guard let v = string(name) else { return false }
        return v == "YES" || v == "1" || v == "true"
    }

    static func float(_ name: String) -> Float? { string(name).flatMap { Float($0) } }
}

func log(_ s: String) {
    print("YD " + s)
    LogFile.shared.write(s)
}

/// 日志同时写一份到 Documents/log.txt（上一次运行的挪成 log-prev.txt）：
/// 真机上出了问题，不用接着电脑重现，`tools/device.sh pull` 拉回来就能看当时发生了什么。
final class LogFile {
    static let shared = LogFile()
    private let queue = DispatchQueue(label: "log")
    private var handle: FileHandle?
    private let start = Date()

    private init() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = dir.appendingPathComponent("log.txt"), prev = dir.appendingPathComponent("log-prev.txt")
        try? FileManager.default.removeItem(at: prev)
        try? FileManager.default.moveItem(at: url, to: prev)
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try? FileHandle(forWritingTo: url)
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss"
        write("—— " + f.string(from: start) + " ——")
    }

    func write(_ s: String) {
        let t = Date().timeIntervalSince(start)
        queue.async { [handle] in
            guard let data = String(format: "%7.2f  %@\n", t, s).data(using: .utf8) else { return }
            try? handle?.write(contentsOf: data)
        }
    }
}
