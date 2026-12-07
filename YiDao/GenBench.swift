import CoreML
import Foundation
import QuartzCore

/// 手机上生成模型（见 Gen.swift）的四个网络各要多久、占多少内存。
/// `-mlBench YES` 启动就只跑这个，不开相机；`-mlUnits gpu|all|cpu` 换计算单元；结果写进日志（tools/device.sh pull 能拉回来）。
enum GenBench {
    static func footprint() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1e9 : 0
    }

    static func machine() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }

    static func array(_ shape: [Int], _ fill: (Int) -> Float) -> MLMultiArray {
        let a = try! MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        let p = a.dataPointer.bindMemory(to: Float.self, capacity: a.count)
        for i in 0..<a.count { p[i] = fill(i) }
        return a
    }

    static func run() {
        let units = Args.string("-mlUnits") ?? "gpu"
        let only = Args.string("-mlOnly")?.split(separator: ",").map(String.init)
        let rounds = Int(Args.float("-mlRounds") ?? 3)
        let free = Double(os_proc_available_memory()) / 1e9
        log(String(format: "测速：计算单元 %@，机型 %@，还能用的内存 %.1f GB，已占 %.2f GB", units, machine(), free, footprint()))
        let noise: (Int) -> Float = { i in Float((i &* 2654435761) % 2000) / 1000 - 1 }
        let feeds: [(String, [String: MLMultiArray])] = [
            ("enc", ["image": array([1, 3, 518, 518], noise)]),
            ("dit", ["x": array([1, 512, 64], noise), "t": array([1]) { _ in 0.5 }, "cond": array([1, 1370, 1536], noise), "guidance": array([1]) { _ in 5 }]),
            ("vae", ["latents": array([1, 512, 64], noise)]),
            ("geo", ["queries": array([1, 16384, 3], noise), "feats": array([1, 512, 1024], noise)]),
        ]
        var total = 0.0
        for (name, feed) in feeds where only?.contains(name) ?? true {
            autoreleasepool {
                guard let url = Gen.modelURL(name) else { log("测速：\(name) 没找到模型文件"); return }
                let t0 = CACurrentMediaTime()
                guard let model = try? MLModel(contentsOf: url, configuration: Gen.config(units)) else { log("测速：\(name) 装不上"); return }
                let load = CACurrentMediaTime() - t0
                let input = try! MLDictionaryFeatureProvider(dictionary: feed)
                var times: [Double] = []
                var sum: Float = 0
                for _ in 0..<rounds {
                    let t1 = CACurrentMediaTime()
                    guard let out = try? model.prediction(from: input), let a = out.featureValue(for: "out")?.multiArrayValue else { log("测速：\(name) 跑不了"); return }
                    times.append(CACurrentMediaTime() - t1)
                    sum = a[0].floatValue
                }
                let steady = times.dropFirst().min() ?? times[0]
                total += steady * (name == "dit" ? 5 : 1)
                log(String(format: "测速：%@ 装入 %.2f 秒，第一次 %.2f 秒，之后 %.3f 秒，占内存 %.2f GB（输出 %.3f）", name, load, times[0], steady, footprint(), sum))
            }
            log(String(format: "测速：放掉之后占 %.2f GB", footprint()))
        }
        log(String(format: "测速：看图 + 5 步生成 + 解码 + 查一批点合计 %.2f 秒（不含装入）", total))
        log("测速：完")
    }
}
