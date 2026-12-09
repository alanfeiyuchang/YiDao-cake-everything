import BackgroundTasks
import Foundation

/// App 在不在前台（GPU 只有前台能用，见 `MVS.GPU.run`）。场景状态变了由 ContentView 告诉它。
final class AppActive: @unchecked Sendable {
    static let shared = AppActive()
    private let cond = NSCondition()
    private var active = true

    var isActive: Bool { cond.lock(); defer { cond.unlock() }; return active }

    func set(_ on: Bool) {
        cond.lock()
        let changed = on != active
        active = on
        cond.broadcast()
        cond.unlock()
        if changed { log(on ? "App 回到前台" : "App 到后台了") }
    }

    /// 在后台就一直等到回前台（在后台线程调）。
    func wait() {
        cond.lock()
        var logged = false
        while !active {
            if !logged { logged = true; log("照片建模：在后台，GPU 那步等回到前台再接着算") }
            cond.wait()
        }
        cond.unlock()
    }
}

/// 照片建模的时候切走 App 也接着算：iOS 26 起的「继续处理」任务（系统在锁屏 / 灵动岛上显示进度条，用户能在那里停掉）。
/// 后台能用的只有 CPU（后台用 GPU 要另加一项权限，这台 Mac 的 Xcode 没登录账号，加不上）：
/// 对齐、贴图这些在后台照样跑，GPU 那几步（深度图、融合）等回到前台再接着跑。iOS 26 以前的系统什么都不做（切走就停，回来接着算）。
final class BackgroundWork: @unchecked Sendable {
    static let shared = BackgroundWork()
    private let lock = NSLock()
    private var task: AnyObject?
    private var fraction = 0.0
    private var running = false
    private var serial = 0

    /// 开始一段要在后台接着算的活（主线程调，App 必须在前台）。
    func begin() {
        guard #available(iOS 26.0, *), !Args.flag("-noBackground") else { return }
        lock.lock()
        if running { lock.unlock(); return }
        running = true
        fraction = 0
        serial += 1
        let id = "com.feiyuchang.yidao.model.\(serial)-\(UUID().uuidString.prefix(6))"
        lock.unlock()
        let ok = BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: nil) { [weak self] t in
            guard let self, let task = t as? BGContinuedProcessingTask else { t.setTaskCompleted(success: false); return }
            task.progress.totalUnitCount = 100
            task.expirationHandler = { [weak self] in
                log("后台建模：系统让停了")
                self?.lock.lock(); self?.task = nil; self?.lock.unlock()
                task.setTaskCompleted(success: false)
            }
            self.lock.lock()
            let still = self.running
            if still { self.task = task }
            task.progress.completedUnitCount = Int64(self.fraction * 100)
            self.lock.unlock()
            if !still { task.setTaskCompleted(success: true) }
        }
        guard ok else { log("后台建模：注册不上"); lock.lock(); running = false; lock.unlock(); return }
        let request = BGContinuedProcessingTaskRequest(identifier: id, title: tr("一刀：正在做精细模型"), subtitle: tr("可以先去别的 App，好了回来接着切"))
        request.strategy = .fail
        do {
            try BGTaskScheduler.shared.submit(request)
            log("后台建模：已登记，切走 App 也接着算")
        } catch {
            log("后台建模：系统没接（\(error.localizedDescription)），切走就停、回来接着算")
            lock.lock(); running = false; lock.unlock()
        }
    }

    /// 进度（0…1，哪个线程都行）。
    func update(_ f: Double, title: String? = nil) {
        guard #available(iOS 26.0, *) else { return }
        lock.lock()
        fraction = max(fraction, min(f, 1))
        let task = self.task as? BGContinuedProcessingTask
        let value = Int64(fraction * 100)
        lock.unlock()
        task?.progress.completedUnitCount = value
        if let title { task?.updateTitle(task?.title ?? "", subtitle: title) }
    }

    /// 算完了（或者不算了）。
    func end(success: Bool) {
        guard #available(iOS 26.0, *) else { return }
        lock.lock()
        let task = self.task as? BGContinuedProcessingTask
        self.task = nil
        let was = running
        running = false
        lock.unlock()
        guard was else { return }
        if let task {
            task.progress.completedUnitCount = 100
            task.setTaskCompleted(success: success)
        }
        log("后台建模：结束" + (success ? "" : "（没算成）"))
    }
}
