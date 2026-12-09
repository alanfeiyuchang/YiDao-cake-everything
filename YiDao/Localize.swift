import Foundation

// 界面文字跟着手机的系统语言走（设置 → 一刀 → 语言 也能单独改）。
// 代码里写的是中文原文，原文就是查表的键；英文在 Localizable.xcstrings 里，系统语言既不是中文也不是英文时用英文。
// 只给用户看的字过 tr()；日志照旧写中文。

/// 按中文原文查当前语言的说法；表里没有就原样返回。
func tr(_ key: String) -> String {
    Bundle.main.localizedString(forKey: key, value: key, table: nil)
}

/// 先翻译格式串再填数（格式串本身是键，比如 "范围 %.1f 米见方"）。
func tr(_ key: String, _ args: CVarArg...) -> String {
    String(format: tr(key), arguments: args)
}

/// 建模进度：「快速版 对齐照片 37%」这种拼出来的（有的从电脑那边传回来），拆开逐段翻：
/// 可选的版本名 + 步骤名 + 可选的百分比。
func trStage(_ s: String) -> String {
    var rest = s.trimmingCharacters(in: .whitespaces)
    var head = "", tail = ""
    for name in ["快速版", "完整版"] where rest.hasPrefix(name) {
        head = tr(name)
        rest = String(rest.dropFirst(name.count)).trimmingCharacters(in: .whitespaces)
    }
    if let r = rest.range(of: #"\s*\d+%$"#, options: .regularExpression) {
        tail = rest[r].trimmingCharacters(in: .whitespaces)
        rest = String(rest[..<r.lowerBound])
    }
    return [head, rest.isEmpty ? "" : tr(rest), tail].filter { !$0.isEmpty }.joined(separator: " ")
}
