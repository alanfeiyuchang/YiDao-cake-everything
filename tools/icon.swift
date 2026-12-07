// 画应用图标（1024×1024，不透明，圆角由系统裁）：深色底上一个圆，被一刀斜着劈成两半、错开一点。
//   swift tools/icon.swift YiDao/Assets.xcassets/AppIcon.appiconset/icon.png
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let size = 1024
let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "icon.png"
let space = CGColorSpace(name: CGColorSpace.sRGB)!
let ctx = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0, space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
func color(_ hex: UInt32, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: space, components: [CGFloat((hex >> 16) & 255) / 255, CGFloat((hex >> 8) & 255) / 255, CGFloat(hex & 255) / 255, a])!
}

// 底：深墨色，左上略亮。
let bg = CGGradient(colorsSpace: space, colors: [color(0x2E313B), color(0x101116)] as CFArray, locations: [0, 1])!
ctx.drawRadialGradient(bg, startCenter: CGPoint(x: 330, y: 760), startRadius: 0, endCenter: CGPoint(x: 512, y: 512), endRadius: 820, options: [.drawsAfterEndLocation])

// 刀的方向：左下到右上。
let angle = CGFloat(38) * .pi / 180
let dir = CGPoint(x: cos(angle), y: sin(angle)), nor = CGPoint(x: -sin(angle), y: cos(angle))
let center = CGPoint(x: 512, y: 512)
let radius: CGFloat = 285
let slide: CGFloat = 46, gap: CGFloat = 26

// 两半：各自裁成半个圆，沿刀口错开、再分开一条缝。
for side in [CGFloat(1), -1] {
    ctx.saveGState()
    ctx.translateBy(x: (dir.x * slide + nor.x * gap) * side, y: (dir.y * slide + nor.y * gap) * side)
    let far: CGFloat = 2000
    let half = CGMutablePath()
    half.move(to: CGPoint(x: center.x - dir.x * far, y: center.y - dir.y * far))
    half.addLine(to: CGPoint(x: center.x + dir.x * far, y: center.y + dir.y * far))
    half.addLine(to: CGPoint(x: center.x + dir.x * far + nor.x * far * side, y: center.y + dir.y * far + nor.y * far * side))
    half.addLine(to: CGPoint(x: center.x - dir.x * far + nor.x * far * side, y: center.y - dir.y * far + nor.y * far * side))
    half.closeSubpath()
    ctx.addPath(half)
    ctx.clip()
    let disc = CGGradient(colorsSpace: space, colors: [color(0xFFF8EC), color(0xE9DFCF)] as CFArray, locations: [0, 1])!
    ctx.addEllipse(in: CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2))
    ctx.clip()
    ctx.drawLinearGradient(disc, start: CGPoint(x: 360, y: 800), end: CGPoint(x: 680, y: 230), options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    ctx.restoreGState()
}

// 刀光：两头尖的一道，外红里白。
func streak(length: CGFloat, width: CGFloat) -> CGPath {
    let a = CGPoint(x: center.x - dir.x * length / 2, y: center.y - dir.y * length / 2)
    let b = CGPoint(x: center.x + dir.x * length / 2, y: center.y + dir.y * length / 2)
    let p = CGMutablePath()
    p.move(to: a)
    p.addQuadCurve(to: b, control: CGPoint(x: center.x + nor.x * width, y: center.y + nor.y * width))
    p.addQuadCurve(to: a, control: CGPoint(x: center.x - nor.x * width, y: center.y - nor.y * width))
    return p
}
ctx.setShadow(offset: .zero, blur: 46, color: color(0xFF3B2F, 0.85))
ctx.addPath(streak(length: 940, width: 30))
ctx.setFillColor(color(0xFF4A3A))
ctx.fillPath()
ctx.setShadow(offset: .zero, blur: 0, color: nil)
ctx.addPath(streak(length: 860, width: 11))
ctx.setFillColor(color(0xFFF3E6))
ctx.fillPath()

let image = ctx.makeImage()!
let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: out) as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(dst, image, nil)
CGImageDestinationFinalize(dst)
print("wrote \(out)")
