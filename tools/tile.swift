// 把几张图横着拼成一张：tile <输出.png> <图…>（tools/dumpsheet.sh 用）。
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
let args = CommandLine.arguments
let imgs = args[2...].map { p -> CGImage in CGImageSourceCreateImageAtIndex(CGImageSourceCreateWithURL(URL(fileURLWithPath: p) as CFURL, nil)!, 0, nil)! }
let w = imgs.map(\.width).reduce(0, +), h = imgs.map(\.height).max()!
let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
var x = 0
for i in imgs { ctx.draw(i, in: CGRect(x: x, y: h - i.height, width: i.width, height: i.height)); x += i.width }
let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[1]) as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(dst, ctx.makeImage()!, nil)
CGImageDestinationFinalize(dst)
