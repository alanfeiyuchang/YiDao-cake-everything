import Foundation
import SceneKit
import AppKit

// view <model.usdz|obj> <out.png> [elevDeg] [upAxis x|y|z|-x…] : 5 views in a row
let a = CommandLine.arguments
let scene = try SCNScene(url: URL(fileURLWithPath: a[1]), options: [.checkConsistency: false])
let elev = a.count > 3 ? Float(a[3])! : 20
let up = a.count > 4 ? a[4] : "y"
let holder = SCNNode()
for c in scene.rootNode.childNodes { holder.addChildNode(c) }
let pivot = SCNNode(); pivot.addChildNode(holder); scene.rootNode.addChildNode(pivot)
switch up {
case "x": pivot.eulerAngles = SCNVector3(0, 0, CGFloat.pi / 2)
case "-x": pivot.eulerAngles = SCNVector3(0, 0, -CGFloat.pi / 2)
case "z": pivot.eulerAngles = SCNVector3(-CGFloat.pi / 2, 0, 0)
case "-z": pivot.eulerAngles = SCNVector3(CGFloat.pi / 2, 0, 0)
case "-y": pivot.eulerAngles = SCNVector3(CGFloat.pi, 0, 0)
default: break
}
let (lo, hi) = pivot.boundingBox
let (c, r) = pivot.boundingSphere
print("bbox", lo, hi, "radius", r)
scene.rootNode.enumerateHierarchy { n, _ in
    n.geometry?.materials.forEach { $0.lightingModel = .constant; $0.isDoubleSided = true }
}
let cam = SCNCamera(); cam.fieldOfView = 30; cam.zNear = Double(r) * 0.01; cam.zFar = Double(r) * 100
let camNode = SCNNode(); camNode.camera = cam; scene.rootNode.addChildNode(camNode)
let renderer = SCNRenderer(device: MTLCreateSystemDefaultDevice(), options: nil)
renderer.scene = scene; renderer.pointOfView = camNode
scene.background.contents = NSColor(white: 0.93, alpha: 1)
let W = 480, H = 600
let angles: [(Float, Float)] = [(0, elev), (90, elev), (180, elev), (270, elev), (45, 60)]
let sheet = NSImage(size: NSSize(width: W * angles.count, height: H))
sheet.lockFocus()
for (i, (az, el)) in angles.enumerated() {
    let d = Float(r) * 4.2
    let e = el * .pi / 180, z = az * .pi / 180
    let centre = pivot.convertPosition(c, to: nil)
    camNode.position = SCNVector3(CGFloat(Float(centre.x) + d * cos(e) * sin(z)), CGFloat(Float(centre.y) + d * sin(e)), CGFloat(Float(centre.z) + d * cos(e) * cos(z)))
    camNode.look(at: centre)
    let img = renderer.snapshot(atTime: 0, with: CGSize(width: W, height: H), antialiasingMode: .multisampling4X)
    img.draw(in: NSRect(x: i * W, y: 0, width: W, height: H))
}
sheet.unlockFocus()
let rep = NSBitmapImageRep(data: sheet.tiffRepresentation!)!
try rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: a[2]))
