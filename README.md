# YiDao 一刀 · cake everything

English | [中文](README.zh-CN.md)

Walk around anything with your iPhone, swipe across it, and it splits open. It's cake inside.

<table>
  <tr>
    <td><img src="docs/bottle.gif" width="360" alt="Cat scratcher bottle"></td>
    <td><img src="docs/house.gif" width="360" alt="Gingerbread house"></td>
  </tr>
  <tr>
    <td><img src="docs/cow.gif" width="360" alt="Cow plush"></td>
    <td><img src="docs/car.gif" width="360" alt="Cybertruck"></td>
  </tr>
</table>

All clips are screen recordings from a real iPhone. Scanning, modeling and cutting all run on the phone, with or without LiDAR.

## How to play

The app's interface is in Chinese; button names are given below.

1. Point at an object and tap 开始扫描 (Start scan).
2. Walk around it once. The small model in the middle of the screen fills in color where you've covered it.
3. Tap 扫好了 (Done). A dozen or so seconds later you can cut: swipe across it and it splits in two. Tap 复原 (Restore) to put it back together and cut again.

Small things on a table, big things on the floor, even a whole car.

## How it works

- **Tracking**: ARKit gives the camera pose for every frame. Depth comes from LiDAR, or from Depth Anything V2 (monocular depth) on phones without it.
- **A cuttable model first**: the app finds the main object, builds a mesh from silhouette carving plus depth voting, textures it from the photos, and fills in the patch of table it was hiding.
- **Then a detailed model**: during the scan it also takes a set of high-resolution photos for photogrammetry. iPhones with LiDAR use Apple's Object Capture; others use a hand-written Metal multi-view reconstruction ([`YiDao/MVS/`](YiDao/MVS): feature matching and bundle adjustment, PatchMatch depth maps, TSDF fusion, decimation, texturing).
- **Relocalization**: while you play, about once a second a camera frame is matched against the model's feature points, pulling back ARKit's slow drift.
- **The cut**: the swipe defines a cutting plane, the mesh is split in two, and the cut face is filled with 4–6 layers of randomly flavored cake.
- You can leave the app while the detailed model is still building. Even after closing it, open it again and tap 继续上次 (Continue last) to pick up where you left off.

## Building

You need a Mac, Xcode, [XcodeGen](https://github.com/yonaskolb/XcodeGen), and an iPhone on iOS 18 or later. The simulator can only replay recorded scans.

```bash
xcodegen generate
open YiDao.xcodeproj
```

Set `DEVELOPMENT_TEAM` in `project.yml` to your own team first.

Model files are not in the repo; add them as needed:

- **Monocular depth** (needed on phones without LiDAR): [`DepthAnythingV2SmallF16.mlpackage`](https://huggingface.co/apple/coreml-depth-anything-v2-small), placed at the path given in `project.yml`.
- **On-device shape refinement** (optional, the app works without it): convert [Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini) into four Core ML models with [`tools/ondevice/convert.py`](tools/ondevice/convert.py). That model's license has regional and commercial-use restrictions; read it before use.

## Support

If you enjoy YiDao and want to say thanks, tips are welcome and entirely optional: [WeChat Pay / Venmo](https://alanfeiyuchang.github.io/freefall-support/donate.html)
