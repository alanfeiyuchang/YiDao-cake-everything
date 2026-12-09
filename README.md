# 一刀 YiDao · cake everything

拿手机绕着一样东西转一圈，划一刀，切开里面是蛋糕。

Walk around anything with your iPhone, swipe across it, and it splits open — it's cake inside.

<table>
  <tr>
    <td><img src="docs/bottle.gif" width="360" alt="猫抓板"></td>
    <td><img src="docs/house.gif" width="360" alt="姜饼屋"></td>
  </tr>
  <tr>
    <td><img src="docs/cow.gif" width="360" alt="奶牛玩偶"></td>
    <td><img src="docs/car.gif" width="360" alt="Cybertruck"></td>
  </tr>
</table>

以上都是 iPhone 实机录屏。从扫描、建模到切开，全在手机上算，有没有激光雷达都能用。

## 怎么玩

1. 对准一样东西，点「开始扫描」。
2. 拿着手机绕它走一圈。屏幕中间的小模型会把拍到的地方上色。
3. 点「扫好了」，十几秒后就能切：手指划过它，一刀两断。点「复原」拼回去，可以接着切。

桌上的小东西、地上的大件都行，一整辆车也可以。

## 它是怎么做的

- **定位**：ARKit 给出每一帧相机的位置。深度来自激光雷达；没有激光雷达就用 Depth Anything V2 估单目深度。
- **先出一个能切的模型**：认出主物件，用轮廓雕刻加深度投票建出网格，再拿照片贴图，把桌面上它挡住的地方补上。
- **再换上精细模型**：扫描时另拍一组高清照片做照片建模。有激光雷达的 iPhone 用苹果的 Object Capture；没有的用自己写的 Metal 多视角重建（[`YiDao/MVS/`](YiDao/MVS)：特征匹配与平差、PatchMatch 深度图、TSDF 融合、减面、贴图）。
- **镜头对模型**：玩的时候每秒拿一帧画面和模型的特征点对一次，把 ARKit 慢慢漂掉的位置拉回来。
- **切开**：按手指划过的线算出切面，把网格劈成两半，切口填上 4 到 6 层随机口味的蛋糕。
- 精细模型算到一半可以切走 App；把 App 关掉，之后再打开，点「继续上次」也能接着切。

## 编译

需要 Mac、Xcode、[XcodeGen](https://github.com/yonaskolb/XcodeGen)，以及一台 iOS 18 以上的 iPhone。模拟器只能回放录好的扫描。

```bash
xcodegen generate
open YiDao.xcodeproj
```

先把 `project.yml` 里的 `DEVELOPMENT_TEAM` 换成你自己的。

模型文件不在仓库里，按需要另外放：

- **单目深度**（没有激光雷达的手机要用）：[`DepthAnythingV2SmallF16.mlpackage`](https://huggingface.co/apple/coreml-depth-anything-v2-small)，放到 `project.yml` 里写的路径。
- **手机上生成精修形状**（可选，不放也能用）：[Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini) 用 [`tools/ondevice/convert.py`](tools/ondevice/convert.py) 转成四个 Core ML 模型。这个模型的许可有地区和商用限制，用之前请先看它的许可条款。

## 打赏

如果你喜欢一刀，想说声谢谢，欢迎打赏，完全自愿：[微信支付 / Venmo](https://alanfeiyuchang.github.io/freefall-support/donate.html)
