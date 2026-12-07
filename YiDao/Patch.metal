#include <metal_stdlib>
#include <RealityKit/RealityKit.h>
using namespace metal;

// 把「想让屏幕显示的颜色」（线性 sRGB）换成该交给渲染器的值。
// 量出来的两件事（模拟器里摆色块对着截图量的，tools 里 -toneTest YES 可以重量）：
//   1. 渲染器内部按 Display P3 的线性值算，而我们的贴图是原样塞进去的 sRGB，不换算的话颜色偏浓；
//   2. 自定义材质的输出最后还要过一道色调曲线（暗部压得多），不反过来的话整张相机画面偏暗。
// 这里先乘 sRGB→P3 的矩阵，再查表把那道曲线反过来。表是按 sqrt(亮度) 等分的 25 个点。
// 相机画面、补丁、碎块表面全走这一个函数，所以即使真机上那道曲线和这里量的有出入，它们之间也还是一致的。
static inline float untone(float y)
{
    const float lut[25] = { 0.00000, 0.00580, 0.01668, 0.03037, 0.04731, 0.06768, 0.09230, 0.12152, 0.15511, 0.19200, 0.23405, 0.28076, 0.33171, 0.38696, 0.45225, 0.52458, 0.60318, 0.69347, 0.79624, 0.91725, 1.05211, 1.22071, 1.43124, 1.68025, 1.99033 };
    float x = sqrt(clamp(y, 0.0, 1.0)) * 24.0;
    int i = min(int(x), 23);
    return mix(lut[i], lut[i + 1], x - float(i));
}

static inline half3 display(float3 c)
{
    float3 p3 = float3(dot(c, float3(0.8225, 0.1774, 0.0)),
                       dot(c, float3(0.0332, 0.9669, 0.0)),
                       dot(c, float3(0.0171, 0.0724, 0.9108)));
    return half3(float3(untone(p3.x), untone(p3.y), untone(p3.z)));
}

// 「抹掉真物体」用的材质：这块面上不画它自己，画的是「顺着视线穿过去，后面本来是什么」。
// 视线先和桌面求交，落在桌面贴图范围里就取桌面贴图（物体压住的那块已经补好了）；
// 落不到桌面上就取背景全景图（按一个固定半径的球来查）。
//
// 参数怎么塞进来的（CustomMaterial 只给一个 float4，其余借用几个标量）：
//   custom.value   = 桌面贴图中心 x、桌面高度、中心 z、贴图边长（米）
//   roughness      = 模式：0 罩在物体外面的壳（边缘按视角淡出），1 贴在桌面上的一片（透明度取贴图的 alpha）
//   metallic       = 背景球半径 ÷ 10
//   specular / clearcoat / clearcoatRoughness = 颜色增益 ÷ 2（跟着相机曝光变）
//   custom.texture = 桌面贴图（RGBA，A 是这一片的透明度）
//   baseColor.texture = 背景全景图（等距柱状）

constexpr sampler patchClamp(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler patchWrap(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear);

[[visible]]
void patchSurface(realitykit::surface_parameters params)
{
    auto geo = params.geometry();
    auto surf = params.surface();
    auto mc = params.material_constants();
    float4 table = params.uniforms().custom_parameter();
    float mode = mc.roughness_scale();
    float radius = mc.metallic_scale() * 10.0;
    float3 gain = float3(mc.specular_scale(), mc.clearcoat_scale(), mc.clearcoat_roughness_scale()) * 2.0;

    // 画什么只看视线，不看这块面自己在哪：视线从相机出发，方向就是这个像素的方向。
    // （不能用插值出来的面上位置——顶点被推到了远处，大三角形中间插值出来的位置是歪的。）
    float4x4 w2v = params.uniforms().world_to_view();
    float3x3 rot = float3x3(w2v[0].xyz, w2v[1].xyz, w2v[2].xyz);
    float3 P = -(transpose(rot) * w2v[3].xyz);
    float3 V = normalize(geo.view_direction());
    float3 d = -V;
    float t = (table.y - P.y) / min(d.y, -1e-4);
    float2 uv = (P.xz + d.xz * t - table.xz) / table.w + 0.5;

    half4 texel = half4(0);
    float alpha = 1.0;
    if (mode > 1.5) {
        // 调试：只出增益那个颜色，核对这种材质的颜色会不会被后处理改掉。
        texel = half4(1);
    } else if (mode > 0.5) {
        texel = params.textures().custom().sample(patchClamp, uv);
        alpha = d.y < -1e-4 ? float(texel.a) : 0.0;
    } else {
        bool onTable = false;
        if (d.y < -1e-4 && uv.x > 0.002 && uv.x < 0.998 && uv.y > 0.002 && uv.y < 0.998) {
            texel = params.textures().custom().sample(patchClamp, uv);
            // 贴图的 A = 这里是不是桌面（桌子外面的不是，改查背景）。
            onTable = texel.a > 0.5h;
        }
        if (!onTable) {
            // 背景：按方向查全景图。全景图的 A 里存着那个方向上的东西有多远（÷8 米），
            // 先按一个大概的半径查一次，拿到距离再查，来回几次，视差就对上了。
            float3 c = float3(table.x, table.y + 0.15, table.z);
            float3 oc = P - c;
            float b = dot(oc, d);
            float R = radius;
            for (int it = 0; it < 3; ++it) {
                float cc = dot(oc, oc) - R * R;
                float tt = -b + sqrt(max(b * b - cc, 0.0));
                float3 q = normalize(oc + d * max(tt, 0.0));
                float2 puv = float2(atan2(q.x, -q.z) / (2.0 * M_PI_F) + 0.5, acos(clamp(q.y, -1.0, 1.0)) / M_PI_F);
                texel = params.textures().base_color().sample(patchWrap, puv);
                R = max(float(texel.a) * 8.0, 0.3);
            }
        }
        // 壳的边缘（法线和视线快垂直的地方）淡出去，和真画面接上的那一圈才不是一条硬线。
        // 壳是两面都画的：视线穿进去、穿出来各算一层，颜色一样，透明度叠起来；
        // 只有贴着轮廓擦过去的视线两层都很淡——正好是想淡出的那一圈。
        float nv = abs(dot(normalize(geo.normal()), V));
        alpha = smoothstep(0.0, 0.3, nv);
    }
    surf.set_base_color(half3(0));
    surf.set_emissive_color(mode > 1.5 ? half3(gain) : display(float3(texel.rgb) * gain));
    surf.set_opacity(half(alpha * mc.opacity_scale()));
}

// 「照片」材质：贴图是什么颜色就出什么颜色，不受光、不做色调映射。相机画面的片子、切出来的碎块表面都用它。
// （系统自带的不受光材质会把颜色改掉一点——同一张贴图比这个更浓，补丁和相机画面就接不上了。所以凡是
//   颜色来自照片的东西，一律走自己写的着色器。）
//   specular / clearcoat / clearcoatRoughness = 颜色增益 ÷ 2
constexpr sampler photoSampler(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);

[[visible]]
void photoSurface(realitykit::surface_parameters params)
{
    auto mc = params.material_constants();
    float2 uv = params.geometry().uv0();
    half4 texel = params.textures().base_color().sample(photoSampler, uv);
    float3 gain = float3(mc.specular_scale(), mc.clearcoat_scale(), mc.clearcoat_roughness_scale()) * 2.0;
    params.surface().set_base_color(half3(0));
    params.surface().set_emissive_color(display(float3(texel.rgb) * gain));
    params.surface().set_opacity(half(mc.opacity_scale()));
}

// 切面：蛋糕。所有东西都当成是蛋糕做的——一层蛋糕胚、一层奶油，叠 4～6 层，顶上一层糖霜。
// 不用贴图，直接按「这一点在整样东西里的位置」算颜色：层是按高度分的，气孔、果粒是三维的花纹，
// 所以横着切、竖着切、斜着切、切了再切，露出来的都接得上。
//   uv0.x          = 这一点在整样东西里的高度（0 = 贴着桌面，1 = 顶）
//   custom.value   = xyz：这块碎块的原点在整样东西里的位置（米，相对物体中心）；w：这样东西的随机数（决定是哪种蛋糕）
//   specular / clearcoat / clearcoatRoughness = 颜色增益 ÷ 2（跟着相机曝光变）
static inline float cakeHash(float n) { return fract(sin(n * 12.9898 + 4.1414) * 43758.5453); }

static inline float cakeHash3(float3 p)
{
    p = fract(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

static inline float cakeNoise(float3 x)
{
    float3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    float a = mix(mix(cakeHash3(i), cakeHash3(i + float3(1, 0, 0)), f.x), mix(cakeHash3(i + float3(0, 1, 0)), cakeHash3(i + float3(1, 1, 0)), f.x), f.y);
    float b = mix(mix(cakeHash3(i + float3(0, 0, 1)), cakeHash3(i + float3(1, 0, 1)), f.x), mix(cakeHash3(i + float3(0, 1, 1)), cakeHash3(i + float3(1, 1, 1)), f.x), f.y);
    return mix(a, b, f.z);
}

// 一款蛋糕的配方。颜色都是 sRGB。
struct CakeRecipe {
    float3 spongeA;     // 蛋糕胚
    float3 spongeB;     // 第二种蛋糕胚（一层隔一层的时候用）
    float3 cream;       // 夹层和顶上的奶油
    float3 jam;         // 夹在奶油中间的那一道（果酱 / 巧克力酱 / 红豆）
    float3 bits;        // 蛋糕胚里的小颗粒
    float layers;       // 多少层蛋糕胚
    float creamPart;    // 每层里奶油占多厚
    int scheme;         // 0 一种蛋糕胚到底，1 两种一层隔一层，2 彩虹
    float jamAmount;    // 有没有那一道（0 没有，1 有）
    float bitsAmount;   // 蛋糕胚里有没有颗粒
    float fruitAmount;  // 奶油里夹不夹水果片
};

static inline CakeRecipe cakeRecipe(float seed)
{
    const float3 vanilla = float3(0.96, 0.85, 0.60), choco = float3(0.36, 0.21, 0.14), velvet = float3(0.64, 0.13, 0.14);
    const float3 matcha = float3(0.62, 0.70, 0.38), pink = float3(0.96, 0.72, 0.72), ube = float3(0.62, 0.48, 0.72);
    const float3 mocha = float3(0.74, 0.54, 0.34), lemon = float3(0.98, 0.90, 0.56), crepe = float3(0.95, 0.80, 0.50);
    const float3 white = float3(0.99, 0.97, 0.93), cheese = float3(0.99, 0.94, 0.80), ganache = float3(0.27, 0.15, 0.10);
    const float3 pinkCream = float3(0.99, 0.84, 0.85), matchaCream = float3(0.82, 0.88, 0.66);
    const float3 strawberry = float3(0.82, 0.12, 0.16), blueberry = float3(0.30, 0.20, 0.50), mango = float3(0.98, 0.68, 0.14);
    const float3 cherry = float3(0.55, 0.05, 0.12), redBean = float3(0.45, 0.16, 0.14);

    CakeRecipe c;
    c.spongeA = vanilla; c.spongeB = choco; c.cream = white; c.jam = strawberry; c.bits = choco;
    c.scheme = 0; c.jamAmount = 0.0; c.bitsAmount = 0.0; c.fruitAmount = 0.0;
    float r1 = cakeHash(seed + 1.0), r2 = cakeHash(seed + 2.0), r3 = cakeHash(seed + 3.0);
    c.layers = 4.0 + floor(r1 * 2.999);        // 4～6 层（用户定的：层数不用多）
    c.creamPart = 0.30 + 0.12 * r2;
    int kind = int(cakeHash(seed + 4.0) * 13.999);
    switch (kind) {
        case 0:  c.jamAmount = 1.0; c.fruitAmount = 1.0; break;                                             // 草莓奶油蛋糕
        case 1:  c.spongeA = choco; c.cream = r3 < 0.5 ? white : ganache; c.bits = white; break;            // 巧克力
        case 2:  c.spongeA = velvet; c.cream = cheese; break;                                               // 红丝绒
        case 3:  c.spongeA = matcha; c.cream = r3 < 0.5 ? white : matchaCream; c.jam = redBean; c.jamAmount = 1.0; break;   // 抹茶红豆
        case 4:  c.spongeA = choco; c.jam = cherry; c.jamAmount = 1.0; c.fruitAmount = 1.0; break;          // 黑森林
        case 5:  c.scheme = 2; c.layers = 6.0; c.bits = white; break;                                       // 彩虹
        case 6:  c.spongeA = mocha; c.cream = cheese; c.jam = ganache; c.jamAmount = 1.0; break;            // 提拉米苏
        case 7:  c.spongeA = ube; break;                                                                    // 紫薯
        case 8:  c.scheme = 1; c.cream = r3 < 0.5 ? white : ganache; break;                                 // 香草 / 巧克力一层隔一层
        case 9:  c.spongeA = pink; c.cream = r3 < 0.5 ? white : pinkCream; c.jam = strawberry; c.jamAmount = 1.0; break;    // 草莓
        case 10: c.spongeA = lemon; c.jam = blueberry; c.jamAmount = 1.0; c.bits = blueberry; c.bitsAmount = 1.0; break;    // 柠檬蓝莓
        case 11: c.spongeA = crepe; c.creamPart = 0.45; c.jam = mango; c.jamAmount = r3 < 0.5 ? 1.0 : 0.0; break;  // 芒果（原来是千层，层数也收到 4～6）
        case 12: c.spongeA = r3 < 0.5 ? matcha : choco; c.creamPart = 0.45; break;       // 抹茶 / 巧克力（原来是千层，层数也收到 4～6）
        default: c.bitsAmount = 1.0; c.jam = mango; c.fruitAmount = 1.0; break;                             // 香草巧克力豆
    }
    return c;
}

[[visible]]
void capSurface(realitykit::surface_parameters params)
{
    auto mc = params.material_constants();
    auto geo = params.geometry();
    float4 cp = params.uniforms().custom_parameter();
    float seed = cp.w;
    float3 q = geo.model_position() + cp.xyz;   // 在整样东西里的位置（米）
    float h = geo.uv0().x;
    CakeRecipe c = cakeRecipe(seed);
    float top = 0.05 + 0.03 * cakeHash(seed + 5.0);   // 顶上那层奶油多厚

    // 层不是笔直的：手抹的奶油总有点高低。层越多起伏越小（千层很平）。
    float wob = (cakeNoise(float3(q.x, 0.0, q.z) * 55.0) - 0.5) * 0.9 + (cakeNoise(q * 23.0 + 7.0) - 0.5) * 0.6;
    float hh = h + wob * 0.10 / c.layers;

    float3 col;
    float gloss = 0.0;
    if (hh > 1.0 - top) {
        col = c.cream * (0.97 + 0.05 * cakeNoise(q * 160.0));
        gloss = 1.0;
    } else {
        float x = clamp(hh / (1.0 - top), 0.0, 0.9999) * c.layers;
        float li = floor(x), f = x - li;
        float spongeEnd = 1.0 - c.creamPart;
        if (f < spongeEnd) {
            float3 base = c.spongeA;
            if (c.scheme == 1 && fmod(li, 2.0) > 0.5) { base = c.spongeB; }
            if (c.scheme == 2) {
                // 彩虹：从下到上 紫 蓝 绿 黄 橙 红。
                float t = li / max(c.layers - 1.0, 1.0);
                base = clamp(0.60 + 0.36 * cos(6.28318 * (float3(0.78, 0.45, 0.12) - t * 0.80)), 0.0, 1.0);
            }
            // 蛋糕胚的质地：细细的颗粒感，加零星几个小气孔。
            float grain = cakeNoise(q * 900.0) * 0.5 + cakeNoise(q * 420.0) * 0.3 + cakeNoise(q * 150.0) * 0.2;
            float holes = smoothstep(0.70, 0.82, cakeNoise(q * 520.0) * 0.65 + cakeNoise(q * 260.0) * 0.35);
            // 每层蛋糕胚上下两个面烤得深一点。
            float crust = smoothstep(0.0, 0.12, f) * smoothstep(0.0, 0.12, spongeEnd - f);
            col = base * (0.90 + 0.16 * grain) * mix(0.84, 1.0, crust) * (1.0 - 0.16 * holes);
            if (c.bitsAmount > 0.5) {
                float chip = cakeNoise(q * 210.0 + 3.0);
                col = mix(col, c.bits, smoothstep(0.76, 0.80, chip));
            }
            if (c.scheme == 2) {
                // 彩虹蛋糕里的彩色糖粒。
                float3 cell = floor(q * 650.0);
                float pick = cakeHash3(cell);
                if (pick > 0.95) { col = mix(col, float3(0.99, 0.97, 0.92), 0.8); }
            }
        } else {
            float g = (f - spongeEnd) / c.creamPart;   // 0…1 穿过这层奶油
            col = c.cream * (0.96 + 0.06 * cakeNoise(q * 180.0));
            gloss = 1.0;
            if (c.jamAmount > 0.5) {
                float mid = abs(g - 0.5 + (cakeNoise(q * 60.0) - 0.5) * 0.22);
                float band = 1.0 - smoothstep(0.07, 0.14, mid);
                col = mix(col, c.jam * (0.85 + 0.3 * cakeNoise(q * 240.0)), band);
            }
            if (c.fruitAmount > 0.5) {
                // 水果片：奶油里隔一段一块，切开是一个个小圆。
                float blob = cakeNoise(float3(q.x * 75.0, li * 3.7 + seed, q.z * 75.0));
                float inside = smoothstep(0.64, 0.70, blob) * smoothstep(0.05, 0.22, g) * smoothstep(0.05, 0.22, 1.0 - g);
                float3 fruitColor = mix(c.jam, float3(1.0, 0.90, 0.86), smoothstep(0.78, 0.92, blob) * 0.7);
                col = mix(col, fruitColor, inside);
            }
            // 奶油贴着蛋糕胚的地方渗进去一点，不是一条硬线。
            col *= mix(0.94, 1.0, smoothstep(0.0, 0.14, g) * smoothstep(0.0, 0.14, 1.0 - g));
        }
    }

    // 一盏固定的光：碎块翻滚时切面的明暗跟着变，才看得出是个面。奶油带一点反光。
    float3 n = normalize(geo.normal());
    float3 L = normalize(float3(0.45, 1.0, 0.35));
    float ndl = max(dot(n, L), 0.0);
    float shade = 0.66 + 0.34 * ndl;
    float3 V = normalize(geo.view_direction());
    float spec = pow(max(dot(n, normalize(L + V)), 0.0), 24.0) * 0.08 * gloss;
    float3 lin = pow(clamp(col, 0.0, 1.0), float3(2.2)) * shade + spec;
    float3 gain = float3(mc.specular_scale(), mc.clearcoat_scale(), mc.clearcoat_roughness_scale()) * 2.0;
    params.surface().set_base_color(half3(0));
    params.surface().set_emissive_color(display(lin * gain));
    params.surface().set_opacity(half(1.0));
}

// 抹除补丁的顶点：沿着视线推到几十米外（屏幕上的位置不变，只是深度变得很远）。
// 这样它永远在所有虚拟的东西后面——碎块一开始就待在壳里面，壳要是按原位置画会把碎块挡住。
// 透明的东西也写深度，所以两种补丁要分开两层放：地面那一片更远，壳在它前面，谁也不挡谁。
static inline void pushFar(realitykit::geometry_parameters params, float distance)
{
    auto geo = params.geometry();
    float4x4 m2v = params.uniforms().model_to_view();
    float3 pm = geo.model_position();
    float4 pv = m2v * float4(pm, 1.0);
    // 按深度（不是按距离）推：推完整片都在同一个深度上，大三角形中间也不会鼓到别的层前面去。
    float k = distance / max(-pv.z, 0.01);
    float3 offView = pv.xyz * (k - 1.0);
    float3x3 r = float3x3(m2v[0].xyz, m2v[1].xyz, m2v[2].xyz);
    geo.set_custom_attribute(float4(geo.world_position(), 1.0));
    geo.set_model_position_offset(transpose(r) * offView);
}

[[visible]]
void patchGeometry(realitykit::geometry_parameters params) { pushFar(params, 30.0); }

[[visible]]
void patchGeometryFar(realitykit::geometry_parameters params) { pushFar(params, 40.0); }

// 高亮：物体轮廓上一圈光（法线和视线越垂直越亮），中间是透的。
//   specular / clearcoat / clearcoatRoughness = 颜色 ÷ 2，opacity = 强度
[[visible]]
void rimSurface(realitykit::surface_parameters params)
{
    auto mc = params.material_constants();
    auto geo = params.geometry();
    float3 color = float3(mc.specular_scale(), mc.clearcoat_scale(), mc.clearcoat_roughness_scale()) * 2.0;
    float nv = abs(dot(normalize(geo.normal()), normalize(geo.view_direction())));
    // 只亮轮廓那一圈：正对着镜头的面几乎不画，不然整样东西像罩了个玻璃罩。
    float rim = smoothstep(0.45, 0.95, 1.0 - nv);
    params.surface().set_base_color(half3(0));
    params.surface().set_emissive_color(half3(color * 1.8));
    params.surface().set_opacity(half(saturate(rim * 1.2 + 0.015) * mc.opacity_scale()));
}

// 碎块底下的一团影子：中间黑、往外淡出的圆。
[[visible]]
void shadowSurface(realitykit::surface_parameters params)
{
    float2 uv = params.geometry().uv0() * 2.0 - 1.0;
    float a = 1.0 - smoothstep(0.2, 1.0, length(uv));
    params.surface().set_base_color(half3(0));
    params.surface().set_emissive_color(half3(0));
    params.surface().set_opacity(half(a * a * params.material_constants().opacity_scale()));
}

// 罩在东西上的一层半透明浅色薄膜：正对镜头的地方淡淡一层，轮廓那一圈稍微实一点（看得出形状，又不挡住东西本身）。
static inline float filmAlpha(float3 normal, float3 view)
{
    float nv = abs(dot(normalize(normal), normalize(view)));
    return 0.26 + 0.34 * smoothstep(0.35, 1.0, 1.0 - nv);
}

// 扫描时的覆盖视图：扫到的地方罩一层薄膜。贴图坐标 x 的整数部分（÷2）是颜色编号：
//   0 = 桌面 / 地面（很淡的一层薄荷色），1…7 = 各样东西（每样一种浅色）。
[[visible]]
void overlaySurface(realitykit::surface_parameters params)
{
    auto geo = params.geometry();
    float idx = floor(geo.uv0().x * 0.5 + 0.001);
    const float3 palette[8] = {
        float3(0.72, 1.00, 0.92), float3(1.00, 0.80, 0.58), float3(0.64, 0.82, 1.00), float3(1.00, 0.70, 0.86),
        float3(1.00, 0.94, 0.62), float3(0.82, 0.74, 1.00), float3(1.00, 0.70, 0.64), float3(0.80, 1.00, 0.66)
    };
    int i = clamp(int(idx), 0, 7);
    // uv0.y：桌面那一层在边上淡出去用的（东西的薄膜恒为 1）。
    float a = (i == 0 ? 0.2 : filmAlpha(geo.normal(), geo.view_direction())) * saturate(geo.uv0().y);
    params.surface().set_base_color(half3(0));
    params.surface().set_emissive_color(half3(palette[i]));
    params.surface().set_opacity(half(a * params.material_constants().opacity_scale()));
}

// 玩的时候挑东西用的同一种薄膜，一样东西一个颜色。
//   specular / clearcoat / clearcoatRoughness = 颜色 ÷ 2，opacity = 强度
[[visible]]
void tintSurface(realitykit::surface_parameters params)
{
    auto mc = params.material_constants();
    auto geo = params.geometry();
    float3 color = float3(mc.specular_scale(), mc.clearcoat_scale(), mc.clearcoat_roughness_scale()) * 2.0;
    params.surface().set_base_color(half3(0));
    params.surface().set_emissive_color(half3(color));
    params.surface().set_opacity(half(saturate(filmAlpha(geo.normal(), geo.view_direction()) * mc.opacity_scale())));
}
