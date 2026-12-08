/// 本机多视角重建的 GPU 程序（运行时编译：手机和 Mac 同一份，不用另外的 .metal 文件）。
extension MVS {
    static let metalSource = #"""
#include <metal_stdlib>
using namespace metal;

struct Cam { float3x3 K; float3x3 Kinv; float3x3 R; float3 t; float3 C; float2 size; float2 pad; };
struct Params { uint width, height, ref, nsrc; uint src[8]; uint color, iteration, seed, minAgree; uint geom; float costMax; uint npx; float relDepth; float3 lo; float3 hi; };

constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);

inline uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
inline float rnd(thread uint &s) { s = s * 1664525u + 1013904223u; return float(s >> 8) * (1.0 / 16777216.0); }

// 视线和主物件范围的交段（视线方向的光轴分量是 1，所以 t 就是深度）。
inline bool boxRange(constant Cam &c, float2 px, float3 lo, float3 hi, thread float &t0, thread float &t1) {
    float3 d = transpose(c.R) * (c.Kinv * float3(px, 1));
    float3 inv = 1.0 / d;
    float3 a = (lo - c.C) * inv, b = (hi - c.C) * inv;
    float3 mn = min(a, b), mx = max(a, b);
    t0 = max(max(mn.x, mn.y), max(mn.z, 0.03));
    t1 = min(min(mx.x, mx.y), mx.z);
    return t1 > t0 * 1.001;
}

// 参照窗口：6×6 个点（间隔 2 像素），双边权重。
struct Win { half v[36]; half w[36]; float sw, mr, vr; };

inline void makeWin(texture2d_array<float> img, uint ref, int2 p, uint W, uint H, thread Win &win) {
    float c = img.read(uint2(p), ref).r;
    float sw = 0, s1 = 0, s2 = 0;
    int k = 0;
    for (int dy = -5; dy <= 5; dy += 2) {
        for (int dx = -5; dx <= 5; dx += 2) {
            int2 q = clamp(p + int2(dx, dy), int2(0), int2(W - 1, H - 1));
            float v = img.read(uint2(q), ref).r;
            float d = v - c;
            float w = exp(-float(dx * dx + dy * dy) / 32.0 - d * d / (2.0 * 0.08 * 0.08));
            win.v[k] = half(v); win.w[k] = half(w);
            sw += w; s1 += w * v; s2 += w * v * v;
            k++;
        }
    }
    win.sw = sw; win.mr = s1 / sw; win.vr = max(s2 / sw - win.mr * win.mr, 0.0);
}

// 一个平面猜测（参照相机坐标里的法线 n、像素 p 处的深度 d）在所有参照照片里的代价：取最好的几张的平均（防遮挡）。
inline float planeCost(texture2d_array<float> img, constant Cam *cams, constant Params &P, int2 p, float3 n, float d, thread const Win &win, device const float4 *prev) {
    if (win.vr < 1e-5) return 1.2;          // 参照窗口没纹理：说不准
    constant Cam &r = cams[P.ref];
    float3 X0 = d * (r.Kinv * float3(float2(p), 1));
    float dp = dot(n, X0);
    if (abs(dp) < 1e-6) return 2.0;
    float c[8];
    uint m = P.nsrc;
    float3 Xw = transpose(r.R) * (X0 - r.t);
    for (uint s = 0; s < m; s++) {
        constant Cam &q = cams[P.src[s]];
        float3x3 Rrs = q.R * transpose(r.R);
        float3 trs = q.t - Rrs * r.t;
        float3x3 H = q.K * (Rrs + float3x3(trs * n.x, trs * n.y, trs * n.z) * (1.0 / dp)) * r.Kinv;
        float s1 = 0, s2 = 0, s12 = 0;
        int k = 0;
        bool bad = false;
        for (int dy = -5; dy <= 5 && !bad; dy += 2) {
            for (int dx = -5; dx <= 5; dx += 2) {
                float3 h = H * float3(float(p.x + dx), float(p.y + dy), 1);
                if (h.z <= 1e-6) { bad = true; break; }
                float2 uv = h.xy / h.z;
                if (uv.x < 0 || uv.y < 0 || uv.x > q.size.x - 1 || uv.y > q.size.y - 1) { bad = true; break; }
                float v = img.sample(lin, (uv + 0.5) / q.size, P.src[s]).r;
                float w = float(win.w[k]);
                s1 += w * v; s2 += w * v * v; s12 += w * v * float(win.v[k]);
                k++;
            }
        }
        if (bad) { c[s] = 2.0; continue; }
        float ms = s1 / win.sw;
        float vs = max(s2 / win.sw - ms * ms, 0.0);
        float cov = s12 / win.sw - ms * win.mr;
        float ncc = vs < 1e-6 ? -1.0 : cov / sqrt(win.vr * vs);
        c[s] = clamp(1.0 - ncc, 0.0, 2.0);
        if (P.geom != 0) {
            // 几何一致：这个点投到参照照片里，那张上一轮的深度反投回来，离原像素多远（ACMM 的做法）。
            float ge = 3.0;
            float3 xs = q.K * (q.R * Xw + q.t);
            if (xs.z > 0) {
                int2 u = int2(round(xs.xy / xs.z));
                if (u.x >= 0 && u.y >= 0 && u.x < int(P.width) && u.y < int(P.height)) {
                    float4 ps = prev[P.src[s] * P.npx + uint(u.y) * P.width + uint(u.x)];
                    if (ps.w > 0) {
                        float3 Xs = ps.w * (q.Kinv * float3(float2(u), 1));
                        float3 back = r.K * (r.R * (transpose(q.R) * (Xs - q.t)) + r.t);
                        if (back.z > 0) ge = min(length(back.xy / back.z - float2(p)), 3.0);
                    }
                }
            }
            c[s] += 0.2 * ge;
        }
    }
    // 取最好的 k 张
    uint best = min(m, 3u);
    float sum = 0;
    for (uint i = 0; i < best; i++) {
        uint bi = i;
        for (uint j = i + 1; j < m; j++) if (c[j] < c[bi]) bi = j;
        float tmp = c[i]; c[i] = c[bi]; c[bi] = tmp;
        sum += c[i];
    }
    return best > 0 ? sum / float(best) : 2.0;
}

inline float3 randomNormal(thread uint &s, float3 ray) {
    float z = rnd(s) * 2 - 1, a = rnd(s) * 6.2831853;
    float r = sqrt(max(0.0, 1 - z * z));
    float3 n = float3(r * cos(a), r * sin(a), z);
    if (dot(n, ray) > 0) n = -n;
    return n;
}

kernel void pm_init(texture2d_array<float> img [[texture(0)]], constant Cam *cams [[buffer(0)]], constant Params &P [[buffer(1)]],
                    device float4 *plane [[buffer(2)]], device float *cost [[buffer(3)]], device const float4 *prev [[buffer(4)]],
                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= P.width || gid.y >= P.height) return;
    uint i = gid.y * P.width + gid.x;
    constant Cam &r = cams[P.ref];
    float t0, t1;
    if (P.geom != 0) {
        // 第二轮：从上一轮的结果接着来，只重算代价（带几何项）。
        float4 pl = prev[P.ref * P.npx + i];
        plane[i] = pl;
        if (pl.w <= 0) { cost[i] = 2; return; }
        Win win;
        makeWin(img, P.ref, int2(gid), P.width, P.height, win);
        cost[i] = planeCost(img, cams, P, int2(gid), pl.xyz, pl.w, win, prev);
        return;
    }
    if (!boxRange(r, float2(gid), P.lo, P.hi, t0, t1)) { plane[i] = float4(0, 0, -1, 0); cost[i] = 2; return; }
    uint s = hash(P.seed ^ (gid.x * 73856093u) ^ (gid.y * 19349663u));
    // 深度倒数上均匀取
    float d = 1.0 / mix(1.0 / t0, 1.0 / t1, rnd(s));
    float3 ray = normalize(r.Kinv * float3(float2(gid), 1));
    float3 n = randomNormal(s, ray);
    Win win;
    makeWin(img, P.ref, int2(gid), P.width, P.height, win);
    plane[i] = float4(n, d);
    cost[i] = planeCost(img, cams, P, int2(gid), n, d, win, prev);
}

kernel void pm_step(texture2d_array<float> img [[texture(0)]], constant Cam *cams [[buffer(0)]], constant Params &P [[buffer(1)]],
                    device float4 *plane [[buffer(2)]], device float *cost [[buffer(3)]], device const float4 *prev [[buffer(4)]],
                    uint2 g2 [[thread_position_in_grid]]) {
    // 只派这种颜色的格子（每行一半）。
    uint2 gid = uint2(g2.x * 2 + ((g2.y + P.color) & 1u), g2.y);
    if (gid.x >= P.width || gid.y >= P.height) return;
    uint i = gid.y * P.width + gid.x;
    if (plane[i].w <= 0) return;
    constant Cam &r = cams[P.ref];
    float t0, t1;
    boxRange(r, float2(gid), P.lo, P.hi, t0, t1);
    float3 rayp = r.Kinv * float3(float2(gid), 1);
    Win win;
    makeWin(img, P.ref, int2(gid), P.width, P.height, win);
    float4 best = plane[i];
    float bestC = cost[i];
    int W = int(P.width), H = int(P.height);
    int2 p = int2(gid);
    // 8 个方向各挑一个代价最低的邻居（另一种颜色的格子）：4 条长条 + 4 个斜角块。
    int2 picks[8];
    for (int dir = 0; dir < 4; dir++) {
        int2 step = dir == 0 ? int2(1, 0) : dir == 1 ? int2(-1, 0) : dir == 2 ? int2(0, 1) : int2(0, -1);
        float bc = 1e9; int2 bp = int2(-1);
        for (int k = 1; k <= 23; k += 2) {
            int2 q = p + step * k;
            if (q.x < 0 || q.y < 0 || q.x >= W || q.y >= H) break;
            uint j = uint(q.y * W + q.x);
            if (plane[j].w > 0 && cost[j] < bc) { bc = cost[j]; bp = q; }
        }
        picks[dir] = bp;
    }
    const int2 diag[6] = { int2(1, 2), int2(2, 1), int2(2, 3), int2(3, 2), int2(1, 4), int2(4, 1) };
    for (int qd = 0; qd < 4; qd++) {
        int2 sg = qd == 0 ? int2(1, 1) : qd == 1 ? int2(-1, 1) : qd == 2 ? int2(1, -1) : int2(-1, -1);
        float bc = 1e9; int2 bp = int2(-1);
        for (int k = 0; k < 6; k++) {
            int2 q = p + diag[k] * sg;
            if (q.x < 0 || q.y < 0 || q.x >= W || q.y >= H) continue;
            uint j = uint(q.y * W + q.x);
            if (plane[j].w > 0 && cost[j] < bc) { bc = cost[j]; bp = q; }
        }
        picks[4 + qd] = bp;
    }
    for (int k = 0; k < 8; k++) {
        int2 q = picks[k];
        if (q.x < 0) continue;
        float4 pl = plane[uint(q.y * W + q.x)];
        float3 n = pl.xyz;
        // 邻居的平面延伸到这个像素的深度
        float dp = dot(n, pl.w * (r.Kinv * float3(float2(q), 1)));
        float den = dot(n, rayp);
        if (abs(den) < 1e-6) continue;
        float d = dp / den;
        if (d < t0 * 0.95 || d > t1 * 1.05) continue;
        float c = planeCost(img, cams, P, p, n, d, win, prev);
        if (c < bestC) { bestC = c; best = float4(n, d); }
    }
    // 随机抖动：范围随轮数变小
    uint s = hash(P.seed ^ (gid.x * 73856093u) ^ (gid.y * 19349663u));
    float3 ray = normalize(rayp);
    float scale = pow(0.5, float(P.iteration));
    for (int k = 0; k < 4; k++) {
        float3 n = best.xyz;
        float d = best.w;
        if (k == 0) {
            d = 1.0 / mix(1.0 / t0, 1.0 / t1, rnd(s));
            n = randomNormal(s, ray);
        } else {
            float rng = (k == 3 ? 0.25 : 1.0) * scale;
            if (k != 2) d = d * (1.0 + (rnd(s) - 0.5) * 0.1 * rng);
            if (k != 1) {
                n = normalize(n + (float3(rnd(s), rnd(s), rnd(s)) - 0.5) * rng);
                if (dot(n, ray) > -0.05) continue;
            }
        }
        if (d < t0 || d > t1) continue;
        float c = planeCost(img, cams, P, p, n, d, win, prev);
        if (c < bestC) { bestC = c; best = float4(n, d); }
    }
    plane[i] = best;
    cost[i] = bestC;
}

// 一致性过滤：这个点投到参照照片里，那张的深度反投回来，要落回原处、深度对得上。
kernel void pm_filter(constant Cam *cams [[buffer(0)]], constant Params &P [[buffer(1)]], device const float4 *plane [[buffer(2)]],
                      device const float *cost [[buffer(3)]], device float *out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= P.width || gid.y >= P.height) return;
    uint npx = P.width * P.height;
    uint i = gid.y * P.width + gid.x;
    float4 pl = plane[P.ref * npx + i];
    float c0 = cost[P.ref * npx + i];
    out[i] = 0;
    if (pl.w <= 0) return;
    constant Cam &r = cams[P.ref];
    // 贴着主物件范围边上的深度多半是「真表面在范围外、只好挑个边上的」：不要。
    float b0, b1;
    if (!boxRange(r, float2(gid), P.lo, P.hi, b0, b1) || pl.w < b0 + (b1 - b0) * 0.01) return;
    // 贴着远端：这条视线在范围里一路都是空的（真表面在范围后面），记成 -1，融合时用来「挖空」。
    if (pl.w > b1 - (b1 - b0) * 0.01) { if (c0 < 1.2) out[i] = -1; return; }
    if (c0 > P.costMax) return;
    float3 Xc = pl.w * (r.Kinv * float3(float2(gid), 1));
    float3 X = transpose(r.R) * (Xc - r.t);
    uint agree = 0;
    float sum = pl.w;
    for (uint s = 0; s < P.nsrc; s++) {
        uint v = P.src[s];
        constant Cam &q = cams[v];
        float3 xs = q.K * (q.R * X + q.t);
        if (xs.z <= 0) continue;
        float2 uv = xs.xy / xs.z;
        int2 u = int2(round(uv));
        if (u.x < 0 || u.y < 0 || u.x >= int(P.width) || u.y >= int(P.height)) continue;
        uint j = v * npx + uint(u.y) * P.width + uint(u.x);
        float4 ps = plane[j];
        if (ps.w <= 0 || cost[j] > P.costMax) continue;
        float3 Xs = ps.w * (q.Kinv * float3(float2(u), 1));
        float3 Xw = transpose(q.R) * (Xs - q.t);
        float3 back = r.K * (r.R * Xw + r.t);
        if (back.z <= 0) continue;
        float2 e = back.xy / back.z - float2(gid);
        float dz = abs(back.z - pl.w) / pl.w;
        if (length(e) < 1.0 && dz < P.relDepth) { agree++; sum += back.z; }
    }
    if (agree >= P.minAgree) out[i] = sum / float(agree + 1);
}
struct FuseP { uint4 dims; float4 origin; float trunc; uint width, height; float robust; uint useMask, pad0, pad1, pad2; };
// 抠图核对深度：前景像素的深度点，要是在别的照片里大多落在背景上，就是配到了后面的东西（没纹理的物件边上常见），丢掉。
kernel void mask_check(constant Cam *cams [[buffer(0)]], constant FuseP &P [[buffer(1)]], device float *depth [[buffer(2)]],
                       device const uchar *mask [[buffer(7)]], uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= P.width || gid.y >= P.height || gid.z >= P.dims.w) return;
    uint npx = P.width * P.height;
    uint i = gid.z * npx + gid.y * P.width + gid.x;
    float d = depth[i];
    if (d <= 0 || mask[i] != 1) return;
    constant Cam &r = cams[gid.z];
    float3 X = transpose(r.R) * (d * (r.Kinv * float3(float2(gid.xy), 1)) - r.t);
    float bg = 0, fg = 0;
    for (uint k = 0; k < P.dims.w; k++) {
        if (k == gid.z) continue;
        constant Cam &c = cams[k];
        float3 xc = c.R * X + c.t;
        if (xc.z <= 0.01) continue;
        float3 h = c.K * xc;
        int2 u = int2(round(h.xy / h.z));
        if (u.x < 0 || u.y < 0 || u.x >= int(P.width) || u.y >= int(P.height)) continue;
        uchar m = mask[k * npx + uint(u.y) * P.width + uint(u.x)];
        if (m == 0) bg += 1; else if (m == 1) fg += 1;
    }
    if (bg >= 2 && bg >= 0.25 * (bg + fg)) depth[i] = 0;
}
// TSDF 融合：每个体素看每张深度图。
kernel void tsdf_fuse(constant Cam *cams [[buffer(0)]], constant FuseP &P [[buffer(1)]], device const float *depth [[buffer(2)]],
                      device float *tsdf [[buffer(3)]], device float *weight [[buffer(4)]], device float *seen [[buffer(5)]],
                      device const char4 *normal [[buffer(6)]], device const uchar *mask [[buffer(7)]], device float4 *hull [[buffer(8)]],
                      uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y || gid.z >= P.dims.z) return;
    float3 X = P.origin.xyz + float3(gid) * P.origin.w;
    uint npx = P.width * P.height;
    // 两遍：先求加权平均，第二遍只收和平均差得不多的（离群的深度不参加）。
    // 权重 = 视线和表面法线夹角的余弦平方：斜着看到的面深度最不准。
    float mean = 0, inView = 0, free = 0, bg = 0, fg = 0, pos = 0, neg = 0;
    float sum = 0, wsum = 0, count = 0;
    for (uint pass = 0; pass < 2; pass++) {
        sum = 0; wsum = 0; count = 0; inView = 0; pos = 0; neg = 0;
        for (uint k = 0; k < P.dims.w; k++) {
            constant Cam &c = cams[k];
            float3 xc = c.R * X + c.t;
            if (xc.z <= 0.01) continue;
            float3 h = c.K * xc;
            int2 u = int2(round(h.xy / h.z));
            if (u.x < 0 || u.y < 0 || u.x >= int(P.width) || u.y >= int(P.height)) continue;
            inView += 1;
            uint j = k * npx + uint(u.y) * P.width + uint(u.x);
            uchar m = P.useMask != 0 ? mask[j] : 255;
            if (pass == 0) { if (m == 0) bg += 1; else if (m == 1) fg += 1; }
            float d = depth[j];
            // 「一路看穿」只信背景上的像素：抠图说是主物件的像素看穿了，多半是没纹理配错了。
            if (d < 0) { if (pass == 0 && m != 1) free += 1; continue; }
            if (d == 0) continue;
            float sdf = d - xc.z;
            if (sdf < -P.trunc) continue;
            float s = min(1.0, sdf / P.trunc);
            if (pass == 1 && s < 1.0 && abs(s - mean) > P.robust) continue;
            float3 n = float3(normal[j].xyz) * (1.0 / 127.0);
            float cs = abs(dot(n, normalize(xc)));
            float w = max(cs * cs, 0.05);
            sum += s * w; wsum += w; count += 1;
            if (s >= 1.0) pos += 1;
            if (s < 0 && s >= -0.3) neg += 1;
        }
        mean = wsum > 0 ? sum / wsum : 1;
        if (P.robust <= 0) break;
    }
    uint i = (gid.z * P.dims.y + gid.y) * P.dims.x + gid.x;
    tsdf[i] = wsum > 0 ? sum / wsum : 1;
    // 没有真深度、但至少两条视线说这里是空的：算看到过的空地方（不会被当成看不见的里面填实）。
    weight[i] = count > 0 ? count : (free >= 2 ? 0.5 : 0);
    seen[i] = inView / float(P.dims.w);
    if (P.useMask != 0) hull[i] = float4(bg, fg, pos, neg);
}
"""#
}
