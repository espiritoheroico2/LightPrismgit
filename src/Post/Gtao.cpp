#include "LightPrism/Post/Gtao.hpp"

#include <algorithm>
#include <cmath>

namespace LightPrism::Gtao {

namespace {

float SmoothStep01(float t) { t = Saturate(t); return t * t * (3.0f - 2.0f * t); }

void HalfSize(uint32_t w, uint32_t h, uint32_t& hw, uint32_t& hh) {
    hw = std::max(1u, w / 2u);
    hh = std::max(1u, h / 2u);
}

void HalfToFull(int hx, int hy, int w, int h, int& fx, int& fy) {
    fx = std::min(std::max(hx * 2, 0), w - 1);
    fy = std::min(std::max(hy * 2, 0), h - 1);
}

float SampleHorizonCos(const GtaoConfig& cfg, const Ssao::SsaoInput& full, int sx, int sy,
                       const Vec3& pv, const Vec3& N, float biasM, const Vec3& viewDir, float unoccCos) {
    if (sx < 0 || sy < 0 || sx >= int(full.width) || sy >= int(full.height)) return unoccCos;
    const float sd = full.viewDepth[size_t(sy) * full.width + size_t(sx)];
    if (sd <= 0.0f) return unoccCos;
    const Vec3 delta = Ssao::ViewPosFromDepth(full, uint32_t(sx), uint32_t(sy), sd) - pv;
    const float dist = Length(delta);
    if (dist <= 1e-4f) return unoccCos;
    // So ocluem amostras acima do plano tangente: o arredondamento para o pixel tira a amostra da fatia, e sem isso o piso se escurece.
    const float above = Dot(delta, N) - biasM;
    if (above <= 0.0f) return unoccCos;
    const float hCos = Dot(delta, viewDir) / dist;
    const float reach = cfg.radius * cfg.radiusScale;
    const float w = Saturate((reach - dist) / std::max(cfg.falloff * reach, 1e-4f)) * Saturate(above / (0.1f * dist));
    return Lerp(unoccCos, hCos, w);
}

float IntegrateArcs(float h0, float h1, float n) {
    const float a0 = std::cos(n) + 2.0f * h0 * std::sin(n) - std::cos(2.0f * h0 - n);
    const float a1 = std::cos(n) + 2.0f * h1 * std::sin(n) - std::cos(2.0f * h1 - n);
    return (a0 + a1) * 0.25f;
}

} // namespace

uint32_t Bayer4x4(uint32_t x, uint32_t y) {
    const uint32_t bx = x & 3u, by = y & 3u, xr = bx ^ by;
    return ((xr & 1u) << 3) | ((by & 1u) << 2) | (xr & 2u) | ((by & 2u) >> 1);
}

void SetSamples(GtaoConfig& cfg, uint32_t samples) {
    cfg.slices = samples < 4u ? 1u : samples < 24u ? 2u : 4u;
    cfg.steps = std::clamp(samples / (2u * cfg.slices), 2u, 6u);
    // Mais passos acham horizontes mais altos: o alcance cai para a media continuar igual a do AO por raios.
    constexpr float kScale[7] = {0, 0, 1.6f, 1.4f, 1.2f, 1.1f, 1.05f};
    cfg.radiusScale = kScale[cfg.steps];
}

void ComputeGtaoRawHalf(const GtaoConfig& cfg, const Ssao::SsaoInput& full, std::vector<float>& outHalf) {
    const int W = int(full.width), H = int(full.height);
    uint32_t hw = 0, hh = 0;
    HalfSize(full.width, full.height, hw, hh);
    outHalf.assign(size_t(hw) * hh, 1.0f);

    const uint32_t numSlices = std::min(std::max(cfg.slices, 1u), 4u);
    const uint32_t numSteps  = std::min(std::max(cfg.steps, 2u), 6u);
    const float invSlices = 1.0f / float(numSlices);
    const float invSteps  = 1.0f / float(numSteps);

    for (uint32_t hy = 0; hy < hh; ++hy)
        for (uint32_t hx = 0; hx < hw; ++hx) {
            int fx = 0, fy = 0;
            HalfToFull(int(hx), int(hy), W, H, fx, fy);
            const size_t fIdx = size_t(fy) * full.width + size_t(fx);
            const float d = full.viewDepth[fIdx];
            if (d <= 0.0f) continue;

            const Vec3 pv = Ssao::ViewPosFromDepth(full, uint32_t(fx), uint32_t(fy), d);
            const Vec3 N = full.viewNormal[fIdx];
            const Vec3 viewDir = Normalize(Vec3{0, 0, 0} - pv);
            const float biasM = cfg.bias + cfg.biasPerMeter * d;

            const float radiusPx = std::clamp(cfg.radius * cfg.radiusScale * full.proj11 * 0.5f * float(H) / d, cfg.minRadiusPx, cfg.maxRadiusPx);
            const uint32_t bayer = Bayer4x4(hx, hy);
            const float noiseAngle = (float(bayer) + 0.5f) / 16.0f;
            const float noiseStep  = (float((bayer * 7u + 5u) & 15u) + 0.5f) / 16.0f;

            float vis = 0.0f, open = 0.0f;   // open = a mesma integral sem nenhum oclusor
            for (uint32_t s = 0; s < numSlices; ++s) {
                const float phi = kPi * (float(s) + noiseAngle) * invSlices;
                const float cs = std::cos(phi), sn = std::sin(phi);
                const Vec3 sliceDir{cs, sn, 0.0f};
                const float sdX = cs, sdY = -sn;

                const Vec3 planeN = Normalize(Cross(sliceDir, viewDir));
                const Vec3 tangent = Cross(viewDir, planeN);   // aponta para +sliceDir (lado 1 dos horizontes)

                const Vec3 projN = N - planeN * Dot(N, planeN);
                const float projNLen = Length(projN);
                float nAngle = 0.0f;
                if (projNLen > 1e-5f) {
                    const Vec3 projNDir = projN * (1.0f / projNLen);
                    nAngle = std::atan2(Dot(projNDir, tangent), Dot(projNDir, viewDir));
                }

                const float unocc0 = std::cos(nAngle - kPi * 0.5f);
                const float unocc1 = std::cos(nAngle + kPi * 0.5f);
                float maxCos0 = unocc0, maxCos1 = unocc1;

                for (uint32_t st = 0; st < numSteps; ++st) {
                    const float fracStep = (float(st) + noiseStep) * invSteps;
                    const float offPx = std::max(fracStep * fracStep * radiusPx, float(st + 1u));
                    const int ox = int(std::lround(sdX * offPx));
                    const int oy = int(std::lround(sdY * offPx));
                    maxCos0 = std::max(maxCos0, SampleHorizonCos(cfg, full, fx - ox, fy - oy, pv, N, biasM, viewDir, unocc0));
                    maxCos1 = std::max(maxCos1, SampleHorizonCos(cfg, full, fx + ox, fy + oy, pv, N, biasM, viewDir, unocc1));
                }

                float h0 = std::acos(std::clamp(maxCos0, -1.0f, 1.0f));
                float h1 = std::acos(std::clamp(maxCos1, -1.0f, 1.0f));
                h0 = nAngle + std::max(-h0 - nAngle, -kPi * 0.5f);
                h1 = nAngle + std::min(h1 - nAngle, kPi * 0.5f);
                vis += projNLen * IntegrateArcs(h0, h1, nAngle);
                open += projNLen * (std::cos(nAngle) + nAngle * std::sin(nAngle));
            }

            const float ao = Saturate(vis / std::max(open, 1e-4f));   // razao: superficie livre da exatamente 1 mesmo com poucas fatias
            const float shaped = cfg.power == 1.0f ? ao : std::pow(ao, cfg.power);
            const float fade = SmoothStep01((d - cfg.fadeStart) / std::max(cfg.fadeEnd - cfg.fadeStart, 1e-3f));
            outHalf[size_t(hy) * hw + hx] = Lerp(shaped, 1.0f, fade);
        }
}

void BilateralBlurHalf(const GtaoConfig& cfg, const Ssao::SsaoInput& full, const std::vector<float>& rawHalf, std::vector<float>& outHalf) {
    const int W = int(full.width), H = int(full.height);
    uint32_t hwU = 0, hhU = 0;
    HalfSize(full.width, full.height, hwU, hhU);
    const int hw = int(hwU), hh = int(hhU);
    outHalf.assign(size_t(hw) * hh, 1.0f);

    for (int hy = 0; hy < hh; ++hy)
        for (int hx = 0; hx < hw; ++hx) {
            int fx = 0, fy = 0;
            HalfToFull(hx, hy, W, H, fx, fy);
            const float d = full.viewDepth[size_t(fy) * W + fx];
            if (d <= 0.0f) continue;

            float sum = 0.0f, wsum = 0.0f;
            for (int dy = -1; dy <= 2; ++dy)
                for (int dx = -1; dx <= 2; ++dx) {
                    const int qx = hx + dx, qy = hy + dy;
                    if (qx < 0 || qy < 0 || qx >= hw || qy >= hh) continue;
                    int qfx = 0, qfy = 0;
                    HalfToFull(qx, qy, W, H, qfx, qfy);
                    const float dj = full.viewDepth[size_t(qfy) * W + qfx];
                    if (dj <= 0.0f || std::fabs(dj - d) > cfg.blurDepthRel * d) continue;
                    sum += rawHalf[size_t(qy) * hw + qx];
                    wsum += 1.0f;
                }
            outHalf[size_t(hy) * hw + hx] = wsum > 0.0f ? sum / wsum : rawHalf[size_t(hy) * hw + hx];
        }
}

void UpsampleGtao(const GtaoConfig& cfg, const Ssao::SsaoInput& full, const std::vector<float>& blurHalf, std::vector<float>& outFull) {
    const int W = int(full.width), H = int(full.height);
    uint32_t hwU = 0, hhU = 0;
    HalfSize(full.width, full.height, hwU, hhU);
    const int hw = int(hwU), hh = int(hhU);
    outFull.assign(size_t(W) * H, 1.0f);

    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float d = full.viewDepth[size_t(y) * W + x];
            if (d <= 0.0f) continue;

            const int bx = x / 2, by = y / 2;
            const float fx = (x & 1) ? 0.5f : 0.0f, fy = (y & 1) ? 0.5f : 0.0f;
            float sum = 0.0f, wsum = 0.0f, nearestAo = 1.0f, nearestDz = 1e30f;

            for (int oy = 0; oy < 2; ++oy)
                for (int ox = 0; ox < 2; ++ox) {
                    const int qx = std::min(bx + ox, hw - 1), qy = std::min(by + oy, hh - 1);
                    int qfx = 0, qfy = 0;
                    HalfToFull(qx, qy, W, H, qfx, qfy);
                    const float dh = full.viewDepth[size_t(qfy) * W + qfx];
                    if (dh <= 0.0f) continue;
                    const float ao = blurHalf[size_t(qy) * hw + qx];
                    const float dz = std::fabs(dh - d);
                    if (dz < nearestDz) { nearestDz = dz; nearestAo = ao; }
                    if (dz > cfg.blurDepthRel * d) continue;
                    const float wb = (ox == 0 ? 1.0f - fx : fx) * (oy == 0 ? 1.0f - fy : fy) + 1e-4f;
                    sum += ao * wb;
                    wsum += wb;
                }
            outFull[size_t(y) * W + x] = wsum > 0.0f ? sum / wsum : nearestAo;
        }
}

void ComputeGtaoHalf(const GtaoConfig& cfg, const Ssao::SsaoInput& full, std::vector<float>& outFull) {
    std::vector<float> rawHalf, blurHalf;
    ComputeGtaoRawHalf(cfg, full, rawHalf);
    BilateralBlurHalf(cfg, full, rawHalf, blurHalf);
    UpsampleGtao(cfg, full, blurHalf, outFull);
}

GtaoGPU MakeGtaoGPU(const GtaoConfig& cfg, uint32_t width, uint32_t height, float proj00, float proj11) {
    GtaoGPU g{};
    uint32_t hw = 0, hh = 0;
    HalfSize(width, height, hw, hh);
    g.proj00 = proj00; g.proj11 = proj11;
    g.invWidth = 1.0f / float(width); g.invHeight = 1.0f / float(height);
    g.width = width; g.height = height;
    g.halfWidth = hw; g.halfHeight = hh;
    g.radius = cfg.radius * cfg.radiusScale; g.bias = cfg.bias; g.biasPerMeter = cfg.biasPerMeter; g.power = cfg.power;
    g.fadeStart = cfg.fadeStart; g.fadeEnd = cfg.fadeEnd; g.blurDepthRel = cfg.blurDepthRel; g.falloff = cfg.falloff;
    g.slices = std::min(std::max(cfg.slices, 1u), 4u);
    g.steps  = std::min(std::max(cfg.steps, 2u), 6u);
    g.minRadiusPx = cfg.minRadiusPx; g.maxRadiusPx = cfg.maxRadiusPx;
    return g;
}

} // namespace LightPrism::Gtao
