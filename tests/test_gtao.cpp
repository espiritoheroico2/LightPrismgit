// Testes do GTAO em meia resolucao: piso plano, comparacao com AO por raios e SSAO cheio, raio, tamanho impar e layout.
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "LightPrism/Post/Gtao.hpp"
#include "LightPrism/Post/Ssao.hpp"
#include "LightPrism/Soft/DemoScene.hpp"
#include "LightPrism/Soft/Png.hpp"

using namespace LightPrism;
using namespace LightPrism::Soft;

static int g_failures = 0;
#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) { std::printf("FALHOU %s:%d  %s\n", __FILE__, __LINE__, #cond); ++g_failures; } \
    } while (0)

#ifndef LP_TEST_OUTPUT_DIR
#define LP_TEST_OUTPUT_DIR ""
#endif

namespace {

Scene MakeCornerScene(bool withGeometry) {
    Scene s;
    Plane floor;
    floor.point = {0, 0, 0}; floor.normal = {0, 1, 0};
    s.planes.push_back(floor);
    if (withGeometry) {
        Plane wall;
        wall.point = {0, 0, -6}; wall.normal = {0, 0, 1};
        s.planes.push_back(wall);
        Sphere a; a.center = {-1.6f, 0.8f, -4.2f}; a.radius = 0.8f; s.spheres.push_back(a);
        Sphere b; b.center = {1.4f, 0.8f, -3.0f}; b.radius = 0.8f; s.spheres.push_back(b);
    }
    return s;
}

CameraSetup MakeCam(uint32_t w, uint32_t h) {
    CameraSetup c;
    c.eye = {0.0f, 2.4f, 0.5f}; c.target = {0.0f, 0.5f, -5.0f};
    c.fovYRad = 1.0f; c.zNear = 0.1f; c.zFar = 80.0f; c.width = w; c.height = h;
    return c;
}

struct Result {
    GBufferView gb;
    std::vector<float> gtao, ssao, truth;
};

Result Run(const Scene& scene, const Gtao::GtaoConfig& gcfg, uint32_t w, uint32_t h, uint32_t rays = 256, bool runSsao = false) {
    SoftRenderer r(scene, MakeCam(w, h));
    Result out;
    out.gb = r.ExportGBuffer();
    Ssao::SsaoInput in;
    in.width = w; in.height = h; in.viewDepth = out.gb.viewDepth.data(); in.viewNormal = out.gb.viewNormal.data();
    in.proj00 = r.Proj().m[0][0]; in.proj11 = r.Proj().m[1][1];
    Gtao::ComputeGtaoHalf(gcfg, in, out.gtao);
    if (runSsao) {
        Ssao::SsaoConfig scfg;
        scfg.kernelSize = 16; scfg.radius = gcfg.radius;
        Ssao::ComputeSsao(scfg, in, out.ssao);
    }
    r.ComputeRayTracedAO(gcfg.radius, rays, out.truth);
    return out;
}

struct Err { double mean = 0, max = 0, corr = 0; size_t n = 0; };

Err Compare(const Result& r, const std::vector<float>& test) {
    Err e;
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (size_t i = 0; i < test.size(); ++i) {
        if (!r.gb.hit[i]) continue;
        const double a = test[i], b = r.truth[i], d = std::fabs(a - b);
        e.mean += d; e.max = std::max(e.max, d); ++e.n;
        sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
    }
    const double n = double(e.n);
    e.mean /= n;
    const double cov = sab / n - (sa / n) * (sb / n), va = saa / n - (sa / n) * (sa / n), vb = sbb / n - (sb / n) * (sb / n);
    e.corr = (va > 1e-12 && vb > 1e-12) ? cov / std::sqrt(va * vb) : 1.0;
    return e;
}

double OccMeanErr(const Result& r, const std::vector<float>& test, size_t& outN) {
    double err = 0; outN = 0;
    for (size_t i = 0; i < test.size(); ++i)
        if (r.gb.hit[i] && r.truth[i] < 0.9f) { err += std::fabs(test[i] - r.truth[i]); ++outN; }
    return err / double(outN);
}

} // namespace

static void TestFlatFloor() {
    Gtao::GtaoConfig cfg;
    const Result r = Run(MakeCornerScene(false), cfg, 160, 90);
    double mn = 1.0, sum = 0; size_t n = 0;
    for (size_t i = 0; i < r.gtao.size(); ++i) if (r.gb.hit[i]) { mn = std::min<double>(mn, r.gtao[i]); sum += r.gtao[i]; ++n; }
    std::printf("  piso plano: AO medio %.4f, minimo %.4f\n", sum / double(n), mn);
    CHECK(sum / double(n) >= 0.98);
    CHECK(mn >= 0.98);
}

static void TestAgainstRayTracedAO() {
    const uint32_t W = 320, H = 180;
    Result r;
    double ssaoOcc = 0, ssaoMean = 0;
    for (uint32_t samples : {8u, 16u, 32u}) {   // as tres qualidades usadas pela engine
        Gtao::GtaoConfig cfg;
        cfg.radius = 0.6f;
        Gtao::SetSamples(cfg, samples);
        r = Run(MakeCornerScene(true), cfg, W, H, 256, true);
        const Err eg = Compare(r, r.gtao), es = Compare(r, r.ssao);
        size_t occN = 0;
        const double gtaoOcc = OccMeanErr(r, r.gtao, occN);
        ssaoOcc = OccMeanErr(r, r.ssao, occN); ssaoMean = es.mean;
        double bias = 0;
        for (size_t i = 0; i < r.gtao.size(); ++i) if (r.gb.hit[i] && r.truth[i] < 0.9f) bias += r.gtao[i] - r.truth[i];
        bias /= double(occN);
        std::printf("  %2u amostras (%ux%u): erro %.4f corr %.3f, ocluidos %.4f vies %.4f | SSAO cheio 16: erro %.4f corr %.3f, ocluidos %.4f\n",
                    samples, cfg.slices, cfg.steps, eg.mean, eg.corr, gtaoOcc, bias, es.mean, es.corr, ssaoOcc);
        CHECK(occN > 1500);
        CHECK(eg.corr > es.corr);
        CHECK(gtaoOcc < ssaoOcc);        // meia resolucao mais perto dos raios que o SSAO em resolucao cheia
        CHECK(eg.mean < ssaoMean * 1.1);
        CHECK(std::fabs(bias) < 0.06);
    }

    const char* envDir = std::getenv("LP_TEST_OUTPUT_DIR");
    const std::string dir = envDir ? envDir : LP_TEST_OUTPUT_DIR;
    if (!dir.empty()) {
        WritePng((dir + "/gtao.png").c_str(), AoRgb8(r.gtao, r.gb.hit), W, H);
        WritePng((dir + "/gtao_truth.png").c_str(), AoRgb8(r.truth, r.gb.hit), W, H);
    }
}

static void TestRadiusMonotonic() {
    double prev = 2.0;
    for (float radius : {0.15f, 0.4f, 0.9f}) {
        Gtao::GtaoConfig cfg; cfg.radius = radius;
        const Result r = Run(MakeCornerScene(true), cfg, 160, 90);
        double sum = 0; size_t n = 0;
        for (size_t i = 0; i < r.gtao.size(); ++i) if (r.gb.hit[i]) { sum += r.gtao[i]; ++n; }
        const double mean = sum / double(n);
        std::printf("  raio %.2f m: AO medio %.4f\n", radius, mean);
        CHECK(mean <= prev + 1e-4);
        prev = mean;
    }
}

static void TestOddSizes() {
    Gtao::GtaoConfig cfg; cfg.radius = 0.6f;
    const Result r = Run(MakeCornerScene(true), cfg, 161, 91, 64);
    CHECK(r.gtao.size() == size_t(161) * 91);
    bool allFinite = true;
    for (float v : r.gtao) if (!std::isfinite(v) || v < 0.0f || v > 1.0f) allFinite = false;
    CHECK(allFinite);
}

static void TestLayout() {
    CHECK(sizeof(Gtao::GtaoGPU) == 80);
    CHECK(offsetof(Gtao::GtaoGPU, width) == 16);
    CHECK(offsetof(Gtao::GtaoGPU, radius) == 32);
    CHECK(offsetof(Gtao::GtaoGPU, slices) == 64);

    Gtao::GtaoConfig cfg;
    const auto g = Gtao::MakeGtaoGPU(cfg, 161, 91, 1.5f, 2.0f);
    CHECK(g.halfWidth == 80 && g.halfHeight == 45);
    CHECK(g.slices == 2 && g.steps == 3);

    bool seen[16] = {};
    for (uint32_t y = 0; y < 4; ++y)
        for (uint32_t x = 0; x < 4; ++x)
            seen[Gtao::Bayer4x4(x, y)] = true;
    for (bool s : seen) CHECK(s);
}

int main() {
    TestFlatFloor();
    TestAgainstRayTracedAO();
    TestRadiusMonotonic();
    TestOddSizes();
    TestLayout();
    if (g_failures == 0) std::printf("Testes de GTAO: todos passaram.\n");
    else std::printf("Testes de GTAO: %d falha(s).\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
