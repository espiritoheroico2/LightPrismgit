// BVH plano (layout de GPU): a travessia sobre arrays POD deve bater com Bvh::Intersect/Occluded.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "LightPrism/Rt/Bvh.hpp"

using namespace LightPrism;
using namespace LightPrism::Rt;

static int g_failures = 0;
#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) { std::printf("FALHOU %s:%d  %s\n", __FILE__, __LINE__, #cond); ++g_failures; } \
    } while (0)

// Cubo [-1,1]^3 subdividido n x n por face (12*n*n triangulos).
static std::vector<Triangle> MakeCube(int n) {
    std::vector<Triangle> out;
    for (int face = 0; face < 6; ++face) {
        const int axis = face / 2;
        const float s = (face % 2) ? 1.0f : -1.0f;
        const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
        auto P = [&](int i, int j) {
            float c[3];
            c[axis] = s; c[a1] = -1.0f + 2.0f * float(i) / float(n); c[a2] = -1.0f + 2.0f * float(j) / float(n);
            return Vec3{c[0], c[1], c[2]};
        };
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                out.push_back({P(i, j), P(i + 1, j), P(i + 1, j + 1)});
                out.push_back({P(i, j), P(i + 1, j + 1), P(i, j + 1)});
            }
    }
    return out;
}

static void RunCase(const std::vector<Triangle>& tris, BvhBuild mode, uint32_t leaf, const char* name) {
    Bvh bvh;
    bvh.Build(tris, mode, leaf);
    const FlatBvh flat = ExportFlat(bvh);
    CHECK(flat.nodes.size() == bvh.Nodes().size());
    CHECK(flat.verts.size() == tris.size() * 9);
    CHECK(sizeof(BvhNode) == 32);

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    uint32_t hits = 0, bad = 0, badOcc = 0;
    const uint32_t N = 5000;
    for (uint32_t k = 0; k < N; ++k) {
        Ray r;
        r.origin = Vec3{U(rng) * 3.0f, U(rng) * 3.0f, U(rng) * 3.0f};
        const Vec3 target{U(rng) * 1.2f, U(rng) * 1.2f, U(rng) * 1.2f};
        r.dir = target - r.origin;
        if (k % 4 == 0) r.tMax = 0.5f + 2.0f * std::fabs(U(rng));  // tambem testa limite de distancia
        Hit a, b;
        const bool ha = bvh.Intersect(r, a), hb = IntersectFlat(flat, r, b);
        if (ha != hb) { ++bad; continue; }
        if (ha) {
            ++hits;
            if (a.t != b.t || a.tri != b.tri || a.u != b.u || a.v != b.v) ++bad;
        }
        if (bvh.Occluded(r) != OccludedFlat(flat, r)) ++badOcc;
    }
    std::printf("[%s] raios=%u acertos=%u divergentes=%u oclusao_divergente=%u\n", name, N, hits, bad, badOcc);
    CHECK(bad == 0);
    CHECK(badOcc == 0);
    CHECK(hits > 500);
}

int main() {
    const auto cube = MakeCube(4);
    RunCase(MakeCube(1), BvhBuild::BinnedSah, 4, "cubo12-SAH");
    RunCase(cube, BvhBuild::BinnedSah, 4, "cubo-SAH");
    RunCase(cube, BvhBuild::Lbvh, 2, "cubo-LBVH");
    FlatBvh empty;
    Hit h;
    CHECK(!IntersectFlat(empty, Ray{}, h));
    if (g_failures) { std::printf("%d falha(s)\n", g_failures); return 1; }
    std::printf("OK\n");
    return 0;
}
