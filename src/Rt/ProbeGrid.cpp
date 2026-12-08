#include "LightPrism/Rt/ProbeGrid.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "LightPrism/Rt/Transfer.hpp"   // FibonacciSphere

namespace LightPrism::Rt {

namespace {
uint32_t Hash(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
float H01(uint32_t x) { return float(Hash(x) >> 8) / float(1u << 24); }

constexpr int kRes = 8;
// Direcao -> coordenada continua no mapa octaedrico (0..kRes).
void OctaUv(const Vec3& d, float& x, float& y) {
    const float l1 = std::max(std::fabs(d.x) + std::fabs(d.y) + std::fabs(d.z), 1e-12f);
    float u = d.x / l1, v = d.z / l1;
    if (d.y < 0.0f) {
        const float uu = (1.0f - std::fabs(v)) * (u >= 0 ? 1.0f : -1.0f);
        const float vv = (1.0f - std::fabs(u)) * (v >= 0 ? 1.0f : -1.0f);
        u = uu; v = vv;
    }
    x = (u * 0.5f + 0.5f) * float(kRes); y = (v * 0.5f + 0.5f) * float(kRes);
}
// Texel com a dobra do octaedro: sair por uma borda volta pela mesma borda, espelhado.
int OctaWrap(int x, int y) {
    if (x < 0) { x = 0; y = kRes - 1 - y; } else if (x >= kRes) { x = kRes - 1; y = kRes - 1 - y; }
    if (y < 0) { y = 0; x = kRes - 1 - x; } else if (y >= kRes) { y = kRes - 1; x = kRes - 1 - x; }
    return x + kRes * y;
}

Vec3 OctaDir(int cell) {
    const float u = (float(cell % kRes) + 0.5f) / float(kRes) * 2.0f - 1.0f;
    const float v = (float(cell / kRes) + 0.5f) / float(kRes) * 2.0f - 1.0f;
    Vec3 d{u, 1.0f - std::fabs(u) - std::fabs(v), v};
    if (d.y < 0.0f) {
        const float uu = (1.0f - std::fabs(v)) * (u >= 0 ? 1.0f : -1.0f);
        const float vv = (1.0f - std::fabs(u)) * (v >= 0 ? 1.0f : -1.0f);
        d.x = uu; d.z = vv;
    }
    return Normalize(d);
}

Vec3 Rotate(const Vec3& v, const Vec3& axis, float c, float s) {
    return v * c + Cross(axis, v) * s + axis * (Dot(axis, v) * (1.0f - c));
}

uint16_t FloatToHalf(float f) {
    if (!(f == f)) return 0;   // NaN -> 0
    if (f > 65504.0f) f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

uint32_t Pack2Halves(float a, float b) {
    return uint32_t(FloatToHalf(a)) | (uint32_t(FloatToHalf(b)) << 16);
}
} // namespace

void ProbeGrid::ResetProbe(Probe& p, uint32_t idx) {
    p = Probe{};
    const float vd = 2.0f * d_.spacing;
    for (int o = 0; o < kVisTexels; ++o) {
        p.m1[o] = vd;
        p.m2[o] = vd * vd;
    }
    valid_[idx] = 0;
}

void ProbeGrid::Init(const ProbeGridDesc& d) {
    d_ = d;
    probes_.resize(Count());
    valid_.assign(Count(), 0);
    dirs_ = FibonacciSphere(d.raysPerProbe);
    cursor_ = 0;
    frame_ = 0;
    stats_ = {};
    for (uint32_t i = 0; i < Count(); ++i) ResetProbe(probes_[i], i);
}

bool ProbeGrid::FindExit(const Bvh& bvh, const ProbeEnvironment& env, const Vec3& pos, const Vec3& offset, const Vec3& nearestBack, Vec3& out) const {
    const Vec3 tries[7] = {nearestBack, {0, 1, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 0, 1}, {0, 0, -1}, {0, -1, 0}};
    const float maxOff = 0.45f * d_.spacing;
    auto back = [&](const Vec3& o, const Vec3& dir, float& t) {   // acerta uma face por tras?
        Ray r; r.origin = o; r.dir = dir; r.tMin = 1e-3f; r.tMax = d_.maxDistance;
        Hit h;
        if (!bvh.Intersect(r, h)) return false;
        const Triangle& tr = (*env.triangles)[h.tri];
        t = h.t;
        return Dot(Cross(tr.v1 - tr.v0, tr.v2 - tr.v0), dir) > 0.0f;
    };
    float best = maxOff;
    bool found = false;
    for (const Vec3& dir : tries) {
        float t = 0.0f;
        if (Dot(dir, dir) < 0.5f || !back(pos, dir, t)) continue;
        const Vec3 off = offset + dir * (t + 0.1f * d_.spacing);
        const float len = Length(off);
        if (len >= best) continue;
        uint32_t inside = 0, n = 0;
        float unused;
        for (size_t k = 0; k < dirs_.size(); k += 4, ++n) inside += back(pos - offset + off, dirs_[k], unused) ? 1u : 0u;
        if (inside * 4u > n) continue;   // caiu dentro de outro objeto
        best = len; out = off; found = true;
    }
    return found;
}

void ProbeGrid::UpdateOne(const Bvh& bvh, const ProbeEnvironment& env, uint32_t i) {
    Probe& p = probes_[i];
    const Vec3 pos = Position(i) + p.offset;

    // Modo progressivo: a rotacao depende so da contagem. Uma luz que muda sem parar (Touch repetido) repete os mesmos raios e nao tremula.
    const uint32_t seed = i * 9781u + (d_.maxSamples > 0 ? p.count : frame_ + p.count) * 6271u;
    const float z = 2.0f * H01(seed) - 1.0f;
    const float phi = 2.0f * kPi * H01(seed + 1);
    const float ang = 2.0f * kPi * H01(seed + 2);
    const float rxy = std::sqrt(std::max(0.0f, 1.0f - z * z));
    const Vec3 axis{rxy * std::cos(phi), rxy * std::sin(phi), z};
    const float ca = std::cos(ang), sa = std::sin(ang);

    Ibl::Sh9 acc{};
    constexpr int T = kVisTexels;
    float sum1[T] = {}, sum2[T] = {}, wsum[T] = {};
    static const std::vector<Vec3> texDir = [] { std::vector<Vec3> v; for (int t = 0; t < kRes * kRes; ++t) v.push_back(OctaDir(t)); return v; }();
    const float visDist = 2.0f * d_.spacing;
    // Visibilidade justa usa a media harmonica: na quina de um predio a media comum junta a parede perto com o ceu longe e a sonda "ve" atraves da parede.
    const bool nearest = d_.maxVisSigma > 0.0f;
    const float w = 4.0f * kPi / float(dirs_.size());

    uint32_t backHits = 0;
    float closestBackDist = 1e30f;
    Vec3 closestBackDir{0, 0, 0};
    float closestFrontDist = 1e30f;
    Vec3 closestFrontN{0, 0, 0};

    for (const Vec3& d0 : dirs_) {
        const Vec3 dir = Rotate(d0, axis, ca, sa);
        Ray r;
        r.origin = pos;
        r.dir = dir;
        r.tMin = 1e-3f;
        r.tMax = d_.maxDistance;
        ++stats_.raysCast;

        Hit h;
        Vec3 L{};
        float dist = d_.maxDistance;
        if (bvh.Intersect(r, h)) {
            const Triangle& t = (*env.triangles)[h.tri];
            const Vec3 geomN = Normalize(Cross(t.v1 - t.v0, t.v2 - t.v0));
            const bool isBack = Dot(geomN, dir) > 0.0f;
            if (isBack) {
                ++backHits;
                if (h.t < closestBackDist) {
                    closestBackDist = h.t;
                    closestBackDir = dir;
                }
            } else if (h.t < closestFrontDist) {
                closestFrontDist = h.t;
                closestFrontN = geomN;
            }

            Vec3 N = isBack ? -geomN : geomN;
            const Vec3 hp = pos + dir * h.t;
            const Vec3 biasPos = hp + N * d_.normalBias;
            const Vec3 alb = env.albedo ? env.albedo(h.tri) : Vec3{0.8f, 0.8f, 0.8f};

            Vec3 E{};
            // Sol direto: E_dir = sunIrradiance * ndl, radiancia = (alb/pi) * E_dir.
            const float ndl = Dot(N, env.sunToLight);
            if (ndl > 0.0f) {
                Ray s;
                s.origin = biasPos;
                s.dir = env.sunToLight;
                s.tMax = d_.maxDistance;
                if (!bvh.Occluded(s)) E = env.sunIrradiance * (ndl / kPi);
            }

            // Luzes locais (ponto/spot) com raio de sombra no ponto de acerto.
            if (env.lights) {
                for (const ProbeLight& lt : *env.lights) {
                    if (lt.radius <= 0.0f) continue;
                    const Vec3 toL = lt.position - hp;
                    const float d2 = Dot(toL, toL);
                    if (d2 >= lt.radius * lt.radius) continue;
                    const float ld = std::sqrt(std::max(d2, 1e-8f));
                    const Vec3 ldir = toL * (1.0f / ld);
                    const float lndl = Dot(N, ldir);
                    if (lndl <= 0.0f) continue;

                    float cone = 1.0f;
                    if (lt.spotScale > 0.0f) {
                        const float c = Dot(-ldir, lt.direction) * lt.spotScale + lt.spotOffset;
                        cone = std::min(1.0f, std::max(0.0f, c));
                        cone *= cone;
                        if (cone <= 1e-5f) continue;
                    }

                    Ray s;
                    s.origin = biasPos;
                    s.dir = ldir;
                    s.tMax = std::max(1e-3f, ld - 2.0f * d_.normalBias);
                    if (bvh.Occluded(s)) continue;

                    const float rr = ld / lt.radius;
                    const float win = std::max(0.0f, 1.0f - rr * rr * rr * rr);
                    const float att = (win * win) / std::max(d2, 1e-4f);
                    E = E + lt.colorIntensity * (att * cone * lndl / kPi);
                }
            }

            if (env.multiBounce) E = E + Irradiance(biasPos, N, true, dir * -std::min(d_.viewBias, 0.5f * h.t));

            const Vec3 em = env.emissive ? env.emissive(h.tri) : Vec3{};
            L = alb * E + em;
            dist = h.t;
        } else if (env.sky) {
            L = env.sky(dir);
        }

        float y[9];
        Ibl::ShBasis(dir, y);
        for (int k = 0; k < 9; ++k) acc.c[k] = acc.c[k] + L * (y[k] * w);

        const float dc = dist < visDist ? dist : visDist;
        for (int t = 0; t < T; ++t) {
            const float c = Dot(dir, texDir[t]);
            if (c <= 0.9f) continue;   // cos^128 ja e desprezivel
            const float c2 = c * c, c4 = c2 * c2, c8 = c4 * c4, c16 = c8 * c8, c32 = c16 * c16, wt = c32 * c32 * c32 * c32;
            wsum[t] += wt;
            sum1[t] += wt * (nearest ? 1.0f / std::max(dc, 1e-2f) : dc);
            sum2[t] += wt * dc * dc;
        }
    }

    // Mais de 25% de back-faces: a sonda esta dentro de geometria. Sai pelo lado mais curto que de num lugar livre; sem saida, fica desligada.
    if (d_.classify && backHits * 4u > uint32_t(dirs_.size())) {
        Vec3 off;
        if (!p.relocated && FindExit(bvh, env, pos, p.offset, closestBackDir, off)) {
            ResetProbe(p, i);
            p.offset = off;
            p.relocated = true;
            return;
        }
        p.dead = true;
        valid_[i] = 1;   // resolvido: nao conta como pendente
        p.count = d_.maxSamples > 0 ? d_.maxSamples : 1;
        return;
    }

    // Colada numa superficie a sonda ve quase so aquele pedaco de parede: afasta uma vez, sem passar da superficie oposta.
    if (d_.classify && !p.relocated && closestFrontDist < 0.2f * d_.spacing) {
        Ray away;
        away.origin = pos; away.dir = closestFrontN; away.tMin = 1e-3f; away.tMax = 0.8f * d_.spacing;
        Hit h;
        const float room = bvh.Intersect(away, h) ? 0.5f * (h.t - closestFrontDist) : d_.spacing;
        const float move = std::min(0.25f * d_.spacing - closestFrontDist, room);
        const Vec3 off = p.offset + closestFrontN * move;
        if (move > 0.02f * d_.spacing && Length(off) <= 0.45f * d_.spacing) {
            ResetProbe(p, i);
            p.offset = off;
            p.relocated = true;
            return;
        }
    }

    p.dead = false;
    const Ibl::Sh9 conv = Ibl::ConvolveCosine(acc);
    float newW = 1.0f;
    if (d_.maxSamples > 0) {
        // Primeira metade: peso >= minBlend, para a luz se propagar pelos rebatimentos. Segunda: media, para tirar o ruido.
        const uint32_t half = d_.maxSamples / 2u;
        newW = p.count < half ? std::max(1.0f / float(p.count + 1u), d_.minBlend) : 1.0f / (1.0f / d_.minBlend + float(p.count - half));
    } else if (valid_[i]) {
        newW = 1.0f - d_.hysteresis;
    }
    const float oldW = 1.0f - newW;

    for (int k = 0; k < 9; ++k) p.irr.c[k] = conv.c[k] * newW + p.irr.c[k] * oldW;
    for (int t = 0; t < T; ++t) {
        if (wsum[t] > 1e-4f) {
            const float m1 = nearest ? wsum[t] / sum1[t] : sum1[t] / wsum[t];
            p.m1[t] = m1 * newW + p.m1[t] * oldW;
            p.m2[t] = (sum2[t] / wsum[t]) * newW + p.m2[t] * oldW;
        }
    }
    valid_[i] = 1;
    if (d_.maxSamples == 0 || p.count < d_.maxSamples) ++p.count;

    // Marca paredes nos 6 eixos (-X, +X, -Y, +Y, -Z, +Z) para a leitura nao misturar sondas separadas por parede.
    if (d_.surfaceBias > 0.0f && (p.count <= 2u || d_.maxSamples == 0)) {
        const uint32_t ix = i % d_.nx, iy = (i / d_.nx) % d_.ny, iz = i / (d_.nx * d_.ny);
        const int dirs[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
        uint8_t mask = 0;
        for (int b = 0; b < 6; ++b) {
            const int nx = int(ix) + dirs[b][0], ny = int(iy) + dirs[b][1], nz = int(iz) + dirs[b][2];
            if (nx < 0 || nx >= int(d_.nx) || ny < 0 || ny >= int(d_.ny) || nz < 0 || nz >= int(d_.nz)) continue;
            const uint32_t j = uint32_t(nx) + d_.nx * (uint32_t(ny) + d_.ny * uint32_t(nz));
            const Vec3 npos = Position(j) + probes_[j].offset;
            const Vec3 dpos = npos - pos;
            const float len = Length(dpos);
            bool blocked = false;
            if (len > 2e-3f) {
                Ray r; r.origin = pos; r.dir = dpos * (1.0f / len); r.tMin = 1e-3f; r.tMax = len - 1e-3f;
                blocked = bvh.Occluded(r);
            }
            if (blocked) mask |= uint8_t(1u << b);
            const uint8_t opp = uint8_t(1u << (b ^ 1));
            if (blocked) probes_[j].wallMask |= opp;
            else probes_[j].wallMask &= ~opp;
        }
        p.wallMask = mask;
    }
}

uint32_t ProbeGrid::Update(const Bvh& bvh, const ProbeEnvironment& env, uint32_t budget) {
    const uint32_t n = Count();
    if (n == 0) return 0;
    const uint32_t limit = (budget == 0 || budget > n) ? n : budget;
    uint32_t done = 0;

    // 1) Probes sem amostra (count == 0) tem prioridade.
    for (uint32_t k = 0; k < n && done < limit; ++k) {
        const uint32_t idx = (cursor_ + k) % n;
        if (!probes_[idx].dead && probes_[idx].count == 0) {
            UpdateOne(bvh, env, idx);
            ++done;
        }
    }

    // 2) Probes ainda nao convergidos (ou todos se maxSamples == 0).
    for (uint32_t k = 0; k < n && done < limit; ++k) {
        const uint32_t idx = (cursor_ + k) % n;
        const Probe& p = probes_[idx];
        if (p.dead) continue;
        if (d_.maxSamples > 0 && p.count >= d_.maxSamples) continue;
        UpdateOne(bvh, env, idx);
        ++done;
    }

    cursor_ = (cursor_ + limit) % n;
    if (done > 0 && (cursor_ == 0 || limit == n || cursor_ < limit)) ++frame_;
    stats_.updatedLast = done;
    return done;
}

uint32_t ProbeGrid::InvalidateRegion(const Aabb& changed) {
    const Aabb reach = changed.Expanded(d_.invalidateRadius > 0.0f ? d_.invalidateRadius : d_.maxDistance);
    uint32_t n = 0;
    for (uint32_t i = 0; i < Count(); ++i) {
        const Vec3 p = Position(i);
        if (p.x < reach.lo.x || p.x > reach.hi.x || p.y < reach.lo.y || p.y > reach.hi.y || p.z < reach.lo.z || p.z > reach.hi.z) continue;
        if (valid_[i] || probes_[i].count > 0) {
            ResetProbe(probes_[i], i);
            ++n;
        }
    }
    return n;
}

void ProbeGrid::InvalidateAll() {
    for (uint32_t i = 0; i < Count(); ++i) ResetProbe(probes_[i], i);
}

void ProbeGrid::Touch(uint32_t keep) {
    for (uint32_t i = 0; i < Count(); ++i) {
        if (probes_[i].dead) {   // um objeto pode ter saido de cima dele
            probes_[i].dead = false; probes_[i].count = 0; valid_[i] = 0;
            continue;
        }
        if (keep == 0) {
            ResetProbe(probes_[i], i);
        } else if (probes_[i].count > keep) {
            probes_[i].count = keep;
        }
    }
}

void ProbeGrid::Recenter(const Vec3& newOrigin) {
    const int dx = int(std::lround((newOrigin.x - d_.origin.x) / d_.spacing));
    const int dy = int(std::lround((newOrigin.y - d_.origin.y) / d_.spacing));
    const int dz = int(std::lround((newOrigin.z - d_.origin.z) / d_.spacing));
    if (dx == 0 && dy == 0 && dz == 0) return;

    const Vec3 snapped = d_.origin + Vec3{float(dx), float(dy), float(dz)} * d_.spacing;
    std::vector<Probe> nextP(Count());
    std::vector<uint8_t> nextV(Count(), 0);
    const float vd = 2.0f * d_.spacing;

    for (uint32_t z = 0; z < d_.nz; ++z) {
        for (uint32_t y = 0; y < d_.ny; ++y) {
            for (uint32_t x = 0; x < d_.nx; ++x) {
                const uint32_t dst = x + d_.nx * (y + d_.ny * z);
                const int sx = int(x) + dx, sy = int(y) + dy, sz = int(z) + dz;
                if (sx >= 0 && sx < int(d_.nx) && sy >= 0 && sy < int(d_.ny) && sz >= 0 && sz < int(d_.nz)) {
                    const uint32_t src = uint32_t(sx) + d_.nx * (uint32_t(sy) + d_.ny * uint32_t(sz));
                    nextP[dst] = probes_[src];
                    nextV[dst] = valid_[src];
                } else {
                    for (int o = 0; o < kVisTexels; ++o) {
                        nextP[dst].m1[o] = vd;
                        nextP[dst].m2[o] = vd * vd;
                    }
                }
            }
        }
    }
    d_.origin = snapped;
    probes_ = std::move(nextP);
    valid_ = std::move(nextV);
}

bool ProbeGrid::IsConverged() const {
    if (d_.maxSamples == 0) return false;
    for (const Probe& p : probes_) {
        if (!p.dead && p.count < d_.maxSamples) return false;
    }
    return true;
}

Vec3 ProbeGrid::Irradiance(const Vec3& p, const Vec3& n, bool useVisibility, const Vec3& toViewer) const {
    const Vec3 pv = p + n * d_.surfaceBias + toViewer;
    auto probeSeen = [&](uint32_t i, const Probe& pr, float ahead) {
        const Vec3 pos = Position(i) + pr.offset;
        const Vec3 toProbe = pos - pv;
        const float dist = Length(toProbe);
        const Vec3 dir = dist > 1e-5f ? toProbe * (1.0f / dist) : n;
        const float bf = (Dot(dir, n) + 1.0f) * 0.5f;
        float seen = std::max(0.2f, bf * bf);
        if (d_.surfaceBias > 0.0f) {   // atras do plano da superficie: a luz que a sonda recebe nao chega a este lado
            seen *= std::max(0.01f, Saturate(ahead));
        }

        float ox, oy;
        OctaUv(toProbe * -1.0f, ox, oy);
        const int tx = int(std::floor(ox - 0.5f)), ty = int(std::floor(oy - 0.5f));
        const float ax = ox - 0.5f - float(tx), ay = oy - 0.5f - float(ty);
        float m1 = 0.0f, m2 = 0.0f, m1Min = 1e30f, m1Max = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int o = OctaWrap(tx + (k & 1), ty + (k >> 1));
            const float tw = ((k & 1) ? ax : 1.0f - ax) * ((k >> 1) ? ay : 1.0f - ay);
            const float t1 = pr.m1[o];
            m1 += t1 * tw; m2 += pr.m2[o] * tw;
            m1Min = std::min(m1Min, t1);
            m1Max = std::max(m1Max, t1);
        }
        float var = std::max(m2 - m1 * m1, 1e-3f);
        if (d_.maxVisSigma > 0.0f) {
            var = std::min(var, d_.maxVisSigma * d_.maxVisSigma);
            const float split = Saturate((m1Max - m1Min) / (0.75f * d_.spacing) - 1.0f);
            m1 = m1 + (m1Min - m1) * (0.85f * split);
        }
        float vis = 1.0f;
        if (dist > m1) {
            const float dd = dist - m1;
            vis = var / (var + dd * dd);
            vis = vis * vis * vis;
        }
        seen *= std::max(vis, 1e-4f);
        if (d_.surfaceBias > 0.0f && seen < 0.2f) seen *= seen * seen * 25.0f;   // sonda quase tapada some de vez (DDGI)
        return seen;
    };

    // A celula sai do ponto ja afastado da superficie: parede no plano das sondas cairia, por arredondamento, na celula do outro lado.
    const Vec3 q = (p + n * d_.surfaceBias - d_.origin) * (1.0f / d_.spacing);
    const int x0 = std::max(0, std::min(int(std::floor(q.x)), int(d_.nx) - 2));
    const int y0 = std::max(0, std::min(int(std::floor(q.y)), int(d_.ny) - 2));
    const int z0 = std::max(0, std::min(int(std::floor(q.z)), int(d_.nz) - 2));
    const float fx = Saturate(q.x - float(x0));
    const float fy = Saturate(q.y - float(y0));
    const float fz = Saturate(q.z - float(z0));

    Vec3 sum{}, sumTri{};
    float wsum = 0.0f, wTri = 0.0f;
    Vec3 evC[8]{};
    float wC[8]{};
    uint8_t maskC[8]{};
    int bestC = -1;
    float bestW = 0.0f;
    for (int c = 0; c < 8; ++c) {
        const int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
        const uint32_t i = uint32_t(x0 + dx) + d_.nx * (uint32_t(y0 + dy) + d_.ny * uint32_t(z0 + dz));
        const Probe& pr = probes_[i];
        if (!valid_[i] || pr.dead) continue;

        const float tri = (dx ? fx : 1.0f - fx) * (dy ? fy : 1.0f - fy) * (dz ? fz : 1.0f - fz);
        const Vec3 ev = Ibl::EvalSh(pr.irr, n);
        sumTri = sumTri + ev * tri;
        wTri += tri;

        float w = tri;
        if (useVisibility) {
            const float ahead = Dot(Position(i) + pr.offset - p, n) / d_.spacing * 5.0f + 0.5f;
            w *= probeSeen(i, pr, ahead);
        }
        w = std::max(w, 1e-12f * (tri > 0.0f ? 1.0f : 0.0f));
        evC[c] = ev;
        wC[c] = w;
        maskC[c] = pr.wallMask;
        if (w > bestW) { bestW = w; bestC = c; }
    }

    uint32_t reach = 0xFFu;
    if (useVisibility && d_.surfaceBias > 0.0f && bestC >= 0) {
        reach = 1u << bestC;
        for (int step = 0; step < 3; ++step) {
            uint32_t next = reach;
            for (int c = 0; c < 8; ++c) {
                if (!(reach & (1u << c))) continue;
                for (int a = 0; a < 3; ++a) {
                    const int nb = c ^ (1 << a);
                    const int bit = a * 2 + ((c & (1 << a)) ? 0 : 1);
                    if (!(maskC[c] & (1u << bit))) next |= 1u << nb;
                }
            }
            reach = next;
        }
    }
    for (int c = 0; c < 8; ++c) {
        if ((reach & (1u << c)) && wC[c] > 0.0f) {
            sum = sum + evC[c] * wC[c];
            wsum += wC[c];
        }
    }

    if (!useVisibility || d_.surfaceBias <= 0.0f) {
        if (wsum <= 1e-20f) return wTri > 0.0f ? sumTri * (1.0f / wTri) : Vec3{};
        return sum * (1.0f / wsum);
    }

    // Nenhuma sonda enxerga o ponto (quina cuja unica sonda esta desligada): dividir pela soma traria a luz do outro lado da parede inteira.
    Vec3 e = sum * (1.0f / std::max(wsum, 1e-6f));
    constexpr float kLowConf = 0.025f;
    if (wsum < kLowConf) {
        // Confianca baixa na quina: B-spline cubica nas 4x4x4 sondas ao redor, mantendo visibilidade e plano do ponto real.
        auto bsplineAxis = [](float qa, int dim, int idx[4], float w[4]) {
            const float qc = std::max(0.0f, std::min(qa, float(dim - 1)));
            const int b = std::min(int(std::floor(qc)), dim - 1);
            const float t = qc - float(b);
            const float om = 1.0f - t;
            w[0] = (om * om * om) * (1.0f / 6.0f);
            w[1] = ((3.0f * t - 6.0f) * t * t + 4.0f) * (1.0f / 6.0f);
            w[2] = (((-3.0f * t + 3.0f) * t + 3.0f) * t + 1.0f) * (1.0f / 6.0f);
            w[3] = (t * t * t) * (1.0f / 6.0f);
            idx[0] = b - 1; idx[1] = b; idx[2] = b + 1; idx[3] = b + 2;
            // Sondas presas na borda somam peso no indice valido para nao contar a mesma sonda duas vezes.
            if (idx[0] < 0) { w[1] += w[0]; w[0] = 0.0f; idx[0] = 0; }
            if (idx[3] >= dim) { w[2] += w[3]; w[3] = 0.0f; idx[3] = dim - 1; }
            if (idx[2] >= dim) { w[1] += w[2]; w[2] = 0.0f; idx[2] = dim - 1; }
        };
        int ix[4], iy[4], iz[4];
        float wx[4], wy[4], wz[4];
        bsplineAxis(q.x, int(d_.nx), ix, wx);
        bsplineAxis(q.y, int(d_.ny), iy, wy);
        bsplineAxis(q.z, int(d_.nz), iz, wz);

        uint8_t bMask[64]{};
        bool bReach[64]{};
        bool haveSeed = false;
        const int seedX = bestC >= 0 ? x0 + (bestC & 1) : -1;
        const int seedY = bestC >= 0 ? y0 + ((bestC >> 1) & 1) : -1;
        const int seedZ = bestC >= 0 ? z0 + (bestC >> 2) : -1;
        for (int oz = 0; oz < 4; ++oz) {
            for (int oy = 0; oy < 4; ++oy) {
                for (int ox = 0; ox < 4; ++ox) {
                    const int b = ox + 4 * (oy + 4 * oz);
                    const uint32_t i = uint32_t(ix[ox]) + d_.nx * (uint32_t(iy[oy]) + d_.ny * uint32_t(iz[oz]));
                    bMask[b] = probes_[i].wallMask;
                    if (ix[ox] == seedX && iy[oy] == seedY && iz[oz] == seedZ) {
                        bReach[b] = true;
                        haveSeed = true;
                    }
                }
            }
        }
        if (haveSeed) {
            for (int step = 0; step < 3; ++step) {
                bool next[64];
                std::memcpy(next, bReach, sizeof(next));
                for (int oz = 0; oz < 4; ++oz) for (int oy = 0; oy < 4; ++oy) for (int ox = 0; ox < 4; ++ox) {
                    const int b = ox + 4 * (oy + 4 * oz);
                    if (!bReach[b]) continue;
                    if (ox > 0 && !(bMask[b] & 1u)) next[b - 1] = true;
                    if (ox < 3 && !(bMask[b] & 2u)) next[b + 1] = true;
                    if (oy > 0 && !(bMask[b] & 4u)) next[b - 4] = true;
                    if (oy < 3 && !(bMask[b] & 8u)) next[b + 4] = true;
                    if (oz > 0 && !(bMask[b] & 16u)) next[b - 16] = true;
                    if (oz < 3 && !(bMask[b] & 32u)) next[b + 16] = true;
                }
                std::memcpy(bReach, next, sizeof(next));
            }
        }

        Vec3 sum1{};
        float wsum1 = 0.0f;
        for (int oz = 0; oz < 4; ++oz) {
            if (wz[oz] <= 0.0f) continue;
            for (int oy = 0; oy < 4; ++oy) {
                const float wyz = wy[oy] * wz[oz];
                if (wyz <= 0.0f) continue;
                for (int ox = 0; ox < 4; ++ox) {
                    const float bw = wx[ox] * wyz;
                    if (bw <= 0.0f) continue;
                    const int b = ox + 4 * (oy + 4 * oz);
                    if (haveSeed && !bReach[b]) continue;
                    const uint32_t i = uint32_t(ix[ox]) + d_.nx * (uint32_t(iy[oy]) + d_.ny * uint32_t(iz[oz]));
                    const Probe& pr = probes_[i];
                    if (!valid_[i] || pr.dead) continue;
                    const float ahead = Dot(Position(i) + pr.offset - p, n) / d_.spacing * 5.0f + 0.5f;
                    if (ahead <= 0.0f) continue;
                    const float w = bw * probeSeen(i, pr, ahead);
                    sum1 = sum1 + Ibl::EvalSh(pr.irr, n) * w;
                    wsum1 += w;
                }
            }
        }
        const Vec3 e1 = sum1 * (1.0f / std::max(wsum1, 1e-3f));   // piso maior: sondas quase tapadas, somadas, nao viram luz de fora
        const float u = Saturate(wsum * (1.0f / kLowConf));
        const float conf = u * u * (3.0f - 2.0f * u);
        const float better = Saturate((wsum1 - wsum) / std::max(wsum1, 1e-6f));
        e = e + (e1 - e) * ((1.0f - conf) * better);
    }
    return e;
}

void ProbeGrid::PackGpu(std::vector<uint32_t>& out) const {
    const uint32_t n = Count();
    out.resize(size_t(n) * kProbeGpuUints);
    for (uint32_t i = 0; i < n; ++i) {
        const Probe& pr = probes_[i];
        uint32_t* dst = out.data() + size_t(i) * kProbeGpuUints;

        uint16_t flags = uint16_t(pr.wallMask) << 2;
        if (valid_[i]) flags |= kProbeFlagValid;
        if (pr.dead) flags |= kProbeFlagDead;

        dst[0] = uint32_t(flags) | (uint32_t(FloatToHalf(pr.offset.x)) << 16);
        dst[1] = Pack2Halves(pr.offset.y, pr.offset.z);

        float sh[28]{};
        for (int k = 0; k < 9; ++k) {
            sh[k * 3 + 0] = pr.irr.c[k].x;
            sh[k * 3 + 1] = pr.irr.c[k].y;
            sh[k * 3 + 2] = pr.irr.c[k].z;
        }
        for (int k = 0; k < 14; ++k) dst[2 + k] = Pack2Halves(sh[k * 2], sh[k * 2 + 1]);
        for (int k = 0; k < kVisTexels; ++k) dst[16 + k] = Pack2Halves(pr.m1[k], pr.m2[k]);
    }
}

} // namespace LightPrism::Rt
