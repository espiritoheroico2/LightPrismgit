#pragma once
// Fase 6d — Grade de probes de iluminação global (estilo DDGI simplificado), por raios no BVH.
//
// Cada probe lança N raios por atualização (direções de Fibonacci com rotação aleatória por quadro), calcula a radiância que chega
// (céu se o raio escapa, superfície iluminada pelo sol + indireto da própria grade se acerta) e guarda a IRRADIÂNCIA em SH9 já
// convoluída com o cosseno (27 floats). A mistura com histerese (h ≈ 0.9) acumula milhares de raios ao longo dos quadros com poucos
// raios por quadro; com `budget` só uma fatia dos probes é atualizada por quadro (custo previsível, atualização em round-robin).
// Recepção de luz: 8 probes vizinhos com pesos trilineares × face (n·dir) × visibilidade. A visibilidade usa momentos (média e
// média dos quadrados) da distância de acerto num mapa octaédrico 8x8 por probe (raios pesados por cos^128 até o centro do texel, leitura bilinear) e
// Chebyshev — uma versão compacta do mapa de profundidade do DDGI — para a luz não vazar através de paredes finas.
// Invalidação regional: um objeto que se move marca como inválidos só os probes até `maxDistance` dele (o próximo update os substitui
// sem histerese). Mesma ideia do PRT, mas com iluminação dinâmica (céu/sol) e múltiplos rebatimentos.
// NÃO guarda a luz direta do sol sobre o receptor: essa vem do CSM/RT; o probe cobre céu + luz rebatida (difusa).
// Modo progressivo (maxSamples > 0): cada probe faz a media de ate maxSamples atualizacoes e para. Cena parada = zero raios e zero
// tremulacao. Touch() reabre a media quando luz ou geometria mudam. PackGpu() gera o buffer lido por gi_probes.hlsl.
#include <cstdint>
#include <functional>
#include <vector>

#include "LightPrism/Ibl/Ibl.hpp"
#include "LightPrism/Rt/Bvh.hpp"

namespace LightPrism::Rt {

struct ProbeLight {
    Vec3 position{0, 0, 0};
    float radius = 0.0f;
    Vec3 colorIntensity{0, 0, 0};   // cor * intensidade
    float spotScale = 0.0f;         // 0 = ponto; > 0 = spot
    Vec3 direction{0, -1, 0};       // unitaria, para onde o spot aponta
    float spotOffset = 0.0f;
};

struct ProbeGridDesc {
    Vec3 origin;
    float spacing = 2.0f;           // metros
    uint32_t nx = 8, ny = 4, nz = 8;
    uint32_t raysPerProbe = 64;
    float hysteresis = 0.9f;        // peso do historico no modo continuo (maxSamples = 0)
    float maxDistance = 60.0f;      // limite dos raios; sem acerto = ceu
    float normalBias = 0.02f;
    float invalidateRadius = 0.0f;  // alcance da invalidacao regional (0 = maxDistance)
    uint32_t maxSamples = 0;        // 0 = continuo (histerese); > 0 = progressivo, para ao convergir
    float minBlend = 0.25f;         // modo progressivo: peso minimo da amostra nova na primeira metade; tira do historico o estado antigo e os primeiros rebatimentos
    float surfaceBias = 0.0f;       // metros: afasta o ponto da superficie (normal) na escolha da celula e na visibilidade, e descarta sondas atras do plano da superficie; sem isso paredes finas vazam luz
    float viewBias = 0.0f;          // metros: afasta o ponto tambem na direcao de quem olha; perto de um canto a normal sozinha continua colada na parede vizinha
    float maxVisSigma = 0.0f;       // metros: teto do desvio no teste de Chebyshev (0 = sem teto); paredes vistas de lado tem desvio grande e deixariam luz passar. Com teto, a distancia media do mapa e harmonica (vale o obstaculo mais perto)
    bool classify = false;          // probe dentro de geometria (faces de costas) sai pelo lado livre mais perto ou e desligado, e probe colado numa superficie se afasta; exige malhas com faces para fora

    // Recuos calibrados contra vazamento (test_probe_grid.cpp): proporcionais ao espacamento.
    void TightVisibility() { surfaceBias = 0.1f * spacing; viewBias = 0.5f * spacing; maxVisSigma = 0.1f * spacing; }
};

struct ProbeEnvironment {
    const std::vector<Triangle>* triangles = nullptr;
    std::function<Vec3(uint32_t tri)> albedo;
    std::function<Vec3(uint32_t tri)> emissive;          // opcional: radiancia emissiva
    const std::vector<ProbeLight>* lights = nullptr;     // opcional: luzes ponto/spot
    Ibl::EnvFn sky;
    Vec3 sunToLight{0, 1, 0};
    Vec3 sunIrradiance{0, 0, 0};                         // iluminancia perpendicular (rgb)
    bool multiBounce = true;
};

struct ProbeStats {
    uint64_t raysCast = 0;
    uint32_t updatedLast = 0;
};

// Flags empacotados nos 16 bits baixos de uint[0] do PackGpu.
constexpr uint16_t kProbeFlagValid = 1u << 0;
constexpr uint16_t kProbeFlagDead  = 1u << 1;
// Bits 2..7: parede entre a sonda e a vizinha axial (-X, +X, -Y, +Y, -Z, +Z).
constexpr uint32_t kProbeGpuUints = 80;

class ProbeGrid {
public:
    void Init(const ProbeGridDesc& d);
    uint32_t Count() const { return d_.nx * d_.ny * d_.nz; }
    const ProbeGridDesc& Desc() const { return d_; }
    Vec3 Position(uint32_t i) const {
        return d_.origin + Vec3{float(i % d_.nx), float((i / d_.nx) % d_.ny), float(i / (d_.nx * d_.ny))} * d_.spacing;
    }

    // Atualiza ate `budget` probes (0 = todos); probes sem amostra vao primeiro.
    uint32_t Update(const Bvh& bvh, const ProbeEnvironment& env, uint32_t budget = 0);
    uint32_t InvalidateRegion(const Aabb& changed);
    void InvalidateAll();

    // Luz ou geometria mudou: reduz a contagem para `keep` (transicao sem salto). Probes desligados sao testados de novo.
    void Touch(uint32_t keep = 4);

    // Desloca a grade por celulas inteiras preservando probes que continuam dentro.
    void Recenter(const Vec3& newOrigin);

    // Irradiancia/pi (multiplique pelo albedo) em `p` com normal `n`.
    // `toViewer`: deslocamento em metros na direcao de quem olha (viewBias, limitado a metade da distancia), usado so no teste de visibilidade.
    Vec3 Irradiance(const Vec3& p, const Vec3& n, bool useVisibility = true, const Vec3& toViewer = {0, 0, 0}) const;

    // Empacota kProbeGpuUints (320 B) por probe, lido por shaders/Rt/ProbeGrid.hlsli:
    // [0]: flags(16) | offX(16), [1]: offY(16) | offZ(16),
    // [2..15]: 27 coeficientes de SH + 1 livre, [16..79]: (m1, m2) de cada texel do mapa 8x8.
    void PackGpu(std::vector<uint32_t>& out) const;

    const ProbeStats& Stats() const { return stats_; }
    uint64_t Bytes(bool fp16 = true) const { return uint64_t(Count()) * ((27 + 2 * kVisTexels) * (fp16 ? 2u : 4u)); }
    uint32_t InvalidCount() const {
        uint32_t n = 0;
        for (uint8_t v : valid_) n += v ? 0u : 1u;
        return n;
    }
    uint32_t DeadCount() const {
        uint32_t n = 0;
        for (const Probe& p : probes_) n += p.dead ? 1u : 0u;
        return n;
    }
    bool IsConverged() const;

private:
    static constexpr int kVisRes = 8, kVisTexels = kVisRes * kVisRes;   // 4x4 nao basta: o centro do texel fica longe dos eixos e paredes retas vazam
    struct Probe {
        Ibl::Sh9 irr{};
        float m1[kVisTexels]{};
        float m2[kVisTexels]{};
        Vec3 offset{0, 0, 0};
        uint32_t count = 0;
        uint8_t wallMask = 0;
        bool dead = false;
        bool relocated = false;
    };

    void ResetProbe(Probe& p, uint32_t idx);
    bool FindExit(const Bvh& bvh, const ProbeEnvironment& env, const Vec3& pos, const Vec3& offset, const Vec3& nearestBack, Vec3& out) const;
    void UpdateOne(const Bvh& bvh, const ProbeEnvironment& env, uint32_t i);

    ProbeGridDesc d_;
    std::vector<Probe> probes_;
    std::vector<uint8_t> valid_;
    std::vector<Vec3> dirs_;
    uint32_t cursor_ = 0, frame_ = 0;
    ProbeStats stats_;
};

} // namespace LightPrism::Rt
