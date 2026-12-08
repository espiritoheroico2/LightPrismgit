#pragma once
// Referencia CPU do GTAO em meia resolucao (espelha gtao.hlsl linha a linha).
#include <cstdint>
#include <vector>

#include "LightPrism/Post/Ssao.hpp"

namespace LightPrism::Gtao {

struct GtaoConfig {
    uint32_t slices = 2;          // 1..4
    uint32_t steps = 3;           // 2..6
    float radius = 0.5f;          // metros
    float bias = 0.005f;          // metros
    float biasPerMeter = 0.001f;  // compensacao de fp16 ate 100 m
    float power = 1.0f;           // contraste: pow(ao, power)
    float blurDepthRel = 0.05f;   // limiar relativo de profundidade no blur e upsample
    float radiusScale = 1.4f;     // alcance das amostras = radius * radiusScale; calibrado com falloff contra o AO por raios
    float falloff = 0.3f;         // fracao final do alcance em que a amostra perde peso
    float fadeStart = 20.0f;      // metros
    float fadeEnd = 40.0f;
    float minRadiusPx = 2.0f;     // clamp minimo em pixels cheios
    float maxRadiusPx = 64.0f;    // clamp maximo em pixels cheios (cache)
};

// Indice Bayer 4x4 (0..15).
uint32_t Bayer4x4(uint32_t x, uint32_t y);

// Reparte `samples` leituras de profundidade em fatias e passos (8 = 2x2, 16 = 2x4, 32 = 4x4; cada passo le os dois lados).
void SetSamples(GtaoConfig& cfg, uint32_t samples);

// Passes individuais em meia resolucao e upsample para resolucao cheia.
void ComputeGtaoRawHalf(const GtaoConfig& cfg, const Ssao::SsaoInput& full, std::vector<float>& outHalf);
void BilateralBlurHalf(const GtaoConfig& cfg, const Ssao::SsaoInput& full, const std::vector<float>& rawHalf, std::vector<float>& outHalf);
void UpsampleGtao(const GtaoConfig& cfg, const Ssao::SsaoInput& full, const std::vector<float>& blurHalf, std::vector<float>& outFull);

// Pipeline completo: meia resolucao + blur 4x4 + upsample.
void ComputeGtaoHalf(const GtaoConfig& cfg, const Ssao::SsaoInput& full, std::vector<float>& outFull);

// Layout do cbuffer GtaoCB (b4), 80 bytes.
struct alignas(16) GtaoGPU {
    float proj00, proj11;
    float invWidth, invHeight;
    uint32_t width, height;
    uint32_t halfWidth, halfHeight;
    float radius, bias, biasPerMeter, power;   // radius ja multiplicado por radiusScale
    float fadeStart, fadeEnd, blurDepthRel, falloff;
    uint32_t slices, steps;
    float minRadiusPx, maxRadiusPx;
};
static_assert(sizeof(GtaoGPU) == 80, "GtaoGPU deve espelhar GtaoCB do HLSL");

GtaoGPU MakeGtaoGPU(const GtaoConfig& cfg, uint32_t width, uint32_t height, float proj00, float proj11);

} // namespace LightPrism::Gtao
