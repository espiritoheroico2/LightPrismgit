# Changelog

Mudanças notáveis da Light Prism. Formato inspirado em Keep a Changelog.

## Não lançado

### Adicionado
- `Rt::RtLocalVisibility`: sombra de luz pontual/spot com saída antecipada (`Occluded`), descarte de luz atrás da superfície e de luz além de `maxDistance`. Testado contra força bruta (`lp_rt_tests`).
- Layout plano `Rt::FlatBvh` (`ExportFlat`, `IntersectFlat`, `OccludedFlat`) para enviar o BVH a um `StructuredBuffer`, com teste de equivalência (`lp_bvh_flat_tests`).
- `Rt::ProbeGrid`: modo progressivo (`maxSamples`, para ao convergir), luzes ponto/spot e material emissivo, `classify` (probe dentro de geometria sai ou é desligado), `TightVisibility()` contra vazamento e `PackGpu()` (320 B por probe). Testes em `lp_probe_grid_tests`, inclusive sala fechada com a grade em cinco posições.
- `Post/Gtao.hpp`: referência CPU do GTAO em meia resolução.
- Teste `lp_bvh_flat_tests` no ctest e `CHANGELOG.md` (este arquivo).

### Alterado
- Pilha de travessia do BVH de 64 para 128 entradas, tanto em C++ (`kStackSize`) quanto no HLSL (`LP_BVH_STACK`), para a mesma profundidade máxima.
- Orçamento de clusters (`ClusterSystem`) é aprendido por vista (tamanho da tela): Scene e Game com tamanhos diferentes não se corrompem mais.
- Buffers do `ClusterSystem` só crescem (high-water). Encolher o orçamento de índices é o que economiza trabalho; recriar buffers no D3D12 custa caro.
- Com zero luzes locais, o `ClusterSystem` GPU pula os 5 dispatches de compute (fast-path). Antes, o teste esperava 4.

### Corrigido
- `Rt::ProbeGrid`: com paredes exatamente nos planos da grade, o pixel caía na célula de fora e recebia a luz do exterior (pontos claros e linhas). A célula agora sai do ponto afastado pela normal.
- `LightingSystem`: prioridade de luz NaN/infinita (posição ou intensidade inválidas vindas do ECS) vira 0, para não quebrar a ordenação.
- `LightingSystem`: o raio de corte dos clusters usa a intensidade já com pré-exposição; antes a luz sumia na borda.
- `ClusterSystem`: com cena vazia (fast-path), as estatísticas do readback são zero. Sem isso, o orçamento adaptativo nunca encolhia.
- `test_cluster_system` e `test_opt`: testes atualizados ao contrato atual (fast-path e buffers que só crescem).

## 0.1.0

- Núcleo: PBR, luzes point/spot/directional, clustered culling, CSM estável, IBL (SH9 + split-sum), SSAO, VSM, sombras por SDF, neblina volumétrica, probes de GI, PRT com cache.
- Backend Diligent opcional (`LP_ENABLE_DILIGENT`).
- Renderizador por software (`lp_softrender`) como referência visual.
