---
title: "Plano de Porte do 3-opt para TSP/VRP e Integridade de Coorte Estatística (Fase 18)"
description: >
  Plano em 5W2H para levar o 3-opt do experimento `experiment-comparing-3opt-and-2opt`
  para `src/` em quatro mudanças empilhadas: extração de primitivas CUDA e de topologia
  compartilhadas com o 2-opt (sem alteração de comportamento), 3-opt para TSP, 3-opt
  intra-rota para VRP e travas de integridade de coorte na análise estatística
  (`BUG-120` a `BUG-123`), com revisão humana ao fim de cada lote.
created: 2026-11-30
status: draft
author:
  - "Lucas Galdino"
  - "Claude Opus 5.5"
type: plan
scope: global
modifications:
  - date_modified: 2026-11-30
    modifications:
      - description: >
          Criação do plano da Fase 18 com as decisões `DP18-1` a `DP18-4`, os defeitos
          `BUG-120` a `BUG-123` e as Tasks `18.1` a `18.8` em quatro lotes, após as decisões
          do usuário sobre local dos cabeçalhos CUDA, classe separada para o 3-opt
          intra-rota, `candidate_k` em VRP, política de erro para coortes divergentes e
          rejeição de coortes com mais de um tipo de problema.
      - description: >
          Conclusão do Lote 1 (Tasks 18.1–18.2) e repontamento das referências ao
          `two_opt_common.cuh`, movido para `local_search/kernels/`, e ao `_resolve_topology`,
          removido de `two_opt.py` e substituído por `route_helpers.py::resolve_route_topology`.
      - description: >
          Medição dos protótipos de arg-min de bloco com chave `int` por warp shuffle e revisão
          de escopo: o arg-min foi removido da Task 18.1 (0,99×–1,01× em `two_opt_batch.cu` e
          `two_opt_multi_move.cu`, com tours bit-idênticos quando a chave segue a ordem da árvore
          de redução); o 3-opt reutiliza `block_reduce_argmin_double_int`, e o desempate passa a
          ser registrado na Task 18.4 e em `DP18-2`.
  - date_modified: 2026-11-30
    modifications:
      - description: >
          Conclusão do Lote 2 (Tasks 18.3–18.4): núcleo CPU `LocalSearchCPUTourThreeOpt`
          (`three_opt.py`) e núcleo GPU `LocalSearchGPUTourThreeOpt` (`three_opt_gpu.py`, kernels
          `three_opt_*.cu` e `three_opt_common.cuh`) criados a partir do experimento; experimento
          migrado para a classe do núcleo e cópias apagadas; links mortos das referências ao
          experimento repontados ou convertidos em código histórico; aguardando revisão do
          usuário antes do Lote 3.
  - date_modified: 2026-12-02
    modifications:
      - description: >
          Lotes 3, 3b e 4 implementados (Tasks 18.5, 18.6, 18.13, 18.14, 18.7 e 18.8) e
          registrado o Lote 5 (Tasks 18.18 a 18.30). Registrados `DP18-12` a `DP18-20` e
          `BUG-144` a `BUG-146` na tabela de símbolos. Após a verificação dos DoDs, as Tasks
          18.5 e 18.14 foram marcadas como concluídas; as demais permanecem em revisão, com a
          razão de tempo da 18.13, os portões 1, 5, 7 e 8 da 18.6 e a paridade byte a byte de
          `results/checkpoints` da 18.7 e da 18.8 registradas como pendências.
  - date_modified: 2026-12-02
    modifications:
      - description: >
          Decisões do usuário de 2026-12-02 incorporadas: `src/` usa a variante C (um warp por
          rota) com `hybrid_threshold` opcional; `results_v4/` deixou de existir e os padrões
          passam a ser `results/`; `optimal <= 0` vira erro e o gap de referência usa o melhor
          custo da coorte; o relatório separa coortes por `problem_type`. Referências a
          `results_v4/checkpoints` trocadas por `results/checkpoints` nas DoDs das Tasks 18.7 e
          18.8 e no escopo proibido; correção dos links `anchor_best_exhaustive` e
          `three_opt_topology`.
  - date_modified: 2026-12-02
    modifications:
      - description: >
          Renumeração dos defeitos da Fase 18 que colidiam com a Fase 19 (reserva registrada em
          [table-of-symbols.plan.md](./table-of-symbols.plan.md)). Links mortos do experimento 3-opt repontados para
          `experiment-comparing-route-3opt-kernels/`. Tasks 18.7, 18.8 e 18.13 marcadas como
          concluídas com evidência do experimento `experiment-validating-3opt-and-cohort-integrity`;
          Task 18.6 com Solution registrada e reprovação no portão 8; Task 18.31 registrada.
related_files:
  - "[table-of-symbols.plan.md](./table-of-symbols.plan.md)"
  - "[plan-benchmarking-hardening.plan.md](./plan-benchmarking-hardening.plan.md)"
  - "[plan-cvrp-architecture-and-variants.plan.md](./plan-cvrp-architecture-and-variants.plan.md)"
  - "[AGENTS.md](../../AGENTS.md)"
  - "[three_opt_gpu.py](../../src/algorithms/strategies/local_search/three_opt_gpu.py)"
  - "[two_opt.py](../../src/algorithms/strategies/local_search/two_opt.py)"
  - "[two_opt_common.cuh](../../src/algorithms/strategies/local_search/kernels/two_opt_common.cuh)"
  - "[intra_route_two_opt.cuh](../../src/algorithms/strategies/local_search/kernels/intra_route_two_opt.cuh)"
  - "[problem_statistics.py](../../src/benchmarking/analysis/problem_statistics.py)"
  - "[cohort.py](../../src/benchmarking/analysis/cohort.py)"
  - "[checkpoint_validation.py](../../src/benchmarking/runner/checkpoint_validation.py)"
tags:
  - analysis/planning
  - algorithm/local-search
  - algorithm/three-opt
  - algorithm/vrp
  - analysis/statistics
  - benchmark/checkpoints
  - benchmark/reporting
  - review/quality
  - notes/planning
  - notes/handoff
---

# Plano de Porte do 3-opt para TSP/VRP e Integridade de Coorte Estatística (Fase 18)

## Escopo e regras

O 3-opt foi desenvolvido no experimento experimento `experiment-comparing-3opt-and-2opt` (`gpu_three_opt.py`, removido na Task 18.4 e restaurado em 2026-12-01) apenas para TSP: entende um tour cíclico (`(0, n)`) ou um único tour fechado no depósito (`(1, n - 1)`), mas não rotas VRP delimitadas por `0`, e duplica primitivas que já existem em `src/`. Este plano traz o operador para `src/` sem duplicação e, em paralelo, fecha as lacunas de integridade da análise estatística encontradas na mesma auditoria.

- **Escopo permitido:** `src/algorithms/strategies/local_search/`, `src/distances/kernels/`, `src/utils/kernels/`, `src/utils/route_helpers.py`, `src/benchmarking/analysis/`, `src/benchmarking/runner/checkpoint_*.py`, `src/cli/report.py`, testes correspondentes em `tests/`, a pasta do experimento de 3-opt, os esquemas JSON regenerados e `.agents/rules/python-typing-and-architecture.instructions.md` (§6, somente na `Task 18.1`).
- **Escopo proibido:** nenhuma alteração em `results/`; nenhum alias legado (`AGENTS.md` Regra 10); nenhuma mudança de comportamento do 2-opt nos Lotes 1 e 2; movimentos inter-rotas por segmentos (`Relocate(k, 0)`, `CROSS`) fora desta fase; nenhum `git commit`/`git push` sem aprovação explícita.
- **Execução:** cada task é delegada a um subagente — Sonnet com esforço alto para CUDA/python e Haiku com esforço alto apenas para sincronizar plano, tabela de símbolos e documentação — recebendo `AGENTS.md`, [testing.instructions.md](../../.agents/rules/testing.instructions.md), [python-typing-and-architecture.instructions.md](../../.agents/rules/python-typing-and-architecture.instructions.md) e a referência GPU de `code-review-and-quality`.
- **Revisão:** a execução para ao fim de cada lote para revisão do usuário, com auditoria `code-review-and-quality` (incluindo os portões acelerados 1–9) e as evidências de teste anexadas. Nenhuma task vira `[x]` sem essa auditoria (`AGENTS.md` Regra 14).
- **Verificação:** toda correção traz um teste que falha sem ela; ao fim de cada lote, código `0` em `pytest -m "not gpu and not slow"`, na suíte `-m gpu` dos módulos tocados, `mypy src tests benchmark_scripts`, `ruff check`, `schema_generator --check` e `benchmark_scripts.check_docs`.

## Fonte da verdade

Os identificadores `DP18-*` e `BUG-120` a `BUG-123` têm registro canônico em [table-of-symbols.plan.md](./table-of-symbols.plan.md#fase-18-dp18). As decisões de representação VRP (`DP17-2`), penalização (`DP17-9`) e nomenclatura por representação (`DP17-7`) permanecem válidas.

## Decisões fixadas

- `DP18-1`: Cabeçalhos CUDA ficam no `kernels/` do papel que os consome. Um `.cuh` só vive em `src/distances/kernels/` ou `src/utils/kernels/` quando é incluído por pelo menos duas pastas de papel, como [pairwise_device.cuh](../../src/distances/kernels/pairwise_device.cuh), incluído por seis. [two_opt_common.cuh](../../src/algorithms/strategies/local_search/kernels/two_opt_common.cuh) é incluído apenas por `local_search/kernels/` e migra para lá junto com o novo `three_opt_common.cuh`; o compilador já recebe `-I<kernel_dir>` via [gpu_helpers.py::_kernel_compile_options](../../src/utils/gpu_helpers.py).
- `DP18-2`: 3-opt para TSP como par `LocalSearchCPUTourThreeOpt`/`LocalSearchGPUTourThreeOpt`, com os 7 casos de reconexão do experimento e `candidate_k` sob as mesmas regras de topologia do 2-opt (`BUG-107`). As primitivas duplicadas pelo experimento são extraídas antes do porte, sem alterar o 2-opt, e o arg-min de bloco reutiliza [block_reductions.cuh::block_reduce_argmin_double_int](../../src/utils/kernels/block_reductions.cuh), sem arg-min novo com chave `int`; a topologia vem de metadados (`is_closed`, `return_to_depot`) num helper único.
- `DP18-3`: 3-opt intra-rota para VRP como classe separada `LocalSearchCPURouteThreeOpt`/`LocalSearchGPURouteThreeOpt`. Cada rota delimitada por `0` é otimizada isoladamente: o conjunto de clientes da rota não muda, então carga e número de veículos ficam invariantes; o excesso sobre $L_{\max}$ é penalizado por `PenaltyPolicy` ($\omega_L$) como no 2-opt intra-rota; rotas abertas (`OVRP`) são cobertas; e `candidate_k` reutiliza o mapeamento nó → (rota, posição) de [vrp_candidate_neighborhood_scan.cuh::vrp_ls_eval_customer](../../src/algorithms/strategies/local_search/kernels/vrp_candidate_neighborhood_scan.cuh).
- `DP18-4`: Integridade de coorte. Para cada problema, todos os algoritmos devem concordar em `problem_type`, dimensão, ótimo, número de execuções e `raw_seeds`; divergências levantam erro por padrão, e uma *flag* explícita permite a análise truncada, registrando a exceção no relatório. Uma coorte com mais de um `problem_type` é rejeitada, pois o procedimento de Friedman/Nemenyi compara métodos sobre conjuntos de dados da mesma tarefa (Demšar, 2006).
- `DP18-5`: A varredura exaustiva do 3-opt ganha o modo `skip_redundant_two_opt_cases`, desligado por padrão: com `True`, os casos 2 e 3 deixam de ser avaliados por tripla, e o teste de ordem de varredura passa a comparar o array produzido, não só o custo (`TASK 18.9`). Implementado na `TASK 18.9` por especialização em tempo de compilação. Por decisão do usuário, o flag é aceito com `candidate_k` (com listas de candidatos ativas ele não tem efeito, e as docstrings dizem isso), e a paridade do padrão com a cópia congelada é garantida por um teste `gpu` permanente.
- `DP18-6`: `is_closed` passa a ser `has_depot_endpoints`, sem alias; "Closed" passa a significar "a rota volta ao início" tanto no código quanto no guia de nomes, e as classes 3-opt atuais recebem o qualificador `Closed` até aceitarem caminhos (`TASK 18.10`). Implementado na `TASK 18.10`; por decisão do usuário, o `closed` derivado de `is_closed` nos kernels de 2-opt e 3-opt também virou `has_depot_endpoints`, e o nome foi mantido apesar da antiga heurística `_has_depot_endpoints(route)`, agora desambiguada na skill de revisão e no KB.
- `DP18-7` (revisto em 2026-12-01): o caminho aberto de veículo único continua sendo `TSP` ou `ATSP` com `return_to_depot=False`, sem tipo `OTSP`. O flag combina com simétrico e assimétrico (um tipo exigiria `OTSP` e `OATSP`), a TSPLIB95 não tem tipo para o caminho aberto, e o *runner* já não carrega ótimo de ciclo quando `return_to_depot` vem no config (`DP17-10`); a `TASK 18.11` garante isso com teste, inclusive no relatório. Antes: tipo `OTSP` próprio, com `TSP` + `return_to_depot=False` proibido.
- `DP18-8`: O 3-opt aceita caminhos pela aresta virtual de [analysis-3opt.md](../../documentation/knowledge-base/analysis-3opt.md), com início fixo ou livre; ciclos e rotas fechadas mantêm o mesmo código de máquina por especialização em tempo de compilação, e as classes voltam ao nome sem qualificador (`TASK 18.12`). Implementado na `TASK 18.12`: especialização `-DTHREE_OPT_OPEN_PATH`, SASS dos ciclos idêntico ao anterior, e as classes de volta aos nomes sem qualificador.
- `DP18-9`: ATSP recebe classes `...Asymmetric` com deltas dirigidos, geradas do mesmo código-fonte por templates; as classes simétricas levantam `ValueError` em instâncias assimétricas, e o caso simétrico não muda (`TASK 18.13`, `BUG-140`).
- `DP18-10`: O `HCP` é aceito pela redução clássica para TSP simétrico com custos 0/1 (custo 0 significa ciclo hamiltoniano encontrado); os kernels não mudam, e o trabalho fica nos dados e no relatório (`TASK 18.14`, depois do Lote 3).
- `DP18-11`: No 3-opt GPU, um empate de delta entre âncoras é decidido pela menor thread. As âncoras são distribuídas em passo $B$ (`B = prev_power_of_2(min(threads_per_block, max_anchors))`), então a ordem entre âncoras é `(i mod B, i)`; na CPU, é `i`. As duas ordens coincidem quando há no máximo $B$ âncoras. A paridade CPU/GPU é por custo, e os arrays só podem diferir num empate entre âncoras. A cópia congelada do experimento segue a mesma regra, o que preserva o `DP18-5` (`TASK 18.9`; decisão do usuário em 2026-12-01). Com início livre (`TASK 18.12`), as âncoras começam em `-1`, e a ordem passa a `((i + 1) mod B, i)`.

> [!NOTE]
> O custo do 3-opt intra-rota é muito menor que o do 3-opt sobre o tour inteiro. Com $K$ rotas de $s = n/K$ clientes, uma passada exaustiva custa $\mathcal{O}(s^3) = \mathcal{O}(n^3/K^3)$ por rota, e as $K$ rotas juntas custam $K \cdot \mathcal{O}(n^3/K^3) = \mathcal{O}(n^3/K^2)$, contra $\mathcal{O}(n^3)$ no TSP. O 2-opt intra-rota segue o mesmo raciocínio com ganho menor: $K \cdot \mathcal{O}(n^2/K^2) = \mathcal{O}(n^2/K)$. A redução vem de uma vizinhança menor (só movimentos dentro de cada rota) e supõe rotas de tamanho parecido; com uma única rota longa, o custo volta a $\mathcal{O}(n^3)$. Ainda assim, rotas longas ($s \approx 200$, cerca de $8 \times 10^6$ avaliações por rota) justificam `candidate_k`.

## Lote 1 — Primitivas compartilhadas sem mudança de comportamento (Tasks 18.1–18.2)

- [x] **Task 18.1: Extrair primitivas CUDA compartilhadas e mover `two_opt_common.cuh` para `local_search/kernels/` (`DP18-1`, `DP18-2`)**

  + **O quê:** Mover `two_opt_common.cuh` para `src/algorithms/strategies/local_search/kernels/`; extrair a reversão cooperativa de segmento (hoje escrita duas vezes em [two_opt_batch.cu](../../src/algorithms/strategies/local_search/kernels/two_opt_batch.cu) e uma em `three_opt_common.cuh::three_opt_reverse_segment` (removido na Task 18.4 e restaurado em 2026-12-01)) para um helper único (escopo revisado em `2026-11-30`: o arg-min de bloco com chave `int` foi removido após medição; ver Resumo); e corrigir a regra de três níveis de cabeçalhos.
  + **Por quê:** O experimento reimplementa `gpu_edge_distance` (`three_opt_common.cuh::three_opt_dist`, removido na Task 18.4 e restaurado em 2026-12-01, idêntico salvo o atalho `u == v`), a reversão de segmento e uma redução de bloco que termina num laço serial em `tid == 0` (`three_opt_common.cuh::three_opt_reduce_block_min`, removido na Task 18.4 e restaurado em 2026-12-01, portão 8). Portar o cabeçalho como está espalharia duplicações.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [two_opt_common.cuh](../../src/algorithms/strategies/local_search/kernels/two_opt_common.cuh), `src/algorithms/strategies/local_search/kernels/two_opt_{batch,multi_move,single}.cu`, [intra_route_two_opt.cuh](../../src/algorithms/strategies/local_search/kernels/intra_route_two_opt.cuh), [block_reductions.cuh::block_reduce_argmin_double_int](../../src/utils/kernels/block_reductions.cuh), [python-typing-and-architecture.instructions.md](../../.agents/rules/python-typing-and-architecture.instructions.md).
  + **Quando:** Primeira task da fase; sem dependências.
  + **Como:** Mover o cabeçalho e ajustar os `#include`; criar o helper de reversão (escopo revisado em `2026-11-30`: o arg-min de bloco com chave `int` foi removido após medição; ver Resumo); reescrever os kernels de 2-opt para consumi-lo; atualizar a regra para "compartilhado por ≥ 2 pastas de papel → `distances/` ou `utils/`; caso contrário, `kernels/` do papel".
  + **Esforço:** Médio.
  + **Impacto:** Base sem duplicação para os Lotes 2 e 3.
  + **DoD:** Tours do 2-opt GPU bit-idênticos aos de antes da mudança em `burma14` e `berlin52` (modos `batch`, `multi_move`, `naive`, com e sem `candidate_k`), paridade CPU/GPU existente aprovada, `grep -rn --exclude-dir={__pycache__,.mypy_cache,.pytest_cache,.ruff_cache} "two_opt_common.cuh" src/distances` -> `0` e `check_docs` com código `0`.

  + **Solution / O que foi feito:**
    - **Arquivos alterados:**
      + [two_opt_common.cuh::two_opt_reverse_segment](../../src/algorithms/strategies/local_search/kernels/two_opt_common.cuh) (arquivo movido com `git mv` de `src/distances/kernels/`)
      + [two_opt_batch.cu](../../src/algorithms/strategies/local_search/kernels/two_opt_batch.cu), [two_opt_multi_move.cu](../../src/algorithms/strategies/local_search/kernels/two_opt_multi_move.cu), [two_opt_single.cu](../../src/algorithms/strategies/local_search/kernels/two_opt_single.cu)
      + [python-typing-and-architecture.instructions.md](../../.agents/rules/python-typing-and-architecture.instructions.md) (§6, regra de cabeçalhos CUDA); oito documentos em `documentation/` repontados para o novo caminho
      + [test_unit_two_opt_boundaries.py::test_gpu_two_opt_kernels_use_block_wide_cooperative_reversal](../../tests/algorithms/strategies/local_search/test_unit_two_opt_boundaries.py)
    - **Resumo:** A reversão cooperativa de segmento, antes escrita duas vezes em `two_opt_batch.cu`, duas em `two_opt_multi_move.cu` e uma em `two_opt_single.cu`, passou a viver uma única vez em `two_opt_reverse_segment`, no cabeçalho compartilhado; os cinco trechos inline agora chamam o helper. O modo candidato reutiliza o helper com janela de tile vazia (`tile_start > tile_end`), de modo que a edição continua na memória global, como antes. O arg-min de bloco com chave `int` foi removido do escopo porque os protótipos não mostraram ganho (0,99×–1,01× em `two_opt_batch.cu` e `two_opt_multi_move.cu`; ver [analysis-gpu-reduction-patterns.md §Deterministic tie-breaking in block arg-min reductions](../../documentation/knowledge-base/analysis-gpu-reduction-patterns.md#deterministic-tie-breaking-in-block-arg-min-reductions)); o 3-opt reutiliza [block_reductions.cuh::block_reduce_argmin_double_int](../../src/utils/kernels/block_reductions.cuh).
    - **DoD atendido:** Baseline de 36 casos (`burma14` e `berlin52` × modos `batch`, `multi_move` e `naive` × `candidate_k` ∈ {`None`, `5`} × variantes plain e tiled com `max_shared_tour_cities=4`, além de distâncias sob demanda) capturada antes de qualquer edição. Após a mudança, `capture.py check` -> `check cases 36 equal 36` (`np.array_equal`), reexecutado de forma independente pelo orquestrador. `grep -rn --exclude-dir={__pycache__,.mypy_cache,.pytest_cache,.ruff_cache} "two_opt_common.cuh" src/distances` -> `0`; `pytest -m gpu tests` -> `293 passed`; `check_docs` -> `OK: no documentation drift detected` (2026-11-30).

- [x] **Task 18.2: Promover a resolução de topologia e o critério de `candidate_k` a um helper compartilhado (`DP18-2`)**

  + **O quê:** Mover `two_opt.py::_resolve_topology` (agora [route_helpers.py::resolve_route_topology](../../src/utils/route_helpers.py)) e o critério de [two_opt.py::LocalSearchGPUTourTwoOpt._uses_candidates](../../src/algorithms/strategies/local_search/two_opt.py) para [route_helpers.py](../../src/utils/route_helpers.py), substituindo os literais `{"CVRP", "OVRP", "DCVRP"}` por bandeiras de topologia.
  + **Por quê:** O 2-opt e o 3-opt do experimento repetem a mesma decisão em cópias divergentes (o experimento testa `problem_type == "CVRP"` em `gpu_three_opt.py::LocalSearchGPUThreeOpt` (removido na Task 18.4 e restaurado em 2026-12-01)), o que viola "topologia nomeada em vez de heurística posicional" de `code-review-and-quality`.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [two_opt.py](../../src/algorithms/strategies/local_search/two_opt.py), [route_helpers.py::resolve_route_bounds](../../src/utils/route_helpers.py).
  + **Quando:** Depois da Task 18.1.
  + **Como:** Expor um helper público que devolva `(is_closed, is_cyclic, fixed_start)` e outro que decida o uso de candidatos a partir desses metadados, da largura da rota e de `context.dimension`; reescrever o 2-opt CPU e GPU para usá-los.
  + **Esforço:** Baixo.
  + **Impacto:** Uma única regra de topologia para todas as buscas locais de tour.
  + **DoD:** Teste parametrizado sobre TSP cíclico, rota fechada `[0, …, 0]`, `OVRP` e sub-rota esparsa `[0, 5, 18, 0]`, falhando se uma topologia for classificada errado; `grep -rn --exclude-dir={__pycache__,.mypy_cache,.pytest_cache,.ruff_cache} '"CVRP", "OVRP", "DCVRP"' src/algorithms/strategies/local_search/` -> `0`.

  + **Solution / O que foi feito:**
    - **Arquivos alterados:**
      + [route_helpers.py::resolve_route_topology](../../src/utils/route_helpers.py), [route_helpers.py::candidate_lists_admissible](../../src/utils/route_helpers.py) (helpers novos)
      + [two_opt.py::_resolve_candidates](../../src/algorithms/strategies/local_search/two_opt.py), [two_opt.py::LocalSearchGPUTourTwoOpt._uses_candidates](../../src/algorithms/strategies/local_search/two_opt.py) (delegam aos helpers; `two_opt.py::_resolve_topology` foi removido)
      + [test_unit_route_topology.py](../../tests/utils/test_unit_route_topology.py) (13 testes de CPU com `Problem` e `ProblemContext` reais)
    - **Resumo:** O `_resolve_topology` privado de `two_opt.py` foi apagado. `resolve_route_topology` devolve `(is_closed, is_cyclic, fixed_start)` a partir do `ProblemContext`, e `candidate_lists_admissible` decide o uso de candidatos com esses metadados, a largura da rota e `context.dimension`. Os literais `{"CVRP", "OVRP", "DCVRP"}` saíram. `problem_type` continua lido apenas pela constante `VRP_PROBLEM_TYPES` e apenas para `fixed_start`, porque nenhum outro metadado separa uma rota `OVRP` aberta (cabeça ancorada no depósito) de um caminho `TSP` aberto (cabeça livre). A checagem de VRP no portão de candidatos era redundante: `ProblemContext.is_closed` vale `problem_type in VRP_PROBLEM_TYPES and return_to_depot`, então todo contexto VRP é fechado ou não cíclico.
    - **DoD atendido:** Teste de mutação: inverter `has_depot` falhou 2 testes (`open-tsp-free-head`, `ovrp-open-depot-anchored`); remover `not is_cyclic` do portão de candidatos falhou os mesmos 2 casos; restaurado -> `13 passed`. `grep -rn --exclude-dir={__pycache__,.mypy_cache,.pytest_cache,.ruff_cache} '"CVRP", "OVRP", "DCVRP"' src/algorithms/strategies/local_search/` -> `0`; `pytest -m "not gpu and not slow"` -> `1429 passed`; `mypy src tests benchmark_scripts` -> `Success: no issues found in 229 source files`; `ruff check` -> `All checks passed!` (2026-11-30).

## Lote 2 — 3-opt para TSP (Tasks 18.3–18.4)

- [x] **Task 18.3: Criar `LocalSearchCPUTourThreeOpt` a partir das funções de referência do experimento (`DP18-2`)**

  + **O quê:** Transformar `gpu_three_opt.py::cpu_three_opt_refine` (removido na Task 18.4 e restaurado em 2026-12-01) e as funções de delta e aplicação em uma estratégia `LocalSearchCPUTourThreeOpt` em `src/algorithms/strategies/local_search/three_opt.py`, com `candidate_k` e os tipos de modo correspondentes.
  + **Por quê:** Toda estratégia GPU precisa de uma gêmea CPU registrada e de teste de paridade ([testing.instructions.md §5](../../.agents/rules/testing.instructions.md)); no experimento, a referência CPU é só um conjunto de funções.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** `src/algorithms/strategies/local_search/three_opt.py`, `STRATEGY_REGISTRY`, esquemas JSON regenerados, `tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py`.
  + **Quando:** Depois do Lote 1.
  + **Como:** Usar o helper de topologia da Task 18.2; cobrir os 7 casos de reconexão; validar custo por recomputação a partir das coordenadas.
  + **Esforço:** Médio.
  + **Impacto:** Linha de base CPU justa para o 3-opt GPU.
  + **DoD:** Testes com oráculo independente (custo recomputado) em `burma14`/`berlin52`, tours fechados mínimos com `n == 3` e sub-rotas esparsas, falhando se um caso de reconexão for removido; `schema_generator --check` com código `0`.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [three_opt.py::LocalSearchCPUTourThreeOpt, ThreeOptCPUMode, tour_cost, three_opt_delta, apply_three_opt_case](../../src/algorithms/strategies/local_search/three_opt.py) (módulo novo)
      + [local_search/__init__.py](../../src/algorithms/strategies/local_search/__init__.py) e [strategies/__init__.py](../../src/algorithms/strategies/__init__.py) (registro em `STRATEGY_REGISTRY`)
      + [configs/schemas/algorithms.schema.json](../../configs/schemas/algorithms.schema.json) e [algorithms.schema.json](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/configs/algorithms.schema.json) (esquemas regenerados)
      + [test_unit_three_opt_cpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py) (33 testes)
      + [test_unit_algorithms_config_contract.py](../../tests/benchmarking/test_unit_algorithms_config_contract.py) (contagem do registro pinada de 32 para 34)
    - **Resumo:** O núcleo CPU do 3-opt de TSP, que no experimento era um conjunto de funções soltas (`cpu_three_opt_refine`, delta e aplicação), virou `LocalSearchCPUTourThreeOpt`, com modos em `ThreeOptCPUMode`. A topologia vem de `route_helpers.py::resolve_route_topology`, como no 2-opt, e não dos extremos da rota. Os 7 casos de reconexão foram mantidos, e `candidate_k` segue a vizinhança da GPU. `inner_candidate_k` ficou nas duas classes porque os configs do experimento o usam. Rotas abertas (`return_to_depot=False`) levantam `ValueError`: o experimento otimizava silenciosamente o custo cíclico. Entre erro e uma variante de caminho aberto, a escolha é decisão em aberto com o usuário.
    - **DoD atendido:**
      + Oráculo independente: o custo de cada tour é recomputado a partir das coordenadas e comparado ao custo reportado. A cobertura inclui `burma14` e `berlin52` (`test_converges_to_a_three_opt_local_optimum_on_burma14`, `test_candidate_neighbourhood_is_a_subset_of_the_exhaustive_one`), o tour fechado mínimo com três paradas (`test_minimal_closed_route_with_three_stops_is_unchanged`) e a sub-rota CVRP esparsa com depósitos preservados (`test_sparse_cvrp_sub_route_keeps_depots_and_matches_oracle`).
      + Teste que falha sem o caso (mutação): desabilitar a reconexão 4, 5, 6 ou 7 faz falhar 5, 4, 5 e 5 testes, respectivamente. Os casos 1–3 não são pegos pela varredura exaustiva, porque os casos 4–7 os alcançam quando um segmento tem uma única parada; a fórmula de delta deles é fixada por `test_scalar_delta_matches_recomputed_cost_for_every_case`.
      + `pytest -q tests/algorithms/strategies/local_search -k three_opt` -> `77 passed` (33 CPU + 44 GPU; a coleta foi conferida com `pytest --collect-only`, 2026-11-30).
      + `pytest -m "not gpu and not slow"` -> `1465 passed`; `mypy src tests benchmark_scripts` -> `no issues in 231 files`; `ruff check` e `ruff format --check` limpos nos arquivos tocados; `schema_generator --check` -> código `0` (2026-11-30).

- [x] **Task 18.4: Criar `LocalSearchGPUTourThreeOpt`, migrar o experimento e apagar as cópias (`DP18-1`, `DP18-2`)**

  + **O quê:** Portar `gpu_three_opt.py::LocalSearchGPUThreeOpt` (removido na Task 18.4 e restaurado em 2026-12-01) como `LocalSearchGPUTourThreeOpt`, com kernels `three_opt_{batch,multi_move,single}.cu` e `three_opt_common.cuh` em `src/algorithms/strategies/local_search/kernels/` consumindo as primitivas do Lote 1; carregar kernels por [gpu_helpers.py::load_kernel](../../src/utils/gpu_helpers.py); apontar o config do experimento para a classe do núcleo e apagar as cópias do experimento (escopo alterado em 2026-12-01 por decisão do usuário: as cópias ficam como oráculo congelado; ver a Nota de 2026-12-01).
  + **Por quê:** O experimento mantém um carregador próprio de kernels (`_compile_three_opt_kernel_cached`, padrão removido no `BUG-116`) e um cabeçalho de 543 linhas com duplicações.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** `src/algorithms/strategies/local_search/three_opt.py`, `src/algorithms/strategies/local_search/kernels/`, [algorithms.json (3-opt)](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/configs/algorithms.json), `tests/algorithms/strategies/local_search/test_unit_three_opt_gpu.py`.
  + **Quando:** Depois da Task 18.3.
  + **Como:** Mover os testes do experimento para `tests/`, manter o *runner*, os resultados e a documentação do experimento, e regenerar o esquema local do experimento.
  + **Esforço:** Alto.
  + **Impacto:** 3-opt disponível no núcleo para qualquer config TSP.
  + **DoD:** Paridade CPU/GPU (custo igual dentro da tolerância e rotas válidas) em `burma14`/`berlin52`; portões acelerados 1, 3, 5 e 8 com evidência (`__wrapped__` ≈ chamada decorada, `cache_info().currsize` constante, guarda de grade, nenhum laço serial em `tid == 0`); `grep -rn --exclude-dir={__pycache__,.mypy_cache,.pytest_cache,.ruff_cache} "LocalSearchGPUThreeOpt\|three_opt_dist\|_compile_three_opt_kernel_cached" src configs` -> nenhuma linha (DoD ajustada em 2026-12-01: o núcleo não depende do experimento; `tests/` fica de fora porque o teste de paridade permanente carrega a cópia congelada); teste de contrato dos configs de experimento aprovado.
  + **Nota (Lote 1):** o 3-opt reutiliza [block_reductions.cuh::block_reduce_argmin_double_int](../../src/utils/kernels/block_reductions.cuh) (desempate pelo menor índice), então, em empates, pode escolher um movimento diferente do kernel do experimento; substituir as reduções do 2-opt foi medido e descartado (0,99×–1,01× em `batch` e `multi_move`).
  + **Nota (2026-12-01):** por decisão do usuário, as seis cópias do experimento foram restauradas com `git restore --source=HEAD`, para o experimento voltar a reproduzir `results/` sem depender do `src/`. Com isso, o grep da DoD volta a casar com `gpu_three_opt.py`, e a task volta para `[ ]`. Resolvido em 2026-12-01 (D1): (a) as quatro entradas 3-opt do `configs/algorithms.json` do experimento voltaram a carregar a cópia congelada por `module`, e cada uma ganhou um gêmeo `*_core` com `LocalSearchGPUTourThreeOpt` e os mesmos parâmetros; (b) a DoD de grep passou a verificar `src` e `configs`.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [three_opt_gpu.py::LocalSearchGPUTourThreeOpt, ThreeOptGPUMode](../../src/algorithms/strategies/local_search/three_opt_gpu.py) (módulo novo)
      + [three_opt_batch.cu::three_opt_batch_kernel](../../src/algorithms/strategies/local_search/kernels/three_opt_batch.cu), [three_opt_multi_move.cu::three_opt_multi_move_batch_kernel](../../src/algorithms/strategies/local_search/kernels/three_opt_multi_move.cu), [three_opt_single.cu::three_opt_kernel](../../src/algorithms/strategies/local_search/kernels/three_opt_single.cu), [three_opt_common.cuh::three_opt_elect_best, three_opt_apply_reconnection, three_opt_scan_neighborhood](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) (kernels novos)
      + [test_unit_three_opt_gpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_gpu.py) (44 testes)
      + [algorithms.json](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/configs/algorithms.json) (no D1, as entradas `ThreeOpt_Batch_GPU`, `ThreeOpt_MultiMove_GPU`, `ThreeOpt_Batch_GPU_less_candidates` e `ThreeOpt_MultiMove_GPU_less_candidates` voltaram a carregar a cópia congelada por `module`, e cada uma ganhou um gêmeo `*_core` com `LocalSearchGPUTourThreeOpt`; o esquema local foi regenerado), [compare_3opt_2opt_runner.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/compare_3opt_2opt_runner.py) e [knowledge-three-opt-gpu-local-search.md](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/docs/knowledge-three-opt-gpu-local-search.md) (docstring e parágrafo reescritos no D1 para descrever a cópia congelada e os gêmeos)
      + Apagados do experimento na Task 18.4 e restaurados em 2026-12-01 (ver a Nota de 2026-12-01): [gpu_three_opt.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/gpu_three_opt.py), [three_opt_batch.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/kernels/three_opt_batch.cu), [three_opt_multi_move.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/kernels/three_opt_multi_move.cu), [three_opt_single.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/kernels/three_opt_single.cu), [three_opt_common.cuh](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/kernels/three_opt_common.cuh) e [test_gpu_three_opt.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/test_gpu_three_opt.py).
    - **Resumo:** O kernel GPU foi portado como `LocalSearchGPUTourThreeOpt`, com os modos `batch`, `multi_move` e `naive` (`ThreeOptGPUMode`). Os kernels reutilizam as primitivas do Lote 1 e do 2-opt: `gpu_edge_distance`, `two_opt_reverse_segment` (de `two_opt_common.cuh`) e `block_reduce_argmin_double_int` na eleição do melhor movimento, com desempate pelo menor índice. Topologia e `candidate_k` vêm de `resolve_route_topology` e `candidate_lists_admissible`, e os kernels são carregados por `load_kernel`, sem o carregador próprio do experimento. Em empates, o desempate pode escolher um movimento diferente do kernel do experimento (ver a Nota do Lote 1). O `multi_move` da CPU é uma referência gulosa por âncora, não idêntica à GPU; os testes exigem validade e custo não pior que o do passo mais íngreme. Rotas abertas levantam `ValueError`, como na classe CPU. A guarda de topologia aberta está duplicada em `three_opt.py::three_opt_topology` e `three_opt_gpu.py::LocalSearchGPUTourThreeOpt._launch_geometry`, e deve ser consolidada quando a Task 18.5 adicionar o terceiro ponto de chamada. Os resultados congelados em `results/` mantêm o nome antigo `LocalSearchGPUThreeOpt` de propósito, porque são dados históricos e não foram editados. O teste de contrato dos configs do experimento é coberto por `tests/benchmarking/test_unit_algorithms_config_contract.py::test_experiment_algorithm_configs_match_local_schema_and_pass_preflight`; o antigo `test_config_relative_loading_and_validation` não foi portado por essa razão.
    - **DoD atendido:**
      + Paridade bit a bit com o código do experimento: 768/768 tours idênticos em 24 configurações (`burma14` e `berlin52`, população 32, semente 123, modos `batch`, `multi_move` e `naive` × `candidate_k` ∈ {`None`, `5`} × passes ∈ {`1`, `3`}). A classe do experimento foi restaurada de `git show HEAD:` num diretório temporário e comparada com a classe do núcleo; a classe antiga também reproduz a linha de base anterior ao porte, com 768/768 (2026-11-30).
      + Paridade CPU/GPU: o custo do melhor tour CPU é igual ao do modo `batch` da GPU em 8/8 tours nas duas instâncias, com e sem `candidate_k=5`.
      + Portão 1 (mediana da razão entre o wrapper decorado e `__wrapped__`, `berlin52`, população 64, 30 chamadas): `batch` 1,004; `multi_move` 1,007; `naive` 1,096. O `naive` é a linha de base de transferência por rota, limitada pelo host.
      + Portão 3: `_compile_kernel_cached.cache_info().currsize` constante entre chamadas (1 -> 1, 2 -> 2, 3 -> 3).
      + Portão 5: guarda de população em `batch` e `multi_move`; guarda `blockIdx.x != 0` em `single`; nenhuma barreira após retorno antecipado.
      + Portão 8: nenhum laço serial O(bloco) ou O(n); os dois módulos `.py` têm 417 e 321 linhas (abaixo de 550); o único `tid == 0` restante é a escrita do broadcast em `three_opt_elect_best`.
      + D1 (2026-12-01): o grep da DoD ajustada não retorna nenhuma linha (código `1`, reexecutado pelo orquestrador).
      + D1: cópia congelada e gêmeo `*_core`, carregados pelo mesmo caminho do *runner* (`_resolve_class_spec`), dão 512/512 tours bit a bit idênticos (`burma14` e `berlin52`, população 32, semente 123, 1 e 3 passadas, modos `batch` e `multi_move`).
      + D1: `test_unit_algorithms_config_contract.py::test_experiment_algorithm_configs_match_local_schema_and_pass_preflight` -> `5 passed`. Os gêmeos `*_core` não estão no `report_style.json` do experimento e aparecem no fim da legenda com o nome cru.
      + `pytest -q tests/algorithms/strategies/local_search -k three_opt` -> `77 passed`; `pytest -m "not gpu and not slow"` -> `1465 passed`; `mypy src tests benchmark_scripts` -> `no issues in 231 files`; `schema_generator --check` -> código `0` (2026-11-30).

## Lote 2b — Extensões e correções do 3-opt `Tour` (Tasks 18.9–18.13, 18.15–18.17)

Decisões tomadas em 2026-12-01 após a análise em [analysis-3opt.md](../../documentation/knowledge-base/analysis-3opt.md). Este lote roda antes do Lote 3: a varredura reduzida e a nomenclatura por topologia precisam estar prontas antes que caminhos abertos (`OVRP` e `TSP`/`ATSP` com `return_to_depot=False`) e ATSP entrem no 3-opt. Ao fim do lote há uma pausa para revisão do usuário antes de iniciar o Lote 3. As Tasks 18.9, 18.10, 18.11, 18.12, 18.15, 18.16 e 18.17 foram concluídas em 2026-12-01; as 18.15 e 18.16 nasceram na revisão da 18.9, e a 18.17 no rastreio da 18.11. A Task 18.13 foi implementada em 2026-12-02 e permanece em revisão (razão de tempo da DoD não medida).

- [x] **Task 18.9: Varredura reduzida do 3-opt (`skip_redundant_two_opt_cases`) e testes que enxergam a ordem de varredura (`DP18-5`)**

  + **O quê:**
    - adicionar o parâmetro `skip_redundant_two_opt_cases: bool = False` às classes `Tour` do 3-opt, CPU e GPU; com `True`, a varredura exaustiva pula as avaliações por tripla dos casos 2 e 3 (o caso 1, uma vez por par, permanece);
    - teste da ordem de varredura: uma referência em python percorre a ordem documentada (menor `(j, k, caso)` dentro de uma âncora, menor âncora entre âncoras, comparação estrita `<`) e é comparada com o ARRAY produzido, não só com o custo, em CPU e GPU, nos dois ajustes, com um tour plantado cujo melhor movimento é um 2-opt que corta a aresta de fechamento com $p \ge 2$;
    - medir o mutante "caso 1 desabilitado no modo candidato" e adicionar teste se nenhum teste falhar.
  + **Por quê:**
    - cada movimento 2-opt é avaliado cerca de $2n/3$ vezes na varredura completa (modelo $m(p,q)$, verificado por enumeração em $n = 20$ e $n = 52$);
    - os casos 2 e 3 por tripla são cerca de um terço das avaliações (33,1% em $n = 200$);
    - removê-los mediu $0{,}727\times$ no tempo de GPU (GTX 1050, $n = 200$), com conjuntos idênticos de arrays alcançáveis;
    - os testes atuais comparam só custos: o mutante com os casos 1, 2 e 3 desabilitados causou 0 falhas.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [three_opt.py::LocalSearchCPUTourThreeOpt](../../src/algorithms/strategies/local_search/three_opt.py), [three_opt_gpu.py::LocalSearchGPUTourThreeOpt](../../src/algorithms/strategies/local_search/three_opt_gpu.py), [three_opt_common.cuh::three_opt_scan_exhaustive_at](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh), [test_unit_three_opt_cpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py) e [test_unit_three_opt_gpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_gpu.py).
  + **Quando:** primeira task do Lote 2b.
  + **Como:** a CPU mascara os casos 2 e 3 no laço vetorizado sobre $k$; a GPU usa especialização em tempo de compilação ou uma flag uniforme, escolhida por medição.
  + **Esforço:** Médio.
  + **Impacto:** cerca de $-27\%$ no tempo da varredura quando habilitado; o contrato de ordem de varredura passa a ser testado.
  + **DoD:**
    - (a) com `False`, arrays bit a bit idênticos aos da cópia restaurada do experimento, [gpu_three_opt.py::LocalSearchGPUThreeOpt](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/gpu_three_opt.py), nas 24 configurações do *harness* (768/768);
    - (b) com `True`, o caso plantado retorna o array espelhado, e o teste de ordem de varredura passa;
    - (c) remover os casos 2/3 com a flag em `False` faz o teste novo falhar;
    - (d) razão de tempo GPU `True`/`False` em $n = 200$ medida e registrada;
    - (e) resultado do mutante do caso 1 no modo candidato registrado.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [three_opt.py::LocalSearchCPUTourThreeOpt, anchor_best_exhaustive](../../src/algorithms/strategies/local_search/three_opt.py) (parâmetro e máscara dos casos 2 e 3)
      + [three_opt_gpu.py::LocalSearchGPUTourThreeOpt](../../src/algorithms/strategies/local_search/three_opt_gpu.py) (parâmetro; um binário de kernel por valor do flag)
      + [three_opt_common.cuh::three_opt_scan_exhaustive_at](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) (macro `THREE_OPT_SKIP_TWO_OPT_CASES`, padrão `0`)
      + [gpu_helpers.py::load_kernel, _compile_kernel_cached](../../src/utils/gpu_helpers.py) (argumento `extra_options`, parte da chave do cache)
      + [test_unit_three_opt_scan_order.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_scan_order.py), [test_unit_three_opt_candidate_scan.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_candidate_scan.py), [test_unit_three_opt_kernel_specialisation.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_kernel_specialisation.py) e [test_unit_three_opt_gpu_frozen_experiment_parity.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_gpu_frozen_experiment_parity.py) (novos); [test_unit_gpu_helpers.py](../../tests/utils/test_unit_gpu_helpers.py)
      + [configs/schemas/algorithms.schema.json](../../configs/schemas/algorithms.schema.json) e [algorithms.schema.json](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/configs/algorithms.schema.json) (regenerados)
    - **Resumo:** O parâmetro `skip_redundant_two_opt_cases` existe nas duas classes e em todos os modos; com `True`, a varredura exaustiva deixa de avaliar os casos 2 e 3 por tripla, e o caso 1 fica. Na GPU, a escolha entre argumento de kernel e especialização em tempo de compilação foi feita por medição: o argumento deixava o caminho `False` 1,1% mais lento (532,0 contra 526,0 ms, A/B intercalado no mesmo processo), e a especialização (`-DTHREE_OPT_SKIP_TWO_OPT_CASES=0/1`) não custa nada. Por decisão do usuário, o flag é aceito com `candidate_k`: com listas de candidatos ativas ele não muda nada, porque essa varredura nunca avalia os casos 2 e 3 por tripla, e as docstrings dizem isso; quando as listas não são admissíveis, a varredura exaustiva roda no lugar e o flag vale. A revisão mostrou que a GPU desempata entre âncoras pela menor thread, ordem `(i mod B, i)`, enquanto a CPU usa a menor âncora; por decisão do usuário, a ordem real foi documentada (`DP18-11`), e os testes cobrem tamanhos com uma e com duas âncoras por thread. A comparação 768/768 com a cópia congelada virou teste `gpu` permanente, também por decisão do usuário. O `multi_move` ficou fora do teste de ordem, porque só o primeiro movimento dele segue essa ordem.
    - **DoD atendido:**
      + (a) [test_unit_three_opt_gpu_frozen_experiment_parity.py::test_core_class_is_bit_identical_to_the_frozen_experiment_copy](../../tests/algorithms/strategies/local_search/test_unit_three_opt_gpu_frozen_experiment_parity.py) passa nas 24 configurações (768/768 tours); sem a cópia, o teste falha em vez de ser pulado.
      + (b) Tour plantado no círculo com $p \in \{2, 5, n-3\}$: `False` devolve o array canônico e `True` o espelhado, na CPU e na GPU (`batch` e `naive`). Os testes de ordem passam com uma âncora por thread (ciclo $n=16$, rota fechada $n=19$) e com duas (ciclo $n=20$, rota fechada $n=22$, ordem `(i mod B, i)` na GPU), e um teste confere essa pré-condição.
      + (c) Mutante "casos 2 e 3 pulados com `False`": falham os 3 testes plantados da CPU, os 6 da GPU e 6 testes de paridade.
      + (d) Razão de tempo GPU `True`/`False` em $n = 200$ (64 tours, `batch`, `candidate_k=None`, 3 passadas, mediana de 5 após aquecimento, GTX 1050): 0,717–0,723 em 3 rodadas do agente e 0,718 na reexecução do orquestrador (`False` 527 ms, `True` 378 ms). O caminho `False` ficou igual à linha de base anterior à mudança (527,9 ms).
      + (e) Mutante "caso 1 desligado no modo candidato": antes dos testes novos, nenhuma falha na CPU e só 3 testes de paridade na GPU. [test_unit_three_opt_candidate_scan.py::test_cpu_candidate_pass_realises_the_best_candidate_two_opt_move](../../tests/algorithms/strategies/local_search/test_unit_three_opt_candidate_scan.py) passou a matá-lo na CPU; na GPU, quem o mata é o teste de paridade. A parte do array desse teste é uma propriedade das instâncias fixas, não uma lei: conferir a pré-condição custaria 2,4 s, acima do limite de 2 s.
      + `pytest tests/utils/test_unit_gpu_helpers.py tests/utils/test_unit_gpu_helpers_header_invalidation.py tests/algorithms/strategies/local_search -k "three_opt or gpu_helpers or two_opt"` -> `369 passed` (orquestrador, cache CuPy novo, 2026-12-01); `pytest -m "not slow"` -> `1876 passed, 2 deselected`; `ruff`, `ruff format --check` e `mypy` limpos nos arquivos tocados; `schema_generator --check` com código `0` (núcleo e experimento).

- [x] **Task 18.15: Cabeçalhos `.cuh` na detecção de fonte alterada de `load_kernel` (`BUG-141`)**

  + **O quê:** fazer `load_kernel` perceber edições nos cabeçalhos `.cuh`: um digest do `.cu` e de todos os `.cuh` dos diretórios de include limpa o cache em memória e vai anexado ao fonte compilado como comentário, mudando a chave do cache em disco do CuPy.
  + **Por quê:** o `BUG-58` (Task 12.43) cobriu só o `.cu`, e a chave do cache em disco do CuPy é o texto do `.cu` mais as opções, sem os arquivos incluídos. Na Task 18.9, mutantes de `three_opt_common.cuh` rodaram com o binário antigo até o cache ser trocado; as Tasks 18.12 e 18.13 vão editar esse cabeçalho.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [gpu_helpers.py](../../src/utils/gpu_helpers.py), [test_unit_gpu_helpers_header_invalidation.py](../../tests/utils/test_unit_gpu_helpers_header_invalidation.py) e [test_unit_gpu_helpers.py](../../tests/utils/test_unit_gpu_helpers.py).
  + **Quando:** registrada e executada em 2026-12-01, na revisão da Task 18.9 e antes da Task 18.10, por decisão do usuário.
  + **Como:** sha256 sobre o `.cu` e os `*.cuh` dos diretórios de `_kernel_compile_options`, em ordem de caminho; um cabeçalho só é relido quando `(st_mtime_ns, st_size)` muda, e a listagem do diretório só é refeita quando o mtime dele muda.
  + **Esforço:** Baixo.
  + **Impacto:** depois de editar um cabeçalho, testes e benchmarks de GPU deixam de rodar binários antigos sem aviso.
  + **DoD:** um teste CPU mostra que o fonte entregue ao compilador muda quando um cabeçalho muda; um teste GPU mostra o kernel devolvendo o valor novo do cabeçalho no mesmo processo; os dois falham no código anterior; o custo da busca em cache é medido.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [gpu_helpers.py::_kernel_dependency_digest, _header_digest, _directory_headers, _invalidate_if_source_changed, _compile_kernel_cached](../../src/utils/gpu_helpers.py)
      + [test_unit_gpu_helpers_header_invalidation.py](../../tests/utils/test_unit_gpu_helpers_header_invalidation.py) (novo) e [test_unit_gpu_helpers.py](../../tests/utils/test_unit_gpu_helpers.py) (nome do dicionário atualizado)
    - **Resumo:** O digest cobre o `.cu` e os cabeçalhos dos diretórios `-I`, limpa o `lru_cache` quando muda e vai anexado ao fonte (`// kernel-dependency-digest: <sha256>`), o que muda a chave do cache em disco do CuPy. `_KERNEL_SOURCE_DIGESTS` foi renomeado para `_KERNEL_DEPENDENCY_DIGESTS`, sem alias. Hashear todos os cabeçalhos do diretório é mais simples que ler os `#include` e só pode invalidar a mais. Todos os kernels recompilam uma vez, porque o fonte entregue ao CuPy mudou. Limites conhecidos: uma edição que mantém o tamanho e cai no mesmo tique de tempo do sistema de arquivos não é vista, e um kernel já guardado por uma instância de estratégia (`self._kernel`) não é recarregado num processo vivo.
    - **DoD atendido:**
      + No código anterior, o teste CPU falhava com `AssertionError: an edited header must trigger a recompilation` e o teste GPU com `assert 1 == 2`; com a correção, os dois passam.
      + Entre dois processos com o mesmo `CUPY_CACHE_DIR` e o cabeçalho trocado de 1 para 2 (mesmo tamanho), o comportamento antigo devolve `1` e o novo devolve `2` (orquestrador, 2026-12-01).
      + Busca em cache de `load_kernel` (mediana de 1000 chamadas): 91,6–92,3 µs antes e 141,8–147,8 µs depois; o único chamador que pedia o kernel a cada chamada virou o `BUG-142` (Task 18.16).

- [x] **Task 18.16: `strip_depot_delimiters` reaproveita o kernel já compilado (`BUG-142`)**

  + **O quê:** `strip_depot_delimiters` passa a pedir o kernel uma vez por processo e a reaproveitar o kernel compilado.
  + **Por quê:** a função chamava `load_kernel` a cada chamada, e cada chamada repetia a verificação de fonte alterado (hash do `.cu` desde o `BUG-58`; estado dos cabeçalhos desde o `BUG-141`). `GiantTourEncodeStep.run` chama a função uma vez por geração dentro da fase cronometrada `decoding`, e a verificação era 71% da chamada com população 64 e $n=100$ (154 de 218 µs) e 43% com população 256 e $n=500$. Causa e mudanças que levaram ao bug: o pedido por chamada já existia; o `BUG-58` (Task 12.43, 2026-11-14) acrescentou cerca de 92 µs por chamada, e o `BUG-141` (Task 18.15) elevou o custo para cerca de 150 µs.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [delimiter_ops.py](../../src/algorithms/strategies/decoding/delimiter_ops.py) e [test_unit_delimiter_ops_kernel_cache.py](../../tests/algorithms/strategies/decoding/test_unit_delimiter_ops_kernel_cache.py).
  + **Quando:** 2026-12-01, depois da Task 18.15.
  + **Como:** getter de módulo com `functools.cache`, o mesmo padrão do `self._kernel` das estratégias; por decisão do usuário, a mudança só ficaria se as saídas fossem idênticas.
  + **Esforço:** Baixo.
  + **Impacto:** a fase `decoding` passa a medir o kernel, não a verificação. Dados de CVRP já coletados têm essa fase cerca de 92 µs maior por geração, então é preciso comparar com cuidado ou recoletar.
  + **DoD:** saídas bit a bit idênticas antes e depois; um teste mostra um único pedido de kernel em várias chamadas e falha no código anterior; tempo por chamada medido antes e depois.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [delimiter_ops.py::_strip_kernel, strip_depot_delimiters](../../src/algorithms/strategies/decoding/delimiter_ops.py)
      + [test_unit_delimiter_ops_kernel_cache.py](../../tests/algorithms/strategies/decoding/test_unit_delimiter_ops_kernel_cache.py) (novo)
    - **Resumo:** O ramo GPU usa `_strip_kernel()`, que pede o kernel uma vez por processo; o ramo CPU não mudou. O aquecimento de `GiantTourEncodeStep` já chama a função uma vez, então a primeira chamada medida não paga compilação nem verificação. Troca: uma edição em `vrp_split.cu` ou nos cabeçalhos dentro de um processo vivo só vale depois de reiniciar, como em todo `self._kernel`; processos novos ficam cobertos pelo `BUG-141`.
    - **DoD atendido:**
      + 10 casos na GPU (formas 2-D com delimitadores internos, entrada 1-D, lote vazio, `n_customers=0`): `BIT-IDENTICAL: True`. O orquestrador refez a comparação contra as saídas gravadas antes da edição, e os arquivos são idênticos byte a byte.
      + Com o pedido por chamada restaurado, o teste GPU falha (`1 failed, 1 passed`).
      + Tempo por chamada: de 211 para 38 µs (população 64, $n=100$) e de 343 para 178 µs (população 256, $n=500$).
      + `pytest` em `tests/algorithms/strategies/decoding`, `tests/algorithms/test_unit_pipeline_steps.py` e `tests/utils/test_unit_gpu_helpers*.py` -> `78 passed` (orquestrador, cache novo); `ruff`, `format` e `mypy` limpos nos arquivos tocados.

- [x] **Task 18.10: Nomenclatura por topologia: `is_closed` -> `has_depot_endpoints`, guia de nomes e classes 3-opt `...Closed` (`DP18-6`)**

  + **O quê:**
    - renomear `is_closed` para `has_depot_endpoints` em todo lugar, sem alias (regra 10 do AGENTS): [problem_context.py::ProblemContext](../../src/protocols/problem_context.py), [route_helpers.py::resolve_route_topology](../../src/utils/route_helpers.py) e todos os chamadores, cerca de 168 ocorrências (100 em `src/`, distribuídas em 7 arquivos; 39 em `tests/`; 29 em `benchmark_scripts/`);
    - no [guide-strategy-and-operator-naming.md](../../documentation/knowledge-base/guide-strategy-and-operator-naming.md) e em [python-typing-and-architecture.instructions.md](../../.agents/rules/python-typing-and-architecture.instructions.md), definir os qualificadores pela topologia: *Closed* = a rota volta ao início (TSP, ATSP, CVRP, DCVRP); *Open* = a rota não volta (OTSP, OVRP);
    - substituir "open TSP" por OTSP;
    - corrigir os trechos que apresentam HCP como suportado (`Problem(problem_type="HCP")` levanta `ValueError` hoje): o guia passa a dizer que o HCP ainda não é aceito e aponta para a Task 18.14;
    - renomear `LocalSearchCPUTourThreeOpt` para `LocalSearchCPUTourThreeOptClosed` e `LocalSearchGPUTourThreeOpt` para `LocalSearchGPUTourThreeOptClosed` (registro, testes, configs, configs de experimento e docs), porque essas classes recusam caminhos abertos até a Task 18.12.
  + **Por quê:**
    - colisão de termos (regra 15 do AGENTS): no código, `is_closed` significa rota delimitada pelo depósito `[0, ..., 0]`; no guia, `Closed` significa "volta ao início". Um TSP cíclico é `Closed` no guia, mas `is_closed=False` no código;
    - um nome `Tour` sem qualificador promete "ciclo ou caminho", mas essas classes recusam caminhos.
  + **Quem:** Subagente Sonnet para o código e Haiku para o guia, esforço alto.
  + **Onde:** os arquivos já citados em **O quê**: [problem_context.py](../../src/protocols/problem_context.py), [route_helpers.py](../../src/utils/route_helpers.py), [guide-strategy-and-operator-naming.md](../../documentation/knowledge-base/guide-strategy-and-operator-naming.md), [python-typing-and-architecture.instructions.md](../../.agents/rules/python-typing-and-architecture.instructions.md), [three_opt.py](../../src/algorithms/strategies/local_search/three_opt.py) e [three_opt_gpu.py](../../src/algorithms/strategies/local_search/three_opt_gpu.py).
  + **Quando:** depois da Task 18.9 e antes das Tasks 18.11 e 18.12, para que o código novo já nasça com os nomes novos.
  + **Como:** renomeação mecânica, arquivo por arquivo, sem alias. Os `is_closed` da cópia congelada do experimento ([gpu_three_opt.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/gpu_three_opt.py) e [test_gpu_three_opt.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/test_gpu_three_opt.py)) são nomes locais, não a API do `src/`, e ficam como estão; a suíte roda ao fim.
  + **Esforço:** Médio (mecânico, amplo).
  + **Impacto:** nenhum termo ambíguo entre código e guia.
  + **DoD:**
    - `grep -rEn "is_closed|LocalSearch(CPU|GPU)TourThreeOpt\b" src tests benchmark_scripts configs --exclude-dir={__pycache__,.mypy_cache,.pytest_cache,.ruff_cache,results} | grep -Ev "experiment-comparing-3opt-and-2opt/(gpu_three_opt.py|test_gpu_three_opt.py|kernels/)"` retorna 0 linhas (antes: cerca de 168 ocorrências de `is_closed` e as classes antigas em uso); a cópia congelada do experimento fica de fora porque seus `is_closed` são nomes locais;
    - o grep `grep -nw "closed"` sobre os kernels e módulos de 2-opt e 3-opt só retorna `closed` derivado de `return_to_depot` ou prosa sobre o ciclo (acrescentado em 2026-12-01 por decisão do usuário);
    - o guia indica que o HCP ainda não é aceito, com referência à Task 18.14 (antes: listado como tipo suportado);
    - `.venv/bin/python -m benchmark_scripts.check_docs` sai com código `0`;
    - a suíte `pytest -m "not gpu and not slow"` e os testes `gpu` de 3-opt passam.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [problem_context.py::ProblemContext.has_depot_endpoints](../../src/protocols/problem_context.py) e [route_helpers.py::resolve_route_topology, resolve_route_bounds, candidate_lists_admissible](../../src/utils/route_helpers.py) (campo e chamadores renomeados)
      + [three_opt.py](../../src/algorithms/strategies/local_search/three_opt.py) e [three_opt_gpu.py](../../src/algorithms/strategies/local_search/three_opt_gpu.py) (classes renomeadas para `...Closed`; voltaram aos nomes sem qualificador na Task 18.12), com registro e exports em [strategies/__init__.py](../../src/algorithms/strategies/__init__.py) e [local_search/__init__.py](../../src/algorithms/strategies/local_search/__init__.py)
      + kernels de 2-opt e 3-opt em [local_search/kernels/](../../src/algorithms/strategies/local_search/kernels/) (argumento `has_depot_endpoints_flag`, parâmetro e local `has_depot_endpoints`) e kernels de OX/PMX
      + testes de 2-opt, 3-opt, topologia, cruzamento e mutação; [configs/schemas/algorithms.schema.json](../../configs/schemas/algorithms.schema.json) e o esquema local do experimento 3-opt (regenerados)
      + experimento 3-opt: [algorithms.json](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/configs/algorithms.json) (classe dos quatro gêmeos `*_core`), *runner* e documentação; experimento OX-e-PMX: [gpu_pmx_crossover.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-OX-and-PMX/gpu_pmx_crossover.py) e o kernel
      + documentação viva: [guide-strategy-and-operator-naming.md](../../documentation/knowledge-base/guide-strategy-and-operator-naming.md), [python-typing-and-architecture.instructions.md](../../.agents/rules/python-typing-and-architecture.instructions.md) (§6), [code-review-and-quality/SKILL.md](../../.agents/skills/code-review-and-quality/SKILL.md), [analysis-3opt.md](../../documentation/knowledge-base/analysis-3opt.md), [analysis-host-side-sampling-bottlenecks.md](../../documentation/knowledge-base/analysis-host-side-sampling-bottlenecks.md) e os guias de arquitetura
    - **Resumo:** O campo de topologia `is_closed` virou `has_depot_endpoints` em todo o código, sem alias: propriedade do `ProblemContext`, tupla de `resolve_route_topology`, parâmetros nomeados, strings de `getattr` e argumentos de kernel. Por decisão do usuário, o `closed` que vinha de `is_closed` nos kernels de 2-opt e 3-opt também foi renomeado: o argumento passou a `int has_depot_endpoints_flag`, sem mudar a assinatura, e o local a `bool has_depot_endpoints`. O `closed` derivado de `return_to_depot` (2-opt*, *split*, *bin packing*) ficou, porque já significa "volta ao início", como no guia. As classes 3-opt passaram a `LocalSearchCPUTourThreeOptClosed` e `LocalSearchGPUTourThreeOptClosed` até a Task 18.12. O guia e a regra §6 definem `Closed`/`Open` por topologia, separados de `has_depot_endpoints`; "open TSP" virou `OTSP`; e o HCP aparece como ainda não aceito, com referência à Task 18.14. Por decisão do usuário, o nome `has_depot_endpoints` foi mantido, e a skill de revisão e o KB passaram a chamar a antiga heurística posicional de `_has_depot_endpoints(route)`, removida. Só a documentação viva foi atualizada (decisão do usuário); os registros históricos ficaram como estavam, exceto as âncoras `::` quebradas. No experimento OX-e-PMX, o nome local e o argumento do kernel foram renomeados porque o grep da DoD cobre a pasta; a cópia congelada do experimento 3-opt não foi tocada. `pmx_crossover.py` continua fora do `ruff format`, porque já usava recuo de 4 espaços no `HEAD`.
    - **DoD atendido:**
      + O grep da DoD retorna 0 linhas (antes: 272), reexecutado pelo orquestrador em 2026-12-01.
      + O grep do `closed` só encontra o `closed` derivado de `return_to_depot` nos kernels de 2-opt* e "closed-loop tours" (o ciclo) em `two_opt.py`.
      + O guia diz que o HCP ainda não é aceito, com referência à Task 18.14.
      + Comportamento inalterado: [test_unit_three_opt_gpu_frozen_experiment_parity.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_gpu_frozen_experiment_parity.py) -> `24 passed` (768/768); os testes da cópia congelada -> `34 passed`; no PMX do experimento OX-e-PMX, a versão do `HEAD` e a renomeada dão `array_equal=True` com e sem depósito.
      + `pytest` em busca local, cruzamento, mutação, `tests/utils` e `tests/protocols` -> `702 passed` (cache CuPy novo); `pytest -m "not gpu and not slow"` -> `1486 passed`; reexecução do orquestrador -> `590 passed` e `191 passed`.
      + `ruff check` e `mypy src tests benchmark_scripts` limpos (239 arquivos); `schema_generator --check` com código `0` (núcleo e experimento); `check_docs` com código `0`.

- [x] **Task 18.11: Caminho aberto de TSP/ATSP sem tipo próprio: gap indefinido garantido por teste e documentação sem `OTSP` (`DP18-7`, revisto)**

  + **O quê:**
    - garantir com teste que nenhum gap de caminho aberto (`TSP` ou `ATSP` com `return_to_depot=False`) usa um ótimo de ciclo, no *runner* e no relatório (`tsp-report`), e corrigir o relatório se ele buscar o ótimo pelo nome da instância;
    - trocar as menções a `OTSP` como tipo de problema no guia de nomes, na regra §6, no KB e no plano por "`TSP`/`ATSP` com `return_to_depot=False`".
  + **Por quê:**
    - escopo revisto pelo usuário em 2026-12-01, que abandonou o tipo `OTSP`: o caminho aberto já é expresso por `return_to_depot=False`, que combina com simétrico e assimétrico (um tipo exigiria `OTSP` e `OATSP`);
    - a TSPLIB95 não tem tipo para o caminho aberto, que a literatura chama de *path TSP* (Hoogeveen, 1991; Zenklusen, 2019);
    - o motivo original do tipo, não comparar caminho com ótimo de ciclo, já é atendido no *runner* pela regra `DP17-10`, mas sem teste, e o relatório não foi conferido.
  + **Quem:** Subagente Sonnet para o código e Haiku para a documentação (esforço alto).
  + **Onde:** [orchestration_helpers.py::load_problem_and_optimal](../../src/benchmarking/runner/orchestration_helpers.py), o cálculo de gap do relatório, os testes em `tests/benchmarking/`, o [guia de nomes](../../documentation/knowledge-base/guide-strategy-and-operator-naming.md), a [regra §6](../../.agents/rules/python-typing-and-architecture.instructions.md) e o [analysis-3opt.md](../../documentation/knowledge-base/analysis-3opt.md).
  + **Quando:** depois da Task 18.10.
  + **Como:** primeiro um teste do *runner* com mutação (sem a guarda de *override*, o ótimo de ciclo volta e o teste falha); depois o rastreio e o teste do relatório; por fim, a documentação.
  + **Esforço:** Baixo.
  + **Impacto:** nenhum gap de caminho aberto é calculado contra um ótimo de ciclo, e há um só jeito de pedir caminho aberto.
  + **DoD:**
    - um teste do *runner* mostra `optimal_cost is None` para `TSP` e `ATSP` com `return_to_depot=False` e falha se a guarda de *override* for removida;
    - um teste do relatório mostra que um resultado com `return_to_depot=False` não recebe gap de ótimo de ciclo;
    - `OTSP` só aparece na documentação viva como registro da decisão revista;
    - `.venv/bin/python -m benchmark_scripts.check_docs` sai com código `0`.
  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [test_unit_orchestration_helpers_open_path_optimum.py::TestOpenPathOptimum](../../tests/benchmarking/test_unit_orchestration_helpers_open_path_optimum.py) (novo, 24 casos)
      + [test_unit_cli_report_open_path.py::test_open_path_run_measures_rpd_from_cohort_best_never_the_cycle_optimum](../../tests/cli/test_unit_cli_report_open_path.py) (novo)
      + documentação: [guide-strategy-and-operator-naming.md](../../documentation/knowledge-base/guide-strategy-and-operator-naming.md), [python-typing-and-architecture.instructions.md](../../.agents/rules/python-typing-and-architecture.instructions.md) (§6), [analysis-3opt.md](../../documentation/knowledge-base/analysis-3opt.md), este plano e a tabela de símbolos (`DP18-7` revisto) e o `TODO.md` do routing_data (Batch 8 opcional)
    - **Resumo:** Nenhuma mudança no `src/` foi necessária para o caminho aberto. O *runner* já deixa o ótimo de fora quando há *override* (`DP17-10`). O rastreio do relatório não achou busca de ótimo pelo nome da instância: o caminho é `cli/report.py::main` -> `cohort.py::derive_problem_configs` -> `problem_statistics.py::analyze_problem`, e as tabelas e macros passam por `cohort.py::BenchmarkCohort.problem_optimal`. Os testes fixam os dois comportamentos. O rastreio achou o `BUG-143` (Task 18.17). Um `optimal` explícito numa entrada de caminho aberto continua aceito e entra no cálculo do gap; isso ficou como decisão aberta (d) no Handoff.
    - **DoD atendido:**
      + *Runner*: 24 casos ({TSP, ATSP} × {`problem_type` explícito ou não} × {mapa de arquivos TSPLIB, DuckDB, diretório TSP}). Sem a guarda de *override* -> `12 failed, 12 passed`; com a guarda -> `24 passed`. Cada caso de controle sem *override* recebe o ótimo.
      + Relatório: com `optimal: null` e `return_to_depot: false`, `berlin52_stats.json` mantém `optimal_cost` nulo e nenhum gap contra o ótimo de ciclo. Desde a Task 18.22 o gap é RPD contra o melhor custo da coorte (7595 em `berlin52`, `gap_reference == "cohort_best"`), com rótulo `RPD (%)`; antes dessa task, a célula de gap era "—". Os custos ficam acima de 7542, então uma busca pelo nome mostraria um gap.
      + `OTSP` só aparece na documentação viva como registro da decisão revista; `check_docs` com código `0`.
      + `pytest tests/benchmarking tests/cli -q` -> `535 passed`; reexecução dos arquivos novos pelo orquestrador -> `32 passed`.

- [x] **Task 18.17: Os construtores do catálogo preservam os *overrides* da entrada e não anexam o ótimo canônico (`BUG-143`)**

  + **O quê:** `problem_catalog.py::_finalize_problem_config` passa a levar os *overrides* de restrição da entrada correspondente (`return_to_depot`, `capacity`, `max_vehicles`, `max_route_distance`) e deixa de anexar o ótimo canônico resolvido quando há *override* (regra `DP17-10`).
  + **Por quê:** nos modos `--tsp-files`, `--problems` e `--tsp-dir`, `resolve_problem_selection` monta os configs por esses construtores, que descartavam os *overrides* apesar de a docstring prometer preservá-los. Um pedido de caminho aberto ou de variante de CVRP virava, sem aviso, a instância canônica, e o construtor do DuckDB ainda anexava o ótimo de ciclo. O bug foi achado no rastreio da Task 18.11.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [config_models.py](../../src/benchmarking/runner/config_models.py), [problem_catalog.py](../../src/benchmarking/runner/problem_catalog.py), [orchestration_helpers.py](../../src/benchmarking/runner/orchestration_helpers.py) e [test_unit_problem_catalog_overrides.py](../../tests/benchmarking/test_unit_problem_catalog_overrides.py).
  + **Quando:** 2026-12-01, durante a Task 18.11, seguindo a orientação do usuário de corrigir bugs novos quando a correção é segura.
  + **Como:** uma lista única de campos (`ProblemConfig.constraint_overrides`) passa a ser usada por `has_constraint_overrides`, pelo finalizador e por `load_problem_and_optimal`. Com *override*, o finalizador copia a entrada (`dataclasses.replace`) e mantém só o `optimal` explícito dela.
  + **Esforço:** Baixo.
  + **Impacto:** as variantes declaradas no config rodam como declaradas em todos os modos de seleção. Execuções já coletadas nesses modos, com entradas que tinham *override*, rodaram a instância canônica.
  + **DoD:** os *overrides* sobrevivem nos dois construtores e de ponta a ponta nos três modos; o ótimo canônico não é anexado; sem *override*, nada muda; os testes falham no código anterior.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [config_models.py::ProblemConfig.constraint_overrides, ProblemConfig.has_constraint_overrides](../../src/benchmarking/runner/config_models.py)
      + [problem_catalog.py::_finalize_problem_config](../../src/benchmarking/runner/problem_catalog.py)
      + [orchestration_helpers.py::load_problem_and_optimal](../../src/benchmarking/runner/orchestration_helpers.py)
      + [test_unit_problem_catalog_overrides.py](../../tests/benchmarking/test_unit_problem_catalog_overrides.py) (novo)
    - **Resumo:** O construtor do DuckDB era o caso mais grave: além de descartar os *overrides*, ele anexava o ótimo canônico (`optimal=95.0` com `return_to_depot=None`). Os dois construtores passam pelo finalizador corrigido. Sem *override*, o código segue o caminho anterior, sem mudança. Entradas sem `problem_type` casam só pelo nome: com instâncias gêmeas (mesmo nome em TSP e VRP), os *overrides* valem para o arquivo que o construtor resolver, como já acontecia com `problem_type`.
    - **DoD atendido:**
      + Antes da correção, 6 de 7 testes novos falhavam: `assert None is False` nos dois construtores e `assert True is False` de ponta a ponta nos três modos. Depois da correção -> `7 passed`.
      + Controle sem *override*: o ótimo canônico (95,0) continua sendo anexado.
      + `pytest tests/benchmarking tests/cli -q` -> `535 passed`; `ruff`, `format` e `mypy` limpos nos arquivos tocados.

- [x] **Task 18.12: Caminho aberto no 3-opt `Tour` (aresta virtual, início fixo e livre) (`DP18-8`)**

  + **O quê:**
    - implementar a formulação de aresta virtual ([analysis-3opt.md](../../documentation/knowledge-base/analysis-3opt.md), §8.3) em CPU e GPU: em um caminho aberto com $k = n-1$, as distâncias até `f` são 0; um início livre acrescenta a âncora $i = -1$;
    - usar especialização em tempo de compilação para que o código de ciclos e de rotas fechadas não mude;
    - quando caminhos forem aceitos, as classes voltam aos nomes sem qualificador `LocalSearchCPUTourThreeOpt` / `LocalSearchGPUTourThreeOpt` em todos os chamadores, sem alias;
    - os testes usam a redução por cidade virtual como oráculo.
  + **Por quê:**
    - hoje o 3-opt recusa caminhos abertos (`ValueError`), e OVRP (Lote 3) e `TSP`/`ATSP` com `return_to_depot=False` precisam deles;
    - a redução por cidade virtual foi verificada: na linha A-E, o custo 7 (bug) cai para 4 com início livre e 5 com início fixo em B;
    - avaliações extras: +0 com início fixo e +$3/(n-2)$ com início livre.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [three_opt.py](../../src/algorithms/strategies/local_search/three_opt.py), [three_opt_gpu.py](../../src/algorithms/strategies/local_search/three_opt_gpu.py), [three_opt_common.cuh](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) e os testes de 3-opt CPU e GPU.
  + **Quando:** depois da Task 18.11 e antes do Lote 3.
  + **Como:** primeiro a versão CPU, testada contra o oráculo da cidade virtual com início fixo e livre; depois a GPU, com a topologia como argumento de template e uma entrada de kernel por especialização; por fim, o rename de volta das classes.
  + **Esforço:** Alto.
  + **Impacto:** o 3-opt passa a atender rotas `TSP`/`ATSP` com `return_to_depot=False` e OVRP.
  + **DoD:**
    - ciclos e rotas fechadas bit a bit idênticos antes e depois (*harness* 768/768 e rotas fechadas);
    - em instâncias abertas pequenas, o melhor delta de cada passada é igual ao oráculo de cidade virtual, com início fixo e com início livre;
    - a linha A-E alcança 4 (livre) e 5 (fixo em B), antes 7;
    - custo extra em ciclos medido (<= 1%), ou SASS idêntico.
  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [three_opt.py::ThreeOptTopology, three_opt_topology, LocalSearchCPUTourThreeOpt](../../src/algorithms/strategies/local_search/three_opt.py) (aresta virtual; início fixo e livre; fim do `ValueError` de caminho aberto)
      + [three_opt_common.cuh::three_opt_edge, three_opt_scan_exhaustive_at, three_opt_scan_neighborhood](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) (especialização `THREE_OPT_OPEN_PATH` 0/1/2)
      + [three_opt_gpu.py::LocalSearchGPUTourThreeOpt](../../src/algorithms/strategies/local_search/three_opt_gpu.py) (um kernel compilado por topologia)
      + [test_unit_three_opt_open_path.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_open_path.py) (novo) e os demais testes de 3-opt; registro, exports, configs do experimento e esquemas com os nomes sem qualificador
    - **Resumo:** O caminho aberto é tratado como um ciclo fechado por uma aresta virtual de custo 0. Com `k = n - 1`, as distâncias até `f` são 0, e o início livre acrescenta a âncora `i = -1`, cujo `a` é a cidade virtual. Na GPU, a topologia é especialização em tempo de compilação (`-DTHREE_OPT_OPEN_PATH`: 0 para ciclo e rota com depósito, 1 para início fixo, 2 para início livre), e a âncora `-1` nunca indexa o vetor fora dos limites. O código de máquina dos ciclos não mudou. O flag `skip_redundant_two_opt_cases` continua seguro em caminhos abertos: a enumeração mostrou conjuntos iguais de arrays alcançáveis. Com listas de candidatos, o caminho aberto cai na varredura exaustiva, porque `candidate_lists_admissible` devolve `False`. As classes voltaram a `LocalSearchCPUTourThreeOpt` e `LocalSearchGPUTourThreeOpt`, sem alias. Com início livre, as âncoras da GPU começam em `-1`, e a ordem de desempate passa a `((i + 1) mod B, i)` (`DP18-11`). O primeiro lote de edições em `three_opt.py` foi escrito por script, contra a regra 7 do AGENTS; as demais usaram Edit, e o orquestrador revisou o resultado.
    - **DoD atendido:**
      + Ciclos e rotas com depósito ficaram bit a bit iguais: a paridade 768/768 dá `24 passed`, os testes de rota com depósito passam, e o SASS da especialização de ciclo é idêntico ao anterior (md5 igual nos 3 kernels e PTX sem diferença, com o flag em 0 e em 1).
      + Custo extra em ciclos: razão ≈ 1,00 ($n = 200$, 64 tours, `batch`, 3 passadas, mediana de 5; antes, 526,4–527,2 ms; depois, 525,7–526,9 ms).
      + Caminhos abertos pequenos ($n$ de 6 a 14, início fixo e livre, 4 passadas, 8 sementes): o melhor delta de cada passada é igual ao do oráculo da cidade virtual na CPU e nos modos `batch` e `naive` da GPU, e o `multi_move` não fica pior. Forçar a topologia errada dá 9/24 e 11/48 divergências.
      + Linha A–E: de 7 para 4 com início livre e de 7 para 5 com início fixo em B, na CPU e nos 3 modos da GPU.
      + Enumeração do flag em caminhos abertos ($n$ de 12 a 20): conjuntos iguais com e sem o flag, nos dois inícios (livre: 837 a 4409 arrays; fixo: 626 a 3742).
      + `grep` dos nomes `...Closed` em `src`, `tests`, `benchmark_scripts` e `configs` -> 0 linhas; `pytest tests/algorithms/strategies/local_search -k three_opt` -> `221 passed` (orquestrador, cache novo); testes da cópia congelada -> `34 passed`; `pytest -m "not gpu and not slow"` -> `1546 passed`; `mypy` (243 arquivos) e `ruff` limpos.

- [x] **Task 18.13: ATSP: classes `Asymmetric` com deltas dirigidos (`DP18-9`, `BUG-140`)**

  + **O quê:**
    - criar `LocalSearchCPUTourTwoOptAsymmetric`, `LocalSearchGPUTourTwoOptAsymmetric`, `LocalSearchCPUTourThreeOptAsymmetric` e `LocalSearchGPUTourThreeOptAsymmetric` com deltas dirigidos: novos arcos no sentido percorrido (os casos 5, 6 e 7 do 3-opt leem `e->b`, `e->c` e `d->b`) e custo de reversão a partir do vetor de prefixos $G$ ($G_0 = 0$, $G_{p+1} = G_p + d(t_{p+1} \to t_p) - d(t_p \to t_{p+1})$; `flip(x, y) = G_y - G_x`), reconstruído a cada passada em $\mathcal{O}(n)$;
    - compartilhar o código-fonte com as classes simétricas (templates), sem duplicação;
    - as classes simétricas levantam `ValueError` em instâncias assimétricas;
    - a exclusão de "identidade" (reverter o tour inteiro) só se aplica ao caso simétrico.
  + **Por quê:** BUG-140 — 2-opt e 3-opt aceitam ATSP sem erro, com fórmulas simétricas:
    - matriz aleatória de 12 cidades, caso 4: fórmula dá -49, valor real -31;
    - 6 cidades com dois arcos de mão única (+10), caso 1: fórmula dá -20, valor real 0;
    - o problema é latente, porque nenhuma configuração seleciona ATSP.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [two_opt.py::LocalSearchCPUTourTwoOpt](../../src/algorithms/strategies/local_search/two_opt.py), [three_opt.py::three_opt_delta](../../src/algorithms/strategies/local_search/three_opt.py), [three_opt_common.cuh::three_opt_scan_exhaustive_at](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) e as classes GPU correspondentes.
  + **Quando:** depois da Task 18.12 (independente das demais).
  + **Como:** escrever primeiro o oráculo de custo dirigido (custo do tour inteiro recalculado) e os testes dos 7 casos e do 2-opt; depois o vetor $G$ por passada e as fórmulas dirigidas, compartilhando a fonte com as classes simétricas por template; por fim, a guarda `ValueError` nas classes simétricas.
  + **Esforço:** Alto.
  + **Impacto:** suporte correto a ATSP; execuções simétricas mantêm o código de máquina atual.
  + **Decisão aberta (escalar):** modo candidato em ATSP, porque as listas de vizinhos assumem simetria. Decidir na hora da implementação.
  + **DoD:**
    - o delta dirigido é igual ao custo dirigido recalculado nos 7 casos e no 2-opt, em matrizes aleatórias assimétricas (hoje: custos errados nos casos acima);
    - em matriz simétrica, as classes `Asymmetric` dão os mesmos custos que as simétricas;
    - as classes simétricas levantam `ValueError` em ATSP (hoje: aceitam sem erro);
    - a razão de tempo dirigido/simétrico é medida e registrada.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [two_opt.py::LocalSearchCPUTourTwoOptAsymmetric](../../src/algorithms/strategies/local_search/two_opt.py), [three_opt.py::LocalSearchCPUTourThreeOptAsymmetric](../../src/algorithms/strategies/local_search/three_opt.py) e [directed_helpers.py::directed_flip_prefix](../../src/algorithms/strategies/local_search/directed_helpers.py) (deltas dirigidos e vetor de prefixos $G$)
      + [directed_flip_prefix.cuh](../../src/algorithms/strategies/local_search/kernels/directed_flip_prefix.cuh) e [three_opt_common.cuh](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) (fonte GPU compartilhada por template)
      + [test_unit_two_opt_asymmetric_cpu.py](../../tests/algorithms/strategies/local_search/test_unit_two_opt_asymmetric_cpu.py), [test_unit_two_opt_asymmetric_gpu.py](../../tests/algorithms/strategies/local_search/test_unit_two_opt_asymmetric_gpu.py), [test_unit_three_opt_asymmetric_cpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_asymmetric_cpu.py) e [test_unit_three_opt_asymmetric_gpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_asymmetric_gpu.py) (37 testes)
      + [validate_directed_three_opt_time_ratio.py::time_pair](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_directed_three_opt_time_ratio.py) (medição da razão dirigido/simétrico)
    - **Resumo:** As classes `...Asymmetric` usam deltas dirigidos: os arcos novos são lidos no sentido percorrido, e o custo de reversão vem do vetor de prefixos $G$ (`directed_flip_prefix`), reconstruído a cada passada em $\mathcal{O}(n)$. As classes simétricas levantam `ValueError` em ATSP. Com `candidate_k` em ATSP, a varredura cai na exaustiva, porque as listas de vizinhos assumem simetria; essa era a decisão aberta da task, resolvida na implementação. Caminhos abertos e depósitos continuam recusados nessas classes (Task 18.29).
    - **DoD atendido:** O delta dirigido é igual ao custo recalculado nos 7 casos e no 2-opt (`test_every_case_delta_equals_the_recomputed_directed_cost`, `test_steepest_move_delta_equals_recomputed_directed_cost`). O caso do BUG-140 passa (`test_bug_124_case_4_example_is_fixed`). Em matriz simétrica, as classes `Asymmetric` dão os mesmos resultados (`test_symmetric_matrix_gives_the_same_tours_as_the_symmetric_class`). As classes simétricas rejeitam ATSP (`test_symmetric_three_opt_rejects_atsp`, `test_symmetric_cpu_class_rejects_atsp` e as variantes GPU). Os 37 testes fazem parte do lote de 424 testes de 2026-12-02. A razão de tempo dirigido/simétrico foi medida por [validate_directed_three_opt_time_ratio.py::time_pair](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_directed_three_opt_time_ratio.py) em uma instância euclidiana TSP de n = 100, semente 7, com varredura exaustiva e custos de saída iguais. GPU, população 64 × 10 passadas: simétrico 177,85 ms, dirigido 260,41 ms, razão 1,464. CPU, população 2 × 3 passadas: 1334,9 ms contra 1725,6 ms, razão 1,293 ([results/directed_three_opt_time_ratio.json](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/results/directed_three_opt_time_ratio.json)). A configuração da medição foi escolhida pelo executor e está registrada no Handoff para confirmação do usuário.

## Lote 3 — 3-opt intra-rota para VRP (Tasks 18.5–18.6)

- [x] **Task 18.5: Criar `LocalSearchCPURouteThreeOpt` (intra-rota) (`DP18-3`)**

  + **O quê:** Implementar o 3-opt aplicado a cada rota delimitada por `0`, no molde de [two_opt_star_helpers.py::intra_route_two_opt_cpu](../../src/algorithms/strategies/local_search/two_opt_star_helpers.py), com `return_to_depot`, `max_route_distance`, $\omega_L$ e `candidate_k` via mapeamento nó → (rota, posição).
  + **Por quê:** Aplicado a uma linha VRP inteira, o 3-opt de tour moveria os delimitadores `0` e redistribuiria clientes entre veículos sem verificar capacidade.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** `src/algorithms/strategies/local_search/three_opt_route_cpu.py` (nome final conforme a gramática de nomes por algoritmo), `STRATEGY_REGISTRY`, `tests/algorithms/strategies/local_search/test_unit_three_opt_route_cpu.py`.
  + **Quando:** Depois do Lote 2.
  + **Como:** Reutilizar o delta e a aplicação da Task 18.3 sobre o segmento de cada rota, com a topologia aberta (`fixed_start`, sem retorno) para `OVRP`.
  + **Esforço:** Médio.
  + **Impacto:** 3-opt disponível para `CVRP`, `OVRP` e `DCVRP` sem violar capacidade.
  + **DoD:** Testes mostrando conjunto de clientes e carga de cada rota inalterados, custo nunca pior que o de entrada, rota `OVRP` sem aresta de retorno e penalidade de $L_{\max}$ igual à do 2-opt intra-rota no mesmo cenário.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [three_opt_route_cpu.py::LocalSearchCPURouteThreeOpt](../../src/algorithms/strategies/local_search/three_opt_route_cpu.py) (módulo novo, registrado em `STRATEGY_REGISTRY`)
      + [test_unit_three_opt_route_cpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_route_cpu.py) (9 testes)
    - **Resumo:** A classe CPU aplica o 3-opt a cada rota delimitada por `0`, separadamente. Clientes, cargas e número de rotas ficam fixos; o excesso sobre `max_route_distance` passa pela mesma penalidade do 2-opt intra-rota; rotas `OVRP` são avaliadas sem aresta de retorno; `candidate_k` usa o mapeamento nó → (rota, posição).
    - **DoD atendido:** `test_route_sets_loads_and_delimiters_are_invariant_and_cost_never_worse`, `test_ovrp_route_is_priced_without_a_return_edge` e `test_penalty_for_max_route_distance_matches_intra_route_two_opt` passam. Os 9 testes do arquivo fazem parte do lote de 424 testes de 3-opt, topologia, cohort e HCP executado em 2026-12-02 (`pytest` nos 16 arquivos -> `424 passed`).

- [ ] **[IN REVIEW]** **Task 18.6: Criar `LocalSearchGPURouteThreeOpt` (intra-rota) (`DP18-3`)**

  + **O quê:** Criar `intra_route_three_opt.cuh` no molde de [intra_route_two_opt.cuh::vrp_ls_intra_two_opt_route](../../src/algorithms/strategies/local_search/kernels/intra_route_two_opt.cuh), reutilizando [vrp_route_prefix_buffers.cuh](../../src/algorithms/strategies/local_search/kernels/vrp_route_prefix_buffers.cuh) e o mapeamento de candidatos de [vrp_candidate_neighborhood_scan.cuh::vrp_ls_eval_customer](../../src/algorithms/strategies/local_search/kernels/vrp_candidate_neighborhood_scan.cuh), e a classe GPU correspondente.
  + **Por quê:** Paridade com a gêmea CPU e residência em VRAM nas *pipelines* VRP GPU.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** `src/algorithms/strategies/local_search/kernels/intra_route_three_opt.cuh`, módulo python GPU correspondente, `tests/algorithms/strategies/local_search/test_unit_three_opt_route_gpu.py`.
  + **Quando:** Depois da Task 18.5.
  + **Como:** Um bloco por indivíduo, rotas percorridas pelos *warps*, delta e aplicação compartilhados com `three_opt_common.cuh`.
  + **Esforço:** Alto.
  + **Impacto:** 3-opt intra-rota em VRAM para os 3 modos de representação VRP (`DP17-2`).
  + **DoD:** Paridade CPU/GPU nas instâncias VRP de *fixture*; `h2d_bytes`/`d2h_bytes` constantes entre $G = 1$ e $G = 5$; portões acelerados 1, 3, 5, 7 e 8 com evidência.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt](../../src/algorithms/strategies/local_search/three_opt_route_gpu.py) (módulo novo; `hybrid_threshold`, `_warmup_impl`)
      + [intra_route_three_opt.cuh](../../src/algorithms/strategies/local_search/kernels/intra_route_three_opt.cuh), [three_opt_route_steepest.cu](../../src/algorithms/strategies/local_search/kernels/three_opt_route_steepest.cu) e [three_opt_route_triple_space.cuh](../../src/algorithms/strategies/local_search/kernels/three_opt_route_triple_space.cuh) (kernels novos)
      + [test_unit_three_opt_route_gpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_route_gpu.py) (6 testes) e [test_unit_three_opt_route_gpu_segmented.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_route_gpu_segmented.py)
      + [validate_route_three_opt_gates.py](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_route_three_opt_gates.py) (medição dos portões 1, 5, 7 e 8)
    - **Resumo:** Estado final em `src/`: a variante C, com um warp por rota. Uma fila no nível do bloco entrega as rotas de cada indivíduo aos warps. `hybrid_threshold` é opcional: `None` (padrão) mantém o warp puro, e um inteiro manda as rotas com mais clientes que o limiar para o bloco inteiro. O desempate é lexicográfico `(delta, i, j, k, caso)`, com paridade de arrays entre CPU e GPU (`DP18-16`). O `warmup()` usa uma rota de dois clientes, e não há limite de tamanho de instância; a variante S, que empacota o rank em 32 bits, não é usada em `src/`.
    - **DoD atendido:** Paridade CPU/GPU: `test_one_steepest_pass_matches_the_cpu_cost_per_route` e `test_many_passes_end_in_a_local_optimum` passam. Transferências constantes entre $G = 1$ e $G = 5$, com `d2h` zero: `test_transfers_are_constant_between_one_and_five_generations_and_d2h_is_zero`. Lote de 424 testes em 2026-12-02. Portões acelerados, medidos pelo experimento [validate_route_three_opt_gates.py](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_route_three_opt_gates.py):
      + portão 1 (wrapper decorado contra `__wrapped__`, [validate_route_three_opt_gates.py::gate1_decorator_sync](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_route_three_opt_gates.py)): 0,074 ms bruto e 0,074 ms decorado, razão 1,00;
      + portão 3 (cache constante e `warmup` puro) e paridade: cobertos pela suíte GPU, em `test_warmup_is_pure_and_the_kernel_cache_stays_constant`;
      + portão 5 (guarda de grade em `three_opt_route_steepest.cu::three_opt_route_steepest_kernel`; nenhum `__syncthreads` alcançável a partir de `warp_route_queue`, 20 funções, em [validate_route_three_opt_gates.py::audit_kernel_structure](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_route_three_opt_gates.py); blocos `tid == 0` e `lane == 0` com uma única instrução);
      + portão 7 (estados e contadores de RNG idênticos após `warmup()`, [validate_route_three_opt_gates.py::gate7_warmup_purity](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_route_three_opt_gates.py));
      + portão 8 (utilização de lanes, [validate_route_three_opt_gates.py::gate8_lane_and_size](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_route_three_opt_gates.py)): m = 2 0,031; m = 10 0,859; m = 20 0,990; m = 68 1,000 (o kernel antigo usava 9 de 128 threads com m = 10). **Reprovado:** `intra_route_three_opt.cuh` tem 786 linhas e `three_opt_common.cuh` tem 616 linhas, acima do teto de ~600 linhas. A task permanece `[ ]` até a Task 18.31.

## Lote 3b — Suporte a HCP (Task 18.14)

Registrado em 2026-12-01, para executar depois do Lote 3. Implementado em 2026-12-02 e verificado pelos testes listados na Task 18.14.

- [x] **Task 18.14: Tipo de problema `HCP` pela redução para TSP com custos 0/1 (`DP18-10`)**

  + **O quê:**
    - aceitar o `HCP` (problema do ciclo hamiltoniano em grafo, TSPLIB95) pela redução clássica para um TSP simétrico: custo 0 para as arestas do grafo e 1 para as ausentes; existe ciclo hamiltoniano se e só se o tour ótimo custa 0 (Karp, 1972; Garey & Johnson, 1979);
    - adicionar `"HCP"` a [problem.py::VALID_PROBLEM_TYPES](../../src/data_models/problem.py) e carregar as arestas do grafo que o routing_data já armazena (tabela `hcp_problems`);
    - montar a matriz explícita $n \times n$ de custos 0/1;
    - reportar se um ciclo foi encontrado (custo final 0) em vez de gap;
    - o guia de nomes passa a listar o HCP como atendido pelas classes `Tour` simétricas.
  + **Por quê:**
    - o guia de nomes cita o HCP, mas o código o recusa (`ValueError`);
    - o 2-opt e o 3-opt simétricos rodam sem mudança sobre a matriz 0/1: o trabalho está nos dados e no relatório, não nos kernels.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [problem.py](../../src/data_models/problem.py), os loaders em `src/loaders/`, o relatório (métrica de ciclo encontrado), o [guia de nomes](../../documentation/knowledge-base/guide-strategy-and-operator-naming.md) e os testes correspondentes.
  + **Quando:** depois do Lote 3.
  + **Como:** escrever primeiro os testes que falham hoje (`Problem(problem_type="HCP")` levanta `ValueError`; grafo pequeno com ciclo hamiltoniano conhecido); depois o carregamento, a matriz 0/1 e o relatório.
  + **Esforço:** Médio.
  + **Impacto:** as instâncias HCP do routing_data passam a ser utilizáveis pelas classes `Tour` simétricas.
  + **Nota:** com custos 0/1, todo delta do 3-opt fica entre $-3$ e $+3$; empates são a regra, e a ordem de varredura (Task 18.9) decide a trajetória quase sempre. A matriz `int32` ocupa $4n^2$ bytes (100 MB para $n = 5000$).
  + **Decisão aberta (escalar):** o que reportar quando nenhum ciclo é encontrado (custo final, número de arestas fora do grafo). Decidir na implementação.
  + **DoD:**
    - `Problem(problem_type="HCP")` é aceito (hoje: `ValueError`);
    - num grafo com ciclo hamiltoniano conhecido, o tour final custa 0 e usa só arestas do grafo;
    - num grafo sem ciclo hamiltoniano (por exemplo, com um vértice de grau 1), o relatório indica que nenhum ciclo foi encontrado;
    - o guia lista o HCP como atendido pelas classes `Tour` simétricas.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [problem.py::VALID_PROBLEM_TYPES](../../src/data_models/problem.py) (inclui `HCP`)
      + [problem_type_handlers.py::build_hcp_cost_matrix](../../src/loaders/problem_type_handlers.py) (matriz 0/1), [database_loader.py](../../src/loaders/database_loader.py) (leitura de `hcp_problems`) e [hcp.py](../../src/benchmarking/analysis/hcp.py) (taxa de ciclo, módulo novo)
      + [test_unit_hcp_support.py](../../tests/loaders/test_unit_hcp_support.py) (10 testes) e [test_unit_hcp_report.py](../../tests/benchmarking/test_unit_hcp_report.py) (7 testes)
    - **Resumo:** O `HCP` é aceito pela redução clássica para TSP simétrico: aresta do grafo custa 0 e aresta ausente custa 1, de modo que o ótimo custa 0 se e só se existe ciclo hamiltoniano (Karp, 1972). Os kernels 2-opt e 3-opt não mudaram. O relatório mostra a taxa de ciclo e o custo, o gap fica indefinido e, quando nenhum ciclo é encontrado, o relatório diz isso (decisão de 2026-12-02).
    - **DoD atendido:** `test_problem_accepts_hcp` (aceita `HCP`); `test_two_opt_reaches_cost_zero_on_a_known_hamiltonian_graph` (custo 0 num grafo com ciclo conhecido); `test_graph_with_a_degree_one_vertex_has_no_zero_cost_tour` e `test_report_states_when_no_cycle_was_found` (grafo sem ciclo, indicado no relatório); `test_gap_reference_is_undefined_for_hcp`. O guia de nomes foi corrigido nesta sincronização. Os testes passam no lote de 424 testes de 2026-12-02.

## Lote 4 — Integridade de coorte na análise estatística (Tasks 18.7–18.8)

- [x] **Task 18.7: Validar a coorte em tempo de relatório (`DP18-4`, `BUG-120`, `BUG-121`, `BUG-122`)**

  + **O quê:** Verificar, para cada problema, `problem_type`, dimensão, ótimo, número de execuções e `raw_seeds` entre todos os algoritmos em [cohort.py::BenchmarkCohort.from_results](../../src/benchmarking/analysis/cohort.py); tornar `strict_lengths` o padrão de [problem_statistics.py::analyze_problem](../../src/benchmarking/analysis/problem_statistics.py) nas chamadas de `tsp-report`; rejeitar coortes com mais de um `problem_type`; e oferecer uma *flag* explícita de exceção em [report.py::main](../../src/cli/report.py), registrada no relatório.
  + **Por quê:** Hoje algoritmos com sementes, número de execuções e tipos de problema diferentes são analisados como pareados, com apenas um aviso de truncamento (demonstração registrada em `BUG-121`).
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [cohort.py](../../src/benchmarking/analysis/cohort.py), [problem_statistics.py](../../src/benchmarking/analysis/problem_statistics.py), [checkpoint_io.py::load_checkpoints_dir](../../src/benchmarking/runner/checkpoint_io.py), [report.py](../../src/cli/report.py), testes em `tests/benchmarking/` e `tests/cli/`.
  + **Quando:** Independente dos Lotes 1–3; executado por último para respeitar a cadência de revisão.
  + **Como:** Escrever primeiro os testes que falham hoje (sementes divergentes, contagens divergentes, `TSP` vs. `CVRP` sob o mesmo nome, coorte mista); depois implementar a validação com mensagens que nomeiem os checkpoints divergentes.
  + **Esforço:** Médio.
  + **Impacto:** Nenhuma comparação estatística entre execuções não pareadas ou problemas de classes diferentes passa despercebida.
  + **DoD:** Os novos testes falham antes e passam depois; `tsp-report` sobre o corpus do capítulo 4 (60 checkpoints, porque `results/` não existe nesta máquina) continua produzindo as saídas markdown, latex, macros e cd idênticas byte a byte (ou idênticas após normalizar o carimbo `Generated:`), sem alterar o corpus.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [cohort.py::validate_cohort, BenchmarkCohort.from_results](../../src/benchmarking/analysis/cohort.py) (validação de `problem_type`, dimensão, ótimo, execuções e `raw_seeds`; rejeição de coortes com mais de um tipo)
      + [report.py::main](../../src/cli/report.py) (`--allow-unpaired-cohort`; `strict_lengths=not args.allow_unpaired_cohort` nas chamadas de `tsp-report`), [problem_statistics.py::analyze_problem](../../src/benchmarking/analysis/problem_statistics.py) (parâmetro `strict_lengths`) e [checkpoint_io.py::load_checkpoints_dir](../../src/benchmarking/runner/checkpoint_io.py)
      + [test_unit_cohort_integrity.py](../../tests/benchmarking/test_unit_cohort_integrity.py) e [test_unit_cli_report_cohort_integrity.py](../../tests/cli/test_unit_cli_report_cohort_integrity.py) (novos)
    - **Resumo:** A coorte é validada antes da análise: `problem_type`, dimensão, ótimo, número de execuções e `raw_seeds` precisam coincidir entre algoritmos, e as mensagens citam os checkpoints divergentes. Coortes com mais de um `problem_type` são rejeitadas. `--allow-unpaired-cohort` libera apenas sementes e contagens divergentes (`DP18-17`), e o uso fica registrado no relatório (`table_reports.py`).
    - **DoD atendido:** (a) Falha antes e passa depois, medido por [validate_cohort_unpaired_flag.py::part_a_flag](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_cohort_unpaired_flag.py): com sementes divergentes (42.. contra 1042..) em eil51, o HEAD sai com código 0 e sem detecção; agora sai com código 2 e `Cohort is not comparable` sem a flag, e com código 0 e aviso nomeando `raw_seeds` com `--allow-unpaired-cohort`. (b) Paridade byte a byte: [validate_cohort_unpaired_flag.py::part_b_parity](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_cohort_unpaired_flag.py) sobre os 60 checkpoints do capítulo 4 (markdown, latex, macros, cd): 20 arquivos, 18 idênticos byte a byte, 2 idênticos após normalizar o carimbo `Generated:`, 0 diferentes. Testes de coorte no lote de 424 testes de 2026-12-02.

- [x] **Task 18.8: Confirmar e fechar a colisão de checkpoints entre instâncias gêmeas (`DP18-4`, `BUG-123`)**

  + **O quê:** Escrever primeiro um teste que execute `eil51` como `TSP` e depois como `CVRP` no mesmo diretório; se ele confirmar a reutilização indevida, fazer o pré-voo ([checkpoint_validation.py::validate_existing_checkpoints](../../src/benchmarking/runner/checkpoint_validation.py)) comparar a identidade do problema gravada no checkpoint e incluir `problem_type` no nome do checkpoint apenas para VRP e instâncias gêmeas.
  + **Por quê:** [checkpoint_io.py::CheckpointManager.get_checkpoint_path](../../src/benchmarking/runner/checkpoint_io.py) usa só `{problem_name}_{algorithm}.json`, e a checagem de nomes duplicados cobre só uma execução.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [checkpoint_io.py](../../src/benchmarking/runner/checkpoint_io.py), [checkpoint_validation.py](../../src/benchmarking/runner/checkpoint_validation.py), testes em `tests/benchmarking/`.
  + **Quando:** Depois da Task 18.7.
  + **Como:** Manter os nomes de checkpoints TSP comuns inalterados, para preservar a paridade com `results_v4/checkpoints`.
  + **Esforço:** Médio.
  + **Impacto:** Execuções de tipos diferentes nunca compartilham checkpoints.
  + **DoD:** O teste de reprodução falha antes e passa depois (ou, se não reproduzir, `BUG-123` é fechado como não confirmado com o teste anexado); paridade byte a byte de `tsp-report` sobre o corpus do capítulo 4 (ver Task 18.7), porque `results/` não existe nesta máquina.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [checkpoint_io.py::CheckpointManager.get_checkpoint_path](../../src/benchmarking/runner/checkpoint_io.py) (parâmetro `problem_type` opcional) e [checkpoint_validation.py::checkpoint_filename](../../src/benchmarking/runner/checkpoint_validation.py) (nome com tipo quando há gêmeas)
      + [test_unit_checkpoint_twin_collision.py](../../tests/benchmarking/test_unit_checkpoint_twin_collision.py) (novo)
    - **Resumo:** O nome do checkpoint aceita `problem_type` opcional, de modo que gêmeas de tipos diferentes deixam de compartilhar arquivo. O teste de gêmeas passa no lote de 424 testes de 2026-12-02. Os nomes de gêmeas não-VRP no `_stats.json` continuam colidindo; esse caso ficou como Task 18.30 (`BUG-146`).
    - **DoD atendido:** (a) Reprodução confirmada por [validate_checkpoint_twin_paths.py::run_baseline](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_checkpoint_twin_paths.py), que lê o HEAD por `git archive`: TSP e CVRP de `eil51` mapeiam para `eil51_CPU.json`/`eil51_stats.json`, e o CVRP sobrescreve o TSP. Com [validate_checkpoint_twin_paths.py::run_current](../../benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_checkpoint_twin_paths.py), o CVRP vai para `eil51_CVRP_CPU.json`/`eil51_CVRP_stats.json`, e `tsp-report` sai com código 0 com os dois arquivos `_stats.json`. Logo `BUG-123` é fechado com o teste de reprodução. (b) Paridade byte a byte: ver Task 18.7 (60 checkpoints do capítulo 4, 18 idênticos e 2 idênticos após normalizar o carimbo `Generated:`, 0 diferentes).

## Lote 5 — Variantes do 3-opt intra-rota, medição e correções de relatório (registrado em 2026-12-02)

Trabalho executado antes deste registro, em dois lotes de subagentes Sonnet (lote A, GPU; lote B, relatório e *loader*), revisado pelo orquestrador. Parte dos arquivos desses lotes foi escrita por scripts, contra a regra 7 do `AGENTS.md`; isso fica registrado aqui e nas Solutions. As Tasks 18.18 a 18.26 registram o trabalho feito, com DoD restrita ao que foi verificado; as Tasks 18.27 a 18.30 são continuações não iniciadas.

- [x] **Task 18.18: Três variantes do 3-opt intra-rota no experimento (S, C e C-híbrido) e script de medição (`DP18-15`)**

  + **O quê:** Implementar no experimento três kernels de 3-opt intra-rota para comparação: S (bloco por indivíduo, espaço linear de triplas com redução segmentada por rota), C (um warp por rota) e C-híbrido (warp até um limiar $\tau$ de clientes e bloco inteiro acima dele), com $\tau \in \{32, 64, 128\}$, e um script que mede as cinco configurações em 12 células (três tamanhos de instância, dois regimes de corte e 32 ou 128 threads por bloco).
  + **Por quê:** O kernel intra-rota de `src/` distribuía só o primeiro corte entre as threads: um rota com $m$ clientes usava no máximo $m-1$ threads, e 128 threads ficavam até 2,2× mais lentas que 32 (n = 600, m = 10: 43,01 ms contra 93,65 ms). Sem variantes medidas, não havia base para escolher o desenho nem o limiar.
  + **Quem:** Subagente Sonnet (esforço alto) para CUDA; a escolha da variante em `src/` é decisão do usuário (Task 18.19).
  + **Onde:** [gpu_route_three_opt_variants.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/gpu_route_three_opt_variants.py), [measure_route_three_opt_variants.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/measure_route_three_opt_variants.py), kernels [three_opt_route_segmented_block.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/kernels/three_opt_route_segmented_block.cu), [three_opt_route_warp_per_route.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/kernels/three_opt_route_warp_per_route.cu) e [three_opt_route_warp_block_hybrid.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/kernels/three_opt_route_warp_block_hybrid.cu).
  + **Quando:** Depois da Task 18.12 (primitivas e topologia do 3-opt).
  + **Como:** Três kernels no molde comum do 3-opt; um wrapper com seleção de variante; medição com aquecimento e mediana; teste de paridade de custo entre as variantes em [test_gpu_route_three_opt_variants.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/test_gpu_route_three_opt_variants.py).
  + **Esforço:** Médio (registrada após a execução, para documentar o trabalho feito).
  + **Impacto:** Base medida para escolher o desenho do 3-opt intra-rota em `src/`, com a análise em [knowledge-route-three-opt-gpu-variants.md](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/docs/knowledge-route-three-opt-gpu-variants.md).
  + **Stakeholder Implications:** Usuário (escolhe a variante e o limiar); pipelines VRP GPU que usam o 3-opt intra-rota (`DP17-2`).
  + **DoD:** Custo de saída igual nas cinco variantes em cada uma das 12 células (60 execuções em `f2_variants.json`, um único par `(cost_in, cost_out)` por célula); tempos e análise registrados no KB §5.3.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [gpu_route_three_opt_variants.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/gpu_route_three_opt_variants.py) (wrapper), [measure_route_three_opt_variants.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/measure_route_three_opt_variants.py) (medição) e [test_gpu_route_three_opt_variants.py](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/test_gpu_route_three_opt_variants.py) (testes)
      + kernels [three_opt_route_segmented_block.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/kernels/three_opt_route_segmented_block.cu), [three_opt_route_warp_per_route.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/kernels/three_opt_route_warp_per_route.cu), [three_opt_route_warp_block_hybrid.cu](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/kernels/three_opt_route_warp_block_hybrid.cu)
      + [knowledge-route-three-opt-gpu-variants.md](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/docs/knowledge-route-three-opt-gpu-variants.md) (diagnóstico, desenhos, tabela e hardware)
    - **Resumo:** Os três desenhos foram implementados no experimento para comparação. O script mediu as cinco configurações em n ∈ {100, 1000, 2000}, nos regimes uniforme e corte aleatório, com 32 e 128 threads. A variante C foi a mais rápida em 9 das 12 células. C-híbrido-128 venceu em três células de corte aleatório: n = 1000 com 32 threads (margem de 0,4%) e n = 2000 com 32 e com 128 threads. A variante S ficou entre 1,31× e 8,85× atrás de C.
    - **DoD atendido:** Custo de saída igual nas cinco variantes em cada célula, verificado no `f2_variants.json` (60 execuções, 12 células, um par `(cost_in, cost_out)` por célula). A tabela e a análise estão em [KB §4](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/docs/knowledge-route-three-opt-gpu-variants.md#4-measured-results). O arquivo de testes do experimento não foi reexecutado nesta sincronização.

- [x] **Task 18.19: `src/` usa a variante C com `hybrid_threshold` opcional, sem limite de tamanho de instância (`DP18-15`)**

  + **O quê:** Trocar o kernel intra-rota de `src/` pela variante C (um warp por rota), com `hybrid_threshold` opcional: `None` mantém o warp puro, e um inteiro manda as rotas com mais clientes que o limiar para o bloco inteiro. Não há limite de tamanho de instância.
  + **Por quê:** A variante S empacota o rank em 32 bits, o que limitava as instâncias a 1476 clientes (ver a Solution). O usuário decidiu por C, com limiar explícito e sem valor padrão mágico, porque o melhor limiar depende da GPU.
  + **Quem:** Subagente Sonnet (esforço alto); decisão do usuário em 2026-12-02.
  + **Onde:** [three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt](../../src/algorithms/strategies/local_search/three_opt_route_gpu.py), [intra_route_three_opt.cuh](../../src/algorithms/strategies/local_search/kernels/intra_route_three_opt.cuh) e [three_opt_route_steepest.cu](../../src/algorithms/strategies/local_search/kernels/three_opt_route_steepest.cu).
  + **Quando:** Depois da Task 18.18 (medição que justifica a escolha).
  + **Como:** Especialização de compilação `THREE_OPT_ROUTE_BLOCK_PHASE` (0 ou 1) e limiar como argumento de lançamento (`_WARP_UNLIMITED` quando `None`); validação do construtor que rejeita `bool`, não inteiros e valores fora de $[1, 2^{31} - 2]$.
  + **Esforço:** Médio.
  + **Impacto:** `src/` ganha o desenho medido sem limite de tamanho e com o limiar explícito.
  + **Stakeholder Implications:** Usuário (define o limiar por GPU); pipelines VRP GPU.
  + **DoD:** Limiar inválido levanta `ValueError`; `grep` de `1476` em `src/` (excluindo caches) sem linhas; tempos de `src/` iguais aos do experimento em 24 células, com diferença mediana e máxima registradas.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt](../../src/algorithms/strategies/local_search/three_opt_route_gpu.py) (`hybrid_threshold`, especialização por `_get_kernel`)
      + [intra_route_three_opt.cuh](../../src/algorithms/strategies/local_search/kernels/intra_route_three_opt.cuh) e [three_opt_route_steepest.cu](../../src/algorithms/strategies/local_search/kernels/three_opt_route_steepest.cu) (kernel de variante C com fase de bloco opcional)
      + [test_unit_three_opt_route_gpu.py::test_registry_protocol_and_constructor_validation](../../tests/algorithms/strategies/local_search/test_unit_three_opt_route_gpu.py)
    - **Resumo:** `src/` usa a variante C (um warp por rota). `hybrid_threshold=None` (padrão) mantém o warp puro, sem valor mágico; um inteiro manda as rotas acima do limiar para o bloco inteiro. Valores inválidos levantam `ValueError`. A variante S não é usada em `src/`, e não há limite de tamanho de instância.
    - **DoD atendido:** Observado em 2026-12-02: `hybrid_threshold=None` devolve `None`, e `hybrid_threshold=0` levanta `ValueError: hybrid_threshold must be None or an integer in [1, 2147483646], got 0` (snippet em [KB §6](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/docs/knowledge-route-three-opt-gpu-variants.md#6-executable-anchor)). `grep -rn --exclude-dir={__pycache__,.mypy_cache,.pytest_cache,.ruff_cache} "1476" src` não retorna linhas. Tempos de `src/` contra o experimento em 24 células (`f3_src_timing.json`): diferença mediana 0,4% e máxima 12,5%.

- [x] **Task 18.20: `warmup()` do intra-rota com probe de dois clientes (`BUG-145`)**

  + **O quê:** Fazer o `warmup()` do 3-opt intra-rota executar o kernel numa rota de dois clientes, a menor que ele refina, em vez de numa rota com todos os clientes.
  + **Por quê:** O custo do `warmup()` crescia de forma superlinear: 82,6 ms com n = 100 e 731,3 ms com n = 300, porque o 3-opt era aplicado a uma rota com todos os clientes, e a varredura de uma rota custa $\mathcal{O}(m^3)$.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt._warmup_impl](../../src/algorithms/strategies/local_search/three_opt_route_gpu.py).
  + **Quando:** Depois da Task 18.19.
  + **Como:** Probe de uma rota com dois clientes; o `warmup` do decodificador, quando existe, é chamado antes.
  + **Esforço:** Baixo.
  + **Impacto:** O aquecimento deixa de custar $\mathcal{O}(n^3)$ e não polui a medição.
  + **Stakeholder Implications:** Medições de `decoding` e de estratégias GPU VRP.
  + **DoD:** `test_warmup_is_pure_and_the_kernel_cache_stays_constant` passa; custo antes da correção registrado (82,6 ms e 731,3 ms, BUG-145).

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt._warmup_impl](../../src/algorithms/strategies/local_search/three_opt_route_gpu.py)
      + [test_unit_three_opt_route_gpu.py::test_warmup_is_pure_and_the_kernel_cache_stays_constant](../../tests/algorithms/strategies/local_search/test_unit_three_opt_route_gpu.py)
    - **Resumo:** O probe do `warmup()` passou a ser uma rota de dois clientes (`probe[0, 1:3]`), a menor rota que o kernel refina. Antes, o aquecimento custava 82,6 ms com n = 100 e 731,3 ms com n = 300.
    - **DoD atendido:** O teste de pureza e de cache constante passa no lote de 424 testes (2026-12-02). Limite conhecido: o custo depois da correção não foi medido nesta sincronização; a medição de antes está em `BUG-145`.

- [x] **Task 18.21: `tsp-report -i` e `tsp-benchmark --output-dir` com padrão `results/` (`DP18-13`)**

  + **O quê:** Trocar o padrão de `tsp-report -i` e de `tsp-benchmark --output-dir` para `results/`, sem alias para `results_v4/`.
  + **Por quê:** `results_v4/` não existe mais, e o padrão antigo apontava para um caminho inexistente.
  + **Quem:** Subagente Sonnet (lote B).
  + **Onde:** [report.py::build_parser](../../src/cli/report.py) e [benchmark.py::build_parser](../../src/cli/benchmark.py).
  + **Quando:** Sem dependências.
  + **Como:** Troca do padrão nos dois parsers; `-i` e `--output-dir` continuam opcionais.
  + **Esforço:** Baixo.
  + **Impacto:** Os comandos padrão passam a usar o diretório atual de resultados.
  + **Stakeholder Implications:** Quem roda `tsp-report` sem argumentos.
  + **DoD:** `test_unit_cli_default_paths.py` passa; o padrão antigo falha no código anterior (inferido, não executado).

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [report.py::build_parser](../../src/cli/report.py) e [benchmark.py::build_parser](../../src/cli/benchmark.py)
      + [test_unit_cli_default_paths.py](../../tests/cli/test_unit_cli_default_paths.py) (novo)
    - **Resumo:** Os dois comandos usam `results/` por padrão. O alias para `results_v4/` não foi criado (regra 10 do `AGENTS.md`).
    - **DoD atendido:** `test_unit_cli_default_paths.py` passa no lote de 424 testes (2026-12-02). A falha anterior foi inferida do código antigo, não executada nesta sincronização.

- [x] **Task 18.22: `optimal <= 0` é erro; gap de referência contra o melhor custo da coorte, com rótulo RPD (`DP18-12`)**

  + **O quê:** Rejeitar `optimal <= 0` no catálogo de problemas. Quando não há ótimo nem BKS, medir o gap contra o melhor custo da coorte, com o rótulo `RPD (%)` (ou `Gap / RPD (%)`, com ‡ nas tabelas).
  + **Por quê:** Um ótimo zero ou negativo produzia gap silenciosamente inválido, e instâncias sem BKS não tinham gap nenhum no relatório.
  + **Quem:** Subagente Sonnet (lote B); decisão do usuário em 2026-12-02.
  + **Onde:** [gap_reference.py::resolve_gap_reference](../../src/benchmarking/analysis/gap_reference.py), [cohort.py::BenchmarkCohort.gap_reference](../../src/benchmarking/analysis/cohort.py) e [test_unit_gap_reference.py](../../tests/benchmarking/test_unit_gap_reference.py).
  + **Quando:** Depois da Task 18.21.
  + **Como:** `cohort_best_cost` e `reference_gap_percent` calculam a referência; `gap_label` produz o rótulo.
  + **Esforço:** Médio.
  + **Impacto:** Nenhum gap inválido e nenhuma instância sem gap no relatório.
  + **Stakeholder Implications:** Leitores do relatório e das tabelas LaTeX.
  + **DoD:** `optimal = 0` falha com erro; `test_unit_gap_reference.py` passa; falha anterior registrada.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [gap_reference.py::resolve_gap_reference, cohort_best_cost, gap_label](../../src/benchmarking/analysis/gap_reference.py) (módulo novo)
      + [cohort.py::BenchmarkCohort.gap_reference](../../src/benchmarking/analysis/cohort.py)
      + [test_unit_gap_reference.py](../../tests/benchmarking/test_unit_gap_reference.py) (novo) e [test_unit_hcp_report.py::test_report_rejects_a_zero_optimum_in_the_problem_catalogue](../../tests/benchmarking/test_unit_hcp_report.py)
    - **Resumo:** `optimal <= 0` levanta erro no catálogo. Sem ótimo nem BKS, o gap é medido contra o melhor custo da coorte, e o rótulo `RPD (%)` ou `Gap / RPD (%)` com ‡ indica a origem.
    - **DoD atendido:** `test_unit_gap_reference.py` e o teste de ótimo zero passam no lote de 424 testes (2026-12-02). A falha anterior foi inferida do código antigo, não executada.

- [x] **Task 18.23: Relatório separado por `problem_type`, com chave de duplicata (problema, tipo, algoritmo) (`DP18-14`)**

  + **O quê:** Separar as coortes do relatório por `problem_type` automaticamente. O sufixo `_<TIPO>` aparece só quando há mais de um tipo, e a chave de duplicata passa a ser (problema, tipo, algoritmo).
  + **Por quê:** Instâncias com o mesmo nome em tipos diferentes (TSP e CVRP, TSP e HCP) eram tratadas como um só problema, o que misturava resultados de tarefas distintas.
  + **Quem:** Subagente Sonnet (lote B); decisão do usuário em 2026-12-02.
  + **Onde:** [cohort.py::derive_problem_configs](../../src/benchmarking/analysis/cohort.py) e [report.py::_sources_for_type](../../src/cli/report.py).
  + **Quando:** Depois da Task 18.22.
  + **Como:** Agrupamento por tipo antes da validação de coorte (Task 18.7); sufixo condicional ao número de tipos.
  + **Esforço:** Médio.
  + **Impacto:** Nenhum relatório mistura tipos de problema.
  + **Stakeholder Implications:** Relatórios com gêmeas (ver Task 18.24).
  + **DoD:** Os testes de coorte e de CLI do relatório passam (`test_unit_cohort_integrity.py`, `test_unit_cli_report_cohort_integrity.py`).

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [cohort.py::derive_problem_configs](../../src/benchmarking/analysis/cohort.py) e [report.py::_sources_for_type](../../src/cli/report.py)
      + [test_unit_cohort_integrity.py](../../tests/benchmarking/test_unit_cohort_integrity.py) e [test_unit_cli_report_cohort_integrity.py](../../tests/cli/test_unit_cli_report_cohort_integrity.py)
    - **Resumo:** O relatório separa as coortes por `problem_type` sem configuração. O sufixo `_<TIPO>` só aparece com mais de um tipo, e a chave de duplicata é (problema, tipo, algoritmo) (`DP18-14`).
    - **DoD atendido:** Os testes de coorte e de CLI passam no lote de 424 testes (2026-12-02). A falha anterior foi inferida do código antigo, não executada.

- [x] **Task 18.24: Sufixo de tipo no `{problem}_stats.json` de gêmeas (`DP18-14`)**

  + **O quê:** Dar sufixo de tipo ao `{problem}_stats.json` de gêmeas de tipos distintos, para que elas não sobrescrevam o mesmo arquivo.
  + **Por quê:** Duas instâncias com o mesmo nome e tipos diferentes gravavam o mesmo `_stats.json`, e a segunda apagava a primeira.
  + **Quem:** Subagente Sonnet (lote B).
  + **Onde:** [report.py::main](../../src/cli/report.py) e [test_unit_checkpoint_twin_collision.py](../../tests/benchmarking/test_unit_checkpoint_twin_collision.py) (novo).
  + **Quando:** Depois da Task 18.23.
  + **Como:** Sufixo de tipo no nome do arquivo de estatísticas quando há gêmeas; o caso de gêmeas não-VRP fica para a Task 18.30.
  + **Esforço:** Baixo.
  + **Impacto:** Gêmeas VRP e TSP deixam de sobrescrever `_stats.json`.
  + **Stakeholder Implications:** Quem lê os `_stats.json` gerados.
  + **DoD:** `test_unit_checkpoint_twin_collision.py` passa; falha anterior inferida do código antigo.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [report.py::main](../../src/cli/report.py) (nome do `_stats.json` com sufixo de tipo)
      + [test_unit_checkpoint_twin_collision.py](../../tests/benchmarking/test_unit_checkpoint_twin_collision.py) (novo)
    - **Resumo:** Gêmeas de tipos distintos ganham `_stats.json` com sufixo de tipo. O caso de gêmeas não-VRP (TSP e HCP com o mesmo nome) ainda colide e segue como Task 18.30 (`BUG-146`).
    - **DoD atendido:** `test_unit_checkpoint_twin_collision.py` passa no lote de 424 testes (2026-12-02). A falha anterior foi inferida do código antigo, não executada.

- [x] **Task 18.25: Coluna de taxa de ciclo do HCP na Tabela 1 do LaTeX**

  + **O quê:** Acrescentar à Tabela 1 do LaTeX uma coluna de taxa de ciclo para HCP, com traço no lugar do gap.
  + **Por quê:** Para HCP o gap não é definido; o que importa é a fração de execuções que encontraram ciclo hamiltoniano (custo 0).
  + **Quem:** Subagente Sonnet (lote B).
  + **Onde:** [table_latex.py](../../src/benchmarking/reporting/table_latex.py), [latex_macros.py](../../src/benchmarking/reporting/latex_macros.py) e [hcp.py](../../src/benchmarking/analysis/hcp.py).
  + **Quando:** Depois da Task 18.14.
  + **Como:** Coluna condicional a instâncias HCP; a taxa vem de `hcp.py`.
  + **Esforço:** Baixo.
  + **Impacto:** A Tabela 1 mostra a taxa de ciclo sem gap inventado.
  + **Stakeholder Implications:** Texto da tese (Tabela 1 do capítulo de resultados).
  + **DoD:** `test_latex_table1_has_the_cycle_rate_column_for_hcp` passa; falha anterior inferida do código antigo.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [table_latex.py](../../src/benchmarking/reporting/table_latex.py), [latex_macros.py](../../src/benchmarking/reporting/latex_macros.py) e [hcp.py](../../src/benchmarking/analysis/hcp.py)
      + [test_unit_hcp_report.py::test_latex_table1_has_the_cycle_rate_column_for_hcp](../../tests/benchmarking/test_unit_hcp_report.py)
    - **Resumo:** A Tabela 1 ganhou a coluna de taxa de ciclo para HCP. O gap aparece como `—`, porque não é definido para HCP (`DP18-19`).
    - **DoD atendido:** O teste passa no lote de 424 testes (2026-12-02). A falha anterior foi inferida do código antigo, não executada.

- [x] **Task 18.26: `hybrid_threshold` na proveniência de parâmetros (`_STRATEGY_PARAM_ATTRS`, `ADVISORY_PARAM_METADATA`)**

  + **O quê:** Registrar `hybrid_threshold` em `orchestration_helpers.py::_STRATEGY_PARAM_ATTRS` e em `schema_generator.py::ADVISORY_PARAM_METADATA`.
  + **Por quê:** Sem essas entradas, o parâmetro novo não era gravado na proveniência de uma execução que não o declarava no config, e o teste de proveniência falhava com `KeyError`.
  + **Quem:** Subagente Sonnet (lote B).
  + **Onde:** [orchestration_helpers.py](../../src/benchmarking/runner/orchestration_helpers.py), [schema_generator.py](../../src/benchmarking/runner/schema_generator.py) e [test_unit_strategy_params_provenance.py](../../tests/benchmarking/test_unit_strategy_params_provenance.py).
  + **Quando:** Depois da Task 18.19.
  + **Como:** Duas entradas de metadados; o teste de proveniência cobre a execução sem entrada no config.
  + **Esforço:** Baixo.
  + **Impacto:** `hybrid_threshold` aparece na proveniência de toda execução.
  + **Stakeholder Implications:** Reprodutibilidade das execuções com o 3-opt intra-rota.
  + **DoD:** `test_live_hybrid_threshold_is_recorded_without_a_config_entry` passa; falha anterior (`KeyError`) observada no registro de 2026-12-02.

  + **Solution / O que foi feito:**
    - **Arquivos Alterados:**
      + [orchestration_helpers.py::_STRATEGY_PARAM_ATTRS](../../src/benchmarking/runner/orchestration_helpers.py) e [schema_generator.py::ADVISORY_PARAM_METADATA](../../src/benchmarking/runner/schema_generator.py)
      + [test_unit_strategy_params_provenance.py::test_live_hybrid_threshold_is_recorded_without_a_config_entry](../../tests/benchmarking/test_unit_strategy_params_provenance.py)
    - **Resumo:** `hybrid_threshold` entrou nas duas tabelas de proveniência, então a execução o grava mesmo sem entrada no config.
    - **DoD atendido:** O teste passa no lote de 424 testes (2026-12-02). A falha anterior (`KeyError`) foi registrada em 2026-12-02; não foi reexecutada nesta sincronização.

### Continuações (não iniciadas)

- [ ] **Task 18.27: Modo com candidatos do 3-opt intra-rota no nível de warp (`DP18-3`)**

  + **O quê:** Portar o modo com `candidate_k` do 3-opt intra-rota, que hoje refina uma rota por vez, para o nível de warp, como a variante C no modo exaustivo.
  + **Por quê:** Com candidatos, a GPU ainda processa as rotas uma a uma, o que anula o ganho da variante C nas instâncias com listas admissíveis.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt](../../src/algorithms/strategies/local_search/three_opt_route_gpu.py) e [intra_route_three_opt.cuh](../../src/algorithms/strategies/local_search/kernels/intra_route_three_opt.cuh).
  + **Quando:** Depois da Task 18.19.
  + **Como:** Reutilizar a fila de rotas e o warp da variante C no caminho de candidatos; manter o teste de candidatos existente como oráculo.
  + **Esforço:** Alto.
  + **Impacto:** O modo com candidatos ganha o mesmo paralelismo do exaustivo.
  + **Stakeholder Implications:** Experimentos VRP com `candidate_k`.
  + **DoD:** Custo igual ao do caminho atual em `test_candidate_scan_ignores_other_routes_and_matches_the_cpu_result`; tempo antes e depois medido.

- [ ] **Task 18.28: Poda dirigida com listas de saída e de entrada no 3-opt ATSP (decisão (b), `DP18-20`)**

  + **O quê:** Usar listas de vizinhos de saída e de entrada para podar a varredura do 3-opt assimétrico.
  + **Por quê:** A varredura exaustiva atual é correta, mas custa $\mathcal{O}(n^3)$ por passada; a decisão de 2026-12-02 foi adiar a poda até a varredura exaustiva estar validada.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [directed_helpers.py::directed_flip_prefix](../../src/algorithms/strategies/local_search/directed_helpers.py) e [three_opt.py::LocalSearchCPUTourThreeOptAsymmetric](../../src/algorithms/strategies/local_search/three_opt.py).
  + **Quando:** Depois da Task 18.13 (validação do delta dirigido).
  + **Como:** Listas de saída e de entrada por nó; prova de que a poda não perde o melhor movimento com custo dirigido.
  + **Esforço:** Alto.
  + **Impacto:** Menos avaliações no ATSP, sem perder a melhor troca.
  + **Stakeholder Implications:** Usuários de ATSP.
  + **DoD:** Custo do melhor movimento igual ao da varredura exaustiva em matrizes aleatórias; tempo medido.

- [ ] **Task 18.29: Caminho aberto e depósito nas classes `Asymmetric` (`DP18-8`, `DP18-9`)**

  + **O quê:** Aceitar caminhos abertos e rotas com depósito nas classes `LocalSearchCPUTourThreeOptAsymmetric` e `LocalSearchCPUTourTwoOptAsymmetric`, e nas variantes GPU.
  + **Por quê:** Hoje essas classes recusam caminhos abertos e topologias com depósito; a Task 18.12 deu o caminho aberto às classes simétricas e a 18.13 deixou o ATSP sem ele.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [three_opt.py::LocalSearchCPUTourThreeOptAsymmetric](../../src/algorithms/strategies/local_search/three_opt.py), [two_opt.py::LocalSearchCPUTourTwoOptAsymmetric](../../src/algorithms/strategies/local_search/two_opt.py) e [test_unit_three_opt_asymmetric_cpu.py::test_asymmetric_cpu_class_rejects_open_and_depot_bounded_topologies](../../tests/algorithms/strategies/local_search/test_unit_three_opt_asymmetric_cpu.py).
  + **Quando:** Depois da Task 18.13 e em paralelo com a 18.28.
  + **Como:** Oráculo de cidade virtual, como na Task 18.12, aplicado ao custo dirigido; o teste que hoje exige a recusa é substituído pelo oráculo.
  + **Esforço:** Alto.
  + **Impacto:** ATSP com caminho aberto passa a ter o mesmo suporte que TSP simétrico.
  + **Stakeholder Implications:** Usuários de ATSP com `return_to_depot=False`.
  + **DoD:** Melhor delta de cada passada igual ao oráculo de cidade virtual em matrizes aleatórias assimétricas, com início fixo e livre; o teste de recusa removido.

- [ ] **Task 18.30: Gêmeas não-VRP colidem no `{problem}_stats.json` (`BUG-146`)**

  + **O quê:** Fazer `tsp-report` separar o `_stats.json` de gêmeas não-VRP (por exemplo, TSP e HCP com o mesmo nome).
  + **Por quê:** O sufixo de tipo da Task 18.24 cobre o caso VRP e gêmeas que o relatório separa; TSP e HCP com o mesmo nome ainda gravam o mesmo arquivo.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [report.py::main](../../src/cli/report.py) e [checkpoint_io.py::CheckpointManager.get_checkpoint_path](../../src/benchmarking/runner/checkpoint_io.py).
  + **Quando:** Depois da Task 18.24.
  + **Como:** Teste com TSP e HCP de mesmo nome no mesmo diretório, que falha antes; depois o sufixo de tipo para todas as gêmeas.
  + **Esforço:** Médio.
  + **Impacto:** Nenhum `_stats.json` sobrescrito entre tipos.
  + **Stakeholder Implications:** Quem lê os `_stats.json` gerados.
  + **DoD:** Duas instâncias gêmeas (TSP e HCP) geram dois `_stats.json` distintos; o teste falha no código anterior.

- [ ] **Task 18.31: Dividir os cabeçalhos `intra_route_three_opt.cuh` e `three_opt_common.cuh` por coesão (`DP18-3`)**

  + **O quê:** Separar `intra_route_three_opt.cuh` (786 linhas) e `three_opt_common.cuh` (616 linhas) em cabeçalhos coesos, cada um com uma responsabilidade (por exemplo, varredura do vizinhança, aplicação do movimento e fila por rota).
  + **Por quê:** O portão 8 da Task 18.6 reprovou o teto de ~600 linhas por arquivo: os dois cabeçalhos ultrapassam o limite, e a Task 18.6 não pode ser fechada enquanto isso persistir.
  + **Quem:** Subagente Sonnet (esforço alto).
  + **Onde:** [intra_route_three_opt.cuh](../../src/algorithms/strategies/local_search/kernels/intra_route_three_opt.cuh), [three_opt_common.cuh](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) e os `#include` de [three_opt_route_steepest.cu](../../src/algorithms/strategies/local_search/kernels/three_opt_route_steepest.cu).
  + **Quando:** Depois da Task 18.6 (portão 8 reprovado).
  + **Como:** Dividir por coesão, não por contagem de linhas; manter a ordem de definição dos símbolos para que a compilação gere o mesmo PTX e SASS; comparar as 30 variantes de kernel do tour antes e depois.
  + **Esforço:** Médio.
  + **Impacto:** Cabeçalhos com uma responsabilidade cada, dentro do teto de tamanho, sem mudança no código de máquina.
  + **Stakeholder Implications:** Mantenedores dos kernels VRP GPU.
  + **DoD:** Cada cabeçalho com menos de 600 linhas (`wc -l`); PTX e SASS de 30 de 30 kernels do tour idênticos aos anteriores; suíte GPU verde.

## Itens adiados

- Movimentos inter-rotas por segmentos: `Relocate(k, 0)` com $k \le 3$ (Or-opt entre rotas) e `CROSS-exchange` (Taillard et al., 1997), a serem planejados sobre a família `LocalSearch*RouteTwoOptStar` e [vrp_route_prefix_buffers.cuh](../../src/algorithms/strategies/local_search/kernels/vrp_route_prefix_buffers.cuh).
- A `Task 16.9` (tipagem compatível com `pyright`) segue em [plan-benchmarking-hardening.plan.md](./plan-benchmarking-hardening.plan.md), independente desta fase.

## Handoff

- **State**: commits pending. Concluídas (`[x]`): 18.5, 18.7, 18.8, 18.13 e 18.14, além das Tasks 18.18 a 18.26 do Lote 5. Não concluída: 18.6 (solução registrada; portão 8 reprovado, ver Task 18.31). Nova: 18.31 (`[ ]`). Não iniciadas: 18.27 a 18.30.
- **Medições de 2026-12-02** (GTX 1050, 5 SMs, população 100, 10 passadas):
  - o kernel atual do 3-opt intra-rota distribui só o primeiro corte `i` entre as threads (`three_opt_common.cuh::three_opt_scan_neighborhood`); com rotas uniformes, 128 threads ficam até 2,2× mais lentas que 32 (n = 600, m = 10: `43,01 ms` com 32 threads contra `93,65 ms` com 128), a cerca de 1,5 Geval/s;
  - `LocalSearchGPURouteThreeOpt.warmup()` cresce de forma superlinear (`82,6 ms` em n = 100, `731,3 ms` em n = 300), porque roda o 3-opt numa rota com todos os clientes;
  - o DOI de `oneil2015rethinking` no `refs.bib` dava 404 (`10.1145/2732370.2732372`); corrigido para `10.1145/2716282.2716287`, o impresso no artigo, em 2026-12-02, com `check_thesis` com código `0`.
- **Last verified observation** (2026-12-02):
  - `.venv/bin/python -m benchmark_scripts.check_docs` -> `OK: no documentation drift detected` (exit 0, 2026-12-02);
  - `.venv/bin/python -m ruff check src tests benchmark_scripts` -> `All checks passed!` (exit 0, 2026-12-02);
  - `.venv/bin/python -m pytest -q -p no:cacheprovider` nos três arquivos de renomeação e no experimento `experiment-comparing-route-3opt-kernels` -> `29 passed in 42.99s` (2026-12-02);
  - `.venv/bin/python -m mypy` nos 15 arquivos Python tocados -> `Success: no issues found in 15 source files` (2026-12-02);
  - `rg -n "BUG-1(2[4-9]|30)\b"` (excluindo `__pycache__`) -> apenas a frase de reserva em `table-of-symbols.plan.md` (2026-12-02).
- **Next item**: propor commits atômicos por categoria (renumeração `BUG-140` a `BUG-146`; links do experimento repontados; Solutions das Tasks 18.7, 18.8 e 18.13; Solution da 18.6 com a reprovação; Task 18.31), aguardando aprovação explícita do usuário para `git commit`; em seguida, a Task 18.31 (dividir `intra_route_three_opt.cuh` e `three_opt_common.cuh` por coesão).
- **Open decisions** (pendentes, com dono):
  1. Paridade byte a byte (Tasks 18.7 e 18.8): a DoD foi reescrita para o corpus do capítulo 4 (60 checkpoints), porque `results/` não existe neste worktree. Opções: aceitar essa DoD ou repetir a paridade na checkout principal, onde `results/` existe. Dono: usuário.
  2. Configuração da medição dirigido/simétrico (Task 18.13): escolhida pelo executor (TSP euclidiano n = 100, semente 7; GPU população 64 × 10 passadas; CPU população 2 × 3 passadas). Opções: aceitar ou repetir com outra configuração, por exemplo a da Task 18.12. Dono: usuário.
  3. Portão 8 da Task 18.6 reprovado (786 e 616 linhas acima do teto de ~600). Opções: dividir os cabeçalhos (Task 18.31) ou aceitar exceção ao teto. Dono: usuário.
  4. Status na tabela de símbolos: `BUG-120` a `BUG-123` e `BUG-140` foram marcados como resolvidos pelas Tasks 18.7, 18.8 e 18.13. Opções: confirmar ou reverter. Dono: usuário.
  5. Diretório `benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/results/` (JSON de evidência, não rastreado): decidir se entra no commit ou sai. Dono: usuário.
- **Decisões tomadas** (registradas em `DP18-12` a `DP18-20`):
  - 2026-12-02: `src/` usa a variante C com `hybrid_threshold` opcional, padrão `None` (`DP18-15`); `results/` é o padrão de `tsp-report -i` e de `tsp-benchmark --output-dir` (`DP18-13`); `optimal <= 0` é erro e o gap de referência é o melhor custo da coorte, com rótulo `RPD (%)` (`DP18-12`); o relatório separa coortes por `problem_type` (`DP18-14`); desempate lexicográfico `(delta, i, j, k, caso)` com paridade CPU/GPU (`DP18-16`).
  - 2026-12-02: (b) varredura exaustiva agora, poda dirigida depois (`DP18-20`); (c) `--allow-unpaired-cohort` libera só sementes e contagens divergentes (`DP18-17`); (d) `optimal` explícito em caminho aberto continua aceito (`DP18-18`); HCP mostra taxa de ciclo e custo, com gap indefinido (`DP18-19`).
- **Read first**: `src/algorithms/strategies/local_search/three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt`, `src/benchmarking/analysis/cohort.py::validate_cohort`, `src/benchmarking/analysis/gap_reference.py::resolve_gap_reference`, `benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_route_three_opt_gates.py::main`, `benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/validate_cohort_unpaired_flag.py::part_b_parity`
