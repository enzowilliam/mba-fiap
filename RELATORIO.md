# Algoritmo Genético para o Quebra-Cabeça das N-Peças

**FIAP — Tech Challenge (Fase 2)**

## 1. O problema

O quebra-cabeça das N-peças (N-puzzle) é um tabuleiro `n × n` com `n² − 1` peças numeradas e um espaço vazio. Um movimento desliza uma peça adjacente para o espaço vazio. O objetivo é, a partir de um tabuleiro embaralhado, encontrar uma **sequência de movimentos** que ordene as peças (`1, 2, …, n²−1` com o vazio no canto inferior direito).

O problema é computacionalmente desafiador: o 8-puzzle (3×3) tem 9!/2 = 181.440 estados alcançáveis e o 15-puzzle (4×4) tem mais de 10 trilhões — encontrar a solução ótima do 15-puzzle é NP-difícil. Além disso, apenas metade das permutações do tabuleiro é solúvel, o que exige cuidado na geração das instâncias.

## 2. A abordagem

A solução usa um **algoritmo genético** com os três operadores clássicos — seleção, cruzamento e mutação. Cada indivíduo da população é uma **sequência de movimentos**, e o fitness mede a **distância do tabuleiro resultante ao objetivo**.

### 2.1 Codificação do cromossomo

Cada indivíduo é uma lista de tamanho fixo `L` de movimentos do espaço vazio: `U` (cima), `D` (baixo), `L` (esquerda), `R` (direita). Usa-se `L ≈ 3×` o número de movimentos do embaralhamento, dando folga para o AG encontrar caminhos não ótimos. Movimentos inválidos (que empurrariam o vazio para fora do tabuleiro) são tratados como *no-ops* durante a avaliação — isso mantém todo cromossomo viável, sem necessidade de reparo.

### 2.2 Função de fitness (menor = melhor)

O cromossomo é aplicado ao tabuleiro embaralhado, movimento a movimento. Se o objetivo é atingido no passo `t`, a avaliação para ali. O fitness é:

- **Não resolvido:** `manhattan(estado final) × 100 + L`
- **Resolvido no passo t:** `t` (apenas o custo dos passos)

onde `manhattan` é a soma das distâncias Manhattan de cada peça à sua posição-alvo. O peso 100 garante que resolver o tabuleiro sempre domina sobre encurtar a sequência; o custo por passo pressiona por soluções mais curtas entre indivíduos que resolvem.

### 2.3 Operadores genéticos

| Operador | Implementação |
|---|---|
| **Seleção** | Elitismo (os 10 melhores passam intactos) + **torneio de tamanho 3** para escolher os pais — o torneio mantém diversidade e evita convergência prematura. |
| **Cruzamento** | **Um ponto**, com taxa 0,9: os filhos herdam o prefixo de um pai e o sufixo do outro. Prefixos bons (que aproximam o tabuleiro do objetivo) são preservados e recombinados com sufixos diferentes. |
| **Mutação** | Cada gene tem probabilidade 0,08 de ser substituído por um movimento aleatório — introduz novos trechos de caminho que o cruzamento sozinho não geraria. |

### 2.4 Parâmetros padrão

| Parâmetro | Valor |
|---|---|
| População | 200 |
| Gerações (máx.) | 500, com parada antecipada ao resolver |
| Tamanho do cromossomo | 3 × movimentos de embaralhamento (mín. 20) |
| Taxa de mutação | 0,08 por gene |
| Taxa de cruzamento | 0,9 |
| Elite | 10 |

### 2.5 Geração de instâncias solúveis

O embaralhamento aplica `k` movimentos válidos aleatórios a partir do estado resolvido (evitando desfazer o movimento anterior). Isso **garante solubilidade** — embaralhar por permutação aleatória geraria instâncias insolúveis em 50% dos casos.

### 2.6 Estrutura do código

| Arquivo | Papel |
|---|---|
| `puzzle.py` | Domínio: estado do tabuleiro, aplicação de movimentos, embaralhamento solúvel, heurísticas (Manhattan, peças fora do lugar). Roda asserts com `uv run puzzle.py`. |
| `genetic_algorithm.py` | Núcleo do AG: avaliação, torneio, crossover de um ponto, mutação, loop evolutivo com elitismo e histórico de convergência. |
| `run.py` | CLI, impressão de progresso, gráfico de convergência (Matplotlib) e animação da solução (Pygame). |

### 2.7 Como executar

```bash
uv sync                                   # instala as dependências
uv run run.py                             # 8-puzzle, embaralhado com 20 movimentos, com animação
uv run run.py --scramble 40 --seed 7      # instância mais difícil, reprodutível
uv run run.py --n 4 --scramble 15         # 15-puzzle (4×4)
uv run run.py --no-viz                    # sem a janela Pygame
```

## 3. Resultados

Execuções no 8-puzzle (3×3), população 200 (valores obtidos com os seeds indicados):

| Embaralhamento | Seed | Manhattan inicial | Gerações até resolver | Movimentos da solução |
|---|---|---|---|---|
| 10 | 42 | 10 | 4 | 22 |
| 20 | 42 | 4 | 14 | 36 |
| 20 | 7 | 14 | 4 | 36 |
| 40 | 42 | 8 | 5 | 26 |
| 40 | 7 | 14 | 14 | 78 |
| 15 (4×4) | 42 | 8 | 12 | 23 |

Todas as instâncias testadas foram resolvidas em menos de 15 gerações (poucos segundos de execução). O gráfico de convergência de uma execução típica (embaralhamento 20, seed 42) está em `convergencia.png`:

![Convergência](convergencia.png)

O padrão observado é característico de AGs neste problema: o melhor fitness cai em **saltos** (platôs seguidos de quedas bruscas quando cruzamento/mutação descobrem um trecho de caminho que destrava o tabuleiro), enquanto o fitness médio da população cai gradualmente conforme a seleção por torneio propaga os bons prefixos.

## 4. Conclusões

- O algoritmo genético **resolve o 8-puzzle** e também instâncias moderadas do 15-puzzle, confirmando que a metaheurística evolutiva otimiza a solução ao longo das gerações, como pedido no enunciado.
- A decisão de projeto mais importante foi a **função de fitness**: a distância Manhattan dá um gradiente suave que guia a evolução (peças fora do lugar, sozinha, gera platôs longos), e a avaliação com parada antecipada + custo por passo direciona para soluções mais curtas.
- **Limitações:** o AG não garante soluções ótimas — as sequências encontradas contêm movimentos redundantes (pares que se cancelam), pois a pressão por encurtar é fraca comparada à pressão por resolver. Para otimalidade, uma busca informada como A* com heurística Manhattan é superior neste domínio. Instâncias profundas do 15-puzzle exigiriam populações e cromossomos bem maiores, com custo de avaliação crescente.
- **Extensões possíveis:** mutação orientada (trocar trechos por caminhos gulosos), fitness que avalia o melhor estado intermediário da trajetória (não só o final), e pós-processamento para remover pares de movimentos que se cancelam.
