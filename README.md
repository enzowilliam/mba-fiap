# N-Puzzle com Algoritmo Genético

Resolve o quebra-cabeça das N-peças (8-puzzle por padrão) usando um algoritmo genético: cada indivíduo é uma sequência de movimentos do espaço vazio, evoluída com seleção por torneio, elitismo, crossover de um ponto e mutação até encontrar a sequência que ordena o tabuleiro.

## Como executar

Requer [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                # instala as dependências
uv run run.py                          # resolve um 3x3 embaralhado e anima a solução
uv run run.py --scramble 40 --seed 7   # instância mais difícil, reprodutível
uv run run.py --n 4                    # 15-puzzle (4x4)
uv run run.py --no-viz                 # sem a janela Pygame
```

Ao final, imprime a sequência de movimentos encontrada e salva o gráfico de convergência em `convergencia.png`.

## Estrutura

| Arquivo | Papel |
|---|---|
| `puzzle.py` | Domínio: tabuleiro, movimentos, embaralhamento solúvel, heurística Manhattan |
| `genetic_algorithm.py` | Núcleo do AG: fitness, seleção, crossover, mutação, loop evolutivo |
| `run.py` | CLI, gráfico de convergência (Matplotlib) e animação (Pygame) |
| `RELATORIO.md` | Documento detalhado: problema, abordagem, resultados e conclusões |
