"""Domínio do quebra-cabeça das N-peças (sliding puzzle).

O tabuleiro é representado como uma tupla achatada de n*n inteiros,
onde 0 é o espaço vazio. O estado objetivo é (1, 2, ..., n*n-1, 0).

Os movimentos 'U', 'D', 'L', 'R' descrevem o deslocamento do ESPAÇO VAZIO:
'U' move o vazio para cima (a peça acima desce), e assim por diante.
"""

from __future__ import annotations

import random

MOVES = ("U", "D", "L", "R")

# Deslocamento (linha, coluna) do espaço vazio para cada movimento.
_DELTAS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

# Movimento inverso, usado para evitar desfazer o passo anterior no embaralhamento.
INVERSE = {"U": "D", "D": "U", "L": "R", "R": "L"}


def goal_state(n: int) -> tuple[int, ...]:
    """Estado resolvido do tabuleiro n x n."""
    return tuple(list(range(1, n * n)) + [0])


def apply_move(state: tuple[int, ...], move: str, n: int) -> tuple[int, ...] | None:
    """Aplica um movimento ao estado. Retorna o novo estado, ou None se inválido."""
    blank = state.index(0)
    row, col = divmod(blank, n)
    dr, dc = _DELTAS[move]
    new_row, new_col = row + dr, col + dc
    if not (0 <= new_row < n and 0 <= new_col < n):
        return None
    target = new_row * n + new_col
    board = list(state)
    board[blank], board[target] = board[target], board[blank]
    return tuple(board)


def scramble(n: int, k: int, rng: random.Random) -> tuple[int, ...]:
    """Embaralha o tabuleiro aplicando k movimentos válidos a partir do objetivo.

    Embaralhar por movimentos (e não por permutação aleatória) garante que a
    instância gerada é sempre solúvel. Evita desfazer o movimento anterior para
    que o embaralhamento não se cancele.
    """
    state = goal_state(n)
    last: str | None = None
    applied = 0
    while applied < k:
        move = rng.choice(MOVES)
        if last is not None and move == INVERSE[last]:
            continue
        new_state = apply_move(state, move, n)
        if new_state is None:
            continue
        state = new_state
        last = move
        applied += 1
    return state


def manhattan(state: tuple[int, ...], n: int) -> int:
    """Soma das distâncias Manhattan de cada peça até sua posição-alvo."""
    total = 0
    for idx, tile in enumerate(state):
        if tile == 0:
            continue
        goal_idx = tile - 1
        total += abs(idx // n - goal_idx // n) + abs(idx % n - goal_idx % n)
    return total


def misplaced(state: tuple[int, ...], n: int) -> int:
    """Quantidade de peças fora do lugar (ignora o espaço vazio)."""
    goal = goal_state(n)
    return sum(1 for a, b in zip(state, goal) if a != 0 and a != b)


if __name__ == "__main__":
    n = 3
    goal = goal_state(n)
    assert goal == (1, 2, 3, 4, 5, 6, 7, 8, 0)
    assert manhattan(goal, n) == 0
    assert misplaced(goal, n) == 0

    # Vazio no canto inferior direito: 'D' e 'R' são inválidos.
    assert apply_move(goal, "D", n) is None
    assert apply_move(goal, "R", n) is None

    # 'U' seguido de 'D' retorna ao estado original.
    up = apply_move(goal, "U", n)
    assert up is not None and manhattan(up, n) == 1
    assert apply_move(up, "D", n) == goal

    # Embaralhamento sempre gera estados solúveis e reprodutíveis por seed.
    rng = random.Random(42)
    s1 = scramble(n, 20, rng)
    s2 = scramble(n, 20, random.Random(42))
    assert s1 == s2
    assert manhattan(s1, n) > 0

    print("puzzle.py: todos os asserts passaram.")
