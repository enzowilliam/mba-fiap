"""Ponto de entrada: executa o AG no N-puzzle e visualiza o resultado.

Uso:
    uv run run.py                       # 8-puzzle, embaralhado com 20 movimentos
    uv run run.py --scramble 30 --seed 7
    uv run run.py --n 4 --no-viz        # 15-puzzle sem animação

Ao final, salva o gráfico de convergência em convergencia.png e (salvo
--no-viz) anima a solução em uma janela Pygame.
"""

from __future__ import annotations

import argparse
import random

import matplotlib
import pygame

matplotlib.use("Agg")  # backend sem janela; o gráfico é salvo em arquivo
import matplotlib.pyplot as plt

from genetic_algorithm import GAResult, run_ga, solution_moves
from puzzle import apply_move, manhattan, misplaced, scramble

TILE_SIZE = 110
MARGIN = 8
MOVE_INTERVAL_MS = 500  # ~2 movimentos por segundo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Algoritmo genético para o quebra-cabeça das N-peças."
    )
    parser.add_argument(
        "--n", type=int, default=3, help="lado do tabuleiro (3 = 8-puzzle)"
    )
    parser.add_argument(
        "--scramble", type=int, default=20, help="movimentos de embaralhamento"
    )
    parser.add_argument(
        "--population", type=int, default=200, help="tamanho da população"
    )
    parser.add_argument(
        "--generations", type=int, default=500, help="máximo de gerações"
    )
    parser.add_argument(
        "--chromosome",
        type=int,
        default=None,
        help="tamanho do cromossomo (padrão: 3x o embaralhamento)",
    )
    parser.add_argument(
        "--mutation", type=float, default=0.08, help="taxa de mutação por gene"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="seed para reprodutibilidade"
    )
    parser.add_argument(
        "--no-viz", action="store_true", help="desabilita a animação Pygame"
    )
    parser.add_argument(
        "--plot", default="convergencia.png", help="arquivo do gráfico de convergência"
    )
    return parser.parse_args()


def save_convergence_plot(result: GAResult, path: str) -> None:
    generations = range(1, len(result.best_history) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(generations, result.best_history, label="Melhor fitness", color="#1f77b4")
    ax.plot(
        generations,
        result.mean_history,
        label="Fitness médio",
        color="#ff7f0e",
        alpha=0.7,
    )
    ax.set_xlabel("Geração")
    ax.set_ylabel("Fitness (menor = melhor)")
    ax.set_title("Convergência do algoritmo genético")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def animate_solution(
    start: tuple[int, ...], moves: list[str], n: int, result: GAResult
) -> None:
    pygame.init()
    board_px = n * TILE_SIZE + (n + 1) * MARGIN
    screen = pygame.display.set_mode((board_px, board_px))
    pygame.display.set_caption(
        f"N-Puzzle GA — resolvido em {result.generations_run} gerações, "
        f"{len(moves)} movimentos"
        if result.solved
        else f"N-Puzzle GA — melhor fitness {result.best_evaluation.fitness}"
    )
    font = pygame.font.SysFont(None, TILE_SIZE // 2)
    clock = pygame.time.Clock()

    state = start
    move_idx = 0
    last_move_at = pygame.time.get_ticks() + 1000  # pausa inicial de 1s

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        now = pygame.time.get_ticks()
        if move_idx < len(moves) and now - last_move_at >= MOVE_INTERVAL_MS:
            new_state = apply_move(state, moves[move_idx], n)
            if new_state is not None:
                state = new_state
            move_idx += 1
            last_move_at = now

        solved = manhattan(state, n) == 0
        screen.fill((30, 30, 40))
        for idx, tile in enumerate(state):
            if tile == 0:
                continue
            row, col = divmod(idx, n)
            x = MARGIN + col * (TILE_SIZE + MARGIN)
            y = MARGIN + row * (TILE_SIZE + MARGIN)
            color = (60, 160, 90) if solved else (70, 110, 180)
            pygame.draw.rect(
                screen, color, (x, y, TILE_SIZE, TILE_SIZE), border_radius=10
            )
            label = font.render(str(tile), True, (255, 255, 255))
            screen.blit(
                label, label.get_rect(center=(x + TILE_SIZE // 2, y + TILE_SIZE // 2))
            )
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def main() -> None:
    args = parse_args()
    n = args.n
    chromosome_length = args.chromosome or max(20, 3 * args.scramble)

    rng = random.Random(args.seed)
    start = scramble(n, args.scramble, rng)

    print(
        f"Tabuleiro {n}x{n} embaralhado com {args.scramble} movimentos "
        f"(Manhattan inicial = {manhattan(start, n)}, "
        f"peças fora do lugar = {misplaced(start, n)})"
    )
    print(
        f"População = {args.population}, gerações máx. = {args.generations}, "
        f"cromossomo = {chromosome_length}, mutação = {args.mutation}"
    )

    def report(gen: int, best_eval, mean_fitness: float) -> None:
        if gen == 1 or gen % 10 == 0 or best_eval.solved:
            status = " [RESOLVIDO]" if best_eval.solved else ""
            print(
                f"Geração {gen:4d}: melhor fitness = {best_eval.fitness:5d}, "
                f"média = {mean_fitness:8.1f}{status}"
            )

    result = run_ga(
        start,
        n,
        population_size=args.population,
        generations=args.generations,
        chromosome_length=chromosome_length,
        mutation_rate=args.mutation,
        seed=args.seed,
        on_generation=report,
    )

    moves = solution_moves(result.best_chromosome, start, n)
    if result.solved:
        print(
            f"\nResolvido em {result.generations_run} gerações com "
            f"{len(moves)} movimentos: {''.join(moves)}"
        )
    else:
        print(
            f"\nNão resolvido em {result.generations_run} gerações. "
            f"Melhor fitness = {result.best_evaluation.fitness} "
            f"(Manhattan restante ~ {result.best_evaluation.fitness // 100})"
        )

    save_convergence_plot(result, args.plot)
    print(f"Gráfico de convergência salvo em {args.plot}")

    if not args.no_viz:
        animate_solution(start, moves, n, result)


if __name__ == "__main__":
    main()
