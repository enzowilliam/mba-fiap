"""Algoritmo genético para o quebra-cabeça das N-peças.

Fluxo evolutivo clássico: população -> fitness -> seleção (elitismo +
torneio) -> crossover de um ponto -> mutação. O cromossomo é uma sequência de movimentos do
espaço vazio ('U', 'D', 'L', 'R') aplicada ao tabuleiro embaralhado.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from puzzle import MOVES, apply_move, manhattan

# Peso do Manhattan no fitness. Deve superar a penalidade máxima de passos
# para que resolver o tabuleiro sempre domine sobre encurtar a sequência.
MANHATTAN_WEIGHT = 100

# Penalidade por passo usado: pressiona por soluções mais curtas.
STEP_COST = 1


@dataclass
class Evaluation:
    fitness: int
    steps_used: int
    solved: bool


@dataclass
class GAResult:
    best_chromosome: list[str]
    best_evaluation: Evaluation
    generations_run: int
    solved: bool
    best_history: list[int] = field(default_factory=list)
    mean_history: list[float] = field(default_factory=list)


def evaluate(chromosome: list[str], start: tuple[int, ...], n: int) -> Evaluation:
    """Aplica a sequência de movimentos e mede a qualidade do resultado.

    Movimentos inválidos (que empurrariam o vazio para fora do tabuleiro)
    são ignorados como no-ops. Se o objetivo é atingido no meio da
    sequência, a avaliação para ali — o restante do cromossomo é ignorado.
    Fitness menor é melhor; 0 só ocorre com o tabuleiro resolvido.
    """
    state = start
    steps = 0
    if manhattan(state, n) == 0:
        return Evaluation(0, 0, True)
    for move in chromosome:
        new_state = apply_move(state, move, n)
        steps += 1
        if new_state is None:
            continue
        state = new_state
        if manhattan(state, n) == 0:
            return Evaluation(steps * STEP_COST, steps, True)
    return Evaluation(
        manhattan(state, n) * MANHATTAN_WEIGHT + len(chromosome) * STEP_COST,
        len(chromosome),
        False,
    )


def random_chromosome(length: int, rng: random.Random) -> list[str]:
    return [rng.choice(MOVES) for _ in range(length)]


def tournament_select(
    population: list[list[str]],
    evaluations: list[Evaluation],
    rng: random.Random,
    size: int = 3,
) -> list[str]:
    """Seleção por torneio: sorteia `size` indivíduos e retorna o melhor."""
    best_idx = min(
        rng.sample(range(len(population)), size),
        key=lambda i: evaluations[i].fitness,
    )
    return population[best_idx]


def one_point_crossover(
    parent_a: list[str], parent_b: list[str], rng: random.Random
) -> tuple[list[str], list[str]]:
    """Crossover de um ponto: os filhos trocam prefixo e sufixo dos pais."""
    point = rng.randint(1, len(parent_a) - 1)
    return (
        parent_a[:point] + parent_b[point:],
        parent_b[:point] + parent_a[point:],
    )


def mutate(chromosome: list[str], rate: float, rng: random.Random) -> list[str]:
    """Cada gene tem probabilidade `rate` de virar um movimento aleatório."""
    return [rng.choice(MOVES) if rng.random() < rate else gene for gene in chromosome]


def run_ga(
    start: tuple[int, ...],
    n: int,
    population_size: int = 200,
    generations: int = 500,
    chromosome_length: int = 60,
    mutation_rate: float = 0.08,
    crossover_rate: float = 0.9,
    elite_size: int = 10,
    tournament_size: int = 3,
    seed: int | None = None,
    on_generation=None,
) -> GAResult:
    """Executa o loop evolutivo. Para antecipadamente ao resolver o tabuleiro.

    `on_generation(gen, best_eval, mean_fitness)` é chamado a cada geração,
    se fornecido (usado pelo run.py para imprimir progresso).
    """
    rng = random.Random(seed)
    population = [
        random_chromosome(chromosome_length, rng) for _ in range(population_size)
    ]

    best_history: list[int] = []
    mean_history: list[float] = []
    best_chromosome = population[0]
    best_eval = evaluate(best_chromosome, start, n)

    for gen in range(1, generations + 1):
        evaluations = [evaluate(ind, start, n) for ind in population]

        order = sorted(range(population_size), key=lambda i: evaluations[i].fitness)
        gen_best_idx = order[0]
        if evaluations[gen_best_idx].fitness < best_eval.fitness:
            best_eval = evaluations[gen_best_idx]
            best_chromosome = population[gen_best_idx]

        mean_fitness = sum(e.fitness for e in evaluations) / population_size
        best_history.append(best_eval.fitness)
        mean_history.append(mean_fitness)
        if on_generation is not None:
            on_generation(gen, best_eval, mean_fitness)

        if best_eval.solved:
            return GAResult(
                best_chromosome, best_eval, gen, True, best_history, mean_history
            )

        # Elitismo: os melhores passam intactos para a próxima geração.
        next_population = [population[i] for i in order[:elite_size]]

        while len(next_population) < population_size:
            parent_a = tournament_select(population, evaluations, rng, tournament_size)
            parent_b = tournament_select(population, evaluations, rng, tournament_size)
            if rng.random() < crossover_rate:
                child_a, child_b = one_point_crossover(parent_a, parent_b, rng)
            else:
                child_a, child_b = parent_a[:], parent_b[:]
            next_population.append(mutate(child_a, mutation_rate, rng))
            if len(next_population) < population_size:
                next_population.append(mutate(child_b, mutation_rate, rng))

        population = next_population

    return GAResult(
        best_chromosome,
        best_eval,
        generations,
        best_eval.solved,
        best_history,
        mean_history,
    )


def solution_moves(chromosome: list[str], start: tuple[int, ...], n: int) -> list[str]:
    """Extrai apenas os movimentos válidos até o ponto em que resolve.

    Útil para a animação: descarta no-ops e o excedente do cromossomo.
    """
    state = start
    moves: list[str] = []
    if manhattan(state, n) == 0:
        return moves
    for move in chromosome:
        new_state = apply_move(state, move, n)
        if new_state is None:
            continue
        state = new_state
        moves.append(move)
        if manhattan(state, n) == 0:
            break
    return moves
