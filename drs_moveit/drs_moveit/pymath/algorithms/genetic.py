"""Genetic algorithm."""

import random
import secrets
from collections.abc import Callable
from math import log2

import sympy.combinatorics.graycode as graycode

from ..exceptions import WrongArgumentValueError
from ..utils import LoggerHandler


class Genetic(LoggerHandler):
    """Genetic optimizer."""

    def __init__(
        self,
        func: Callable[[list[list[float]]], float],
        crosses_amount: int,
        mutations_amount: int,
        precision: int,
        bounds: list[tuple[float, float]],
    ) -> None:
        """Initialize the optimizer.

        Args:
            bounds: allowed bounds.
            mutations_amount: number of mutations per generation.
            func: objective function.
            crosses_amount: number of crossovers per iteration.
            precision: number of decimal places.
        """
        super().__init__()
        self.func = func
        self.crosses_amount = crosses_amount
        self.mutations_amount = mutations_amount
        self.precision = precision
        self.bounds = bounds
        self.MAX_GRAY_LENGTH = (
            int(
                log2(
                    (max([bound[1] for bound in self.bounds]) - min([bound[0] for bound in self.bounds]))
                    * (10**self.precision),
                ),
            )
            + 1
        )

    def get_gray(self, number: float, minimum: float) -> str:
        """Encode a number in Gray code.

        Args:
            number: number, to encode in Gray code.
            minimum: minimum possible value.

        Returns:
            Gray code string.
        """
        return graycode.bin_to_gray(
            bin(int((max(number - minimum, 0)) * (10**self.precision)))[2:].zfill(self.MAX_GRAY_LENGTH)[
                : self.MAX_GRAY_LENGTH
            ],
        )

    def get_decimal(self, gray: str, minimum: float, maximum: float) -> float:
        """Decode a Gray code string to a decimal number.

        Args:
            gray: Gray code, to convert to a decimal number.
            minimum: minimum possible value.
            maximum: maximum possible value.

        Returns:
            Decimal number, corresponding to the Gray code.
        """
        return max(
            min(
                int(graycode.gray_to_bin(gray), 2) / (10**self.precision) + minimum,
                maximum,
            ),
            minimum,
        )

    def start(
        self,
        initial_population: list[list[list[float]]],
        iterations: int,
    ) -> list[list[float]]:
        """Run the genetic algorithm.

        Args:
            initial_population: initial coordinates.
            iterations: count

        Returns:
            Best coordinates found by the optimizer.

        Raises:
            WrongArgumentValueError: Population size must be at least 2 times the number of crossovers.
        """
        population = [(candidate, self.func(candidate)) for candidate in initial_population.copy()]
        len_population = len(population)
        if len_population < self.crosses_amount * 2:
            raise WrongArgumentValueError('Population size must be at least 2 times the number of crossovers')
        population = sorted(population, key=lambda candidate: candidate[1])
        for _ in range(iterations):
            self.logger.info(f'Best point F(q)={{0: 0.{self.precision}f}}'.format(population[0][1]))
            parents = random.sample(population, self.crosses_amount * 2)
            for cross_iteration in range(self.crosses_amount):
                population.extend(
                    [
                        (child, self.func(child))
                        for child in self.crossover(
                            parents[2 * cross_iteration][0],
                            parents[2 * cross_iteration + 1][0],
                            secrets.choice((True, False)),
                        )
                    ],
                )
            population = sorted(population, key=lambda candidate: candidate[1])[:len_population]
        ideal_candidate = population[0]
        self.logger.info(
            'Result: \n['
            + ']\n['.join(
                [', '.join([f'{coord: 0.{self.precision}f}' for coord in coords]) for coords in ideal_candidate[0]],
            )
            + ']',
        )
        return ideal_candidate[0]

    def element_crossover(
        self,
        parent1: list[float],
        parent2: list[float],
        minimum: float,
        maximum: float,
        mutate: bool = False,
    ) -> tuple[list[float], list[float]]:
        """Cross two individuals.

        Args:
            parent1: first individual.
            parent2: second individual.
            minimum: minimum possible value.
            maximum: maximum possible value.
            mutate: whether to mutate.

        Returns:
            Pair of individuals.
        """
        child1: list[float] = []
        child2: list[float] = []
        for parent1_item, parent2_item in zip(parent1, parent2, strict=False):
            child1_gray: list[str] = []
            child2_gray: list[str] = []
            for child_gray in (child1_gray, child2_gray):
                for parent1_symbol, parent2_symbol in zip(
                    self.get_gray(parent1_item, minimum),
                    self.get_gray(parent2_item, minimum),
                    strict=False,
                ):
                    if secrets.choice((True, False)):
                        child_gray.append(parent1_symbol)
                    else:
                        child_gray.append(parent2_symbol)
                if mutate:
                    indices = random.sample(range(len(child_gray)), self.mutations_amount)
                    for index in indices:
                        child_gray[index] = '1' if child_gray[index] == '0' else '0'
            child1.append(self.get_decimal(''.join(child1_gray), minimum, maximum))
            child2.append(self.get_decimal(''.join(child2_gray), minimum, maximum))
        self.logger.debug(
            'Crossover complete:\n'
            + '\n'.join(
                [
                    f'{f"{{0: 0.{self.precision}f}}".format(parent1_item)} + '
                    f'{f"{{0: 0.{self.precision}f}}".format(parent2_item)} -> '
                    f'{f"{{0: 0.{self.precision}f}}".format(child1_item)} + '
                    f'{f"{{0: 0.{self.precision}f}}".format(child2_item)}\n'
                    for parent1_item, parent2_item, child1_item, child2_item in zip(
                        parent1, parent2, child1, child2, strict=False
                    )
                ],
            ),
        )
        return child1, child2

    def crossover(
        self,
        parent1: list[list[float]],
        parent2: list[list[float]],
        mutate: bool = False,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Cross control inputs.

        Args:
            parent1: first parent.
            parent2: second parent.
            mutate: whether to mutate offspring.

        Returns:
            Pair of offspring control inputs.
        """
        parent3 = []
        parent4 = []
        for parent1_item, parent2_item, (minimum, maximum) in zip(parent1, parent2, self.bounds, strict=False):
            parent3_item, parent4_item = self.element_crossover(
                parent1_item,
                parent2_item,
                minimum,
                maximum,
                mutate,
            )
            parent3.append(parent3_item)
            parent4.append(parent4_item)
        return parent3, parent4
