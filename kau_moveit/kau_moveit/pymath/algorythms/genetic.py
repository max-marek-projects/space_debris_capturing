"""Генетический алгоритм."""

import random
from collections.abc import Callable
from math import log2

import sympy.combinatorics.graycode as graycode  # type: ignore[import]

from ..exceptions import WrongArgumentValueError
from ..utils import LoggerHandler


class Genetic(LoggerHandler):
    """Обработчик генетического алгоритма."""

    def __init__(
        self,
        func: Callable[[list[list[float]]], float],
        crosses_amount: int,
        mutations_amount: int,
        precision: int,
        boarders: list[tuple[float, float]],
    ) -> None:
        """Иниаицлизировать обработчик градиентного спуска.

        Args:
            func: обрабатываемая функция.
            crosses_amount: количество скрещиваний за одну итерацию.
            precision: количество цифр после запятой.
        """
        super().__init__()
        self.func = func
        self.crosses_amount = crosses_amount
        self.mutations_amount = mutations_amount
        self.precision = precision
        self.boarders = boarders
        self.MAX_GRAY_LENGTH = (
            int(
                log2(
                    (max([boarder[1] for boarder in self.boarders]) - min([boarder[0] for boarder in self.boarders]))
                    * (10**self.precision),
                ),
            )
            + 1
        )

    def get_gray(self, number: float, minimum: float) -> str:
        """Преобразовать число в код Грея.

        Args:
            number: число, которое необходимо преобразовать в код Грея.
            minimum: миниальное возможное значение.

        Returns:
            Код грея в виде строки.
        """
        return graycode.bin_to_gray(
            bin(int((max(number - minimum, 0)) * (10**self.precision)))[2:].zfill(self.MAX_GRAY_LENGTH)[
                : self.MAX_GRAY_LENGTH
            ],
        )

    def get_decimal(self, gray: str, minimum: float, maximum: float) -> float:
        """Преобразовать код Грея в десятичное число.

        Args:
            gray: код грея, который необходимо преобразовать в десятичное число.
            minimum: миниальное возможное значение.
            maximum: максимальное возможное значение.

        Returns:
            Десятичное число, соответствующее заданному коду Грея.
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
        """Запустить генетический алгоритм.

        Args:
            initial_population: начальное значение координат.
            iterations: количество
        """
        population = [(candidate, self.func(candidate)) for candidate in initial_population.copy()]
        len_population = len(population)
        if len_population < self.crosses_amount * 2:
            raise WrongArgumentValueError('Количество особей должно минимум  в 2 раза превышать количество скрещиваний')
        population = sorted(population, key=lambda candidate: candidate[1])
        for _ in range(iterations):
            self.logger.info(f'Лучшая точка F(q)={{0: 0.{self.precision}f}}'.format(population[0][1]))
            parents = random.sample(population, self.crosses_amount * 2)
            for cross_iteration in range(self.crosses_amount):
                population.extend(
                    [
                        (child, self.func(child))
                        for child in self.coitus(
                            parents[2 * cross_iteration][0],
                            parents[2 * cross_iteration + 1][0],
                            random.choice([True, False]),
                        )
                    ],
                )
            population = sorted(population, key=lambda candidate: candidate[1])[:len_population]
        ideal_candidate = population[0]
        self.logger.info(
            'Найденное значение: \n['
            + ']\n['.join(
                [', '.join([f'{coord: 0.{self.precision}f}' for coord in coords]) for coords in ideal_candidate[0]],
            )
            + ']',
        )
        return ideal_candidate[0]

    def element_coitus(
        self,
        parent1: list[float],
        parent2: list[float],
        minimum: float,
        maximum: float,
        tmnt: bool = False,
    ) -> tuple[list[float], list[float]]:
        """Скрещивание двух особей.

        Args:
            parent1: первая особь.
            parent2: вторая особь.
            minimum: миниальное возможное значение.
            maximum: максимальное возможное значение.
            tmnt: мутировать ли.

        Returns:
            Кортеж из двух особей.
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
                    if random.choice([True, False]):
                        child_gray.append(parent1_symbol)
                    else:
                        child_gray.append(parent2_symbol)
                if tmnt:
                    indices = random.sample(range(len(child_gray)), self.mutations_amount)
                    for index in indices:
                        child_gray[index] = '1' if child_gray[index] == '0' else '0'
            child1.append(self.get_decimal(''.join(child1_gray), minimum, maximum))
            child2.append(self.get_decimal(''.join(child2_gray), minimum, maximum))
        self.logger.debug(
            'Произведено скрещивание:\n'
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

    def coitus(
        self,
        parent1: list[list[float]],
        parent2: list[list[float]],
        tmnt: bool = False,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Скрестить управления.

        Args:
            u1_dt: первый элемент управления.
            u2_dt: второй элемент управления.

        Returns:
            Кортеж из 3-го и 4-го элемента управления.
        """
        parent3 = []
        parent4 = []
        for parent1_item, parent2_item, (minimum, maximum) in zip(parent1, parent2, self.boarders, strict=False):
            parent3_item, parent4_item = self.element_coitus(
                parent1_item,
                parent2_item,
                minimum,
                maximum,
                tmnt,
            )
            parent3.append(parent3_item)
            parent4.append(parent4_item)
        return parent3, parent4
