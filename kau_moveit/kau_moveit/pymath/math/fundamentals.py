"""Треугольник Паскаля."""


class PascalTriangle:
    """Обработчик треугольника Паскаля."""

    @staticmethod
    def get(rows: int) -> list[list[int]]:
        """Получить заданное число строк треугольника Паскаля.

        Returns:
            Список из строк треугольника Паскаля.
        """
        from .logger import logger

        triangle: list[list[int]] = []
        for row in range(rows):
            triangle.append([0] * rows)
            for col in range(rows):
                if row == 0:
                    if col == 0:
                        triangle[row][col] = 1
                else:
                    triangle[row][col] = triangle[row - 1][col - 1] + triangle[row - 1][col]
        logger.debug(f'Получено {rows} строк треугольника Паскаля')
        return triangle
