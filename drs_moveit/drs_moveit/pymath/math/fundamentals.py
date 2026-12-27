"""Pascal triangle."""


class PascalTriangle:
    """Pascal triangle generator."""

    @staticmethod
    def get(rows: int) -> list[list[int]]:
        """Get the requested number of Pascal triangle rows.

        Returns:
            List of Pascal triangle rows.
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
        logger.debug(f'Generated {rows} rows of the Pascal triangle')
        return triangle
