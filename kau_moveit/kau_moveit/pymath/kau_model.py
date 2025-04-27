"""Моделирование манипулятора в MSC Adams."""

import Adams  # type: ignore[import-not-found]

if __name__ == '__main__':
    m = Adams.getCurrentModel()
    m.name
    m.Parts
