"""ZDT problems and reference fronts. Both objectives are minimized."""
from __future__ import annotations

import numpy as np


def _g(x: np.ndarray) -> np.ndarray:
    return 1.0 + 9.0 * x[:, 1:].mean(axis=1)


def zdt1(x: np.ndarray) -> np.ndarray:
    f1 = x[:, 0]
    g = _g(x)
    f2 = g * (1.0 - np.sqrt(np.clip(f1 / g, 0.0, None)))
    return np.column_stack((f1, f2))


def zdt2(x: np.ndarray) -> np.ndarray:
    f1 = x[:, 0]
    g = _g(x)
    f2 = g * (1.0 - (f1 / g) ** 2)
    return np.column_stack((f1, f2))


def zdt3(x: np.ndarray) -> np.ndarray:
    f1 = x[:, 0]
    g = _g(x)
    ratio = f1 / g
    f2 = g * (1.0 - np.sqrt(np.clip(ratio, 0.0, None)) - ratio * np.sin(10.0 * np.pi * f1))
    return np.column_stack((f1, f2))


PROBLEMS = {"ZDT1": zdt1, "ZDT2": zdt2, "ZDT3": zdt3}


def true_front(name: str, n: int = 200) -> np.ndarray:
    f1 = np.linspace(0.0, 1.0, n)
    if name == "ZDT1":
        f2 = 1.0 - np.sqrt(f1)
    elif name == "ZDT2":
        f2 = 1.0 - f1 ** 2
    elif name == "ZDT3":
        f2 = 1.0 - np.sqrt(f1) - f1 * np.sin(10.0 * np.pi * f1)
        points = np.column_stack((f1, f2))
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j and np.all(points[j] <= points[i]) and np.any(points[j] < points[i]):
                    keep[i] = False
                    break
        return points[keep]
    else:
        raise ValueError(name)
    return np.column_stack((f1, f2))
