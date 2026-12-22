"""Set metrics and distribution metrics for multiobjective samples.

Minimization is the default. Hypervolume is exact in two objectives.
Duplicate objective vectors keep their probability mass unless a caller
explicitly asks for the unique support.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog


def as_points(points) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.ndim != 2:
        raise ValueError("points must have shape (n, m)")
    if len(array) == 0:
        raise ValueError("empty point set")
    if not np.isfinite(array).all():
        raise ValueError("points contain non-finite values")
    return array


def as_weights(weights, n: int) -> np.ndarray:
    if weights is None:
        values = np.full(n, 1.0 / n)
    else:
        values = np.asarray(weights, dtype=float)
        if values.shape != (n,):
            raise ValueError("weights must match the number of points")
        if np.any(values < 0) or not np.isfinite(values).all():
            raise ValueError("weights must be finite and non-negative")
        total = values.sum()
        if total <= 0:
            raise ValueError("weights must have positive mass")
        values = values / total
    return values


def _orient(points: np.ndarray, minimize: bool) -> np.ndarray:
    return points if minimize else -points


def dominates(a, b, minimize: bool = True) -> bool:
    left, right = _orient(np.asarray(a, float), minimize), _orient(np.asarray(b, float), minimize)
    return bool(np.all(left <= right) and np.any(left < right))


def nondominated_mask(points, minimize: bool = True) -> np.ndarray:
    values = _orient(as_points(points), minimize)
    n = len(values)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if np.all(values[j] <= values[i]) and np.any(values[j] < values[i]):
                keep[i] = False
                break
    return keep


def nondominated_sort(points, minimize: bool = True) -> np.ndarray:
    """NSGA-II ranks. Rank 0 is the first front."""
    values = _orient(as_points(points), minimize)
    n = len(values)
    domination_count = np.zeros(n, dtype=int)
    dominated = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            i_dom = np.all(values[i] <= values[j]) and np.any(values[i] < values[j])
            j_dom = np.all(values[j] <= values[i]) and np.any(values[j] < values[i])
            if i_dom:
                dominated[i].append(j)
                domination_count[j] += 1
            elif j_dom:
                dominated[j].append(i)
                domination_count[i] += 1
    ranks = np.full(n, -1, dtype=int)
    front = list(np.flatnonzero(domination_count == 0))
    rank = 0
    while front:
        next_front = []
        for i in front:
            ranks[i] = rank
            for j in dominated[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        front = next_front
        rank += 1
    if np.any(ranks < 0):
        raise RuntimeError("nondominated sort did not rank every point")
    return ranks


def unique_rows(points, weights=None, decimals: int = 12):
    values = as_points(points)
    mass = as_weights(weights, len(values))
    keys = np.round(values, decimals)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    grouped = np.zeros((inverse.max() + 1, values.shape[1]))
    grouped_mass = np.zeros(len(grouped))
    for index, row in enumerate(inverse):
        grouped[row] = values[index]
        grouped_mass[row] += mass[index]
    return grouped, grouped_mass


def hypervolume_2d(points, reference, minimize: bool = True) -> float:
    """Exact 2-objective hypervolume of the nondominated support."""
    values = _orient(as_points(points), minimize)
    ref = _orient(np.asarray(reference, dtype=float), minimize)
    if values.shape[1] != 2 or ref.shape != (2,):
        raise ValueError("hypervolume_2d requires two objectives")
    front = values[nondominated_mask(values, minimize=True)]
    front = front[np.all(front < ref, axis=1)]
    if len(front) == 0:
        return 0.0
    order = np.argsort(front[:, 0], kind="mergesort")
    front = front[order]
    area = 0.0
    best_second = ref[1]
    for point in front:
        height = best_second - point[1]
        if height > 0:
            area += (ref[0] - point[0]) * height
            best_second = point[1]
    return float(area)


def _pairwise(points) -> np.ndarray:
    values = as_points(points)
    delta = values[:, None, :] - values[None, :, :]
    return np.linalg.norm(delta, axis=2)


def generational_distance(points, reference, weights=None, weighted: bool = False) -> float:
    samples = as_points(points)
    target = as_points(reference)
    distance = np.linalg.norm(samples[:, None, :] - target[None, :, :], axis=2).min(axis=1)
    if not weighted:
        mask = nondominated_mask(samples)
        chosen = distance[mask]
        return float(chosen.mean()) if len(chosen) else math.nan
    return float(np.dot(as_weights(weights, len(samples)), distance))


def inverted_generational_distance(points, reference) -> float:
    samples = as_points(points)
    target = as_points(reference)
    distance = np.linalg.norm(target[:, None, :] - samples[None, :, :], axis=2).min(axis=1)
    return float(distance.mean())


def joint_success_rate(points, thresholds, weights=None, minimize: bool = True) -> float:
    values = _orient(as_points(points), minimize)
    limits = _orient(np.asarray(thresholds, dtype=float), minimize)
    if limits.shape != (values.shape[1],):
        raise ValueError("thresholds must have one value per objective")
    passed = np.all(values <= limits, axis=1).astype(float)
    return float(np.dot(as_weights(weights, len(values)), passed))


def distribution_entropy(weights) -> float:
    mass = as_weights(weights, len(np.asarray(weights)))
    positive = mass[mass > 0]
    return float(-(positive * np.log(positive)).sum())


def coverage(points, reference, epsilon: float = 0.0) -> float:
    samples = as_points(points)
    target = as_points(reference)
    distance = np.linalg.norm(target[:, None, :] - samples[None, :, :], axis=2).min(axis=1)
    return float(np.mean(distance <= epsilon))


def ground_cost(support_a, support_b, order: int = 2) -> np.ndarray:
    left, right = as_points(support_a), as_points(support_b)
    distance = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
    if order == 1:
        return distance
    if order == 2:
        return distance ** 2
    raise ValueError("order must be 1 or 2")


def _transport_plan(mass_a, mass_b, cost) -> np.ndarray:
    a = as_weights(mass_a, len(np.asarray(mass_a)))
    b = as_weights(mass_b, len(np.asarray(mass_b)))
    n, m = len(a), len(b)
    bounds = [(0, None)] * (n * m)
    row_constraints = np.zeros((n, n * m))
    col_constraints = np.zeros((m, n * m))
    for i in range(n):
        row_constraints[i, i * m:(i + 1) * m] = 1
    for j in range(m):
        col_constraints[j, j::m] = 1
    result = linprog(
        cost.reshape(-1),
        A_eq=np.vstack((row_constraints, col_constraints)),
        b_eq=np.concatenate((a, b)),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"transport failed: {result.message}")
    return result.x.reshape(n, m)


def wasserstein(support_a, mass_a, support_b, mass_b, order: int = 2) -> float:
    cost = ground_cost(support_a, support_b, order)
    plan = _transport_plan(mass_a, mass_b, cost)
    total = float(np.sum(plan * cost))
    if order == 1:
        return total
    return math.sqrt(max(total, 0.0))


def sinkhorn_cost(support_a, mass_a, support_b, mass_b, epsilon: float = 0.05, iterations: int = 200) -> float:
    """Entropic transport cost on squared Euclidean ground cost, before the square root."""
    cost = ground_cost(support_a, support_b, 2)
    a = as_weights(mass_a, cost.shape[0])
    b = as_weights(mass_b, cost.shape[1])
    kernel = np.exp(-cost / epsilon)
    scale = np.ones(len(b))
    for _ in range(iterations):
        row = a / np.maximum(kernel @ scale, 1e-300)
        scale = b / np.maximum(kernel.T @ row, 1e-300)
    plan = row[:, None] * kernel * scale[None, :]
    return float(np.sum(plan * cost))


def maximum_mean_discrepancy(support_a, mass_a, support_b, mass_b, sigma: float = 1.0) -> float:
    def kernel(left, right):
        delta = as_points(left)[:, None, :] - as_points(right)[None, :, :]
        return np.exp(-(delta ** 2).sum(axis=2) / (2 * sigma ** 2))

    a = as_weights(mass_a, len(as_points(support_a)))
    b = as_weights(mass_b, len(as_points(support_b)))
    kaa, kbb, kab = kernel(support_a, support_a), kernel(support_b, support_b), kernel(support_a, support_b)
    value = float(a @ kaa @ a + b @ kbb @ b - 2 * a @ kab @ b)
    return max(value, 0.0)
