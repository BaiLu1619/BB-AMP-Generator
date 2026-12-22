"""V019: ZDT1-3 set metrics versus distribution metrics.

Protocol fixed before the run:
- 30 decision variables, 200 objective vectors per method and seed
- seeds 17, 18, 19
- HV reference (1.1, 11.0)
- joint success: both objectives <= 0.5
- reference distribution: 200 points on the true front
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from metrics import (
    distribution_entropy,
    generational_distance,
    hypervolume_2d,
    inverted_generational_distance,
    joint_success_rate,
    nondominated_mask,
    unique_rows,
    wasserstein,
)
from zdt import PROBLEMS, true_front

OUT = Path(__file__).resolve().parent / "results" / "zdt_benchmark"
SEEDS = (17, 18, 19)
N_VAR = 30
N_SAMPLES = 200
HV_REF = np.array([1.1, 11.0])
THRESHOLD = np.array([0.5, 0.5])


def random_objectives(problem, rng):
    x = rng.random((N_SAMPLES, N_VAR))
    return problem(x)


def weighted_sum_objectives(problem, rng):
    pieces = []
    per = N_SAMPLES // 10
    for weight in np.linspace(0.0, 1.0, 10):
        best = None
        best_score = np.inf
        for _ in range(40):
            x = rng.random((1, N_VAR))
            value = problem(x)[0]
            score = weight * value[0] + (1.0 - weight) * value[1]
            if score < best_score:
                best_score = score
                best = value
        pieces.append(np.repeat(best[None, :], per, axis=0))
    return np.vstack(pieces)


def front_mass_objectives(name, rng, concentrated: bool):
    front = true_front(name, 400)
    if concentrated:
        center = front[len(front) // 2]
        chosen = np.repeat(center[None, :], N_SAMPLES, axis=0)
        noise = rng.normal(0.0, 0.005, size=chosen.shape)
        return np.clip(chosen + noise, 0.0, None)
    index = rng.integers(0, len(front), size=N_SAMPLES)
    noise = rng.normal(0.0, 0.005, size=(N_SAMPLES, 2))
    return np.clip(front[index] + noise, 0.0, None)


def evaluate(points, reference):
    support, mass = unique_rows(points)
    front = points[nondominated_mask(points)]
    ref_mass = np.full(len(reference), 1.0 / len(reference))
    sample_mass = np.full(len(points), 1.0 / len(points))
    return dict(
        hypervolume=hypervolume_2d(points, HV_REF),
        gd=generational_distance(points, reference),
        igd=inverted_generational_distance(points, reference),
        joint_success=joint_success_rate(points, THRESHOLD),
        w2_to_front=wasserstein(points, sample_mass, reference, ref_mass, order=2),
        entropy_support=distribution_entropy(mass),
        n_support=int(len(support)),
        n_front=int(len(front)),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    methods = ("random", "weighted_sum", "front_uniform", "front_center")
    for name, problem in PROBLEMS.items():
        reference = true_front(name, 200)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            samples = {
                "random": random_objectives(problem, rng),
                "weighted_sum": weighted_sum_objectives(problem, rng),
                "front_uniform": front_mass_objectives(name, rng, concentrated=False),
                "front_center": front_mass_objectives(name, rng, concentrated=True),
            }
            for method in methods:
                metrics = evaluate(samples[method], reference)
                rows.append(dict(problem=name, seed=seed, method=method, **metrics))
    summary = []
    for name in PROBLEMS:
        for method in methods:
            chosen = [row for row in rows if row["problem"] == name and row["method"] == method]
            summary.append(
                dict(
                    problem=name,
                    method=method,
                    hypervolume=float(np.mean([row["hypervolume"] for row in chosen])),
                    gd=float(np.mean([row["gd"] for row in chosen])),
                    igd=float(np.mean([row["igd"] for row in chosen])),
                    joint_success=float(np.mean([row["joint_success"] for row in chosen])),
                    w2_to_front=float(np.mean([row["w2_to_front"] for row in chosen])),
                )
            )
    payload = dict(
        protocol=dict(
            n_var=N_VAR,
            n_samples=N_SAMPLES,
            seeds=list(SEEDS),
            hv_reference=HV_REF.tolist(),
            joint_threshold=THRESHOLD.tolist(),
        ),
        rows=rows,
        summary=summary,
    )
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
