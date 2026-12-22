"""V017: identical Pareto support, different probability mass."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import (
    coverage,
    distribution_entropy,
    generational_distance,
    hypervolume_2d,
    inverted_generational_distance,
    joint_success_rate,
    maximum_mean_discrepancy,
    sinkhorn_cost,
    wasserstein,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "multiobjective_metrics"
SUPPORT = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
NAMES = ("A", "B", "C")
REFERENCE = np.array([1.2, 1.2])
THRESHOLD = np.array([0.6, 0.6])
DISTRIBUTIONS = {
    "Q1": np.array([0.10, 0.80, 0.10]),
    "Q2": np.array([0.20, 0.60, 0.20]),
    "Q3": np.full(3, 1 / 3),
    "Q4": np.array([0.40, 0.20, 0.40]),
    "Q5": np.array([0.45, 0.10, 0.45]),
}


def evaluate():
    rows = []
    labels = list(DISTRIBUTIONS)
    w2 = np.zeros((len(labels), len(labels)))
    for i, left in enumerate(labels):
        for j, right in enumerate(labels):
            w2[i, j] = wasserstein(SUPPORT, DISTRIBUTIONS[left], SUPPORT, DISTRIBUTIONS[right], order=2)
        mass = DISTRIBUTIONS[left]
        rows.append(
            dict(
                name=left,
                mass=[round(float(v), 6) for v in mass],
                hypervolume=hypervolume_2d(SUPPORT, REFERENCE),
                gd=generational_distance(SUPPORT, SUPPORT),
                igd=inverted_generational_distance(SUPPORT, SUPPORT),
                joint_success=joint_success_rate(SUPPORT, THRESHOLD, mass),
                entropy=distribution_entropy(mass),
                coverage=coverage(SUPPORT, SUPPORT),
                w1_to_q1=wasserstein(SUPPORT, mass, SUPPORT, DISTRIBUTIONS["Q1"], order=1),
                w2_to_uniform=w2[i, labels.index("Q3")],
                w2_to_q1=w2[i, labels.index("Q1")],
                mmd_to_q1=maximum_mean_discrepancy(SUPPORT, mass, SUPPORT, DISTRIBUTIONS["Q1"]),
            )
        )
    near = np.array([[0.5, 0.5], [0.61, 0.5]])
    reverse = dict(
        description="All mass on B versus all mass on a nearby infeasible point.",
        w2=wasserstein(near[:1], [1.0], near[1:], [1.0]),
        joint_left=joint_success_rate(near[:1], THRESHOLD, [1.0]),
        joint_right=joint_success_rate(near[1:], THRESHOLD, [1.0]),
    )
    sinkhorn = dict(
        exact_squared_cost=0.35,
        entropic_squared_cost_eps_0_05=sinkhorn_cost(
            SUPPORT, DISTRIBUTIONS["Q1"], SUPPORT, DISTRIBUTIONS["Q5"], epsilon=0.05
        ),
        entropic_squared_cost_eps_0_5=sinkhorn_cost(
            SUPPORT, DISTRIBUTIONS["Q1"], SUPPORT, DISTRIBUTIONS["Q5"], epsilon=0.5
        ),
        w2_q1_q5=w2[0, -1],
    )
    ranking = dict(
        by_joint_success=sorted(labels, key=lambda name: -DISTRIBUTIONS[name][1]),
        by_w2_to_uniform=sorted(labels, key=lambda name: rows[labels.index(name)]["w2_to_uniform"]),
        by_w2_to_q1=sorted(labels, key=lambda name: rows[labels.index(name)]["w2_to_q1"]),
        by_hypervolume=labels,
    )
    return dict(rows=rows, w2=w2.tolist(), labels=labels, reverse=reverse, sinkhorn=sinkhorn, ranking=ranking)


def plot(report):
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    labels = report["labels"]
    rows = report["rows"]

    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    axis.add_patch(plt.Rectangle((0, 1), 1.2, 0.2, color="#c7d2fe", alpha=0.8, label="A"))
    axis.add_patch(plt.Rectangle((0.5, 0.5), 0.7, 0.7, color="#818cf8", alpha=0.35, label="B"))
    axis.add_patch(plt.Rectangle((1, 0), 0.2, 1.2, color="#4338ca", alpha=0.28, label="C"))
    axis.scatter(SUPPORT[:, 0], SUPPORT[:, 1], color="#1e1b4b", zorder=3)
    for name, point in zip(NAMES, SUPPORT):
        axis.text(point[0] + 0.03, point[1] + 0.03, name)
    axis.scatter([1.2], [1.2], marker="x", color="#b91c1c")
    axis.set_xlabel("objective 1")
    axis.set_ylabel("objective 2")
    axis.set_xlim(-0.05, 1.35)
    axis.set_ylim(-0.05, 1.35)
    axis.set_aspect("equal")
    figure.tight_layout()
    figure.savefig(folder / "objective_space.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.2, 3.8))
    index = np.arange(3)
    width = 0.15
    for offset, name in enumerate(labels):
        axis.bar(index + (offset - 2) * width, DISTRIBUTIONS[name], width=width, label=name)
    axis.set_xticks(index, NAMES)
    axis.set_ylabel("probability")
    axis.legend(ncol=5, fontsize=8)
    figure.tight_layout()
    figure.savefig(folder / "probability_mass.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.4, 3.8))
    success = [row["joint_success"] for row in rows]
    axis.plot(success, [row["hypervolume"] for row in rows], marker="o", color="#4338ca")
    for name, value in zip(labels, success):
        axis.text(value + 0.01, 0.692, name, fontsize=8)
    axis.set_xlabel("joint success rate")
    axis.set_ylabel("hypervolume")
    axis.set_ylim(0.66, 0.72)
    figure.tight_layout()
    figure.savefig(folder / "hv_vs_joint_success.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(4.6, 4.0))
    image = axis.imshow(report["w2"], cmap="Purples")
    axis.set_xticks(range(5), labels)
    axis.set_yticks(range(5), labels)
    for i in range(5):
        for j in range(5):
            axis.text(j, i, f"{report['w2'][i][j]:.2f}", ha="center", va="center", fontsize=8)
    figure.colorbar(image, fraction=0.046)
    figure.tight_layout()
    figure.savefig(folder / "wasserstein_matrix.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.0, 3.6))
    positions = np.arange(len(labels))
    axis.plot(positions, [row["w2_to_uniform"] for row in rows], marker="o", label="W2 to uniform")
    axis.plot(positions, [row["w2_to_q1"] for row in rows], marker="s", label="W2 to Q1")
    axis.plot(positions, [1 - row["joint_success"] for row in rows], marker="^", label="1 - joint success")
    axis.set_xticks(positions, labels)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(folder / "reference_ranking.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.0, 3.6))
    axis.plot(positions, [row["hypervolume"] for row in rows], marker="o", label="HV")
    axis.plot(positions, [row["gd"] for row in rows], marker="s", label="GD")
    axis.plot(positions, [row["joint_success"] for row in rows], marker="^", label="joint success")
    axis.plot(positions, [row["w2_to_q1"] for row in rows], marker="d", label="W2 to Q1")
    axis.set_xticks(positions, labels)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(folder / "set_vs_distribution.png", dpi=160)
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = evaluate()
    plot(report)
    checks = dict(
        hv_constant=all(abs(row["hypervolume"] - 0.69) < 1e-12 for row in report["rows"]),
        gd_igd_zero=all(row["gd"] == 0 and row["igd"] == 0 for row in report["rows"]),
        joint_success=[round(row["joint_success"], 6) for row in report["rows"]],
        w1_q1_q5=report["rows"][-1]["w1_to_q1"],
        w1_q1_q5_target=0.7 * math.sqrt(0.5),
        w2_q1_q5=report["w2"][0][-1],
        w2_q1_q5_target=math.sqrt(0.35),
        sinkhorn_small_eps_close=abs(report["sinkhorn"]["entropic_squared_cost_eps_0_05"] - 0.35) < 1e-6,
        sinkhorn_large_eps_differs=abs(report["sinkhorn"]["entropic_squared_cost_eps_0_5"] - 0.35) > 1e-3,
        ranking_depends_on_reference=report["ranking"]["by_w2_to_uniform"] != report["ranking"]["by_w2_to_q1"],
    )
    payload = dict(distributions=report["rows"], sinkhorn=report["sinkhorn"], reverse=report["reverse"], ranking=report["ranking"], checks=checks)
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
