"""Why GEPA samples parents from a Pareto front instead of mutating the
single best candidate.

Three candidates, four tasks. C has the best *average*, so a greedy
optimizer would always mutate C -- and the strategies that make A great
at task 1 and B great at task 2 would be lost forever. Pareto selection
keeps every candidate that is best on at least one task and samples
parents weighted by how many tasks they win.

    python pareto_demo.py
"""

SCORES = {
    "A": [0.9, 0.2, 0.5, 0.5],
    "B": [0.2, 0.9, 0.5, 0.5],
    "C": [0.6, 0.6, 0.7, 0.7],
}


def main() -> None:
    n_tasks = len(next(iter(SCORES.values())))
    print(f"{'candidate':<10}" + "".join(f"task{i + 1:<3}" for i in range(n_tasks))
          + "avg")
    for name, scores in SCORES.items():
        row = "".join(f"{s:<7.1f}" for s in scores)
        print(f"{name:<10}{row}{sum(scores) / n_tasks:.3f}")

    best_avg = max(SCORES, key=lambda k: sum(SCORES[k]))
    print(f"\ngreedy selection: always mutates {best_avg} "
          f"(best average) -- A's task-1 strategy and B's task-2 strategy "
          f"can never recombine with it.")

    best_per_task = [max(s[i] for s in SCORES.values()) for i in range(n_tasks)]
    wins = {name: sum(1 for i in range(n_tasks)
                      if scores[i] >= best_per_task[i] - 1e-9)
            for name, scores in SCORES.items()}
    front = {n: w for n, w in wins.items() if w > 0}
    total = sum(front.values())
    print("\nPareto selection keeps the whole front and samples parents by wins:")
    for name, w in front.items():
        print(f"  {name}: best on {w} task(s) -> sampled with p={w / total:.2f}")
    print("\nDiverse partial strategies stay in the pool, so a later mutation "
          "can combine them instead of climbing a single local optimum.")


if __name__ == "__main__":
    main()
