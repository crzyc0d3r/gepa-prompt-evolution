"""A minimal GEPA-style optimizer: reflective prompt evolution with
Pareto candidate selection.

The idea: an agent rollout is a rich natural-language artifact (queries,
retrieved documents, errors, judge rationales). Policy-gradient methods
compress all of it into one scalar reward; GEPA instead hands the full
trace plus textual feedback to a *reflection* model, which rewrites one
module's prompt. Candidates that improve are kept in a Pareto pool so
that diverse strategies survive instead of collapsing onto the single
best average scorer.

Main loop (one iteration):
  1. Pareto-sample a candidate (a full set of module prompts) from the pool.
  2. Round-robin pick one module to mutate.
  3. Sample a small minibatch of training examples (default 3).
  4. Roll the system out on the minibatch, collecting traces + feedback.
  5. Reflect: ask the reflector for a rewritten prompt for that module.
  6. Accept iff the mutated candidate beats the parent on the same
     minibatch; accepted candidates are scored on the full train set and
     added to the pool.

No gradients, no PPO, no KL penalties -- only forward rollouts and text.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Rollout:
    """Everything one system execution produced for one example."""
    example: object
    score: float
    feedback: str  # textual feedback from the feedback function mu_f
    trace: str     # full execution trace (queries, docs, intermediate text)


@dataclass
class Candidate:
    prompts: dict            # module name -> prompt text
    scores: list             # per-example score on the full train set
    parent: int | None = None
    note: str = ""

    @property
    def mean_score(self) -> float:
        return sum(self.scores) / len(self.scores)


@dataclass
class GEPA:
    """system must expose:
         .modules            -- ordered list of module names
         .run(prompts, ex)   -- execute the pipeline, return a Rollout
       reflector must expose:
         .propose(module, current_prompt, rollouts) -> new prompt or None
    """
    system: object
    reflector: object
    trainset: list
    minibatch_size: int = 3
    seed: int = 0
    tie_tol: float = 1e-9
    log: list = field(default_factory=list)

    # ------------------------------------------------------------------

    def optimize(self, seed_prompts: dict, iterations: int = 12) -> Candidate:
        rng = random.Random(self.seed)
        pool = [Candidate(dict(seed_prompts), self._eval_full(seed_prompts),
                          note="seed")]
        self._log(f"seed candidate: mean train score "
                  f"{pool[0].mean_score:.3f}")

        for it in range(1, iterations + 1):
            parent_idx, parent = self._pareto_sample(pool, rng)
            module = self.system.modules[(it - 1) % len(self.system.modules)]
            batch = rng.sample(self.trainset,
                               k=min(self.minibatch_size, len(self.trainset)))

            parent_rollouts = [self.system.run(parent.prompts, ex) for ex in batch]
            parent_score = _mean(r.score for r in parent_rollouts)

            new_prompt = self.reflector.propose(
                module, parent.prompts[module], parent_rollouts)
            if not new_prompt or new_prompt.strip() == parent.prompts[module].strip():
                self._log(f"iter {it:>2} [{module}] reflector proposed no change")
                continue

            child_prompts = dict(parent.prompts)
            child_prompts[module] = new_prompt
            child_rollouts = [self.system.run(child_prompts, ex) for ex in batch]
            child_score = _mean(r.score for r in child_rollouts)

            if child_score > parent_score + self.tie_tol:
                child = Candidate(child_prompts, self._eval_full(child_prompts),
                                  parent=parent_idx)
                pool.append(child)
                pool = self._pareto_prune(pool)
                self._log(f"iter {it:>2} [{module}] ACCEPT "
                          f"(minibatch {parent_score:.2f} -> {child_score:.2f}, "
                          f"full train {child.mean_score:.3f}, pool={len(pool)})")
            else:
                self._log(f"iter {it:>2} [{module}] reject "
                          f"(minibatch {parent_score:.2f} -> {child_score:.2f})")

        best = max(pool, key=lambda c: c.mean_score)
        self._log(f"best candidate: mean train score {best.mean_score:.3f}")
        return best

    # ------------------------------------------------------------------

    def _eval_full(self, prompts: dict) -> list:
        return [self.system.run(prompts, ex).score for ex in self.trainset]

    def _pareto_front(self, pool: list) -> list:
        """Indices of candidates that are best (within tol) on >= 1 example."""
        n_ex = len(self.trainset)
        best_per_ex = [max(c.scores[i] for c in pool) for i in range(n_ex)]
        front = []
        for idx, cand in enumerate(pool):
            wins = sum(1 for i in range(n_ex)
                       if cand.scores[i] >= best_per_ex[i] - self.tie_tol)
            if wins > 0:
                front.append((idx, wins))
        return front

    def _pareto_prune(self, pool: list) -> list:
        """Drop candidates strictly dominated by another pool member."""
        keep = []
        for i, c in enumerate(pool):
            dominated = any(
                all(o.scores[k] >= c.scores[k] for k in range(len(c.scores)))
                and any(o.scores[k] > c.scores[k] for k in range(len(c.scores)))
                for j, o in enumerate(pool) if j != i
            )
            if not dominated:
                keep.append(c)
        return keep or pool

    def _pareto_sample(self, pool: list, rng: random.Random):
        """Sample a parent from the Pareto front, weighted by the number of
        training examples on which the candidate attains the best score."""
        front = self._pareto_front(pool)
        total = sum(w for _, w in front)
        pick = rng.uniform(0, total)
        acc = 0.0
        for idx, w in front:
            acc += w
            if pick <= acc:
                return idx, pool[idx]
        idx, _ = front[-1]
        return idx, pool[idx]

    def _log(self, msg: str) -> None:
        self.log.append(msg)
        print(msg)


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0
