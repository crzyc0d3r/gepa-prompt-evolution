"""Run the GEPA loop on the offline two-hop QA task.

    python run_demo.py                 # mock reflector, fully offline
    python run_demo.py --iterations 16
    python run_demo.py --llm           # real reflection model (needs
                                       # OPENAI_API_KEY; see llm_reflector.py)
"""

from __future__ import annotations

import argparse

from gepa import GEPA
from toy_task import SEED_PROMPTS, MockReflector, TwoHopSystem, build_trainset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--iterations", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm", action="store_true",
                    help="use an OpenAI-compatible LLM as the reflector")
    args = ap.parse_args()

    system = TwoHopSystem()
    trainset = build_trainset()
    if args.llm:
        from llm_reflector import LLMReflector
        reflector = LLMReflector()
    else:
        reflector = MockReflector()

    print(f"train set: {len(trainset)} examples "
          f"(two-hop Title-Case, two-hop lowercase, single-hop)")
    print("seed prompts:")
    for name, prompt in SEED_PROMPTS.items():
        print(f"  [{name}] {prompt}")
    print()

    optimizer = GEPA(system, reflector, trainset, seed=args.seed)
    best = optimizer.optimize(SEED_PROMPTS, iterations=args.iterations)

    print("\nfinal evolved prompts:")
    for name, prompt in best.prompts.items():
        print(f"  [{name}] " + prompt.replace("\n", "\n         "))
    seed_mean = sum(system.run(SEED_PROMPTS, ex).score
                    for ex in trainset) / len(trainset)
    print(f"\nmean train score: seed {seed_mean:.3f} -> "
          f"evolved {best.mean_score:.3f}")


if __name__ == "__main__":
    main()
