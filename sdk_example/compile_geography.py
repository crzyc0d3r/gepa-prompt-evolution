"""Compile a geography QA predictor with DSPy's GEPA optimizer."""

import argparse
import json
import re

import dspy
from dspy.utils import DummyLM

from geography import DOCS, PLACE_REGION, REGION_POP, build_trainset

REVISED = ("Resolve the place to its region using the documents, then read that "
           "region's population. Return the digits only.")


class Population(dspy.Signature):
    """Answer the population question using the documents."""

    documents: str = dspy.InputField()
    question: str = dspy.InputField()
    population: str = dspy.OutputField()


class FixturePredictor(dspy.Predict):
    """Two scripted behaviors, selected by the instruction GEPA installed."""

    def forward(self, documents, question):
        # The baseline copies the first population it encounters. The reflected
        # prompt makes this fixture follow the place-to-region link instead.
        population = re.search(r"population of (\d+)", documents).group(1)
        if self.signature.instructions == REVISED:
            text = documents.lower()
            region = next((r for r in REGION_POP if r in question.lower()), None)
            if region is None:
                place = next(p for p in PLACE_REGION if p in question.lower())
                region = re.search(re.escape(place) + r" is a parish located in (\w+)", text).group(1)
            population = re.search(re.escape(region) + r" has a population of (\d+)", text).group(1)
        lm = DummyLM([{"population": population}])
        return super().forward(documents=documents, question=question, lm=lm)


def datasets():
    """Keep all questions about each region together in one split."""
    groups = {"train": [], "validation": [], "test": []}
    documents = "\n".join(DOCS.values())
    for case in build_trainset():
        region = case.gold_docs[-1].removeprefix("region:")
        split = {"gotland": "test", "svalbard": "validation"}.get(region, "train")
        groups[split].append(dspy.Example(
            documents=documents, question=case.question, answer=str(case.gold_answer),
            evidence=DOCS[case.gold_docs[-1]]
        ).with_inputs("documents", "question"))
    return groups


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    answer = str(pred.population).strip().replace(",", "")
    if answer == gold.answer:
        return dspy.Prediction(score=1.0, feedback="The population matches the region document.")
    return dspy.Prediction(score=0.0, feedback=(
        f"Returned {answer!r}. Trace the requested region. Evidence: {gold.evidence}"))


def audit(program, cases):
    rows = []
    for case in cases:
        pred = program(**case.inputs())
        rows.append(dict(question=case.question, expected=case.answer, actual=pred.population,
                         score=metric(case, pred).score))
    return rows


def run(model=None, reflection_model=None, budget=24):
    groups = datasets()
    if model:
        student = dspy.LM(model)
        reflector = dspy.LM(reflection_model or model)
        program = dspy.Predict(Population)
    else:
        student = DummyLM([])
        reflector = DummyLM({"Trace the requested region": {"new_instruction": REVISED}})
        program = FixturePredictor(Population)

    with dspy.context(lm=student):
        baseline = audit(program, groups["test"])
        optimizer = dspy.GEPA(
            metric=metric, max_metric_calls=budget, reflection_minibatch_size=3,
            candidate_selection_strategy="pareto", reflection_lm=reflector,
            use_merge=True, track_stats=True, num_threads=1, seed=0,
        )
        compiled = optimizer.compile(program, trainset=groups["train"], valset=groups["validation"])
        selected = audit(compiled, groups["test"])
    stats = compiled.detailed_results
    return {
        "mode": model or "scripted offline model",
        "dspy_version": dspy.__version__,
        "split_counts": {key: len(rows) for key, rows in groups.items()},
        "validation_scores": stats.val_aggregate_scores,
        "selected_candidate": stats.best_idx,
        "instruction": compiled.signature.instructions,
        "optimizer_metric_calls": stats.total_metric_calls,
        "held_out_before": baseline,
        "held_out_after": selected,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="DSPy provider/model ID for a real student")
    parser.add_argument("--reflection-model", help="Optional separate provider/model ID for reflection")
    parser.add_argument("--budget", type=int, default=24, help="GEPA metric-call budget (default 24)")
    args = parser.parse_args()
    if args.reflection_model and not args.model:
        parser.error("--reflection-model requires --model")
    if args.budget < 3:
        parser.error("budget must cover the initial three validation cases")
    print(json.dumps(run(args.model, args.reflection_model, args.budget), indent=2))
