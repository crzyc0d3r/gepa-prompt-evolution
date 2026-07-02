"""A fully offline two-hop QA task for exercising the GEPA loop.

The "compound AI system" is a two-module retrieval pipeline over a tiny
knowledge base of places and regions:

    hop1 (entity finder)  -> retrieve a first document
    hop2 (query writer)   -> retrieve a second document
    answer                -> read a population number off retrieved docs

The LLM modules are *simulated*: each module's behavior is keyed off
whether its prompt contains certain instructions. The seed prompts lack
those instructions, so two realistic failure modes appear:

  * hop1 only matches Title-Case place names, so lowercase questions
    retrieve nothing;
  * hop2 paraphrases the question and re-retrieves the hop-1 document,
    so the region-level document is never found.

The feedback function mu_f returns a scalar score *plus a diagnostic
sentence* describing exactly which document is missing and why -- the
signal the reflector uses to rewrite prompts. A rule-based MockReflector
turns those diagnostics into prompt directives, keeping the whole demo
free of API calls.
"""

from __future__ import annotations

from dataclasses import dataclass

from gepa import Rollout

# ---------------------------------------------------------------- corpus

REGION_POP = {"madeira": 250000, "azores": 236000,
              "svalbard": 2900, "gotland": 61000}
PLACE_REGION = {"sao vicente": "madeira", "ponta delgada": "azores",
                "longyearbyen": "svalbard", "visby": "gotland"}

DOCS = {}
for _place, _region in PLACE_REGION.items():
    DOCS[f"place:{_place}"] = (
        f"{_place.title()} is a parish located in {_region.title()}.")
for _region, _pop in REGION_POP.items():
    DOCS[f"region:{_region}"] = (
        f"{_region.title()} has a population of {_pop}.")


def retrieve(query: str):
    """Return (doc_id, text) for the first known name found in the query."""
    q = query.lower()
    for place in PLACE_REGION:
        if place in q:
            return f"place:{place}", DOCS[f"place:{place}"]
    for region in REGION_POP:
        if region in q:
            return f"region:{region}", DOCS[f"region:{region}"]
    return None, ""


# ---------------------------------------------------------------- dataset

@dataclass
class Example:
    question: str
    gold_answer: int
    gold_docs: tuple  # doc ids needed for a complete answer


def build_trainset() -> list:
    examples = []
    for place, region in PLACE_REGION.items():
        pop = REGION_POP[region]
        # Two-hop, Title-Case place name (hop2 must target the region).
        examples.append(Example(
            f"What is the population of the region containing the parish "
            f"of {place.title()}?",
            pop, (f"place:{place}", f"region:{region}")))
        # Two-hop, lowercase phrasing (hop1 must ignore capitalization too).
        examples.append(Example(
            f"how many people live in the wider area around the parish of "
            f"{place}?",
            pop, (f"place:{place}", f"region:{region}")))
    for region, pop in REGION_POP.items():
        # Single-hop: solvable by the seed prompts.
        examples.append(Example(
            f"What is the population of {region.title()}?",
            pop, (f"region:{region}",)))
    return examples


# ------------------------------------------------------- simulated system

SEED_PROMPTS = {
    "hop1": "Given the field question, produce the field query.",
    "hop2": "Given the fields question, summary_1, produce the field query.",
}


class TwoHopSystem:
    """Simulated compound system. Module behavior depends on prompt text."""

    modules = ["hop1", "hop2"]

    def run(self, prompts: dict, ex: Example) -> Rollout:
        trace = [f"question: {ex.question}"]

        # ---- hop1: entity finder -------------------------------------
        hop1_prompt = prompts["hop1"].lower()
        case_insensitive = "case-insensitiv" in hop1_prompt
        q1 = None
        for name in list(PLACE_REGION) + list(REGION_POP):
            if name.title() in ex.question or (
                    case_insensitive and name in ex.question.lower()):
                q1 = name
                break
        doc1_id, doc1 = retrieve(q1) if q1 else (None, "")
        trace.append(f"hop1 query: {q1!r} -> {doc1_id}")

        # ---- hop2: second-hop query writer ---------------------------
        hop2_prompt = prompts["hop2"].lower()
        targets_broader = ("broader" in hop2_prompt
                           or "not found in the first hop" in hop2_prompt)
        if targets_broader and doc1_id and doc1_id.startswith("place:"):
            # read the region name out of summary_1
            q2 = next((r for r in REGION_POP if r in doc1.lower()), None)
        else:
            q2 = q1  # paraphrase: same entity, same document, again
        doc2_id, doc2 = retrieve(q2) if q2 else (None, "")
        trace.append(f"hop2 query: {q2!r} -> {doc2_id}")

        # ---- answer: read a population number off the region doc -----
        answer = None
        for did, text in ((doc1_id, doc1), (doc2_id, doc2)):
            if did and did.startswith("region:"):
                answer = int(text.rsplit(" ", 1)[-1].rstrip("."))
        trace.append(f"answer: {answer}")

        score, feedback = self._mu_f(ex, doc1_id, doc2_id, q1, q2, answer)
        trace.append(f"feedback: {feedback}")
        return Rollout(ex, score, feedback, "\n".join(trace))

    @staticmethod
    def _mu_f(ex, doc1_id, doc2_id, q1, q2, answer):
        """Feedback function: scalar score + a diagnostic sentence."""
        retrieved = {d for d in (doc1_id, doc2_id) if d}
        missing = [d for d in ex.gold_docs if d not in retrieved]
        if answer == ex.gold_answer:
            return 1.0, "both gold documents retrieved; answer correct."
        if doc1_id is None:
            return 0.0, (f"first-hop query {q1!r} matched no document; the "
                         f"place name appears in lowercase in the question "
                         f"and was not recognized.")
        if doc2_id == doc1_id:
            return 0.2, (f"second-hop query {q2!r} retrieved the same "
                         f"document as the first hop; still missing: "
                         f"{missing}.")
        return 0.2, f"answer wrong; retrieved {sorted(retrieved)}, missing {missing}."


# ----------------------------------------------------------- reflection

class MockReflector:
    """Rule-based stand-in for a reflection LLM.

    Reads the feedback strings from failed rollouts and appends the first
    directive whose trigger phrase appears in them. When it has nothing
    targeted to say, it proposes a plausible-but-useless edit, which the
    accept/reject step of the loop then discards.
    """

    DIRECTIVES = {
        "hop1": [("was not recognized",
                  "Match place names against the question case-insensitively; "
                  "do not rely on capitalization.")],
        "hop2": [("same document as the first hop",
                  "Generate a query for documents NOT found in the first hop: "
                  "avoid paraphrasing the question and target the broader "
                  "entity (such as the region) mentioned in summary_1.")],
    }

    def propose(self, module, current_prompt, rollouts):
        failures = [r for r in rollouts if r.score < 1.0]
        if not failures:
            return None
        feedback = " ".join(r.feedback for r in failures)
        for trigger, directive in self.DIRECTIVES.get(module, []):
            if trigger in feedback and directive not in current_prompt:
                return current_prompt + "\n" + directive
        return current_prompt + "\nBe concise."  # useless edit -> rejected
