"""Geography documents, lookup, and labeled questions for both examples."""

from dataclasses import dataclass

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
