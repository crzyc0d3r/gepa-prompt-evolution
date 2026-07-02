# gepa-prompt-evolution

A minimal, fully offline implementation of **GEPA-style reflective prompt
evolution**: optimize a compound AI system by letting a reflection model
*read* full rollout traces and rewrite module prompts, instead of
compressing every trajectory into one scalar reward and pushing gradients
through model weights.

Policy-gradient methods like GRPO reduce a ~5,000-token rollout (queries,
retrieved documents, errors, judge rationales) to a single number -- one
bit of signal per trajectory. GEPA's bet is that the trace is already a
natural-language artifact, so the cheapest, highest-bandwidth learning
signal is to hand the trace plus textual feedback to an LLM and ask
"what went wrong, and how should the prompt change?" On compound systems
this matches or beats weight-tuning RL with orders of magnitude fewer
rollouts and zero training infrastructure. Important caveat: prompt
evolution can only change *how you ask* -- if the base model lacks the
capability entirely, you still need fine-tuning.

## What's implemented

- **The 6-step GEPA loop** (`gepa.py`):
  1. Pareto-sample a candidate (a full set of module prompts) from the pool
  2. round-robin pick one module to mutate
  3. sample a 3-example minibatch
  4. roll the system out, collecting full traces + textual feedback
  5. reflect -> rewritten prompt for that module
  6. accept iff it beats the parent on the same minibatch.
- **Feedback function `mu_f`**: returns the scalar score *plus a
  diagnostic sentence* ("second-hop query retrieved the same document as
  the first hop; still missing ..."). Diagnostic feedback is what makes
  reflection work -- with feedback like "wrong answer" the method decays
  into blind mutation.
- **Pareto candidate selection**: keep every candidate that is best on at
  least one training example (pruning strictly dominated ones) and sample
  parents weighted by how many examples they win, so diverse partial
  strategies survive instead of collapsing onto the single best average.
- **An offline toy compound system** (`toy_task.py`): a two-module,
  two-hop QA pipeline over a tiny place/region knowledge base. The "LLM
  modules" are simulated by keying behavior off prompt contents, and a
  rule-based `MockReflector` plays the reflection model, so the whole
  demo runs with no API calls. Two realistic failure modes (hop-1 misses
  lowercase entity names; hop-2 paraphrases the question and re-retrieves
  the hop-1 document) get fixed one directive at a time -- watch the mean
  train score climb from 0.40 to 1.00.
- **Optional real reflector** (`llm_reflector.py`): swap the mock for any
  OpenAI-compatible endpoint via `--llm` (stdlib urllib, no SDK).

## Code map

| File | Responsibility |
| --- | --- |
| `gepa.py` | The optimizer: candidate pool, Pareto front/prune/sample, minibatch reflect-mutate-accept loop. Task-agnostic. |
| `toy_task.py` | Offline two-hop QA system, dataset, feedback function `mu_f`, rule-based `MockReflector`. |
| `llm_reflector.py` | Optional reflection via an OpenAI-compatible API (env vars `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `GEPA_REFLECT_MODEL`). |
| `run_demo.py` | Entry point: wires system + reflector + trainset into GEPA and prints the evolution log. |
| `pareto_demo.py` | Standalone illustration of greedy vs Pareto parent selection. |

## Architecture

```mermaid
flowchart TD
    POOL[("candidate pool<br/>(Pareto front of prompt sets)")] -->|"1. sample parent<br/>(weighted by per-example wins)"| PARENT[parent candidate]
    PARENT -->|"2. round-robin module<br/>3. 3-example minibatch"| ROLL["rollouts on the compound system"]
    ROLL --> MU["feedback fn mu_f:<br/>score + diagnostic text"]
    MU -->|traces + feedback| REFL["reflector (mock or LLM):<br/>rewrite the module prompt"]
    REFL --> CHILD[mutated candidate]
    CHILD -->|"rerun same minibatch"| GATE{"beats parent?"}
    GATE -->|yes: score on full trainset| POOL
    GATE -->|no| DISCARD[discard]
```

## Run it

```bash
python run_demo.py               # fully offline, no dependencies
python run_demo.py --iterations 16 --seed 3
python pareto_demo.py            # why Pareto beats greedy selection

# optional: real reflection model (placeholder env var, never commit keys)
export OPENAI_API_KEY=sk-...     # and optionally OPENAI_BASE_URL / GEPA_REFLECT_MODEL
python run_demo.py --llm
```

Pure standard library; `requirements.txt` is empty on purpose.

## Practical notes

- Small, clean training sets work best for reflective evolution -- a few
  dozen well-chosen examples often beat hundreds, because the reflector
  starts chasing noise otherwise.
- Reach for reflective prompt evolution when rollouts are expensive, you
  lack weight access, and your metric can be *described in words*; reach
  for RL fine-tuning when you have abundant cheap rollouts, open weights,
  and a verifiable terminal reward.

## Upstream projects

- GEPA paper: [Reflective Prompt Evolution Can Outperform Reinforcement Learning (arXiv:2507.19457)](https://arxiv.org/abs/2507.19457)
- GEPA reference implementation: <https://github.com/gepa-ai/gepa>
- DSPy (ships GEPA as a first-class optimizer): <https://github.com/stanfordnlp/dspy>
