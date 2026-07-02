"""Optional: use a real LLM as the reflection model.

Talks to any OpenAI-compatible chat-completions endpoint via stdlib
urllib -- no SDK dependency. Configure with environment variables:

    OPENAI_API_KEY   (required; placeholder -- never commit a real key)
    OPENAI_BASE_URL  (default: https://api.openai.com/v1)
    GEPA_REFLECT_MODEL (default: gpt-4o-mini)
"""

from __future__ import annotations

import json
import os
import urllib.request

SYSTEM_MSG = (
    "You improve prompts for one module of a compound AI pipeline. "
    "You will see the module's current prompt and several execution traces "
    "with textual feedback describing what went wrong. Respond with ONLY "
    "the full rewritten prompt for that module -- no commentary.")


class LLMReflector:
    def __init__(self):
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("set OPENAI_API_KEY to use the LLM reflector")
        self.base_url = os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("GEPA_REFLECT_MODEL", "gpt-4o-mini")

    def propose(self, module, current_prompt, rollouts):
        failures = [r for r in rollouts if r.score < 1.0]
        if not failures:
            return None
        traces = "\n\n---\n\n".join(
            f"TRACE:\n{r.trace}\nFEEDBACK: {r.feedback}" for r in failures)
        user_msg = (f"Module: {module}\n\nCurrent prompt:\n{current_prompt}\n\n"
                    f"Failed rollouts:\n{traces}\n\n"
                    f"Rewrite the prompt so these failures are fixed.")
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_MSG},
                         {"role": "user", "content": user_msg}],
            "temperature": 0.7,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()
