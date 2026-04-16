import json
import os
import re
import requests
from pathlib import Path
from typing import Any, Dict


class SkillGenerator:
    """Generate a skill JSON from a trace JSON."""

    def __init__(
        self,
        api_provider: str = "openai",
        openai_model: str = "gpt-4o",
        claude_model: str = "claude-sonnet-4-20250514",
        api_keys_path: str = "config/api_keys.json",
    ):
        self.api_provider = api_provider.lower()
        self.openai_model = openai_model
        self.claude_model = claude_model

        self.openai_key = ""
        self.claude_key = ""

        self.openai_base_url = "https://api.openai.com/v1"
        self.claude_base_url = "https://api.anthropic.com/v1"

        self._load_api_keys(api_keys_path)

    def _load_api_keys(self, api_keys_path: str) -> None:
        try:
            with open(api_keys_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            self.openai_key = cfg.get("OPENAI_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
            self.claude_key = cfg.get("CLAUDE_API_KEY", "") or os.environ.get("ANTHROPIC_API_KEY", "")

            self.openai_base_url = cfg.get("OPENAI_BASE_URL", "") or os.environ.get("OPENAI_BASE_URL", "") or self.openai_base_url
            self.claude_base_url = cfg.get("CLAUDE_BASE_URL", "") or os.environ.get("ANTHROPIC_BASE_URL", "") or self.claude_base_url

        except FileNotFoundError:
            self.openai_key = os.environ.get("OPENAI_API_KEY", "")
            self.claude_key = os.environ.get("ANTHROPIC_API_KEY", "")

        if not self.openai_key and not self.claude_key:
            raise RuntimeError("No API keys found.")

    # 🔥 更稳的 JSON 提取
    def _extract_json(self, text: str) -> Dict[str, Any]:
        try:
            return json.loads(text)
        except Exception:
            pass

        # fallback: 找第一个完整 JSON
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass

        return {}

    def _call_openai(self, prompt: str) -> str:
        url = f"{self.openai_base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.openai_key}", "Content-Type": "application/json"}

        data = {
            "model": self.openai_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }

        r = requests.post(url, headers=headers, json=data, timeout=120)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def _call_claude(self, prompt: str) -> str:
        url = f"{self.claude_base_url}/messages"
        headers = {
            "x-api-key": self.claude_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        data = {
            "model": self.claude_model,
            "max_tokens": 1200,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        }

        r = requests.post(url, headers=headers, json=data, timeout=120)
        r.raise_for_status()
        return r.json()["content"][0]["text"]

    # 🔥 强化 prompt（关键升级）
    def _build_prompt(self, trace: Dict[str, Any], overall_task: str = "") -> str:
        task_desc = (trace.get("task_description") or "").strip() or overall_task
        traj = trace.get("trajectory") or []

        steps = []
        for step in traj:
            cap = step.get("caption") or {}
            action = cap.get("action") or ""
            expectation = cap.get("expectation") or ""
            if action or expectation:
                steps.append({"action": action, "expectation": expectation})

        if len(steps) > 80:
            steps = steps[:20] + steps[-60:]

        steps_json = json.dumps(steps, ensure_ascii=False, indent=2)

        return f"""You are an expert GUI skill extraction model.

    Your task is to convert a low-level GUI trajectory into a reusable, generalizable skill for a GUI agent.

    Task description:
    {task_desc}

    Trajectory steps (action/expectation):
    {steps_json}

    ====================
    OUTPUT JSON ONLY:
    ====================

    {{
    "skill_name": "snake_case_name",
    "goal": "generalized objective",
    "parameters": {{
        "param_name": "type or example"
    }},
    "subgoals": ["..."],
    "preconditions": ["..."],
    "postconditions": ["..."],
    "hints": ["..."],
    "embedding_text": "..."
    }}

    ====================
    STRICT RULES:
    ====================

    1. GENERALIZATION (CRITICAL)
    - Remove all specific entities:
    ❌ city names (Singapore, LA)
    ❌ brand names (Qatar Airways)
    - Replace with abstract variables:
    ✅ "origin city"
    ✅ "destination city"
    ✅ "airline website"

    2. PARAMETER EXTRACTION (CRITICAL)
    - Extract all variable inputs into "parameters"
    - Typical parameters:
    - origin
    - destination
    - date
    - service / website
    - Do NOT hardcode values into goal or subgoals

    3. SUBGOALS DESIGN
    - 4-8 steps
    - Each step must be:
    - action-oriented
    - UI-agnostic
    - concise, 3-8 words
    - lowercase verb-led phrase
    - Good:
    "enter origin city"
    "select citation style"
    - Bad:
    "click the left input box"
    "find and open the article on the specified topic"
    - Avoid system behaviors:
    ❌ "wait for page to load"

    4. REMOVE UI-SPECIFIC DETAILS
    - Do NOT include:
    - coordinates
    - colors
    - layout positions
    - cookie banners / ads
    - Use abstract actions:
    "enter text", "select option", "submit form"

    5. PRE/POST CONDITIONS
    - Must describe observable UI states
    - Keep concise and general

    6. HINTS (IMPORTANT)
    - Provide 2–4 practical hints for execution
    - Example:
    - "look for input fields labeled 'From' and 'To'"
    - "autocomplete suggestions may appear"

    7. EMBEDDING TEXT (CRITICAL)
    - Generate a short phrase (5–15 words)
    - Include core actions and intent
    - DO NOT include specific entities
    - Example:
    "search flight enter origin destination select date submit"

    8. SKILL NAME
    - snake_case
    - 2–5 words
    - general (no specific entities)

    9. SUBGOAL STYLE CONSISTENCY (CRITICAL)
    - Use skill-like reusable phrases, not explanatory clauses.
    - Prefer templates: "navigate to ...", "search for ...", "open ...", "select ...", "copy ...".
    - Avoid filler words: "specified", "relevant", "desired", "for the article", "on the specified topic".

    ====================
    IMPORTANT:
    ====================
    You are NOT summarizing the trajectory.
    You are extracting a reusable SKILL that can generalize across different GUI environments.

    Return valid JSON only.
    """

    def _normalize_subgoals(self, subgoals: Any) -> list:
        if not isinstance(subgoals, list):
            return []

        filler_re = re.compile(
            r"\b(specified|relevant|desired|appropriate|particular|current|for the article|on the specified topic|to the clipboard)\b",
            re.I,
        )

        normalized = []
        for item in subgoals:
            if not isinstance(item, str):
                continue
            s = item.strip().lower()
            s = re.sub(r"^(the task is to|the goal is to|i need to|we need to|please|to)\s+", "", s)
            s = filler_re.sub("", s)
            s = re.sub(r"\s+", " ", s).strip(" .;:!?,")

            words = re.findall(r"[a-z0-9\-']+", s)
            if not words:
                continue
            if len(words) > 8:
                words = words[:8]

            s = " ".join(words)
            if s == "copy citation clipboard":
                s = "copy citation"
            elif s == "open citation options article":
                s = "open citation options"

            normalized.append(s)

        # Deduplicate while preserving order.
        deduped = []
        seen = set()
        for s in normalized:
            if s not in seen:
                deduped.append(s)
                seen.add(s)
        return deduped

    def generate_skill(self, trace_json_path: str, output_skill_path: str, overall_task: str = "") -> Dict[str, Any]:
        with open(trace_json_path, "r", encoding="utf-8") as f:
            trace = json.load(f)

        prompt = self._build_prompt(trace, overall_task)

        if self.api_provider == "claude":
            txt = self._call_claude(prompt)
        else:
            txt = self._call_openai(prompt)

        data = self._extract_json(txt)

        # 🔥 保留完整字段（关键升级）
        skill = {
            "skill_name": data.get("skill_name", ""),
            "goal": data.get("goal", ""),
            "parameters": data.get("parameters", {}),
            "subgoals": self._normalize_subgoals(data.get("subgoals", []) or []),
            "preconditions": data.get("preconditions", []) or [],
            "postconditions": data.get("postconditions", []) or [],
            "hints": data.get("hints", []) or [],
            "embedding_text": data.get("embedding_text", ""),
        }

        output_path = Path(output_skill_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(skill, f, ensure_ascii=False, indent=2)

        return skill


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", default="")
    parser.add_argument("--provider", default="openai", choices=["openai", "claude"])
    parser.add_argument("--openai_model", default="gpt-4o")
    parser.add_argument("--claude_model", default="claude-sonnet-4-20250514")
    args = parser.parse_args()

    sg = SkillGenerator(
        api_provider=args.provider,
        openai_model=args.openai_model,
        claude_model=args.claude_model,
        api_keys_path="config/api_keys.json",
    )
    sg.generate_skill(args.trace, args.out, overall_task=args.task)
