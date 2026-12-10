"""Cheap checks that decide whether the small model's answer is good enough.

check types (header ``x-prune-check`` or auto-detected):
  json         - parses as JSON and has the required keys (x-prune-json-keys)
  code         - a Python code block that parses; runs x-prune-tests if given
  consistency  - a second small-model sample at higher temperature agrees on the final answer
  format       - free text: not a refusal, and has the number of sentences / list items the prompt asks for
  selfgrade    - the small model grades its own answer YES/NO (off by default: a 1B grader rejected
                 42 of 45 free-text answers in our first benchmark run, so it only added cost)
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile

_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def auto_check(prompt: str, json_mode: bool) -> str:
    p = prompt.lower()
    if json_mode or "json" in p:
        return "json"
    if "python function" in p or "write a function" in p or "```" in p:
        return "code"
    if len(prompt) < 220 and any(k in p for k in ("how many", "what is", "which", "who ", "calculate", "how much")):
        return "consistency"
    return "format"


def extract_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON")
    return json.loads(text[start:])


def check_json(answer: str, required_keys: list[str]) -> tuple[bool, str]:
    try:
        obj = extract_json(answer)
    except Exception as e:  # noqa: BLE001
        return False, f"invalid JSON: {e.__class__.__name__}"
    if required_keys:
        if not isinstance(obj, dict):
            return False, "not an object"
        missing = [k for k in required_keys if k not in obj or obj[k] in (None, "")]
        if missing:
            return False, f"missing keys {missing}"
    return True, "valid JSON"


def extract_code(answer: str) -> str:
    m = _CODE.search(answer)
    return (m.group(1) if m else answer).strip()


def run_python_tests(code: str, tests: str, timeout: float = 5.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + tests + "\n")
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "tests timed out"
    if r.returncode != 0:
        last = (r.stderr.strip().splitlines() or ["error"])[-1]
        return False, f"tests failed: {last[:120]}"
    return True, "tests passed"


def check_code(answer: str, tests: str | None) -> tuple[bool, str]:
    code = extract_code(answer)
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax error line {e.lineno}"
    if tests:
        return run_python_tests(code, tests)
    return True, "parses"


def final_answer(text: str) -> str:
    """Normalised final answer: last number if any, else first line lowercased."""
    t = text.strip()
    for marker in ("final answer", "answer:", "answer is"):
        i = t.lower().rfind(marker)
        if i >= 0:
            t = t[i + len(marker):]
            break
    nums = _NUM.findall(t)
    if nums:
        return nums[-1].replace(",", "").rstrip(".").rstrip("0").rstrip(".") if "." in nums[-1] else nums[-1].replace(",", "")
    first = re.sub(r"[^a-z0-9 ]", "", t.lower().splitlines()[0] if t else "")
    return " ".join(first.split()[:6])


def answers_agree(a: str, b: str) -> bool:
    fa, fb = final_answer(a), final_answer(b)
    if not fa or not fb:
        return False
    return fa == fb or fa in fb or fb in fa


SELFGRADE_PROMPT = (
    "You are a strict reviewer. Question:\n{q}\n\nAnswer:\n{a}\n\n"
    "Is the answer correct, complete and on-topic? Reply with exactly one word: YES or NO."
)


def parse_grade(text: str) -> bool:
    return text.strip().upper().startswith("YES")


_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_REFUSAL = ("i can't", "i cannot", "i'm unable", "i am unable", "as an ai", "i'm not able", "i won't")
_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+", re.M)


def _wanted(prompt: str, nouns: str) -> int | None:
    m = re.search(rf"\b(\d+|{'|'.join(_NUMWORDS)})\s+(?:short\s+|brief\s+|clear\s+)?(?:{nouns})\b", prompt.lower())
    if not m:
        return None
    w = m.group(1)
    return int(w) if w.isdigit() else _NUMWORDS[w]


def count_sentences(text: str) -> int:
    body = re.sub(r"\s+", " ", re.sub(r"\b(e\.g|i\.e|etc|vs|Dr|Mr|Mrs)\.", r"\1", text.strip()))
    return len([x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*])", body) if x.strip()])


def check_format(prompt: str, answer: str, max_chars: int = 4000) -> tuple[bool, str]:
    a = answer.strip()
    if not a:
        return False, "empty answer"
    low = a.lower()[:200]
    if any(r in low for r in _REFUSAL):
        return False, "refusal"
    if len(a) > max_chars:
        return False, "too long"
    n_items = _wanted(prompt, "tips|items|steps|points|ideas|reasons|ways|examples")
    if n_items is not None:
        got = len(_ITEM.findall(a))
        if got != n_items:
            return False, f"asked for {n_items} items, got {got}"
        return True, f"{n_items} items as asked"
    n_sent = _wanted(prompt, "sentences?")
    if n_sent is not None:
        got = count_sentences(a)
        if abs(got - n_sent) > 1:
            return False, f"asked for {n_sent} sentences, got {got}"
        return True, f"{got} sentences (asked {n_sent})"
    return True, "format ok"
