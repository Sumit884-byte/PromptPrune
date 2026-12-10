"""Offline unit tests (no model or network needed)."""
from datetime import datetime, timedelta, timezone

import pytest

from promptprune import checks, impact
from promptprune.cache import entities
from promptprune.carbon import Slot, best_slot


def test_energy_fit_reproduces_source_values():
    # short prompt (100 in / 300 out) and long prompt (10k in / 1.5k out), Jegham Table 4
    assert impact.energy_wh("large", 100, 300) == pytest.approx((0.24, 0.871))
    assert impact.energy_wh("large", 10000, 1500)[1] == pytest.approx(4.833)
    assert impact.energy_wh("small", 100, 300)[0] == pytest.approx(0.109)
    assert impact.energy_wh("small", 10000, 1500)[0] == pytest.approx(0.552)
    # input tokens are much cheaper than output tokens
    assert impact.energy_wh("large", 1000, 0)[1] < impact.energy_wh("large", 0, 1000)[1] / 10


def test_carbon_and_water():
    assert impact.carbon_g((1.0, 2.0), 200) == (0.2, 0.4)
    lo, hi = impact.water_ml((1.0, 1.0))
    assert lo == pytest.approx(1.0833, rel=1e-3) and hi == pytest.approx(3.612, rel=1e-3)


def test_size_class():
    assert impact.size_class("llama3.2:1b", "llama3.2:1b", "qwen3:8b") == "small"
    assert impact.size_class("qwen3:8b", "llama3.2:1b", "qwen3:8b") == "large"
    assert impact.size_class("gpt-4.1-nano", "x", "y") == "small"
    assert impact.size_class("gpt-4.1", "x", "y") == "large"


def test_entity_guard_separates_confusable_prompts():
    assert entities("What is the capital of Austria?") != entities("What is the capital of Australia?")
    assert entities("What is 12 multiplied by 7?") != entities("What is 12 multiplied by 8?")
    # paraphrases keep the same entities
    assert entities("What is the capital of Austria? Answer briefly.") == \
        entities("Which city is the capital of Austria? Answer briefly.")


def test_json_check():
    assert checks.check_json('{"name": "A", "age": 3, "city": "B"}', ["name", "age", "city"])[0]
    assert checks.check_json('```json\n{"name": "A", "age": 3, "city": "B"}\n```', ["name"])[0]
    assert not checks.check_json('{"name": "A"}', ["name", "age"])[0]
    assert not checks.check_json("not json", [])[0]


def test_code_check_runs_tests():
    good = "```python\ndef f(x):\n    return x * 2\n```"
    bad = "```python\ndef f(x):\n    return x + 2\n```"
    assert checks.check_code(good, "assert f(3) == 6")[0]
    assert not checks.check_code(bad, "assert f(3) == 6")[0]
    assert not checks.check_code("```python\ndef f(:\n```", None)[0]


def test_final_answer_and_agreement():
    assert checks.final_answer("12 x 7 = 84. Answer: 84") == "84"
    assert checks.final_answer("Total is 1,250") == "1250"
    assert checks.answers_agree("so Answer: 63", "Answer: 63")
    assert not checks.answers_agree("Answer: 63", "Answer: 36")


def test_auto_check():
    assert checks.auto_check("Return JSON with keys a", False) == "json"
    assert checks.auto_check("Write a Python function `f(x)`", False) == "code"
    assert checks.auto_check("What is the capital of Peru?", False) == "consistency"
    assert checks.auto_check("Give three tips for sleeping better.", False) == "format"


def test_format_check():
    ok3 = "Here you go:\n1. Sleep early.\n2. No screens.\n3. Keep it dark."
    assert checks.check_format("Give three short tips for sleeping better.", ok3)[0]
    assert not checks.check_format("Give three short tips for sleeping better.", "1. Sleep.\n2. Rest.")[0]
    assert checks.check_format("Explain DNS to a beginner in two sentences.", "DNS maps names to IPs. It works like a phone book.")[0]
    assert not checks.check_format("Explain DNS in two sentences.", "A. B. C. D. E. F.".replace(".", ". X"))[0]
    assert not checks.check_format("Explain DNS.", "I'm sorry, I can't help with that.")[0]


def test_best_slot_picks_cleanest_within_deadline():
    t0 = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
    vals = [200, 180, 90, 120, 60]
    slots = [Slot(t0 + timedelta(minutes=30 * i), t0 + timedelta(minutes=30 * (i + 1)), v) for i, v in enumerate(vals)]
    assert best_slot(slots, t0, t0 + timedelta(hours=3)).intensity == 60
    assert best_slot(slots, t0, t0 + timedelta(hours=2)).intensity == 90  # 60 slot ends after deadline
    assert best_slot(slots, t0, t0 - timedelta(hours=1)) is None
