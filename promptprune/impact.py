"""Impact model: turns measured tokens and routing into Wh, gCO2e and mL ranges.

Every factor here has a source; the dashboard shows these same values.
Nothing is a single point estimate: each quantity is a (low, high) range.
"""
from __future__ import annotations

from dataclasses import dataclass

# Jegham et al. (2025), Table 4: Wh per query for a short prompt (100 input / 300 output
# tokens) and a long prompt (10,000 input / 1,500 output tokens).
REF_TOKENS = 400
JEGHAM = {
    "llama-3.2-1b": (0.109, 0.552),
    "llama-3.2-3b": (0.143, 0.707),
    "gpt-4.1": (0.871, 4.833),
}
GOOGLE_MEDIAN_WH = 0.24  # median Gemini Apps text prompt, arXiv:2508.15734, Table 2


def fit_in_out(short: float, long: float) -> tuple[float, float]:
    """Solve 100a + 300b = short, 10000a + 1500b = long for Wh per input token (a) and
    per output token (b). Output (decode) tokens cost far more than input (prefill) tokens."""
    a = (long - 5 * short) / 9500
    a = max(a, 0.0)
    b = (short - 100 * a) / 300
    return a, b


_s_lo = fit_in_out(*JEGHAM["llama-3.2-1b"])
_s_hi = fit_in_out(*JEGHAM["llama-3.2-3b"])
_s_hi = (max(_s_hi[0], _s_lo[0]), _s_hi[1])  # 3B fit gives a <= 0; use the 1B input rate instead
_l_hi = fit_in_out(*JEGHAM["gpt-4.1"])
_g = GOOGLE_MEDIAN_WH / JEGHAM["gpt-4.1"][0]
_l_lo = (_l_hi[0] * _g, _l_hi[1] * _g)  # GPT-4.1's in/out shape scaled to Google's 0.24 Wh median prompt

# (Wh per input token, Wh per output token) for the low and the high end of each size class.
COEF = {"small": (_s_lo, _s_hi), "large": (_l_lo, _l_hi)}
# Wh for the 100-in/300-out reference prompt, for display.
ENERGY_WH_PER_REF = {k: tuple(round(100 * a + 300 * b, 4) for a, b in v) for k, v in COEF.items()}

# mL of water per Wh of facility energy.
# Low: Google median prompt 0.26 mL / 0.24 Wh = 1.083 mL/Wh (arXiv:2508.15734).
# High: Li et al. US average, on-site WUE 0.55 L/kWh at PUE 1.17 plus off-site
#       EWIF 3.142 L/kWh -> 0.55/1.17 + 3.142 = 3.612 mL/Wh (arXiv:2304.03271, Table 1).
WATER_ML_PER_WH = (0.26 / 0.24, 0.55 / 1.17 + 3.142)

SOURCES = {
    "energy_small": "Jegham et al., How Hungry is AI?, arXiv:2505.09598, Table 4: LLaMA-3.2 1B 0.109 / 0.552 Wh, 3B 0.143 / 0.707 Wh (short 100 in/300 out; long 10k in/1.5k out)",
    "energy_large": "Low: Google, arXiv:2508.15734, median Gemini prompt 0.24 Wh (GPT-4.1 in/out shape). High: Jegham et al., Table 4, GPT-4.1 0.871 / 4.833 Wh",
    "water": "Google, arXiv:2508.15734 (0.26 mL/0.24 Wh); Li et al., Making AI Less Thirsty, arXiv:2304.03271, Table 1 (US avg WUE 0.55, EWIF 3.142 L/kWh, PUE 1.17)",
    "carbon": "Live grid intensity: UK Carbon Intensity API (api.carbonintensity.org.uk) or Electricity Maps",
}

FORMULAS = {
    "energy": "Wh = a[class] x tokens_in + b[class] x tokens_out  (a, b fitted from short and long prompts in Jegham Table 4)",
    "energy_saved": "Wh saved = sum Wh(baseline: every call to the large model) - sum Wh(PromptPrune route, incl. embeddings and checks)",
    "carbon": "gCO2e = Wh x grid gCO2/kWh / 1000",
    "deferral": "gCO2e saved by deferral = Wh(job) x (intensity now - intensity at run slot) / 1000",
    "water": "mL = Wh x water factor (mL/Wh)",
}


Range = tuple[float, float]


def size_class(model: str, small_model: str, large_model: str) -> str:
    if model == small_model:
        return "small"
    if model == large_model:
        return "large"
    name = model.lower()
    for tag in ("1b", "3b", "mini", "nano", "small", "flash-lite", "haiku", "8b-instant"):
        if tag in name:
            return "small"
    return "large"


def energy_wh(cls: str, tokens_in: int, tokens_out: int = 0) -> Range:
    (a0, b0), (a1, b1) = COEF[cls]
    return (a0 * tokens_in + b0 * tokens_out, a1 * tokens_in + b1 * tokens_out)


def carbon_g(wh: Range, intensity: float) -> Range:
    return (wh[0] * intensity / 1000.0, wh[1] * intensity / 1000.0)


def water_ml(wh: Range) -> Range:
    return (wh[0] * WATER_ML_PER_WH[0], wh[1] * WATER_ML_PER_WH[1])


def add(a: Range, b: Range) -> Range:
    return (a[0] + b[0], a[1] + b[1])


def sub(a: Range, b: Range) -> Range:
    # Saving range: pair low with low and high with high (same factor set).
    return (a[0] - b[0], a[1] - b[1])


@dataclass
class Footprint:
    wh: Range = (0.0, 0.0)
    g: Range = (0.0, 0.0)
    ml: Range = (0.0, 0.0)

    def add_usage(self, cls: str, tokens_in: int, tokens_out: int, intensity: float) -> None:
        w = energy_wh(cls, tokens_in, tokens_out)
        self.wh = add(self.wh, w)
        self.g = add(self.g, carbon_g(w, intensity))
        self.ml = add(self.ml, water_ml(w))

    def to_dict(self) -> dict:
        return {"wh": list(self.wh), "gco2e": list(self.g), "ml": list(self.ml)}
