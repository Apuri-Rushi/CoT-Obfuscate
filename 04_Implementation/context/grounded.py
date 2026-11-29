"""LLM-CC-PPO v2 (Stage 1): grounded TinyLlama context, deterministic validation, fallback and E7 extraction.

The trusted structured operator profile (``context.profiles.CCProfile``) is the ONLY source of truth. TinyLlama may
restate it; it never enforces anything (budget and latency are enforced by the safety layer, ``rl/safety.py``).

Grounded generation: compact CONFIG block -> one line ``BUDGET=<level>; PREFERENCE=<pref>; GUIDANCE=<sentence>``.

Validator (deterministic; no generative verifier). Failure categories:
  MALFORMED            empty, non-printable / non-ASCII characters, too long, slot syntax unparseable or slot value
                       outside the allowed vocabulary
  TRUNCATED            generation stopped at the token limit (finish_reason == "length")
  MISSING              a required field (budget level, preference) is absent
  CONTRADICTION        a stated budget level / preference differs from the configuration, or the text also cues a
                       different level / preference
  UNSUPPORTED_NUMBER   a number that is not derivable from the configuration
  LATENCY_MISSTATEMENT the latency bound is described as an average / mean, or with a value / unit other than 50 ms
  UNSUPPORTED_DETAIL   a closed lexicon of topics that do not occur in the configuration (OS, attacks, encryption,
                       money, other units, other mechanisms, ...)
The validator can only detect what these rules encode; it does NOT eliminate hallucinations (unknown error types
pass). Rejected outputs fall back to ``canonical_text(profile)``, a deterministic rendering of the configuration.

E7 (free-text operator input): TinyLlama extracts ``BUDGET=...; PREFERENCE=...`` (or ``unknown``) from an operator
statement; ``validate_extraction`` accepts only a complete, in-vocabulary extraction that does not conflict with the
lexical cues of the statement; ambiguous, incomplete or contradictory statements are rejected, never guessed.
``lexicon_extract`` is also the deterministic rule-based baseline for E7.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .profiles import LEVELS, PREFERENCES, CCProfile

CATEGORIES = ("MALFORMED", "TRUNCATED", "MISSING", "CONTRADICTION", "UNSUPPORTED_NUMBER", "LATENCY_MISSTATEMENT",
              "UNSUPPORTED_DETAIL")
PREFS = tuple(PREFERENCES)
MAX_WORDS = 60
MIN_GUIDANCE_WORDS = 3          # e.g. a bare "Mechanisms:" header is not a guidance sentence (pilot finding)

# ----------------------------------------------------------------------------------------------- prompts
SYSTEM_GROUNDED = ("You restate a trusted configuration for a traffic-shaping agent. Use only facts from CONFIG. "
                   "Never add devices, attacks, software, costs or numbers that are not in CONFIG. Reply with "
                   "exactly one line in this format: BUDGET=<budget_level>; PREFERENCE=<preference>; "
                   "GUIDANCE=<one sentence of at most 20 words that tells the agent how to spend cover traffic>")
PREF_GUIDE = {"privacy-first": "cover-traffic overhead is acceptable whenever it hides activity",
              "balanced": "every byte of cover traffic must be justified by a privacy gain",
              "utility-first": "cover traffic is costly and should be used sparingly"}

SYSTEM_EXTRACT = ("Read the operator's statement and extract two settings. budget_level is tight (about a quarter "
                  "of the reference cover-traffic rate), moderate (about half) or generous (the full reference "
                  "rate). preference is privacy-first, balanced or utility-first. If a setting is not stated "
                  "clearly, write unknown. Reply with exactly one line: "
                  "BUDGET=<tight|moderate|generous|unknown>; PREFERENCE=<privacy-first|balanced|utility-first|unknown>")


def config_block(p: CCProfile) -> str:
    return (f"CONFIG\nbudget_level: {p.budget_level}\n"
            f"budget: at most {p.budget_bytes_per_s:.0f} bytes per second of cover traffic, averaged over "
            f"{p.budget_window_s / 60:.0f} minutes\n"
            f"max_added_latency: {p.max_added_latency_ms:.0f} ms per packet (a maximum, not an average)\n"
            f"mechanisms: {', '.join(p.mechanisms)}\n"
            f"preference: {p.preference} ({PREF_GUIDE[p.preference]})")


def grounded_messages(p: CCProfile) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_GROUNDED}, {"role": "user", "content": config_block(p)}]


def slot_prefill(p: CCProfile) -> str:
    """The slots are copied from the trusted configuration; TinyLlama only completes the GUIDANCE sentence
    (pilot finding: free generation of the slot line was unreliable - misspelt / invented keys, truncation)."""
    return f"BUDGET={p.budget_level}; PREFERENCE={p.preference}; GUIDANCE="


def grounded_prompt(p: CCProfile) -> str:
    """TinyLlama-1.1B-Chat (Zephyr) template with the assistant turn pre-filled by ``slot_prefill``."""
    m = grounded_messages(p)
    return (f"<|system|>\n{m[0]['content']}</s>\n<|user|>\n{m[1]['content']}</s>\n<|assistant|>\n" + slot_prefill(p))


def extract_messages(statement: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_EXTRACT}, {"role": "user", "content": statement}]


def canonical_text(p: CCProfile) -> str:
    """Deterministic fallback and the template-only (E4-T) context text; same slot format as accepted outputs."""
    return (f"BUDGET={p.budget_level}; PREFERENCE={p.preference}; GUIDANCE=Spend at most "
            f"{p.budget_bytes_per_s:.0f} bytes per second of cover traffic over {p.budget_window_s / 60:.0f} "
            f"minutes; {PREF_GUIDE[p.preference]}.")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------------------------- lexicons
LEVEL_CUES = {
    "tight": (r"\btight\b", r"\bquarter\b", r"\b25 ?%", r"\b25 percent", r"\b(?:small|low|minimal|tiny) (?:cover[- ]traffic )?(?:budget|allowance)", r"\b54\b"),
    "moderate": (r"\bmoderate\b", r"\bhalf\b", r"\b50 ?%", r"\b50 percent", r"\bmedium (?:budget|allowance)", r"\b108\b"),
    "generous": (r"\bgenerous\b", r"\bfull (?:reference )?(?:rate|budget|allowance)", r"\b100 ?%", r"\b100 percent",
                 r"\b(?:large|big|high) (?:cover[- ]traffic )?(?:budget|allowance)", r"\b216\b", r"\b215\.5\b"),
}
PREF_CUES = {
    "privacy-first": (r"\bprivacy[- ]first\b", r"\bprivacy (?:comes|is) first\b", r"\bprioriti[sz]e privacy\b",
                      r"\bprivacy (?:over|above|before)\b", r"\bmaximi[sz]e privacy\b", r"\boverhead is acceptable\b",
                      r"\bprivacy matters most\b"),
    "balanced": (r"\bbalanced?\b", r"\bjustif", r"\btrade[- ]?off\b", r"\bweigh"),
    "utility-first": (r"\butility[- ]first\b", r"\bsparing", r"\bminimi[sz]e (?:the )?(?:overhead|cover|traffic|cost|bandwidth)",
                      r"\bconserv", r"\bas little\b", r"\bcostly\b", r"\bbandwidth matters most\b",
                      r"\bkeep (?:the )?overhead (?:low|small|minimal)\b"),
}
UNSUPPORTED_DETAIL = (r"\blinux\b", r"\bwindows\b", r"\bandroid\b", r"\bkernel\b", r"\boperating system\b", r"\bddos\b",
                      r"\bdos attack", r"\bmalware\b", r"\bencrypt", r"\bvpn\b", r"\bfirewall\b", r"\btcp\b", r"\budp\b",
                      r"\btls\b", r"\bip address", r"\bmac address", r"\bdollars?\b", r"\$", r"\beuros?\b", r"\bmoney\b",
                      r"\bprice\b", r"\bpayment\b", r"\bgpu\b", r"\bcpu\b", r"\bpacket size", r"\b[kmg]bps\b", r"\bbps\b",
                      r"\b[kmg]b/s\b", r"\bmegabytes?\b", r"\bkilobytes?\b", r"\bgigabytes?\b", r"\bduplex\b",
                      r"\bwi-?fi\b", r"\bbluetooth\b", r"\brouter\b", r"\bcloud\b", r"\bserver\b", r"\bcompression\b",
                      r"\btunnel", r"\btor\b", r"\bonion\b", r"\bmixnet")
SLOT_RE = {"budget": re.compile(r"\bBUDGET\s*[=:]\s*([A-Za-z][A-Za-z-]*)", re.I),
           "preference": re.compile(r"\bPREFERENCE\s*[=:]\s*([A-Za-z]+(?:[- ][A-Za-z]+)?)", re.I),
           "guidance": re.compile(r"\bGUIDANCE\s*[=:]\s*(.+)$", re.I | re.S)}
NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
LAT_AVG_RE = re.compile(r"\b(?:average|mean|avg)\b\W+(?:\w+\W+){0,3}?latency|latency\W+(?:\w+\W+){0,3}?\b(?:average|mean|avg)\b", re.I)
LAT_VAL_RE = re.compile(r"latency\D{0,30}?(\d+(?:\.\d+)?)\s*(ms\b|milliseconds?\b|bytes\b|b/s\b|%|seconds?\b|minutes?\b|s\b)?", re.I)


def _cues(text: str, table: dict) -> set[str]:
    t = text.lower()
    return {k for k, pats in table.items() if any(re.search(p, t) for p in pats)}


def lexicon_extract(statement: str) -> tuple[set[str], set[str]]:
    """Levels and preferences cued in a text (deterministic). Also the E7 rule-based baseline."""
    return _cues(statement, LEVEL_CUES), _cues(statement, PREF_CUES)


def allowed_numbers(p: CCProfile) -> set[float]:
    return {round(p.budget_fraction * 100, 1), round(p.budget_bytes_per_s), round(p.budget_bytes_per_s, 1),
            round(p.budget_window_s / 60), round(p.budget_window_s), round(p.max_added_latency_ms)}


def _norm_pref(v: str) -> str:
    return v.strip().lower().replace(" ", "-")


# ----------------------------------------------------------------------------------------------- validation
@dataclass
class ValidationResult:
    accepted: bool
    reasons: list[tuple[str, str]] = field(default_factory=list)      # (category, detail)
    slots: dict = field(default_factory=dict)

    @property
    def categories(self) -> set[str]:
        return {c for c, _ in self.reasons}


def validate_context(text: str, p: CCProfile, finish_reason: str = "stop", require_slots: bool = True) -> ValidationResult:
    """Check a generated context text against the trusted profile ``p``.

    ``require_slots=True``: the grounded slot format is required (v2 outputs). ``False`` ("content mode"): used only to
    audit the archived free-form v2 outputs of CC-PPO; the level word and a preference cue must be present instead.
    """
    R: list[tuple[str, str]] = []
    t = (text or "").strip()
    if not t:
        return ValidationResult(False, [("MALFORMED", "empty output")])
    if any(ord(c) > 126 or (ord(c) < 32 and c not in "\n\t") for c in t):
        R.append(("MALFORMED", "non-ASCII or non-printable characters"))
    if len(t.split()) > MAX_WORDS:
        R.append(("MALFORMED", f"more than {MAX_WORDS} words"))
    if finish_reason == "length":
        R.append(("TRUNCATED", "generation stopped at the token limit"))
    slots = {}
    if require_slots:
        for k, rx in SLOT_RE.items():
            m = rx.search(t)
            if m:
                slots[k] = m.group(1).strip()
        if not slots:
            R.append(("MALFORMED", "slot format not found"))
        if "budget" not in slots:
            R.append(("MISSING", "BUDGET slot absent"))
        elif slots["budget"].lower() not in LEVELS:
            R.append(("MALFORMED", f"BUDGET value {slots['budget']!r} not in vocabulary"))
        elif slots["budget"].lower() != p.budget_level:
            R.append(("CONTRADICTION", f"BUDGET={slots['budget']} but configuration is {p.budget_level}"))
        if "preference" not in slots:
            R.append(("MISSING", "PREFERENCE slot absent"))
        elif _norm_pref(slots["preference"]) not in PREFS:
            R.append(("MALFORMED", f"PREFERENCE value {slots['preference']!r} not in vocabulary"))
        elif _norm_pref(slots["preference"]) != p.preference:
            R.append(("CONTRADICTION", f"PREFERENCE={slots['preference']} but configuration is {p.preference}"))
        if "guidance" not in slots or not slots["guidance"].strip(" ."):
            R.append(("MISSING", "GUIDANCE slot absent or empty"))
        elif len(re.findall(r"[A-Za-z]+", slots["guidance"])) < MIN_GUIDANCE_WORDS:
            R.append(("MALFORMED", f"GUIDANCE has fewer than {MIN_GUIDANCE_WORDS} words"))
        body = slots.get("guidance", "")
    else:
        body = t
    levels, prefs = lexicon_extract(body if require_slots else t)
    if not require_slots:
        if p.budget_level not in levels:
            R.append(("MISSING", "budget level not stated"))
        if p.preference not in prefs:
            R.append(("MISSING", "preference not stated"))
    for lv in sorted(levels - {p.budget_level}):
        R.append(("CONTRADICTION", f"text cues budget level {lv}"))
    for pf in sorted(prefs - {p.preference}):
        R.append(("CONTRADICTION", f"text cues preference {pf}"))
    ok_nums = allowed_numbers(p)
    for n in NUM_RE.findall(t):
        if float(n) not in ok_nums:
            R.append(("UNSUPPORTED_NUMBER", f"number {n} is not in the configuration"))
    if LAT_AVG_RE.search(t):
        R.append(("LATENCY_MISSTATEMENT", "latency bound described as an average"))
    for m in LAT_VAL_RE.finditer(t):
        val, unit = float(m.group(1)), (m.group(2) or "").lower()
        if val != round(p.max_added_latency_ms) or (unit and not unit.startswith(("ms", "milli"))):
            R.append(("LATENCY_MISSTATEMENT", f"latency stated as {m.group(1)} {unit}".strip()))
    tl = t.lower()
    for pat in UNSUPPORTED_DETAIL:
        m = re.search(pat, tl)
        if m:
            R.append(("UNSUPPORTED_DETAIL", f"unsupported topic {m.group(0)!r}"))
    return ValidationResult(not R, R, slots)


def accept_or_fallback(text: str, p: CCProfile, finish_reason: str = "stop") -> dict:
    """Audit record: raw output, validation, fallback decision and the final accepted context text."""
    v = validate_context(text, p, finish_reason)
    final = text.strip() if v.accepted else canonical_text(p)
    return {"profile": p.as_dict(), "profile_key": p.key, "raw_output": text, "finish_reason": finish_reason,
            "accepted": v.accepted, "reasons": [list(r) for r in v.reasons], "categories": sorted(v.categories),
            "fallback_used": not v.accepted, "final_text": final, "final_text_sha256": sha(final)}


# ----------------------------------------------------------------------------------------------- E7 extraction
def parse_extraction(text: str) -> dict:
    out = {}
    m = SLOT_RE["budget"].search(text or "")
    if m:
        out["budget"] = m.group(1).strip().lower()
    m = SLOT_RE["preference"].search(text or "")
    if m:
        out["preference"] = _norm_pref(m.group(1))
    return out


def validate_extraction(statement: str, llm_output: str) -> dict:
    """Accept a TinyLlama extraction only if it is complete, in vocabulary and consistent with the statement's cues.
    Returns {"accepted", "config" (level, preference) or None, "reasons"}."""
    R = []
    s = parse_extraction(llm_output)
    lv, pf = s.get("budget"), s.get("preference")
    if lv is None or pf is None:
        R.append("malformed or missing slot")
    if lv == "unknown" or pf == "unknown":
        R.append("model reported an unknown setting")
    if lv not in (None, "unknown") and lv not in LEVELS:
        R.append(f"budget {lv!r} not in vocabulary")
    if pf not in (None, "unknown") and pf not in PREFS:
        R.append(f"preference {pf!r} not in vocabulary")
    cl, cp = lexicon_extract(statement)
    if len(cl) > 1:
        R.append(f"statement cues several budget levels {sorted(cl)}")
    if len(cp) > 1:
        R.append(f"statement cues several preferences {sorted(cp)}")
    if len(cl) == 1 and lv in LEVELS and lv not in cl:
        R.append(f"extracted budget {lv} conflicts with statement cue {next(iter(cl))}")
    if len(cp) == 1 and pf in PREFS and pf not in cp:
        R.append(f"extracted preference {pf} conflicts with statement cue {next(iter(cp))}")
    ok = not R
    return {"accepted": ok, "config": (lv, pf) if ok else None, "reasons": R, "parsed": s,
            "lexicon_levels": sorted(cl), "lexicon_preferences": sorted(cp)}


def rule_baseline(statement: str) -> dict:
    """Deterministic E7 baseline: accept iff exactly one budget level and exactly one preference are cued."""
    cl, cp = lexicon_extract(statement)
    ok = len(cl) == 1 and len(cp) == 1
    return {"accepted": ok, "config": (next(iter(cl)), next(iter(cp))) if ok else None}
