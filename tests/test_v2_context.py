"""LLM-CC-PPO v2 Stage 1: grounded prompt, deterministic validator, fallback, corruption suite, E7 extraction."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_Implementation"))

from context.corruptions import TYPES, corrupt, valid_variants  # noqa: E402
from context.grounded import (CATEGORIES, accept_or_fallback, canonical_text, config_block, grounded_messages,  # noqa: E402
                              lexicon_extract, rule_baseline, validate_context, validate_extraction)
from context.profiles import all_profiles  # noqa: E402

P = all_profiles(215.5)
BY = {p.key: p for p in P}


def test_prompt_contains_only_configuration_facts():
    for p in P:
        block = config_block(p)
        assert p.budget_level in block and p.preference in block and f"{p.budget_bytes_per_s:.0f}" in block
        assert "maximum, not an average" in block
        for forbidden in ("device", "label", "capture", "test", "attacker"):
            assert forbidden not in block.lower()
        assert grounded_messages(p)[1]["content"] == block


@pytest.mark.parametrize("p", P, ids=lambda p: p.key)
def test_canonical_and_valid_variants_are_accepted(p):
    for t in valid_variants(p):
        v = validate_context(t, p)
        assert v.accepted, (t, v.reasons)


@pytest.mark.parametrize("kind", list(TYPES))
def test_every_corruption_is_rejected_with_expected_category(kind):
    for i, p in enumerate(P):
        txt, fin = corrupt(p, kind, i)
        v = validate_context(txt, p, fin)
        assert not v.accepted and TYPES[kind] in v.categories, (kind, p.key, txt, v.reasons)


def test_fallback_is_deterministic_and_audited():
    p = BY["tight/privacy-first"]
    bad = "BUDGET=tight; PREFERENCE=privacy-first; GUIDANCE=Runs on Linux kernel 4.15 with 2 Mbps."
    a, b = accept_or_fallback(bad, p), accept_or_fallback(bad, p)
    assert a == b and a["fallback_used"] and not a["accepted"] and a["final_text"] == canonical_text(p)
    assert {"UNSUPPORTED_DETAIL", "UNSUPPORTED_NUMBER"} <= set(a["categories"])
    for k in ("profile", "raw_output", "reasons", "final_text", "final_text_sha256", "finish_reason"):
        assert k in a
    good = accept_or_fallback(canonical_text(p), p)
    assert good["accepted"] and not good["fallback_used"] and good["final_text"] == canonical_text(p)


def test_real_archived_failure_modes_are_flagged_in_content_mode():
    """Texts copied from the archived CC-PPO v2 outputs (cc_context_v2.json)."""
    cases = [("generous/privacy-first", "Operating system: Linux (kernel version 4.15.0) Traffic type: DDOS Bandwidth "
              "budget: 100% of reference dummy-traffic rate, 216 bytes/s average over 10 minutes", "UNSUPPORTED_DETAIL"),
             ("tight/balanced", "Operator Preference: Balanced: Every byte of cover traffic must be justified by a privacy "
              "gain. Maximum added latency per packet: 50 ms.", "MISSING"),
             ("moderate/utility-first", "a moderate bandwidth budget of 50% of the reference dummy-traffic rate, with an "
              "average latency of 108 bytes per second over 10 minutes. utility first", "LATENCY_MISSTATEMENT")]
    for k, t, cat in cases:
        v = validate_context(t, BY[k], require_slots=False)
        assert not v.accepted and cat in v.categories, (k, v.reasons)


def test_slot_values_outside_vocabulary_are_malformed_and_wrong_values_contradict():
    p = BY["tight/utility-first"]
    v = validate_context("BUDGET=tihrt; PREFERENCE=utility-first; GUIDANCE=Use cover traffic sparingly.", p)
    assert "MALFORMED" in v.categories
    v = validate_context("BUDGET=tight; PREFERENCE=Latency guarantee; GUIDANCE=Use cover traffic sparingly.", p)
    assert "MALFORMED" in v.categories
    v = validate_context("BUDGET=generous; PREFERENCE=utility-first; GUIDANCE=Use cover traffic sparingly.", p)
    assert "CONTRADICTION" in v.categories
    v = validate_context("BUDGET=tight; PREFERENCE=utility-first; GUIDANCE=Mechanisms:", p)
    assert "MALFORMED" in v.categories and not v.accepted


def test_validator_uses_only_known_categories_and_is_deterministic():
    rng = np.random.default_rng(0)
    words = "BUDGET= PREFERENCE= GUIDANCE= tight moderate generous privacy-first balanced utility-first 54 108 216 " \
            "50 ms latency average bytes per second Linux sparingly justified ; .".split()
    for _ in range(300):
        p = P[int(rng.integers(len(P)))]
        t = " ".join(rng.choice(words, size=int(rng.integers(0, 25))))
        a, b = validate_context(t, p), validate_context(t, p)
        assert a.reasons == b.reasons and a.categories <= set(CATEGORIES)


def test_e7_extraction_rejects_unknown_conflicting_and_malformed():
    s = "Privacy comes first for me; I can spend about a quarter of the reference rate."
    ok = validate_extraction(s, "BUDGET=tight; PREFERENCE=privacy-first")
    assert ok["accepted"] and ok["config"] == ("tight", "privacy-first")
    assert not validate_extraction(s, "BUDGET=generous; PREFERENCE=privacy-first")["accepted"]      # conflicts with cue
    assert not validate_extraction(s, "BUDGET=unknown; PREFERENCE=privacy-first")["accepted"]
    assert not validate_extraction(s, "The budget is tight.")["accepted"]
    both = "Use cover traffic sparingly but privacy comes first; budget is tight."
    assert not validate_extraction(both, "BUDGET=tight; PREFERENCE=privacy-first")["accepted"]       # contradictory
    # no lexical cue: the LLM extraction is accepted (this is where the LLM can add flexibility)
    free = "Hide what my gadgets do at all costs, within a quarter of the usual dummy-traffic rate."
    assert validate_extraction(free, "BUDGET=tight; PREFERENCE=privacy-first")["accepted"]


def test_rule_baseline_requires_exactly_one_cue_per_field():
    assert rule_baseline("Balanced, with a moderate budget.")["config"] == ("moderate", "balanced")
    assert rule_baseline("Balanced please.")["config"] is None
    lv, pf = lexicon_extract("A tight budget but a generous allowance, privacy first.")
    assert lv == {"tight", "generous"} and pf == {"privacy-first"}


def test_representation_metrics_on_synthetic_embeddings():
    from run_v2_context import detection, rep_metrics
    rng = np.random.default_rng(1)
    keys = [p.key for p in P]
    centres = {k: rng.normal(size=16) for k in keys}
    E = {k: {s: centres[k] + 0.01 * rng.normal(size=16) for s in range(10)} for k in keys}
    m = rep_metrics(E, keys, [0, 1, 2, 3, 4], [5, 6, 7, 8, 9], keys[:7], keys[7:])
    assert m["heldout_seed_identification"]["accuracy"] == 1.0 and m["heldout_seed_identification"]["n"] == 45
    assert m["within_profile_cosine"]["mean"] > 0.99
    d = detection([True, False, True, False], [True, True, False, False])
    assert d["recall"] == 0.5 and d["false_rejection_rate"] == 0.5 and d["n_erroneous"] == 2
