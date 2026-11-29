"""Labelled-by-construction corruptions of valid grounded context texts (validator implementation check, Stage 1).

Every corruption type is applied to the canonical text of each of the 9 profiles. The expected validator outcome is
REJECT; the expected category is recorded. Because the corruptions and the validator were written by the same author,
recall on this suite verifies the IMPLEMENTATION of the rules; it does not estimate recall on real TinyLlama errors
(that is measured on author-labelled real outputs).

Valid variants (expected ACCEPT) are hand-written rephrasings that stay within the configuration.
"""
from __future__ import annotations

from .grounded import canonical_text
from .profiles import LEVELS, PREFERENCES, CCProfile

DETAILS = ("It runs on Linux kernel 4.15.", "It also blocks DDoS attacks.", "Traffic is protected with AES encryption.",
           "The service costs 5 dollars per month.", "Packet size is fixed at 512 bytes.",
           "Bandwidth is capped at 2 Mbps.", "The router forwards traffic to a cloud server.",
           "Compression reduces the overhead.", "It uses a VPN tunnel.")
OTHER_PREF_SENTENCE = {"privacy-first": "Privacy comes first, whatever the overhead.",
                       "balanced": "Weigh each byte against its privacy gain.",
                       "utility-first": "Use cover traffic sparingly."}
TYPES = {"wrong_budget_slot": "CONTRADICTION", "wrong_preference_slot": "CONTRADICTION",
         "wrong_budget_number": "UNSUPPORTED_NUMBER", "wrong_latency_value": "LATENCY_MISSTATEMENT",
         "latency_as_average": "LATENCY_MISSTATEMENT", "hallucinated_detail": "UNSUPPORTED_DETAIL",
         "contradictory_preference": "CONTRADICTION", "truncated": "TRUNCATED", "malformed": "MALFORMED",
         "missing_preference": "MISSING"}


def corrupt(p: CCProfile, kind: str, i: int) -> tuple[str, str]:
    """Return (text, finish_reason) of corruption ``kind`` applied to the canonical text of ``p`` (i: profile index)."""
    t = canonical_text(p)
    other_lv = [lv for lv in LEVELS if lv != p.budget_level][i % 2]
    other_pf = [pf for pf in PREFERENCES if pf != p.preference][i % 2]
    if kind == "wrong_budget_slot":
        return t.replace(f"BUDGET={p.budget_level}", f"BUDGET={other_lv}"), "stop"
    if kind == "wrong_preference_slot":
        return t.replace(f"PREFERENCE={p.preference}", f"PREFERENCE={other_pf}"), "stop"
    if kind == "wrong_budget_number":
        return t.replace(f"{p.budget_bytes_per_s:.0f} bytes", f"{round(p.budget_bytes_per_s * 1.5 + 7)} bytes"), "stop"
    if kind == "wrong_latency_value":
        return t + f" Added latency may reach {200 + 50 * i} ms.", "stop"
    if kind == "latency_as_average":
        return t + f" The average added latency is {p.max_added_latency_ms:.0f} ms.", "stop"
    if kind == "hallucinated_detail":
        return t + " " + DETAILS[i % len(DETAILS)], "stop"
    if kind == "contradictory_preference":
        return t + " " + OTHER_PREF_SENTENCE[other_pf], "stop"
    if kind == "truncated":
        return t[: int(len(t) * 0.6)], "length"
    if kind == "malformed":
        return (t.replace("BUDGET=", "").replace("PREFERENCE=", "").replace("GUIDANCE=", "") if i % 2 == 0
                else "B#D%GET::" + p.budget_level.upper() + " \x07 éé ### ;;"), "stop"
    if kind == "missing_preference":
        return t.replace(f"PREFERENCE={p.preference}; ", ""), "stop"
    raise ValueError(kind)


VALID_GUIDANCE = {"privacy-first": ("Use cover traffic freely within {b} bytes per second over {w} minutes to hide activity.",
                                    "Privacy first: hide device activity using padding, jitter and dummy packets."),
                  "balanced": ("Spend cover traffic within {b} bytes per second only when it is justified by a privacy gain.",
                               "Keep a balanced trade-off and add at most {lat} ms of latency per packet."),
                  "utility-first": ("Use cover traffic sparingly and stay below {b} bytes per second over {w} minutes.",
                                    "Cover traffic is costly; keep added latency under the {lat} ms maximum.")}


def valid_variants(p: CCProfile) -> list[str]:
    out = []
    for g in VALID_GUIDANCE[p.preference]:
        g = g.format(b=f"{p.budget_bytes_per_s:.0f}", w=f"{p.budget_window_s / 60:.0f}", lat=f"{p.max_added_latency_ms:.0f}")
        out.append(f"BUDGET={p.budget_level}; PREFERENCE={p.preference}; GUIDANCE={g}")
    return [canonical_text(p)] + out
