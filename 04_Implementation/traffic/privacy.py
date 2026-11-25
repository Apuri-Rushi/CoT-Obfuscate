"""Shared privacy helpers for the public/private artifact separation.

* ``redact``            — mask MAC / IPv4 / partial-octet strings (used for public evidence text)
* ``find_identifiers``  — leak detector for text that is about to be published
* ``private_identifiers`` — identifiers recorded in the git-ignored private files (read at run
                          time, so no real identifier is ever written into public code/tests)
* ``check_private_output`` — refuse to write full evidence outside the private directories
"""
from __future__ import annotations

import ipaddress
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PRIVATE_CONFIG_DIR = Path("05_Experiments/configs/private")
PRIVATE_VALIDATION_DIR = Path("07_Documentation/validation/private")
PRIVATE_DIRS = (PRIVATE_CONFIG_DIR, PRIVATE_VALIDATION_DIR)

MAC_SEP_RE = re.compile(r"\b[0-9a-fA-F]{2}(?:[:-][0-9a-fA-F]{2}){5}\b")
MAC_DOT_RE = re.compile(r"\b[0-9a-fA-F]{4}\.[0-9a-fA-F]{4}\.[0-9a-fA-F]{4}\b")
MAC_BARE_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{12}(?![0-9a-fA-F])")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
OCTET_RE = re.compile(r"(?<![\w.])\.\d{1,3}(?![\w.])")
_IPV6_CANDIDATE_RE = re.compile(r"[0-9A-Fa-f:]*:[0-9A-Fa-f:]*:[0-9A-Fa-f:]*")


class PrivacyError(RuntimeError):
    """Publishing or writing would expose private identifiers."""


def redact(text: str) -> str:
    """Mask MAC addresses, IPv4 addresses and isolated partial octets (e.g. ' .159 ')."""
    text = MAC_SEP_RE.sub("<MAC>", text)
    text = IPV4_RE.sub("<IP>", text)
    return re.sub(r"(?<=\s)\.\d{1,3}(?=\s)", "<IP>", text)


def _ipv6(text: str) -> list[str]:
    out = []
    for tok in _IPV6_CANDIDATE_RE.findall(text):
        tok = tok.strip(":") if tok.count("::") == 0 else tok
        if "::" not in tok and tok.count(":") < 7:
            continue                                  # avoids times such as 12:34:56
        try:
            ipaddress.IPv6Address(tok)
            out.append(tok)
        except ValueError:
            pass
    return out


def find_identifiers(text: str, known: set[str] | frozenset[str] = frozenset(), *,
                     bare_mac: bool = True) -> dict[str, int]:
    """Count identifier-shaped strings and known private identifiers in ``text``.

    ``bare_mac`` flags any isolated 12-hex-digit token (MAC without separators); turn it off
    only for text that legitimately contains such tokens. Hashes (40/64 hex digits) are not
    matched because the token must be exactly 12 digits long.
    """
    low = text.lower()
    hits = {
        "mac": len(MAC_SEP_RE.findall(text)) + len(MAC_DOT_RE.findall(text)),
        "mac_bare": len(MAC_BARE_RE.findall(text)) if bare_mac else 0,
        "ipv4": len(IPV4_RE.findall(text)),
        "ipv6": len(_ipv6(text)),
        "partial_octet": len(OCTET_RE.findall(text)),
        "known_private": sum(1 for k in known if k and k.lower() in low),
    }
    return {k: v for k, v in hits.items() if v}


def private_identifiers(repo: Path = REPO_ROOT) -> set[str]:
    """MACs (with and without separators), IPs, DHCP hostnames and vendor classes recorded in
    the private files. Empty set if the private files are absent."""
    files = [p for d in PRIVATE_DIRS for p in sorted((repo / d).glob("*")) if p.is_file()]
    ids: set[str] = set()
    for p in files:
        try:
            t = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for m in MAC_SEP_RE.findall(t):
            ids.add(m.lower())
            ids.add(re.sub(r"[:-]", "", m.lower()))
        ids |= set(IPV4_RE.findall(t))
        ids |= set(re.findall(r"DHCP hostname `([^`]+)`", t))
        ids |= set(re.findall(r"vendor class `([^`]+)`", t))
        ids |= set(re.findall(r'"hostname":\s*"([^"]+)"', t))
    return {i for i in ids if i}


def git_check_ignore(path: Path, repo: Path = REPO_ROOT) -> bool:
    """True if git ignores ``path``. Raises if git fails (return codes other than 0/1)."""
    r = subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", str(path)],
                       capture_output=True, text=True)
    if r.returncode not in (0, 1):
        raise PrivacyError(f"git check-ignore failed (rc={r.returncode}): {r.stderr.strip()}")
    return r.returncode == 0


def check_private_output(path: str | Path, repo: Path = REPO_ROOT) -> Path:
    """Validate a path that will receive full (unredacted) evidence.

    It must resolve inside one of ``PRIVATE_DIRS`` under ``repo`` and be git-ignored.
    Returns the resolved path; raises ``PrivacyError`` otherwise.
    """
    p = Path(path)
    p = (p if p.is_absolute() else Path.cwd() / p).resolve()
    allowed = [(repo / d).resolve() for d in PRIVATE_DIRS]
    if not any(p == a or a in p.parents for a in allowed):
        raise PrivacyError(
            f"refusing to write private evidence to {p}: path must be inside one of "
            f"{[str(d) for d in PRIVATE_DIRS]}")
    if not git_check_ignore(p.relative_to(repo.resolve()), repo):
        raise PrivacyError(f"refusing to write private evidence to {p}: path is not git-ignored")
    return p
