"""Output-path restrictions and reproducible manual promotion for verify_device_macs.py.

Identifiers are SYNTHETIC (02:00:... MACs, RFC 5737 192.0.2.0/24 addresses). Path tests use a
throwaway git repository under tmp_path, so nothing is written into the project. Tests that
read the real private draft skip when it is absent and never print its contents.
"""
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

import verify_device_macs as v
from traffic.preprocessing import PrivateMappingError, merge_private_mappings
from traffic.privacy import PrivacyError, redact

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "05_Experiments/configs"
REAL_DRAFT = CONFIGS / "private/device_mappings.draft.yaml"
REAL_ACCEPTED = CONFIGS / "private/device_mappings.yaml"
SYN_A, SYN_B = "02:00:00:00:00:0a", "02:00:00:00:00:0b"
IP5, IP7 = "192.0.2.5", "192.0.2.7"

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


@pytest.fixture
def fake_repo(tmp_path):
    """Minimal git repo with the project's private directories git-ignored."""
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    (r / ".gitignore").write_text("07_Documentation/validation/private/\n05_Experiments/configs/private/\n")
    for d in (v.VALIDATION_PRIVATE_REL, v.CONFIG_PRIVATE_REL, Path("07_Documentation/validation")):
        (r / d).mkdir(parents=True, exist_ok=True)
    return r


def _accepted(repo):
    return {(repo / v.CONFIG_PRIVATE_REL / "device_mappings.yaml").resolve()}


# ============================================================== Fix 1: normal verification --out
@needs_git
@pytest.mark.parametrize("rel", [
    "05_Experiments/configs/private/device_mappings.yaml",        # accepted mapping
    "05_Experiments/configs/private/device_mappings.draft.yaml",  # bootstrap draft
    "05_Experiments/configs/private/evidence.json",               # private, but wrong directory
    "07_Documentation/validation/private/device_mappings.yaml",   # accepted-mapping name, non-json
    "07_Documentation/validation/private/x.draft.yaml",
    "07_Documentation/validation/private/remote_holdout_mac_audit.md",
    "07_Documentation/validation/private/mac_verification.bindings_cache.json",
    "07_Documentation/validation/private/../mac_verification.json",  # traversal to public dir
    "07_Documentation/validation/mac_verification.json",            # public dir
])
def test_verify_out_refuses(fake_repo, rel):
    with pytest.raises(PrivacyError):
        v.validate_verify_out(fake_repo / rel, fake_repo, _accepted(fake_repo))


@needs_git
def test_verify_out_accepts_private_json(fake_repo):
    target = fake_repo / v.VALIDATION_PRIVATE_REL / "mac_verification.json"
    out, cache = v.validate_verify_out(target, fake_repo, _accepted(fake_repo))
    assert out == target.resolve()
    assert cache.name == "mac_verification.bindings_cache.json" and cache.parent == out.parent
    assert not out.exists() and not cache.exists()          # validation writes nothing


def test_real_repo_verify_out_rules():
    acc = v._accepted_paths(v.PIPELINE_CONFIGS)
    for bad in (REAL_ACCEPTED, REAL_DRAFT):
        with pytest.raises(PrivacyError):
            v.validate_verify_out(bad, REPO, acc)
    out, _ = v.validate_verify_out(v.DEFAULT_OUT, REPO, acc)   # default still valid
    assert out == v.DEFAULT_OUT.resolve()


def test_verify_main_refuses_accepted_mapping_before_reading(tmp_path):
    script = tmp_path / "official.sh"
    script.write_text(f'INPUT_PCAP="$SIGNATURES_BASE_DIR/d/wlan1/d.wlan1.local.pcap"\nDEVICE_IP="{IP5}"\n')
    before = REAL_ACCEPTED.read_bytes() if REAL_ACCEPTED.exists() else None
    with pytest.raises(PrivacyError):
        v.main([str(script), "--out", str(REAL_ACCEPTED)])
    assert (REAL_ACCEPTED.read_bytes() if REAL_ACCEPTED.exists() else None) == before


# ============================================================== Fix 2: bootstrap --draft-out
@needs_git
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("rel", [
    "07_Documentation/validation/private/mac_verification.json",
    "07_Documentation/validation/private/remote_holdout_mac_audit.md",
    "07_Documentation/validation/private/mac_verification.bindings_cache.json",
    "07_Documentation/validation/private/x.draft.yaml",           # right suffix, wrong directory
    "05_Experiments/configs/private/device_mappings.yaml",
    "05_Experiments/configs/private/mac_verification.json",
    "05_Experiments/configs/private/remote_holdout_mac_audit.md",
    "05_Experiments/configs/private/mac_verification.bindings_cache.json",
    "05_Experiments/configs/private/notes.yaml",                  # missing .draft.yaml suffix
    "05_Experiments/configs/private/../draft.draft.yaml",         # traversal
])
def test_draft_out_refuses_protected_paths_even_with_overwrite(fake_repo, rel, overwrite):
    target = fake_repo / rel
    if target.parent.is_dir():
        target.write_text("draft: true\nmappings: {}\n")          # existing file, looks like a draft
    before = target.read_bytes() if target.exists() else None
    with pytest.raises(PrivacyError):
        v.validate_draft_out(target, overwrite, fake_repo, _accepted(fake_repo))
    assert (target.read_bytes() if target.exists() else None) == before


@needs_git
def test_draft_overwrite_only_when_requested(fake_repo):
    draft = fake_repo / v.CONFIG_PRIVATE_REL / "device_mappings.draft.yaml"
    assert v.validate_draft_out(draft, False, fake_repo, _accepted(fake_repo)) == draft.resolve()  # new file
    draft.write_text("draft: true\nmappings: {}\n")
    with pytest.raises(PrivacyError, match="--overwrite"):
        v.validate_draft_out(draft, False, fake_repo, _accepted(fake_repo))
    assert v.validate_draft_out(draft, True, fake_repo, _accepted(fake_repo)) == draft.resolve()
    draft.write_text("mappings: {}\n")                            # .draft.yaml but not a draft
    with pytest.raises(PrivacyError, match="not a bootstrap draft"):
        v.validate_draft_out(draft, True, fake_repo, _accepted(fake_repo))


def test_bootstrap_main_refuses_evidence_targets_before_reading(tmp_path):
    script = tmp_path / "official.sh"
    script.write_text(f'INPUT_PCAP="$SIGNATURES_BASE_DIR/d/wlan1/d.wlan1.local.pcap"\nDEVICE_IP="{IP5}"\n')
    for rel in ("07_Documentation/validation/private/mac_verification.json",
                "07_Documentation/validation/private/remote_holdout_mac_audit.md"):
        target = REPO / rel
        before = target.read_bytes() if target.exists() else None
        with pytest.raises(PrivacyError):
            v.main([str(script), "--bootstrap", "--overwrite", "--draft-out", str(target)])
        assert (target.read_bytes() if target.exists() else None) == before


# ============================================================== Fix 3: reproducible promotion
def test_fill_public_evidence():
    tpl = "DEVICE_IP <IP> (line 5; also remote 6, public <IP> 7)"
    filled = v.fill_public_evidence(tpl, {5: IP5, 6: "192.0.2.6", 7: IP7})
    assert filled == f"DEVICE_IP {IP5} (line 5; also remote 6, public {IP7} 7)" and redact(filled) == tpl
    assert v.fill_public_evidence(tpl, {5: IP5}) is None                    # line 7 unknown
    assert v.fill_public_evidence("only phone <MAC> (line 5)", {5: IP5}) is None
    assert v.fill_public_evidence("DEVICE_IP <IP> without a line", {5: IP5}) is None


def _rows():
    P = "evaluation-datasets/{s}/standalone/{d}/wlan1/{d}.wlan1.{t}.pcap"
    own = P.format(s="local-phone", d="dev-a", t="local")
    other_src = P.format(s="ifttt", d="dev-b", t="ifttt")
    other = P.format(s="local-phone", d="dev-b", t="local")
    rows = [{"line": 5, "role": "device", "dataset_pcap": own, "dataset_device": "dev-a", "bound_mac": SYN_A,
             "bound_share": 1.0, "bound_frames": 9, "device_ip": IP5, "side": "DEVICE SIDE"},
            {"line": 7, "role": "device", "dataset_pcap": other_src, "dataset_device": "dev-b", "bound_mac": SYN_B,
             "bound_share": 1.0, "bound_frames": 4, "device_ip": IP7, "side": None}]
    return own, other, rows


def test_bootstrap_evidence_redacts_to_public_template():
    own, other, rows = _rows()
    public = {own: "DEVICE SIDE DEVICE_IP <IP> (line 5)",
              other: "DEVICE_IP <IP> in ifttt capture (line 7); local entry is phone side only"}
    cands, _ = v.bootstrap_candidates([own, other], rows, public)
    for p, c in cands.items():
        assert c["public_evidence_match"] is True
        assert redact(c["mac_official_evidence"]) == public[p]
        assert c["bootstrap_evidence"] and c["review_status"] == "pending_manual_review"
    # a template that cites none of the candidate's rows is not trusted
    cands, _ = v.bootstrap_candidates([own], rows, {own: "DEVICE_IP <IP> (line 7)"})
    assert cands[own]["public_evidence_match"] is False
    assert cands[own]["mac_official_evidence"] == cands[own]["bootstrap_evidence"]


def test_promoted_candidate_passes_loader_and_tampering_fails(tmp_path):
    own, other, rows = _rows()
    tpl = "DEVICE SIDE DEVICE_IP <IP> (line 5)"
    cands, _ = v.bootstrap_candidates([own], rows, {own: tpl})
    promoted = {own: {k: cands[own][k] for k in ("device_mac", "mac_official_evidence")}}  # manual copy
    priv = tmp_path / "05_Experiments/configs/private/device_mappings.yaml"
    priv.parent.mkdir(parents=True)
    priv.write_text(yaml.safe_dump({"mappings": promoted}), encoding="utf-8")
    pub = {"private_mappings": "05_Experiments/configs/private/device_mappings.yaml",
           "captures": [{"pcap": own, "mac_verified": True, "mac_verification": "verified_same_capture",
                         "mac_official_evidence_public": tpl, "mac_evidence": "e"}]}
    c = merge_private_mappings(pub, base=tmp_path)["captures"][0]
    assert c["device_mac"] == SYN_A and redact(c["mac_official_evidence"]) == tpl
    promoted[own]["mac_official_evidence"] = f"DEVICE_IP {IP5} (line 6)"   # consistency check still active
    priv.write_text(yaml.safe_dump({"mappings": promoted}), encoding="utf-8")
    with pytest.raises(PrivateMappingError, match="does not match"):
        merge_private_mappings(pub, base=tmp_path)


def test_candidates_never_auto_accepted():
    own, other, rows = _rows()
    cands, _ = v.bootstrap_candidates([own, other], rows, {})
    for c in cands.values():
        assert c["candidate_status"].startswith("candidate_")
        assert c["review_status"] == "pending_manual_review"
        assert not {"mac_verified", "mac_verification", "accepted"} & set(c)


# ============================================================== real private draft (skips if absent)
need_draft = pytest.mark.skipif(not (REAL_DRAFT.exists() and REAL_ACCEPTED.exists()),
                                reason="private draft / accepted mapping not present")


def _real_draft():
    return yaml.safe_load(REAL_DRAFT.read_text(encoding="utf-8"))


def _public_captures():
    return {c["pcap"]: c for p in v.PIPELINE_CONFIGS
            for c in yaml.safe_load(p.read_text(encoding="utf-8"))["captures"]}


@need_draft
def test_real_draft_every_candidate_matches_public_evidence():
    d, pub = _real_draft(), _public_captures()
    assert d["draft"] is True and d["mappings"]
    for p, c in d["mappings"].items():
        assert c["public_evidence_match"] is True
        assert redact(c["mac_official_evidence"]) == pub[p]["mac_official_evidence_public"]


@need_draft
def test_real_draft_promotion_passes_loader(tmp_path):
    d = _real_draft()
    promoted = {p: {k: c[k] for k in ("device_mac", "mac_official_evidence")} for p, c in d["mappings"].items()}
    priv = tmp_path / "05_Experiments/configs/private/device_mappings.yaml"
    priv.parent.mkdir(parents=True)
    priv.write_text(yaml.safe_dump({"mappings": promoted}), encoding="utf-8")
    accepted = yaml.safe_load(REAL_ACCEPTED.read_text(encoding="utf-8"))["mappings"]
    for cfg_path in v.PIPELINE_CONFIGS:
        pub = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        sub = dict(pub, captures=[c for c in pub["captures"] if c["pcap"] in promoted])
        merged = merge_private_mappings(sub, base=tmp_path)["captures"]
        assert len(merged) == len(sub["captures"])
        assert all(m["device_mac"].lower() == accepted[m["pcap"]]["device_mac"].lower() for m in merged)


@need_draft
def test_real_draft_has_no_acceptance_and_keeps_conflict_unresolved():
    d = _real_draft()
    assert all(c["candidate_status"].startswith("candidate_") and c["review_status"] == "pending_manual_review"
               and not {"mac_verified", "mac_verification", "accepted"} & set(c) for c in d["mappings"].values())
    wemo = [p for p in d["no_candidate"] if p.split("/")[3] == "wemo-insight-plug"]
    assert len(wemo) == 1 and "conflict" in d["no_candidate"][wemo[0]]
    assert not any(p.split("/")[3] == "wemo-insight-plug" for p in d["mappings"])
