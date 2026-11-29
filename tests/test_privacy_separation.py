"""Public/private artifact separation (PingPong data-sharing agreement).

All identifiers in this file are SYNTHETIC: locally administered MACs (02:00:...) and RFC 5737 /
RFC 3849 documentation addresses (192.0.2.0/24, 2001:db8::/32). Real identifiers are never
written here: leak checks read the private files at run time.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import DEV_MAC, synthetic_config
from traffic.preprocessing import (PrivateMappingError, build_dataset, load_config,
                                   merge_private_mappings, resolve_private_mapping_path)
from traffic.privacy import (PrivacyError, check_private_output, find_identifiers,
                             git_check_ignore, private_identifiers, redact)

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "05_Experiments/configs"
PUBLIC_CONFIGS = [CONFIGS / "traffic_config.yaml", CONFIGS / "traffic_config_remote_holdout.yaml"]
PRIVATE_MAP = CONFIGS / "private/device_mappings.yaml"
PRIV_REL = "05_Experiments/configs/private/m.yaml"
SYN_MAC_A, SYN_MAC_B = "02:00:00:00:00:0a", "02:00:00:00:00:0b"
SYN_IP = "192.0.2.10"

need_private = pytest.mark.skipif(not PRIVATE_MAP.exists(), reason="private device mapping not present")


# ============================================================== helpers / fixtures
def _write_private(base: Path, mapping, rel=PRIV_REL, raw: str | None = None) -> Path:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(raw if raw is not None else yaml.safe_dump(mapping), encoding="utf-8")
    return p


def _split(base: Path, cfg: dict, rel=PRIV_REL, evidence="official line 1"):
    """Inline synthetic config -> (public cfg with relative pointer, private file path)."""
    mapping = {"mappings": {c["pcap"]: {"device_mac": c["device_mac"],
                                        "mac_official_evidence": evidence} for c in cfg["captures"]}}
    priv = _write_private(base, mapping, rel)
    pub = dict(cfg, private_mappings=rel)
    pub["captures"] = [{k: v for k, v in c.items() if k != "device_mac"} for c in cfg["captures"]]
    return pub, priv


@pytest.fixture
def split_cfg(synthetic_dataset, tmp_path):
    cfg = synthetic_config(synthetic_dataset["root"], tmp_path / "o")
    return (*_split(tmp_path, cfg), tmp_path, cfg)


def _two_capture_cfg(tmp_path):
    caps = [{"pcap": f"evaluation-datasets/local-phone/standalone/dev-{i}/wlan1/dev-{i}.wlan1.local.pcap",
             "mac_verified": True, "mac_verification": "verified_same_capture",
             "mac_evidence": f"e{i}"} for i in (1, 2)]
    priv = {"mappings": {caps[1]["pcap"]: {"device_mac": SYN_MAC_B, "mac_official_evidence": "L2"},
                         caps[0]["pcap"]: {"device_mac": SYN_MAC_A, "mac_official_evidence": "L1"}}}
    _write_private(tmp_path, priv)
    return {"seed": 1, "private_mappings": PRIV_REL, "captures": caps}


# ============================================================== 1. public configs
@pytest.mark.parametrize("cfg", PUBLIC_CONFIGS, ids=lambda p: p.name)
def test_public_configs_contain_no_identifiers(cfg):
    text = cfg.read_text(encoding="utf-8")
    assert not find_identifiers(text, private_identifiers(REPO))
    raw = yaml.safe_load(text)
    assert raw["private_mappings"] == "05_Experiments/configs/private/device_mappings.yaml"
    for c in raw["captures"]:
        assert "device_mac" not in c and "mac_official_evidence" not in c


# ============================================================== 2. loader: happy paths
def test_relative_private_path_resolves_against_base_not_cwd(split_cfg, monkeypatch, tmp_path_factory):
    pub, _, base, _ = split_cfg
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    c = merge_private_mappings(pub, base=base)["captures"][0]
    assert c["device_mac"] == DEV_MAC and c["mac_official_evidence"] == "official line 1"
    assert list(c)[:2] == ["pcap", "device_mac"]


def test_absolute_path_inside_private_dir_is_accepted(split_cfg):
    pub, priv, base, _ = split_cfg
    assert merge_private_mappings(dict(pub, private_mappings=str(priv)), base=base)["captures"]


def test_capture_and_key_order_preserved(tmp_path):
    merged = merge_private_mappings(_two_capture_cfg(tmp_path), base=tmp_path)
    assert [c["device_mac"] for c in merged["captures"]] == [SYN_MAC_A, SYN_MAC_B]
    assert list(merged["captures"][0]) == ["pcap", "device_mac", "mac_verified", "mac_verification",
                                           "mac_official_evidence", "mac_evidence"]


def test_load_config_reads_both_files(split_cfg):
    pub, _, base, _ = split_cfg
    p = base / "public.yaml"
    p.write_text(yaml.safe_dump(pub), encoding="utf-8")
    assert load_config(p, base=base)["captures"][0]["device_mac"] == DEV_MAC


# ============================================================== 3. loader: rejections
def test_missing_private_file_fails_clearly(split_cfg):
    pub, priv, base, _ = split_cfg
    priv.unlink()
    with pytest.raises(PrivateMappingError, match="private device-mapping file not found"):
        merge_private_mappings(pub, base=base)


@pytest.mark.parametrize("ref", [
    "05_Experiments/configs/private/../m.yaml",             # traversal out of private/
    "05_Experiments/configs/m.yaml",                         # sibling public dir
    "../outside/m.yaml",                                     # above the base
    "05_Experiments/configs/private",                        # the directory itself
    "",
])
def test_private_path_must_stay_inside_private_dir(split_cfg, ref):
    pub, _, base, _ = split_cfg
    with pytest.raises(PrivateMappingError):
        merge_private_mappings(dict(pub, private_mappings=ref), base=base)


def test_absolute_path_outside_private_dir_rejected(split_cfg, tmp_path_factory):
    pub, _, base, cfg = split_cfg
    other = tmp_path_factory.mktemp("other")
    _, outside = _split(other, cfg, rel="m.yaml")
    with pytest.raises(PrivateMappingError, match="must resolve inside"):
        resolve_private_mapping_path(outside, base)


def test_duplicate_yaml_keys_rejected(split_cfg):
    pub, priv, base, _ = split_cfg
    key = pub["captures"][0]["pcap"]
    priv.write_text(f"mappings:\n  {key}:\n    device_mac: '{SYN_MAC_A}'\n    mac_official_evidence: x\n"
                    f"  {key}:\n    device_mac: '{SYN_MAC_B}'\n    mac_official_evidence: y\n", encoding="utf-8")
    with pytest.raises(PrivateMappingError, match="duplicate key"):
        merge_private_mappings(pub, base=base)
    priv.write_text(f"mappings:\n  {key}:\n    device_mac: '{SYN_MAC_A}'\n    device_mac: '{SYN_MAC_B}'\n"
                    "    mac_official_evidence: x\n", encoding="utf-8")
    with pytest.raises(PrivateMappingError, match="duplicate key"):
        merge_private_mappings(pub, base=base)


def _entry_yaml(key, body):
    return f"mappings:\n  {key}:\n{body}"


@pytest.mark.parametrize("raw,match", [
    ("- a\n- b\n", "top level must be a mapping"),
    ("mappings: []\n", "non-empty mapping"),
    ("mappings: {}\n", "non-empty mapping"),
    ("other: 1\n", "non-empty mapping"),
    ("mappings: [\n", "invalid YAML"),
    ("ENTRY_STR", "must be a mapping"),
    ("ENTRY_NO_EVIDENCE", "lacks"),
    ("ENTRY_EMPTY_MAC", "lacks"),
    ("ENTRY_NUMERIC_MAC", "quote MAC"),
    ("ENTRY_BAD_MAC", "invalid device_mac"),
    ("draft: true\nmappings: {x: {device_mac: '02:00:00:00:00:0a', mac_official_evidence: y}}\n", "DRAFT"),
])
def test_malformed_private_files_rejected(split_cfg, raw, match):
    pub, priv, base, _ = split_cfg
    k = pub["captures"][0]["pcap"]
    raw = {
        "ENTRY_STR": f"mappings:\n  {k}: just-a-string\n",
        "ENTRY_NO_EVIDENCE": _entry_yaml(k, f"    device_mac: '{SYN_MAC_A}'\n"),
        "ENTRY_EMPTY_MAC": _entry_yaml(k, "    device_mac: ''\n    mac_official_evidence: x\n"),
        "ENTRY_NUMERIC_MAC": _entry_yaml(k, "    device_mac: 12:34:56:12:34:56\n    mac_official_evidence: x\n"),
        "ENTRY_BAD_MAC": _entry_yaml(k, "    device_mac: 'not-a-mac'\n    mac_official_evidence: x\n"),
    }.get(raw, raw)
    priv.write_text(raw, encoding="utf-8")
    with pytest.raises(PrivateMappingError, match=match):
        merge_private_mappings(pub, base=base)


def test_capture_without_private_entry_rejected(split_cfg):
    pub, priv, base, _ = split_cfg
    priv.write_text(yaml.safe_dump({"mappings": {"other.pcap": {"device_mac": SYN_MAC_A,
                                                                 "mac_official_evidence": "x"}}}),
                    encoding="utf-8")
    with pytest.raises(PrivateMappingError, match="have no entry"):
        merge_private_mappings(pub, base=base)


def test_missing_pointer_never_falls_back_to_inline(split_cfg):
    _, _, base, inline = split_cfg            # inline config carries device_mac
    with pytest.raises(PrivateMappingError, match="no 'private_mappings'"):
        merge_private_mappings(inline, base=base)
    assert merge_private_mappings(inline, base=base, allow_inline_for_tests=True) is inline
    bad = dict(inline, captures=[{k: v for k, v in c.items() if k != "device_mac"} for c in inline["captures"]])
    with pytest.raises(PrivateMappingError, match="lacks device_mac"):
        merge_private_mappings(bad, base=base, allow_inline_for_tests=True)


def test_load_config_has_no_inline_escape_hatch(split_cfg):
    _, _, base, inline = split_cfg
    p = base / "inline.yaml"
    p.write_text(yaml.safe_dump(inline), encoding="utf-8")
    with pytest.raises(PrivateMappingError, match="no 'private_mappings'"):
        load_config(p, base=base)


@pytest.mark.parametrize("field", ["device_mac", "mac_official_evidence"])
def test_inline_private_fields_rejected_with_pointer(split_cfg, field):
    pub, _, base, _ = split_cfg
    pub["captures"][0][field] = SYN_MAC_A if field == "device_mac" else "full evidence"
    with pytest.raises(PrivateMappingError, match="must not contain"):
        merge_private_mappings(pub, base=base)


def test_duplicate_capture_in_public_config_rejected(split_cfg):
    pub, _, base, _ = split_cfg
    pub["captures"] = pub["captures"] * 2
    with pytest.raises(PrivateMappingError, match="more than once"):
        merge_private_mappings(pub, base=base)


def test_public_evidence_cannot_override_private(split_cfg):
    pub, priv, base, inline = split_cfg
    _split(base, inline, evidence=f"DEVICE_IP {SYN_IP} (script line 7)")
    pub["captures"][0]["mac_official_evidence_public"] = "DEVICE_IP <IP> (script line 7)"
    c = merge_private_mappings(pub, base=base)["captures"][0]
    assert c["mac_official_evidence"] == f"DEVICE_IP {SYN_IP} (script line 7)"
    assert "mac_official_evidence_public" not in c
    pub["captures"][0]["mac_official_evidence_public"] = "DEVICE_IP <IP> (script line 99)"   # stale/edited
    with pytest.raises(PrivateMappingError, match="does not match"):
        merge_private_mappings(pub, base=base)


# ============================================================== behaviour unchanged
def test_split_config_builds_identical_dataset(split_cfg):
    pub, _, base, inline = split_cfg
    a = build_dataset(inline, base=base)["arrays"]
    b = build_dataset(merge_private_mappings(pub, base=base), base=base)["arrays"]
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


@need_private
@pytest.mark.real_data
@pytest.mark.parametrize("cfg_name,processed", [("traffic_config", "pingpong_m1"),
                                                ("traffic_config_remote_holdout", "pingpong_m1_remote_holdout")])
def test_merged_config_equals_frozen_manifest(cfg_name, processed):
    man = REPO / "02_Datasets/processed" / processed / "manifest.json"
    if not man.exists():
        pytest.skip("frozen processed dataset absent")
    frozen = json.loads(man.read_text(encoding="utf-8"))["config"]
    merged = load_config(CONFIGS / f"{cfg_name}.yaml")
    assert merged["captures"] == frozen["captures"]
    assert [list(c) for c in merged["captures"]] == [list(c) for c in frozen["captures"]]
    for k in ("seed", "dataset", "output_dir", "packets", "windows", "features", "split"):
        assert merged[k] == frozen[k], k


@need_private
def test_all_20_accepted_mappings_preserved():
    main = load_config(CONFIGS / "traffic_config.yaml")
    hold = load_config(CONFIGS / "traffic_config_remote_holdout.yaml")
    acc_local = [c for c in main["captures"] if c["mac_verified"]]
    assert len(acc_local) == 14
    assert sorted(c["mac_verification"] for c in acc_local).count("verified_other_capture") == 4
    assert [c for c in hold["captures"] if "/local-phone/" in c["pcap"]] == acc_local
    remote = [c for c in hold["captures"] if "/remote-phone/" in c["pcap"]]
    assert len(remote) == 6 and all(c["mac_verified"] and c["mac_verification"] == "verified_same_capture"
                                    for c in remote)
    assert len({c["pcap"] for c in acc_local + remote}) == 20
    unv = [c for c in main["captures"] if not c["mac_verified"]]
    assert len(unv) == 3 and {c["mac_verification"] for c in unv} == {"unverified"}


# ============================================================== leak detector
@pytest.mark.parametrize("text,kind", [
    (f"mac {SYN_MAC_A}", "mac"),
    ("mac 02-00-00-00-00-0a", "mac"),
    ("mac 0200.0000.000a", "mac"),
    ("file Device_02000000000a.pcap", "mac_bare"),
    (f"ip {SYN_IP}", "ipv4"),
    ("ip 2001:db8::1", "ipv6"),
    ("ip fe80::1", "ipv6"),
    ("host ending .159 here", "partial_octet"),
    ("(.130)", "partial_octet"),
])
def test_leak_detector_flags_identifier_shapes(text, kind):
    assert kind in find_identifiers(text)


def test_leak_detector_known_identifiers_and_clean_text():
    assert "known_private" in find_identifiers("hostname synthetic-laptop-01", {"synthetic-laptop-01"})
    clean = ("sha256 ff" + "0" * 62 + " commit " + "a" * 40 + " at 12:34:56, share 1.0, 0.25 s, "
             "line 768, version 1.23.2")
    assert find_identifiers(clean) == {}


def test_redact_masks_all_shapes():
    assert redact(f"DEVICE_IP {SYN_IP} (line 1) = phone {SYN_MAC_A}; ifttt .144 449") == \
        "DEVICE_IP <IP> (line 1) = phone <MAC>; ifttt <IP> 449"


# ============================================================== public artifacts
DOC_SUFFIXES = {".md", ".yaml", ".yml", ".json", ".ini", ".txt", ".cfg"}


def _stageable():
    r = subprocess.run(["git", "-C", str(REPO), "ls-files", "--cached", "--others", "--exclude-standard"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("git ls-files unavailable")
    return [REPO / f for f in r.stdout.splitlines() if (REPO / f).is_file()]


def test_stageable_documents_have_no_identifiers():
    known = private_identifiers(REPO)
    bad = {}
    for p in _stageable():
        if p.suffix.lower() in DOC_SUFFIXES:
            hits = find_identifiers(p.read_text(encoding="utf-8"), known)
            if hits:
                bad[p.relative_to(REPO).as_posix()] = hits
    assert not bad


@need_private
def test_stageable_code_contains_no_real_identifiers():
    known = private_identifiers(REPO)
    assert known, "private identifiers should load when the private files exist"
    bad = [p.name for p in _stageable() if p.suffix == ".py"
           and find_identifiers(p.read_text(encoding="utf-8"), known).get("known_private")]
    assert not bad


def test_public_mac_summary_shape():
    s = json.loads((REPO / "07_Documentation/validation/mac_verification_summary.json").read_text(encoding="utf-8"))
    assert s["counts"]["captures"] == 23 and s["counts"]["accepted"] == 20
    assert s["counts"]["by_status"] == {"unverified": 3, "verified_other_capture": 4,
                                        "verified_same_capture": 16}
    assert len(s["official_commit"]) == 40


# ============================================================== git ignore + output paths
def test_git_check_ignore_rejects_error_codes(monkeypatch):
    class R:
        returncode, stderr = 128, "fatal: not a git repository"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    with pytest.raises(PrivacyError, match="rc=128"):
        git_check_ignore(Path("x"))


@pytest.mark.parametrize("rel", [
    "07_Documentation/validation/private/mac_verification.json",
    "07_Documentation/validation/private/remote_holdout_mac_audit.md",
    "05_Experiments/configs/private/device_mappings.yaml",
    "05_Experiments/configs/private/device_mappings.draft.yaml",
    "07_Documentation/validation/anything.bindings_cache.json",
    "some/dir/model.joblib",
    "01_Literature/Research_Papers/any.pdf",
    "02_Datasets/raw/x.pcap", "02_Datasets/processed/x/windows.npz",
])
def test_private_paths_are_ignored(rel):
    assert git_check_ignore(Path(rel), REPO)


@pytest.mark.parametrize("rel", [
    "07_Documentation/validation/packet_sizes.json",
    "07_Documentation/validation/processed_check_within_session.json",
    "07_Documentation/validation/processed_check_remote_holdout.json",
    "07_Documentation/validation/window_sensitivity.json",
    "07_Documentation/validation/mac_verification_summary.json",
    "07_Documentation/validation/remote_holdout_mac_audit_redacted.md",
    "07_Documentation/validation/publication_privacy_audit.md",
    "05_Experiments/configs/traffic_config.yaml",
    "05_Experiments/configs/traffic_config_remote_holdout.yaml",
])
def test_public_artifacts_are_not_ignored(rel):
    assert not git_check_ignore(Path(rel), REPO)


@pytest.mark.parametrize("target", [
    "07_Documentation/validation/mac_verification.json",                     # public dir
    "07_Documentation/validation/private/../leak.json",                      # traversal
    "05_Experiments/results/x.json",                                         # ignored, but not private
])
def test_check_private_output_refuses_unsafe_paths(target):
    with pytest.raises(PrivacyError):
        check_private_output(REPO / target)


def test_check_private_output_refuses_paths_outside_repo(tmp_path):
    with pytest.raises(PrivacyError, match="must be inside"):
        check_private_output(tmp_path / "x.json")


def test_check_private_output_accepts_private_paths():
    for rel in ("07_Documentation/validation/private/new.json",
                "05_Experiments/configs/private/new.draft.yaml"):
        assert check_private_output(REPO / rel) == (REPO / rel).resolve()


# ============================================================== verify_device_macs CLI safety
def _synthetic_script(tmp_path):
    p = tmp_path / "official.sh"
    p.write_text('INPUT_PCAP="$SIGNATURES_BASE_DIR/dev-1/wlan1/dev-1.wlan1.local.pcap"\n'
                 f'DEVICE_IP="{SYN_IP}"\n', encoding="utf-8")
    return p


def test_verify_refuses_public_out_before_reading_data(tmp_path):
    import verify_device_macs as v
    target = REPO / "07_Documentation/validation/mac_verification.json"
    with pytest.raises(PrivacyError):
        v.main([str(_synthetic_script(tmp_path)), "--out", str(target)])
    with pytest.raises(PrivacyError):
        v.main([str(_synthetic_script(tmp_path)), "--out", str(tmp_path / "x.json")])
    assert not target.exists()


def test_bootstrap_refuses_unsafe_or_accepted_draft_paths(tmp_path):
    import verify_device_macs as v
    with pytest.raises(PrivacyError):
        v.main([str(_synthetic_script(tmp_path)), "--bootstrap", "--draft-out", str(tmp_path / "d.yaml")])
    accepted = CONFIGS / "private/device_mappings.yaml"
    before = accepted.read_bytes() if accepted.exists() else None
    for extra in ([], ["--overwrite"]):
        with pytest.raises(PrivacyError, match="protected private file"):
            v.main([str(_synthetic_script(tmp_path)), "--bootstrap", "--draft-out", str(accepted), *extra])
    assert (accepted.read_bytes() if accepted.exists() else None) == before


def test_verify_rejects_malformed_commit(tmp_path):
    import verify_device_macs as v
    with pytest.raises(SystemExit, match="40-character"):
        v.main([str(_synthetic_script(tmp_path)), "--official-commit", "abc"])


# ============================================================== bootstrap never auto-accepts
def _row(line, pcap, mac, share=1.0, role="device", frames=10, side=None):
    return {"line": line, "role": role, "dataset_pcap": pcap, "dataset_device": pcap.split("/")[3],
            "bound_mac": mac, "bound_share": share, "bound_frames": frames, "device_ip": SYN_IP,
            "side": side}


def test_bootstrap_candidates_are_never_accepted():
    import verify_device_macs as v
    P = "evaluation-datasets/{s}/standalone/{d}/wlan1/{d}.wlan1.{t}.pcap"
    own = P.format(s="local-phone", d="dev-a", t="local")
    other_src = P.format(s="ifttt", d="dev-b", t="ifttt")
    other = P.format(s="local-phone", d="dev-b", t="local")
    conflict = P.format(s="local-phone", d="dev-c", t="local")
    partial = P.format(s="local-phone", d="dev-d", t="local")
    phone_only = P.format(s="local-phone", d="dev-e", t="local")
    rows = [_row(1, own, SYN_MAC_A), _row(2, other_src, SYN_MAC_B),
            _row(3, P.format(s="ifttt", d="dev-c", t="ifttt"), SYN_MAC_A),
            _row(4, P.format(s="remote-phone", d="dev-c", t="remote"), SYN_MAC_B),
            _row(5, partial, SYN_MAC_A, share=0.9),
            _row(6, phone_only, SYN_MAC_A, role="phone_or_lan")]
    cands, rejected = v.bootstrap_candidates([own, other, conflict, partial, phone_only], rows)
    assert cands[own]["candidate_status"] == "candidate_same_capture"
    assert cands[other]["candidate_status"] == "candidate_other_capture"
    assert set(rejected) == {conflict, partial, phone_only}
    assert "conflict" in rejected[conflict] and "share" in rejected[partial]
    for c in cands.values():
        assert c["review_status"] == "pending_manual_review"
        assert not any(k in c for k in ("mac_verified", "mac_verification", "accepted"))
        assert not c["candidate_status"].startswith("verified")


# ============================================================== summary generator
def _summary_fixture(tmp_path, status="verified_same_capture", evidence_from="own", commit="a" * 40,
                     accepted=True):
    import make_public_mac_summary as m
    own = "evaluation-datasets/local-phone/standalone/dev-a/wlan1/dev-a.wlan1.local.pcap"
    elsewhere = "evaluation-datasets/ifttt/standalone/dev-a/wlan1/dev-a.wlan1.ifttt.pcap"
    src = own if evidence_from == "own" else elsewhere
    rows = [{"line": 5, "role": "device", "side": "DEVICE SIDE", "dataset_pcap": src,
             "bound_mac": SYN_MAC_A, "bound_share": 1.0, "bound_frames": 42, "device_ip": SYN_IP}]
    ev_rows = [] if evidence_from == "none" else [
        {k: rows[0][k] for k in ("line", "side", "device_ip", "dataset_pcap", "bound_mac", "bound_share")}]
    ev = {"source": {"repo": "r", "file": "f", "sha256": "0" * 64, "commit": commit},
          "configured_captures": [{"pcap": own, "status": status, "evidence": ev_rows,
                                   "phone_side_rows_for_this_pcap": []}],
          "official_rows": rows}
    pj = tmp_path / "ev.json"
    pj.write_text(json.dumps(ev), encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"captures": [{"pcap": own, "mac_verified": accepted,
                                                 "mac_verification": status}]}), encoding="utf-8")
    return m, pj, cfg


def test_summary_consistent_evidence_builds_without_identifiers(tmp_path):
    m, pj, cfg = _summary_fixture(tmp_path)
    s = m.build(pj, [cfg], check_mapping=False, known_identifiers=set())
    assert s["official_commit"] == "a" * 40 and s["counts"]["accepted"] == 1
    assert not find_identifiers(json.dumps(s))


@pytest.mark.parametrize("kw,match", [
    ({"status": "verified_same_capture", "evidence_from": "other"}, "without evidence from its own"),
    ({"status": "verified_other_capture", "evidence_from": "own"}, "from its own capture"),
    ({"status": "verified_same_capture", "evidence_from": "none"}, "no device-side evidence"),
    ({"status": "unverified", "evidence_from": "own", "accepted": False}, "has device-side evidence"),
    ({"commit": None}, "source.commit missing"),
    ({"commit": "xyz"}, "40-hex"),
])
def test_summary_rejects_status_evidence_mismatch(tmp_path, kw, match):
    m, pj, cfg = _summary_fixture(tmp_path, **kw)
    with pytest.raises(m.SummaryError, match=match):
        m.build(pj, [cfg], check_mapping=False, known_identifiers=set())


def test_summary_rejects_missing_or_malformed_evidence(tmp_path):
    m, pj, cfg = _summary_fixture(tmp_path)
    with pytest.raises(m.SummaryError, match="not found"):
        m.build(tmp_path / "absent.json", [cfg], check_mapping=False, known_identifiers=set())
    pj.write_text("{not json", encoding="utf-8")
    with pytest.raises(m.SummaryError, match="invalid JSON"):
        m.build(pj, [cfg], check_mapping=False, known_identifiers=set())


def test_summary_requires_record_for_main_config_capture(tmp_path):
    m, pj, cfg = _summary_fixture(tmp_path)
    ev = json.loads(pj.read_text(encoding="utf-8"))
    ev["configured_captures"] = []
    pj.write_text(json.dumps(ev), encoding="utf-8")
    with pytest.raises(m.SummaryError, match="no record in the private evidence"):
        m.build(pj, [cfg], check_mapping=False, known_identifiers=set())


def test_summary_leak_guard_refuses(tmp_path):
    import make_public_mac_summary as m
    with pytest.raises(m.SummaryError, match="identifier-shaped"):
        m.assert_publishable(f'{{"note": "{SYN_MAC_A}"}}', set())
    with pytest.raises(m.SummaryError, match="known_private"):
        m.assert_publishable('{"note": "synthetic-host"}', {"synthetic-host"})


@pytest.mark.parametrize("pcap,ok", [
    ("evaluation-datasets/local-phone/standalone/dev-a/wlan1/dev-a.wlan1.local.pcap", True),
    ("evaluation-datasets/local-phone/standalone/dev-a/dev-a-mode/wlan1/dev-a-mode.wlan1.local.pcap", True),
    ("evaluation-datasets/local-phone/standalone/dev-a/other-mode/wlan1/x.pcap", False),
    ("datasets/local-phone/standalone/dev-a/wlan1/x.pcap", False),
    ("evaluation-datasets/local-phone/standalone/dev-a/wlan1/x.txt", False),
])
def test_summary_capture_id_parsing(pcap, ok):
    import make_public_mac_summary as m
    if ok:
        assert m.capture_id(pcap).startswith("local-phone/standalone/dev-a/")
    else:
        with pytest.raises(m.SummaryError):
            m.capture_id(pcap)
