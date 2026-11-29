"""D49: LLM context pipeline (schema, cache, generator/encoder interfaces) and the context-augmented env.

Most tests use MOCK generator / encoder objects (no model inference). The one test marked ``real_model``
runs real TinyLlama + MiniLM inference and is skipped when the model files are absent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "04_Implementation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from context.llm import Generation, LLMConfig, TinyLlamaGenerator, messages_for  # noqa: E402
from context.pipeline import ContextCache, build_context, embedding_table  # noqa: E402
from context.schema import (ALLOWED_LEVELS, ContextSchemaError, make_profile, render_profile,  # noqa: E402
                            validate_profile)
from rl.context_env import MultiBudgetContextEnv  # noqa: E402
from rl.observation import OBS_DIM, ObservationNormaliser  # noqa: E402
from rl.proxy import ProxyAttacker  # noqa: E402
from test_rl_environment import DEVICES, DIST, SIM, make_block, rcfg  # noqa: E402

B_REF = 215.5


class MockGenerator:
    def __init__(self):
        self.calls = 0

    def generate(self, text):
        self.calls += 1
        return Generation(f"guidance for: {text}", 0.01, 10, 5, "stop")


class MockEncoder:
    dim = 8

    def __init__(self):
        self.calls = 0

    def encode(self, text):
        self.calls += 1
        v = np.frombuffer(text.encode()[:32].ljust(32, b"x"), dtype=np.uint8)[:8].astype(np.float32)
        return v / np.linalg.norm(v), 0.001


def good() -> dict:
    return make_profile("moderate", B_REF).as_dict()


# ------------------------------------------------------------------------------ schema
def test_valid_profiles_for_all_approved_levels():
    for lvl, b in ALLOWED_LEVELS.items():
        p = make_profile(lvl, B_REF)
        assert p.budget_fraction == b and p.budget_bytes_per_s == round(b * B_REF, 1)
        assert validate_profile(p.as_dict()) == p


@pytest.mark.parametrize("key", ["device_label", "capture_id", "event_class", "attacker_prediction",
                                 "test_split", "user_name", "gt_device", "future_packet_time"])
def test_forbidden_context_fields_rejected(key):
    d = good()
    d[key] = "x"
    with pytest.raises(ContextSchemaError, match="forbidden"):
        validate_profile(d)


def test_unknown_missing_and_inconsistent_fields_rejected():
    d = good()
    d["comment"] = "x"
    with pytest.raises(ContextSchemaError, match="unknown"):
        validate_profile(d)
    d = good()
    del d["budget_window_s"]
    with pytest.raises(ContextSchemaError, match="missing"):
        validate_profile(d)
    d = good()
    d["budget_fraction"] = 0.3
    with pytest.raises(ContextSchemaError, match="does not match"):
        validate_profile(d)
    d = good()
    d["mechanisms"] = ["packet padding", "tor routing"]
    with pytest.raises(ContextSchemaError, match="mechanisms"):
        validate_profile(d)


def test_profile_rendering_is_deterministic_and_label_free():
    a, b = render_profile(make_profile("tight", B_REF)), render_profile(make_profile("tight", B_REF))
    assert a == b and "25%" in a and "54 bytes per second" in a
    for dev in DEVICES:
        assert dev not in a
    assert messages_for(a)[1]["content"] == a


# ------------------------------------------------------------------------------ pipeline with mocks
def test_pipeline_builds_embeddings_and_uses_the_cache(tmp_path):
    profiles = {l: make_profile(l, B_REF) for l in ALLOWED_LEVELS}
    g, e = MockGenerator(), MockEncoder()
    cache = ContextCache(tmp_path / "c.json")
    c1 = build_context(profiles, g, e, {"gen": 1}, {"enc": 1}, cache)
    assert g.calls == 3 and e.calls == 3
    assert all(not c1[k]["generation"]["cached"] and len(c1[k]["embedding"]) == 8 for k in c1)
    c2 = build_context(profiles, g, e, {"gen": 1}, {"enc": 1}, ContextCache(tmp_path / "c.json"))
    assert g.calls == 3 and e.calls == 3                              # cache hit, no new inference
    assert all(c2[k]["generation"]["cached"] and c2[k]["embedding"] == c1[k]["embedding"] for k in c1)
    build_context(profiles, g, e, {"gen": 2}, {"enc": 1}, ContextCache(tmp_path / "c.json"))
    assert g.calls == 6                                               # different generation settings -> new key
    T = embedding_table(c1, list(ALLOWED_LEVELS))
    assert T.shape == (3, 8) and np.allclose(np.linalg.norm(T, axis=1), 1.0)


def test_generator_rejects_empty_output_without_fallback():
    class FakeLlama:
        def reset(self):
            self.was_reset = True

        def create_chat_completion(self, **kw):
            return {"choices": [{"message": {"content": "   "}, "finish_reason": "stop"}], "usage": {}}
    g = TinyLlamaGenerator.__new__(TinyLlamaGenerator)
    g.llm, g.cfg = FakeLlama(), LLMConfig(model_path="x", model_sha256="y")
    with pytest.raises(RuntimeError, match="empty"):
        g.generate("profile")
    assert g.llm.was_reset


def test_generator_refuses_a_model_file_with_the_wrong_hash(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="SHA-256"):
        TinyLlamaGenerator(LLMConfig(model_path=str(f), model_sha256="0" * 64))


# ------------------------------------------------------------------------------ context-augmented environment
@pytest.fixture(scope="module")
def blocks():
    return [make_block(10 + i, dev, bias=150 * i) for i, dev in enumerate(DEVICES)]


@pytest.fixture(scope="module")
def proxy(blocks):
    X = np.concatenate([b.win_X0 for b in blocks])
    p = ProxyAttacker({"n_estimators": 20, "class_weight": "balanced", "n_jobs": 1}, 7,
                      {"event": list(DEVICES), "background": list(DEVICES)})
    p.fit(X, np.concatenate([b.win_label for b in blocks]), np.concatenate([b.win_kind for b in blocks]),
          np.concatenate([b.win_fold for b in blocks]), "synthetic unshaped")
    return p


TABLE = {0.25: np.full(5, 0.1, np.float32), 0.5: np.full(5, 0.2, np.float32), 1.0: np.full(5, 0.3, np.float32)}


def cenv(blocks, proxy, mode):
    cfgs = {b: rcfg(budget_fraction=b) for b in (0.25, 0.5, 1.0)}
    return MultiBudgetContextEnv(blocks, budget_cfgs=cfgs, mode=mode, context_table=TABLE, size_dist=DIST,
                                 sim_cfg=SIM, normaliser=ObservationNormaliser.identity(), proxy=proxy)


def test_context_modes_dimensions_and_vectors(blocks, proxy):
    dims = {"none": OBS_DIM, "llm": OBS_DIM + 5, "shuffled": OBS_DIM + 5, "numeric": OBS_DIM + 1}
    for mode, d in dims.items():
        env = cenv(blocks, proxy, mode)
        obs, info = env.reset(seed=1, options={"budget": 1.0, "context_budget": 0.25})
        assert obs.shape == (d,) and env.observation_space.contains(obs)
        assert env.cfg.budget_fraction == 1.0 and info["budget"] == 1.0
        if mode == "llm":
            assert np.allclose(obs[OBS_DIM:], 0.3)                 # true profile
        if mode == "shuffled":
            assert np.allclose(obs[OBS_DIM:], 0.1)                 # independently drawn profile
        if mode == "numeric":
            assert obs[OBS_DIM] == 1.0


def test_baseline_observation_and_episode_identical_across_modes(blocks, proxy):
    runs = {}
    for mode in ("none", "llm", "shuffled", "numeric"):
        env = cenv(blocks, proxy, mode)
        obs, _ = env.reset(seed=5)
        base, rets, done = [obs[:OBS_DIM]], 0.0, False
        while not done:
            obs, r, _, done, info = env.step(2)
            base.append(obs[:OBS_DIM])
            rets += r
        runs[mode] = (np.array(base), rets, info["episode_metrics"]["budget_fraction"])
    ref = runs["none"]
    for m, (b, r, bud) in runs.items():
        assert np.array_equal(b, ref[0]) and r == ref[1] and bud == ref[2], m


def test_budget_drawn_per_episode_and_context_constant_within_episode(blocks, proxy):
    env = cenv(blocks, proxy, "llm")
    env.reset(seed=0)
    seen = set()
    for _ in range(30):
        obs, info = env.reset()
        seen.add(info["budget"])
        ctx0 = obs[OBS_DIM:].copy()
        for _ in range(5):
            obs, *_ = env.step(0)
            assert np.array_equal(obs[OBS_DIM:], ctx0)
        assert np.allclose(ctx0, TABLE[info["budget"]])
    assert seen == {0.25, 0.5, 1.0}


def test_context_env_rejects_bad_configuration(blocks, proxy):
    cfgs = {b: rcfg(budget_fraction=b) for b in (0.25, 0.5)}
    with pytest.raises(ValueError, match="mode"):
        MultiBudgetContextEnv(blocks, budget_cfgs=cfgs, mode="oracle", size_dist=DIST, sim_cfg=SIM,
                              normaliser=ObservationNormaliser.identity(), proxy=proxy)
    with pytest.raises(ValueError, match="context_table"):
        MultiBudgetContextEnv(blocks, budget_cfgs=cfgs, mode="llm", context_table=TABLE, size_dist=DIST, sim_cfg=SIM,
                              normaliser=ObservationNormaliser.identity(), proxy=proxy)


def test_context_env_passes_gymnasium_and_sb3_checks(blocks, proxy):
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3.common.env_checker import check_env as sb3_check
    env = cenv(blocks, proxy, "llm")
    check_env(env, skip_render_check=True)
    sb3_check(cenv(blocks, proxy, "llm"), warn=False)


def test_experiment_refuses_test_blocks():
    import run_context_experiment as rce
    with pytest.raises(ValueError, match="test data"):
        rce.make_env("test_blocks", "none", "x")


# ------------------------------------------------------------------------------ real model (optional)
CFG_MODEL = REPO / "03_Models/TinyLlama/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
ENC_DIR = REPO / "03_Models/SentenceBERT/all-MiniLM-L6-v2"


@pytest.mark.real_model
@pytest.mark.skipif(not (CFG_MODEL.exists() and ENC_DIR.exists()), reason="model files absent")
def test_real_tinyllama_and_minilm_are_deterministic():
    import yaml
    from context.encoder import EncoderConfig, MiniLMEncoder
    L = yaml.safe_load((REPO / "05_Experiments/configs/llm_context.yaml").read_text(encoding="utf-8"))["context"]["llm"]
    g = TinyLlamaGenerator(LLMConfig(model_path=str(CFG_MODEL), model_sha256=L["model_sha256"], max_tokens=24))
    txt = render_profile(make_profile("tight", B_REF))
    a, b = g.generate(txt), g.generate(txt)
    assert a.text == b.text and a.text.strip()
    enc = MiniLMEncoder(EncoderConfig(model_dir=str(ENC_DIR), revision="pinned"))
    v1, _ = enc.encode(a.text)
    v2, _ = enc.encode(a.text)
    assert enc.dim == 384 and v1.shape == (384,) and np.array_equal(v1, v2)
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5
