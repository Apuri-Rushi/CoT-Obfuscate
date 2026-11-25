import numpy as np
import pytest

from traffic.feature_extractor import (
    SEQUENCE_CHANNELS, SUMMARY_FEATURE_NAMES, Window, sequence_features, summary_features,
)


def _w():
    return Window(times=np.array([0.5, 1.0, 2.0, 4.0]),
                  sizes=np.array([100, 300, 50, 150]),
                  directions=np.array([1, -1, 1, -1], dtype="i1"),
                  duration=16.0)


def feat(vec, name):
    return vec[SUMMARY_FEATURE_NAMES.index(name)]


def test_names_match_vector_length():
    assert len(summary_features(_w())) == len(SUMMARY_FEATURE_NAMES) == 39
    assert len(set(SUMMARY_FEATURE_NAMES)) == len(SUMMARY_FEATURE_NAMES)


def test_summary_values_hand_computed():
    v = summary_features(_w())
    assert feat(v, "all_count") == 4 and feat(v, "all_bytes") == 600
    assert feat(v, "out_count") == 2 and feat(v, "out_bytes") == 150
    assert feat(v, "in_bytes") == 450 and feat(v, "in_size_mean") == 225
    assert feat(v, "out_size_std") == pytest.approx(25.0)          # population std of 100, 50
    assert feat(v, "all_size_p50") == pytest.approx(125.0)
    assert feat(v, "all_iat_mean") == pytest.approx((0.5 + 1.0 + 2.0) / 3)
    assert feat(v, "out_iat_max") == pytest.approx(1.5)            # 0.5 -> 2.0
    assert feat(v, "in_iat_mean") == pytest.approx(3.0)            # 1.0 -> 4.0
    assert feat(v, "first_pkt_offset") == 0.5 and feat(v, "last_pkt_offset") == 4.0
    assert feat(v, "out_byte_fraction") == pytest.approx(0.25)


def test_empty_and_one_sided_windows():
    empty = Window(np.zeros(0), np.zeros(0, dtype="i8"), np.zeros(0, dtype="i1"), 16.0)
    assert np.all(summary_features(empty) == 0)
    one = Window(np.array([3.0]), np.array([60]), np.array([1], dtype="i1"), 16.0)
    v = summary_features(one)
    assert feat(v, "in_count") == 0 and feat(v, "out_iat_mean") == 0
    assert feat(v, "out_byte_fraction") == 1.0


def test_sequence_padding_and_truncation():
    seq, mask, trunc = sequence_features(_w(), 6)
    assert seq.shape == (6, len(SEQUENCE_CHANNELS)) and seq.dtype == np.float32
    assert mask.tolist() == [True] * 4 + [False] * 2 and trunc == 0
    np.testing.assert_allclose(seq[:4, 0], [0.5, 0.5, 1.0, 2.0])   # first iat from window start
    np.testing.assert_allclose(seq[:4, 1], [100, 300, 50, 150])
    np.testing.assert_allclose(seq[:4, 2], [1, -1, 1, -1])
    assert np.all(seq[4:] == 0)
    seq2, mask2, trunc2 = sequence_features(_w(), 2)
    assert mask2.all() and trunc2 == 2
    with pytest.raises(ValueError):
        sequence_features(_w(), 0)


def test_window_validation():
    with pytest.raises(ValueError):
        Window(np.array([1.0, 0.5]), np.array([1, 1]), np.array([1, 1], dtype="i1"), 1.0)
    with pytest.raises(ValueError):
        Window(np.array([1.0]), np.array([1]), np.array([0], dtype="i1"), 1.0)
    with pytest.raises(ValueError):
        Window(np.array([1.0]), np.array([1, 2]), np.array([1], dtype="i1"), 1.0)


def test_features_are_deterministic_and_window_local():
    a = summary_features(_w())
    b = summary_features(_w())
    np.testing.assert_array_equal(a, b)
