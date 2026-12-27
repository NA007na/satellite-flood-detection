"""Run with: python -m pytest -q"""
import numpy as np
import pytest

from part1_find_water.detect_water import detect_water, otsu_threshold, smooth_db
from shared.load_data import find_pairs, load_pair
from shared.make_practice_image import build, save
from shared.metrics import count_pixels, scores


def test_dark_half_is_found_as_water():
    vv = np.full((64, 64), -7.0)
    vv[:, :32] = -20.0
    water, _ = detect_water(vv)
    assert water[:, :28].all() and not water[:, 36:].any()


def test_bright_image_without_water_gives_no_water():
    vv = np.random.default_rng(0).normal(-7, 1, (64, 64))
    assert not detect_water(vv)[0].any()


def test_otsu_lands_between_two_groups():
    assert -20 < otsu_threshold(np.array([-20.0] * 50 + [-7.0] * 50)) < -7


def test_missing_pixels_stay_missing_and_do_not_spread():
    vv = np.full((20, 20), -8.0)
    vv[:, :5] = np.nan
    out = smooth_db(vv)
    assert np.isnan(out[:, :5]).all()
    assert np.allclose(out[:, 5:], -8.0)
    assert not detect_water(vv)[0][:, :5].any()


def test_empty_image_is_refused():
    with pytest.raises(ValueError):
        detect_water(np.full((8, 8), np.nan))


def test_scores_by_hand_and_unlabelled_ignored():
    predicted = np.array([[True, True, False, True]])
    label = np.array([[1, 0, 1, -1]])
    c = count_pixels(predicted, label)
    assert c == {"hit": 1, "false_alarm": 1, "miss": 1, "correct_land": 0}
    assert scores(c)["iou"] == pytest.approx(1 / 3)


def test_save_and_load_round_trip(tmp_path):
    vv, vh, label = build(size=128)
    save(tmp_path / "S1Hand" / "A_1_S1Hand.tif", [vv, vh])
    save(tmp_path / "LabelHand" / "A_1_LabelHand.tif", [label])
    [(name, radar, lab)] = find_pairs(tmp_path)
    vv2, vh2, label2 = load_pair(radar, lab)
    assert name == "A_1"
    assert np.array_equal(vv, vv2, equal_nan=True)
    assert np.array_equal(vh, vh2, equal_nan=True)
    assert np.array_equal(label, label2)


