"""What the dashboard shows must match the project's own functions."""
import json

import numpy as np
import pytest

from demo import pipeline
from part1_find_water import ground
from part3_protocol import protocol
from shared import config
from shared.metrics import count_pixels, scores

NAMES = [n for n, _ in pipeline.scene_list()]
pytestmark = pytest.mark.skipif(not NAMES, reason="no test images on this computer")


def test_dark_pixels_are_drawn_dark():
    import base64
    import io

    from PIL import Image
    row = np.tile(np.arange(0, 256, 8, dtype="uint8"), (32, 1))[None]
    drawn = pipeline.grey(row).split(",")[1]
    shown = np.asarray(Image.open(io.BytesIO(base64.b64decode(drawn))))[0]
    assert (np.diff(shown.astype(int)) >= 0).all() and shown[0] == 0


def test_only_test_images_are_offered():
    folder = {p.name.removesuffix("_S1Hand.tif") for s in ("test", "bolivia")
              for p in (config.REAL_DIR / s / "S1Hand").glob("*.tif")}
    assert set(NAMES) == folder


@pytest.mark.parametrize("method", pipeline.SHOWN_METHODS)
@pytest.mark.parametrize("snr", [None, 4.0])
def test_run_matches_a_direct_run(method, snr):
    name = NAMES[0]
    view = pipeline.run_view(name, method, 10923, snr, 3)
    codes, label, *_ = pipeline.parts(name)
    r = protocol.send(codes, method, 10923, snr, np.random.default_rng(3))
    s = scores(count_pixels(ground.water_map(r.image, r.level_map), label))
    assert view["score"]["iou"] == pipeline.clean(s["iou"]) == view["steps"][-1]["iou"]
    assert view["bits"]["symbols"] == r.symbols
    assert view["score"]["iou"] == pipeline.quick_score(name, method, 10923, snr, 3)["iou"]
    json.dumps(view, allow_nan=False)


def test_patch_counts_match_the_importance_score():
    name = NAMES[0]
    _, _, _, damage, changed, _, _ = pipeline.parts(name)
    for number in range(0, 256, 17):
        view = pipeline.patch_view(name, number)
        row, col = view["row"], view["col"]
        assert [v["changed"] for v in view["levels"]] == [
            round(float(c)) for c in changed[:, row, col]]
        assert np.allclose(changed[:, row, col], np.rint(changed[:, row, col]), atol=.02)
        assert view["levels"][0]["score"] == round(float(damage[0, row, col]), 1)


def test_tiny_budget_gives_a_clear_message():
    with pytest.raises(ValueError, match="too small"):
        pipeline.run_view(NAMES[0], "priority_qpsk", 3641, 8.0, 1)


def test_stored_results_match_the_summary_file():
    text = (config.RESULTS_DIR / "summary.txt").read_text().splitlines()
    rows = pipeline.stored()
    assert len(rows["noisy"]) + len(rows["perfect"]) == len(text)
    ours = next(r for r in rows["noisy"] if r["method"] == "priority"
                and r["snr"] == "8" and r["split"] == "test")
    line = next(t for t in text if t.split()[:5] == ["noisy", "test", "priority",
                                                     "10923", "8"])
    written = float(line.split("IoU ")[1].split()[0])
    assert abs(ours["iou"] - written) <= 0.00051 and ours["images"] == 90
