"""Score a predicted water map against the true one."""


def count_pixels(predicted, label):
    """Count every kind of pixel. Unlabelled (-1) pixels are ignored."""
    water, land = label == 1, label == 0
    return {
        "hit": int((predicted & water).sum()),
        "false_alarm": int((predicted & land).sum()),
        "miss": int((~predicted & water).sum()),
        "correct_land": int((~predicted & land).sum()),
    }


def _divide(a, b):
    return a / b if b else float("nan")


def scores(c):
    """IoU: overlap / combined area (the fair measure).
    Precision: how much of what we marked is really water.
    Recall: how much of the real water we found.
    Accuracy: all correct pixels. Looks high even for a bad detector,
    because most pixels are land."""
    hit, false, miss = c["hit"], c["false_alarm"], c["miss"]
    right = hit + c.get("correct_land", 0)
    return {
        "iou": _divide(hit, hit + false + miss),
        "precision": _divide(hit, hit + false),
        "recall": _divide(hit, hit + miss),
        "accuracy": _divide(right, right + false + miss),
    }
