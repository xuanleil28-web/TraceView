"""Exp292 M, calibrated on 348 disjoint original IDs."""
THRESHOLD = 2.1545472145080566


def describe_peak(score, index, width, height):
    if min(width, height) < 64 or not 0 <= index < 784:
        raise ValueError("Invalid review geometry")
    alert = score > THRESHOLD
    row, col = divmod(index, 28)
    x = min(width - 64, max(0, int((col + 0.5) * width / 28) - 32))
    y = min(height - 64, max(0, int((row + 0.5) * height / 28) - 32))
    return dict(
        model="Exp292-M", available=True, score=score, threshold=THRESHOLD,
        alert=alert, window_xywh=[x, y, 64, 64] if alert else None,
    )
