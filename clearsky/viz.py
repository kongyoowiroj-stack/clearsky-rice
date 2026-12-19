"""Shared colours and small drawing helpers, so the web app, the batch tool and the report figures show the
confidence map the same way: grey = not restored (outside the shadow gate, or a cloud), red = low,
amber = medium, green = high."""
import numpy as np

CONF_RGB = np.array([[200, 200, 200], [214, 69, 65], [242, 183, 5], [76, 175, 80]], np.uint8)
CONF_LABELS = {0: "not restored (no shadow / cloud)", 1: "low", 2: "medium", 3: "high"}
CONF_LABELS_TH = {0: "ไม่แก้ (นอกเงา/เมฆ)", 1: "ต่ำ", 2: "กลาง", 3: "สูง"}


def rgb_u8(x, gain=1 / 0.3):
    """True colour (B4, B3, B2) as uint8 (H, W, 3)."""
    a = np.clip(np.nan_to_num(x[[2, 1, 0]]).transpose(1, 2, 0) * gain, 0, 1)
    return (a * 255).astype(np.uint8)


def conf_rgb(conf):
    return CONF_RGB[np.asarray(conf, np.uint8)]


def conf_overlay(rgb, conf, alpha_low=0.55, alpha_medium=0.40):
    """Restored image with only the doubtful pixels tinted: low = red, medium = amber; high and grey stay as is,
    so the user reads the picture first and the warnings second."""
    out = rgb.astype(np.float32).copy()
    for lvl, a in ((1, alpha_low), (2, alpha_medium)):
        m = conf == lvl
        out[m] = (1 - a) * out[m] + a * CONF_RGB[lvl]
    return out.astype(np.uint8)


def conf_cmap():
    from matplotlib.colors import ListedColormap
    return ListedColormap(CONF_RGB / 255.0)


def conf_legend(ax, loc="lower right", fontsize=7):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CONF_RGB[k] / 255.0, label=CONF_LABELS[k]) for k in (3, 2, 1, 0)],
              loc=loc, fontsize=fontsize, framealpha=0.85)
