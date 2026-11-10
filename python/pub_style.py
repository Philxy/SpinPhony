"""Common PRB-style matplotlib settings (same as python/pub_Gmp_T.py): serif (Times New Roman, else Liberation Serif), inward ticks on all sides, 600 dpi."""
import matplotlib.pyplot as plt
from matplotlib import font_manager

try:
    import scienceplots  # noqa: F401
    plt.style.use(["science", "no-latex"])
except Exception:
    plt.style.use("default")


def apply():
    serif = [f for f in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif")
             if any(f == x.name for x in font_manager.fontManager.ttflist)]
    plt.rcParams.update({
        "text.usetex": False, "font.family": "serif", "font.serif": serif or ["serif"], "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 1.0,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True, "savefig.dpi": 600,
    })


apply()
