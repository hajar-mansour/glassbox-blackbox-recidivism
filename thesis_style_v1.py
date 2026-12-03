"""Shared figure style for all thesis figures, version 1 (21 Nov): fonts, sizes, colours and saving."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

FONT_NAME = "TeX Gyre Pagella"
FONT_FALLBACK = ["Palatino Linotype", "Palatino", "Book Antiqua", "DejaVu Serif"]

# ---- thesis-wide colour system: one meaning per colour in every figure (change a value here only)
MODEL_ORDER = ["LR", "XGBoost", "EBM"]
MODEL_LINE = {"LR": "#8C8C8C", "XGBoost": "#4C72B0", "EBM": "#B06F72"}      # grey, blue, pink (lines, edges, points)
MODEL_FILL = {"LR": "#CFCFCF", "XGBoost": "#A1C9F4", "EBM": "#E9C3C5"}      # pastel versions (boxes, bars)
MODEL_MARKER = {"LR": "^", "XGBoost": "s", "EBM": "o"}                      # second cue next to colour (grayscale print)
MODEL_LS = {"LR": ":", "XGBoost": "--", "EBM": "-"}                         # line style per model

FEATURE_SET_ORDER = ["static", "dynamic", "combined"]
FS_COLOUR = {"static": "#C25E3E", "dynamic": "#6F5AA5", "combined": "#3A7D74"}   # terracotta, purple, teal
FS_GREY = FS_COLOUR                                                         # old name, kept for older code
FEATURE_LINE = {"static": "#C25E3E", "dynamic": "#6F5AA5"}                  # static / dynamic features (RQ2)
FEATURE_FILL = {"static": "#F8D7CB", "dynamic": "#E2DAF2"}                  # pastel versions

RACE_ORDER = ["Black", "White"]
RACE_LINE = {"Black": "#B8860B", "White": "#937860"}                        # ochre, brown (bars: solid fill)
RACE_FILL = {"Black": "#EFDFB4", "White": "#E8D5C4"}                        # pastel versions (marker fills)
RACE_HATCH = {"Black": None, "White": "//"}                                 # bar plots: White hatched (grayscale print)
RACE_MARKER = {"Black": "o", "White": "^"}                                  # line plots: marker per group
RACE_LS = {"Black": "-", "White": "--"}                                     # line plots: line style per group

OUTCOME_LINE = {0: "#4E8F5E", 1: "#A23B3B"}                                 # not rearrested = green, rearrested = dark red
OUTCOME_COLOUR = {0: "#C4E6CC", 1: "#F6C6C3"}                               # pastel versions

REF_COLOR = "#4D4D4D"                                                       # reference lines, secondary elements
TEXT_COLOR = "#262626"
CM_CMAP = {"XGBoost": LinearSegmentedColormap.from_list("cm_XGBoost", plt.get_cmap("Blues")(np.linspace(0.12, 0.88, 256))),
           "EBM": LinearSegmentedColormap.from_list("cm_EBM", ["#FBEAEC", "#EDC2C7", "#D48C95", "#B65C68", "#8E3A46"])}  # confusion matrices
DIVERGING_CMAP = LinearSegmentedColormap.from_list("diverging", ["#5E7A8C", "#FFFFFF", "#B5895B"])   # signed values (correlations, pair terms): slate - white - sand
MODEL_CMAP = {"LR": LinearSegmentedColormap.from_list("lr", ["#FCFCFC", "#EEEEEE", "#D1D1D1"]),
              "XGBoost": CM_CMAP["XGBoost"], "EBM": CM_CMAP["EBM"]}          # old name, kept for older code
SEQ_CMAP = MODEL_CMAP["XGBoost"]

FULL_WIDTH = 126 / 25.4
HALF_WIDTH = FULL_WIDTH / 2 - 0.1


def _register_fonts():
    font_dir = Path(__file__).resolve().parent / "fonts"
    if font_dir.exists():
        for f in list(font_dir.glob("*.ttf")) + list(font_dir.glob("*.otf")):
            font_manager.fontManager.addfont(str(f))


def apply_style():
    _register_fonts()
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": [FONT_NAME] + FONT_FALLBACK,
        "font.size": 9, "axes.labelsize": 9, "figure.labelsize": 9,      # 11-pt thesis: labels, legends, panel headings 9 pt
        "axes.titlesize": 9, "axes.titleweight": "normal",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 9, "legend.frameon": False,   # tick numbers 8 pt
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR, "xtick.color": TEXT_COLOR, "ytick.color": TEXT_COLOR,
        "axes.edgecolor": "#8C8C8C", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#EBEBEB", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.3, "figure.constrained_layout.use": True, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,   # tight box, small margin; fonts embedded in the PDF
    })


def ref_line(ax, y=None, x=None, label=None):
    if y is not None:
        ax.axhline(y, color=REF_COLOR, linestyle="--", linewidth=0.8, label=label, zorder=1)
    if x is not None:
        ax.axvline(x, color=REF_COLOR, linestyle="--", linewidth=0.8, label=label, zorder=1)


def top_legend(fig, handles=None, ncol=4):
    if handles is None:
        handles = fig.axes[0].get_legend_handles_labels()[0]
    return fig.legend(handles=handles, loc="outside upper center", ncol=ncol)


def check_overlap(fig, verbose=True):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [t.get_window_extent(renderer).expanded(1.02, 1.05) for t in texts]
    clashes = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if boxes[i].overlaps(boxes[j]):
                clashes.append((texts[i].get_text(), texts[j].get_text()))
    return clashes


def save_fig(fig, name, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
