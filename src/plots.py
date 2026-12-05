"""Shared chart style: NOVA IMS colours with IBCS notation (see DECISIONS.md, "Figure style").

Colours: the "NOVA" colour scheme of the official NOVA IMS slide template
(TemplateNOVAIMS_2526_v2.pptx, theme1.xml): black, white and five accents.
Notation: IBCS (International Business Communication Standards), the parts that apply
to ML charts:
- UNIFY: data in black / greys; colour only to highlight a message (one NOVA accent).
  The reference series (here: train) is light grey, the series that matters (validation)
  is dark.
- SIMPLIFY: no gridlines, no top/right frame, no legend when a direct label fits.
- EXPRESS: horizontal bars for categories (species, organs), lines over time (epochs).
- SAY: the title says what is shown; units go in the axis label.

Usage, once per notebook (after importing matplotlib):

    from src.plots import use_style
    use_style()
"""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# --- NOVA IMS ("NOVA" theme of the official template) -------------------------
NOVA_GREEN = "#0EE071"     # accent1
NOVA_BLUE = "#3777FF"      # accent2, also the hyperlink colour
NOVA_MAGENTA = "#FF009C"   # accent3
NOVA_YELLOW = "#F6DA00"    # accent4: unreadable on white, not used for marks
NOVA_RED = "#FF4011"       # accent5
BLACK = "#000000"
WHITE = "#FFFFFF"

# --- IBCS roles ----------------------------------------------------------------
DARK = "#262626"           # the series that matters (validation, actual data)
MID = "#7F7F7F"            # second category
LIGHT = "#BFBFBF"          # reference series (train), third category
AXIS = "#595959"
HIGHLIGHT = NOVA_BLUE      # the one thing the reader should look at
GOOD = NOVA_GREEN          # positive variance (IBCS green)
BAD = NOVA_RED             # negative variance (IBCS red)

# White to dark grey: counts in a confusion matrix without a rainbow scale
GREYS = LinearSegmentedColormap.from_list("ibcs_greys", [WHITE, DARK])


def use_style():
    """Sets the matplotlib defaults for every chart that follows."""
    mpl.rcParams.update({
        # Arial as in the report (PDF rules); Colab has no Arial, Liberation Sans has the same metrics
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.labelcolor": AXIS,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.prop_cycle": mpl.cycler(color=[DARK, MID, LIGHT, HIGHLIGHT]),
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "legend.frameon": False,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "image.cmap": "ibcs_greys",
    })


def label_end(ax, x, y, text, color=DARK):
    """IBCS direct label: writes the series name right after its last point (instead of a legend)."""
    ax.annotate(text, xy=(x, y), xytext=(4, 0), textcoords="offset points",
                va="center", ha="left", color=color, fontsize=9)


def label_bars(ax, values, fmt="{:,.0f}", color=DARK):
    """IBCS data labels at the end of horizontal bars (the x axis can then be hidden)."""
    for i, v in enumerate(values):
        ax.annotate(fmt.format(v), xy=(v, i), xytext=(3, 0), textcoords="offset points",
                    va="center", ha="left", color=color, fontsize=8)


mpl.colormaps.register(GREYS, force=True)
