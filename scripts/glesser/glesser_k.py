"""
glesser_k.py
============
The exciton part of the lesser Green's function in thermal equilibrium,
-i Tr_c G^<_k(omega) / 2pi, one curve per momentum k along a segment of the
map's path, from the replica momentum START towards END, one panel per
temperature, as a waterfall seen from the front (START at the top).

Reads the thermal maps of `xphd arpes --snapshots S --boltzmann T --eta-exph
full --fine N` (the path curves I_fine), normalised per exciton as the whole
map. KMAX is a fraction of the segment START-END; |k| in 1/A from the path
coordinate (1/bohr without 2 pi).

Edit the SETTINGS and run the file.
"""
import os
from fractions import Fraction

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# ==========================================================================
# 1. SETTINGS
# ==========================================================================
PATTERN = "thermal_{T}K_eta.npz"       # one map per temperature, {T} in the name
TEMPS = [10, 100, 300]                 # K, one panel each
LABEL = "GaN"
START, END = "G", "K"                  # adjacent labels of the map's path; the replica sits at START
KMAX = 0.5                             # front lane, fraction of START-END
N_LANES = 25
WINDOW = (2.90, 3.50)                  # eV above the VBM
SIGMA = 0.010                          # eV, total Gaussian resolution
COLOR = "crimson"
LINE_WIDTH = 1.0
HIDDEN = True
DX = 0.0                               # shift of the back lane, fraction of the window
DEPTH = 0.55                           # height of the depth axis, fraction of the tallest peak
SAME_SCALE = True                      # one intensity scale for all panels
N_XTICKS = 4
FONT_SIZE = 11
PANEL_SIZE = (2.6, 3.4)
OUT = "glesser_k"                      # .pdf and .png
BOHR = 0.529177210903                  # A

# ==========================================================================
# 2. READ THE MAPS
# ==========================================================================
plt.rcParams.update({"font.size": FONT_SIZE, "mathtext.fontset": "stix", "font.family": "STIXGeneral"})
e0, e1 = WINDOW
NAME = {"G": r"$\mathbf{\Gamma}$", "K": "K", "K'": r"K$'$", "M": "M"}
fr = Fraction(KMAX).limit_denominator(12)
seg_name = NAME.get(START, START) + NAME.get(END, END)
klabel = (f"{fr.numerator} " if fr.numerator != 1 else "") + seg_name + (
    f"/{fr.denominator}" if fr.denominator != 1 else "")

panels = {}
for T in TEMPS:
    path = PATTERN.format(T=T)
    if not os.path.exists(path):
        continue
    d = np.load(path)
    om = np.asarray(d["omega"], float) - float(d["vbm"])
    dw = float(om[1] - om[0])
    If = np.asarray(d["I_fine"], float) / (np.asarray(d["I"], float).sum() * dw)
    s_add = np.sqrt(max(SIGMA ** 2 - float(d["sigma"]) ** 2, 0.0))
    if s_add > 0.5 * dw:
        x = np.arange(-int(5 * s_add / dw), int(5 * s_add / dw) + 1) * dw
        g = np.exp(-x ** 2 / (2 * s_add ** 2))
        If = np.apply_along_axis(lambda r: np.convolve(r, g / g.sum(), mode="same"), 1, If)
    labels = [str(s) for s in d["path"]]
    xf, xt = np.asarray(d["x_fine"], float), np.asarray(d["xt_fine"], float)
    pair = [(s, e) for s in range(len(labels)) for e in (s - 1, s + 1)
            if labels[s] == START and 0 <= e < len(labels) and labels[e] == END]
    if not pair:
        raise SystemExit(f"{path}: no segment {START}-{END} on the path {' '.join(labels)}")
    s, e = pair[0]
    kabs = 2 * np.pi * np.abs(xf - xt[s]) / BOHR
    lo, hi = sorted((xt[s], xt[e]))
    on = np.nonzero((xf >= lo - 1e-12) & (xf <= hi + 1e-12))[0]
    targets = np.linspace(0.0, KMAX * kabs[on].max(), N_LANES)
    idx = [int(on[np.argmin(np.abs(kabs[on] - t))]) for t in targets]
    m = (om >= e0) & (om <= e1)
    panels[T] = (om[m], [If[i][m] for i in idx])
    print(f"{T:>4} K: {START}-{END} {kabs[on].max():.4f} 1/A, front lane {targets[-1]:.4f} 1/A")
if not panels:
    raise SystemExit(f"no map matching {PATTERN}")
temps = list(panels)

# ==========================================================================
# 3. WATERFALLS
# ==========================================================================
n = N_LANES
tops = {T: max(c.max() for c in panels[T][1]) for T in temps}
LEFT, RIGHT = 0.30, 0.09
spans = [(LEFT if c == 0 else RIGHT) + 1.0 + DX + RIGHT for c in range(len(temps))]
fig, axes = plt.subplots(1, len(temps), figsize=(PANEL_SIZE[0] * sum(spans) / spans[-1], PANEL_SIZE[1]),
                         squeeze=False, gridspec_kw={"width_ratios": spans, "wspace": 0.0})
for col, T in enumerate(temps):
    ax = axes[0, col]
    ax.set_axis_off()
    om, curves = panels[T]
    top = max(tops.values()) if SAME_SCALE else tops[T]
    dx = DX * (e1 - e0) / max(n - 1, 1)
    dy = DEPTH * top / max(n - 1, 1)
    for j in range(n):
        k = n - 1 - j
        xs, base = om + dx * k, np.full(om.size, dy * k)
        if HIDDEN:
            ax.fill_between(xs, base, base + curves[j], color="white", lw=0, zorder=10 + 2 * j)
        ax.plot(xs, base + curves[j], color=COLOR, lw=LINE_WIDTH, zorder=11 + 2 * j)

    ax.plot([e0, e1], [0, 0], color="0.1", lw=0.9, zorder=100)
    ticks = [t for t in mpl.ticker.MaxNLocator(N_XTICKS, steps=[1, 2, 2.5, 5, 10]).tick_values(e0, e1)
             if e0 - 1e-9 <= t <= e1 + 1e-9]
    nd = next(d for d in range(4) if all(abs(round(t, d) - t) < 1e-9 for t in ticks) or d == 3)
    tl = 0.035 * top
    for t in ticks:
        ax.plot([t, t], [0, -tl], color="0.1", lw=0.9, zorder=100)
        ax.text(t, -1.6 * tl, f"{t:.{nd}f}", ha="center", va="top")

    xb, yb = e0 + dx * (n - 1), dy * (n - 1)
    ax.plot([e0, xb], [0, yb], color="0.1", lw=0.9, zorder=100)
    gap = 0.035 * (e1 - e0)
    if col == 0:
        ax.text(xb - gap, yb, NAME.get(START, START), ha="right", va="center")
        ax.text(e0 - gap, 0, klabel, ha="right", va="center")
        ax.annotate("", xy=(e0 + 0.22 * (xb - e0) - 1.6 * gap, 0.22 * yb),
                    xytext=(e0 + 0.78 * (xb - e0) - 1.6 * gap, 0.78 * yb),
                    arrowprops=dict(arrowstyle="-|>", color="0.1", lw=0.9, mutation_scale=12))
        ax.text(e0 + 0.5 * (xb - e0) - 2.6 * gap, 0.5 * yb, r"$k$", ha="right", va="center")
    head = f"{LABEL}, {T} K" if col == 0 else f"{T} K"
    if col == 0:
        head += "\n" + r"$\mathbf{k}$: " + NAME.get(START, START) + r"$\to$" + NAME.get(END, END)
    ax.text(e0 + 0.02 * (e1 - e0), top + yb, head, ha="left", va="top", linespacing=1.4)
    ax.set_xlim(e0 - (LEFT if col == 0 else RIGHT) * (e1 - e0), e1 + dx * (n - 1) + RIGHT * (e1 - e0))
    ax.set_ylim(-5.6 * tl, top + yb + 0.02 * top)

fig.subplots_adjust(left=0.0, right=1.0, bottom=0.075, top=1.0)
fig.canvas.draw()
to_fig = fig.transFigure.inverted()
xa = to_fig.transform(axes[0, 0].transData.transform((e0, 0)))[0]
xz = to_fig.transform(axes[0, -1].transData.transform((e1, 0)))[0]
fig.text(0.5 * (xa + xz), 0.0, r"$\omega-\varepsilon_{\rm VBM}$ (eV)", ha="center", va="bottom")

# ==========================================================================
# 4. SAVE
# ==========================================================================
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
print(f"written {OUT}.pdf and .png")
plt.show()
