"""
glesser_T.py
============
The exciton part of the lesser Green's function in thermal equilibrium,
-i Tr_c G^<_k(omega) / 2pi, one curve per temperature, as a waterfall: energy
along the front axis, the lowest temperature at the back.

Reads the thermal maps of `xphd arpes --snapshots S --boltzmann T --eta-exph
full` (one per temperature), normalised per exciton. WHICH = "k": at the
replica momentum POINT (averaged over its listed images); "zone": summed over
the mesh. DX = 0 draws every lane on the same energy axis (front view).

Edit the SETTINGS and run the file.
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# ==========================================================================
# 1. SETTINGS
# ==========================================================================
PATTERN = "thermal_{T}K_eta.npz"       # one map per temperature, {T} in the name
TEMPS = list(range(10, 301, 10))       # K; those with a map are drawn
LABEL = "GaN"
WHICH = "k"                            # "k" or "zone"
POINT = [(0.0, 0.0)]                   # reduced coordinates; K and K': [(1/3, 1/3), (2/3, 2/3)]
POINT_NAME = r"$\mathbf{\Gamma}$"
WINDOW = (3.30, 3.55)                  # eV above the VBM
SIGMA = 0.010                          # eV, total Gaussian resolution
COLOR = "crimson"
LINE_WIDTH = 1.0
HIDDEN = True                          # each curve hides the lanes behind it
DX = 0.0                               # shift of the back lane, fraction of the window
DEPTH = 0.55                           # height of the depth axis, fraction of the tallest peak
N_XTICKS = 5
FONT_SIZE = 12
FIG_SIZE = (6.4, 3.8)
OUT = "glesser_T"                      # .pdf and .png

# ==========================================================================
# 2. READ THE MAPS
# ==========================================================================
plt.rcParams.update({"font.size": FONT_SIZE, "mathtext.fontset": "stix", "font.family": "STIXGeneral"})
e0, e1 = WINDOW
curves = {}
for T in TEMPS:
    path = PATTERN.format(T=T)
    if not os.path.exists(path):
        continue
    d = np.load(path)
    om = np.asarray(d["omega"], float) - float(d["vbm"])
    dw = float(om[1] - om[0])
    I = np.asarray(d["I"], float)
    I = I / (I.sum() * dw)
    s_add = np.sqrt(max(SIGMA ** 2 - float(d["sigma"]) ** 2, 0.0))
    if s_add > 0.5 * dw:
        x = np.arange(-int(5 * s_add / dw), int(5 * s_add / dw) + 1) * dw
        g = np.exp(-x ** 2 / (2 * s_add ** 2))
        I = np.apply_along_axis(lambda r: np.convolve(r, g / g.sum(), mode="same"), 1, I)
    if WHICH == "k":
        red = np.mod(np.asarray(d["kf"], float)[:, :2], 1.0)
        idx = [int(np.argmin(np.linalg.norm((red - np.array(c) + 0.5) % 1.0 - 0.5, axis=1))) for c in POINT]
        y = I[idx].mean(axis=0)
    else:
        y = I.sum(axis=0)
    m = (om >= e0) & (om <= e1)
    curves[T] = (om[m], y[m])
    j = int(np.argmax(y))
    print(f"{T:>4} K: peak {om[j]:.4f} eV, height {y[j]:.2f} /eV")
if not curves:
    raise SystemExit(f"no map matching {PATTERN}")
temps = sorted(curves)

# ==========================================================================
# 3. WATERFALL
# ==========================================================================
n = len(temps)
top = max(c[1].max() for c in curves.values())
dx = DX * (e1 - e0) / max(n - 1, 1)
dy = DEPTH * top / max(n - 1, 1)
fig, ax = plt.subplots(figsize=FIG_SIZE)
ax.set_axis_off()
for i, T in enumerate(temps):
    om, y = curves[T]
    k = n - 1 - i
    xs, base = om + dx * k, np.full(om.size, dy * k)
    if HIDDEN:
        ax.fill_between(xs, base, base + y, color="white", lw=0, zorder=10 + 2 * i)
    ax.plot(xs, base + y, color=COLOR, lw=LINE_WIDTH, zorder=11 + 2 * i)

ax.plot([e0, e1], [0, 0], color="0.1", lw=0.9, zorder=100)
ticks = [t for t in mpl.ticker.MaxNLocator(N_XTICKS, steps=[1, 2, 2.5, 5, 10]).tick_values(e0, e1)
         if e0 - 1e-9 <= t <= e1 + 1e-9]
nd = next(d for d in range(4) if all(abs(round(t, d) - t) < 1e-9 for t in ticks) or d == 3)
tl = 0.035 * top
for t in ticks:
    ax.plot([t, t], [0, -tl], color="0.1", lw=0.9, zorder=100)
    ax.text(t, -1.6 * tl, f"{t:.{nd}f}", ha="center", va="top")
ax.text(0.5 * (e0 + e1), -5.2 * tl, r"$\omega-\varepsilon_{\rm VBM}$ (eV)", ha="center", va="top")

xb, yb = e0 + dx * (n - 1), dy * (n - 1)
ax.plot([e0, xb], [0, yb], color="0.1", lw=0.9, zorder=100)
gap = 0.035 * (e1 - e0)
ax.text(xb - gap, yb, f"{temps[0]} K", ha="right", va="center")
ax.text(e0 - gap, 0, f"{temps[-1]} K", ha="right", va="center")
ax.annotate("", xy=(e0 + 0.22 * (xb - e0) - 1.6 * gap, 0.22 * yb),
            xytext=(e0 + 0.78 * (xb - e0) - 1.6 * gap, 0.78 * yb),
            arrowprops=dict(arrowstyle="-|>", color="0.1", lw=0.9, mutation_scale=12))
ax.text(e0 + 0.5 * (xb - e0) - 2.6 * gap, 0.5 * yb, r"$T$", ha="right", va="center")
where = rf"$\mathbf{{k}}=${POINT_NAME}" if WHICH == "k" else r"summed over $\mathbf{k}$"
ax.text(e1 + dx * (n - 1), top + yb, f"{LABEL}\n{where}", ha="right", va="top", linespacing=1.4)
ax.set_xlim(e0 - 0.16 * (e1 - e0), e1 + dx * (n - 1) + 0.01 * (e1 - e0))
ax.set_ylim(-7.5 * tl, top + yb + 0.02 * top)

# ==========================================================================
# 4. SAVE
# ==========================================================================
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
print(f"written {OUT}.pdf and .png")
plt.show()
