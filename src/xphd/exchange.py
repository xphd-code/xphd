"""Long-range electron-hole exchange of the bright doublet near Gamma."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core.mesh import hex_norm

__all__ = ["BrightExchange", "first_shell", "splitting", "correct", "add_arguments",
           "from_args", "from_meta", "B_TIMES_ALAT"]

B_TIMES_ALAT = 4.0 * np.pi / np.sqrt(3.0)


@dataclass(frozen=True)
class BrightExchange:
    """slope: eV A, the Q -> 0 slope s0 of the splitting (None: linear through the first shell);
    pair: 0-based (lower, upper) states of the bright doublet at Gamma; alat: hexagonal
    lattice constant, A (needed with a slope)."""
    slope: float | None
    pair: tuple
    alat: float | None = None

    def __post_init__(self):
        lo, hi = (int(x) for x in self.pair)
        if hi != lo + 1 or lo < 0:
            raise ValueError(f"bright pair {self.pair}: two consecutive states, "
                             f"lower first (0-based)")
        if self.slope is not None:
            if not (self.slope > 0):
                raise ValueError("the exchange slope must be positive (eV A)")
            if self.alat is None or not (self.alat > 0):
                raise ValueError("a slope in eV A needs the lattice constant (alat, A)")

    @property
    def bnorm(self):
        """|b| in 1/A (None without alat)."""
        return None if self.alat is None else B_TIMES_ALAT / self.alat

    def describe(self):
        lo, hi = self.pair
        s = "linear through the first shell" if self.slope is None else f"s0 = {self.slope:g} eV A"
        return f"states {lo + 1} and {hi + 1}, {s}"

    def as_meta(self):
        return dict(bright_exchange=("linear" if self.slope is None else float(self.slope)),
                    bright_pair=[int(self.pair[0]) + 1, int(self.pair[1]) + 1],
                    alat=(float("nan") if self.alat is None else float(self.alat)))


def _abs_grid(shape, offset):
    """Absolute reduced momenta of a grid of `shape` (n1, n2) whose point (i, j) is offset + (i
    / n1, j / n2)."""
    n1, n2 = shape
    i, j = np.meshgrid(np.arange(n1) / n1, np.arange(n2) / n2, indexing="ij")
    o = np.asarray(offset, float).ravel()
    return np.stack([o[0] + i, o[1] + j], -1)


def _on_mesh(offset, n1, n2):
    """The archive's Q snapped onto the n1 x n2 mesh it belongs to."""
    o = np.asarray(offset, float).ravel()[:2] * (n1, n2)
    r = np.rint(o)
    if np.abs(o - r).max() > 1e-3:
        raise SystemExit(f"bright exchange: Q = {np.asarray(offset).ravel()[:2]} is not a "
                         f"point of the {n1}x{n2} mesh")
    return r / (n1, n2)


def first_shell(E_c, pair, offset=(0.0, 0.0)):
    """The pair's splitting on the coarse mesh: at Gamma and on the first shell."""
    E_c = np.asarray(E_c, float)
    lo, hi = (int(x) for x in pair)
    if hi >= E_c.shape[-1]:
        raise SystemExit(f"bright pair {lo + 1},{hi + 1}: the energies hold only "
                         f"{E_c.shape[-1]} states")
    offset = _on_mesh(offset, *E_c.shape[:2])
    qn = hex_norm(_abs_grid(E_c.shape[:2], offset))
    g = np.argwhere(qn < 1e-9)
    if len(g) != 1:
        raise SystemExit("bright exchange: Gamma is not a point of this mesh")
    Q1 = float(qn[qn > 1e-9].min())
    shell = np.abs(qn - Q1) < 1e-6 * Q1
    d = E_c[..., hi] - E_c[..., lo]
    return dict(Q1=Q1, D0=float(d[tuple(g[0])]), D1=float(d[shell].mean()),
                spread=float(np.ptp(d[shell])), n_shell=int(shell.sum()),
                gamma=tuple(int(x) for x in g[0]))


def splitting(qn, Q1, D1, slope_b=None):
    """Delta(|Q|), eV, with |Q| and Q1 in units of |b|."""
    qn = np.asarray(qn, float)
    if slope_b is None:
        return D1 * qn / Q1, np.inf
    s1 = slope_b * Q1
    if s1 <= D1 * (1 + 1e-9):
        raise SystemExit(
            f"bright exchange: the slope reaches only {s1 * 1e3:.1f} meV at the first "
            f"shell, below the BSE splitting there ({D1 * 1e3:.1f} meV); the "
            f"saturating form needs a steeper slope. Use 'linear' for the line "
            f"through the mesh point")
    Qc = Q1 / (s1 / D1 - 1.0)
    return slope_b * qn / (1.0 + qn / Qc), Qc


def correct(E_f, E_c, cfg, offset=(0.0, 0.0), parity=None, tol=1e-4, verbose=True,
            label=""):
    """Put the exchange onset into refined energies."""
    E_f = np.asarray(E_f, float)
    E_c = np.asarray(E_c, float)
    N1, N2, ne = E_f.shape
    n1, n2 = E_c.shape[:2]
    if N1 % n1 or N2 % n2:
        raise ValueError(f"fine mesh {N1}x{N2} is not a refinement of {n1}x{n2}")
    lo, hi = (int(x) for x in cfg.pair)
    offset = _on_mesh(offset, n1, n2)
    sh = first_shell(E_c, cfg.pair, offset)
    Q1, D1 = sh["Q1"], sh["D1"]
    if not D1 > 0:
        raise SystemExit(f"bright exchange: states {lo + 1},{hi + 1} are not split on the "
                         f"first shell ({D1 * 1e3:.3f} meV) -- not the bright pair?")
    if abs(sh["D0"]) > 1e-3:
        raise SystemExit(f"bright exchange: states {lo + 1},{hi + 1} are "
                         f"{sh['D0'] * 1e3:.2f} meV apart at Gamma, not a degenerate pair")
    if parity is not None:
        p = np.asarray(parity, float).reshape(n1, n2, -1)
        qn_c = hex_norm(_abs_grid((n1, n2), offset))
        pts = (qn_c < 1e-9) | (np.abs(qn_c - Q1) < 1e-6 * Q1)
        if not (p[pts][:, [lo, hi]] > 0.5).all():
            raise SystemExit(f"bright exchange: states {lo + 1},{hi + 1} are not both even "
                             f"(sigma_h) at Gamma and on the first shell")
    slope_b = None if cfg.slope is None else cfg.slope * cfg.bnorm
    qn = hex_norm(_abs_grid((N1, N2), offset))
    m = qn <= Q1 * (1 + 1e-9)
    D, Qc = splitting(qn[m], Q1, D1, slope_b)
    new = E_f[m][:, lo] + D
    over = 0.0
    if hi + 1 < ne:
        over = float((new - E_f[m][:, hi + 1]).max())
        if over > tol:
            raise SystemExit(
                f"bright exchange: the corrected state {hi + 1} rises {over * 1e3:.2f} meV "
                f"above state {hi + 2} inside the first shell; the bands would reorder")
    out = E_f.copy()
    old = out[m][:, hi]
    sub = out[m]
    sub[:, hi] = new
    out[m] = sub
    change = new - old
    r1, r2 = N1 // n1, N2 // n2
    node = np.zeros((N1, N2), bool)
    node[::r1, ::r2] = True
    node_change = float(np.abs((out - E_f)[node & m][:, hi]).max()) if (node & m).any() else 0.0
    b = cfg.bnorm
    info = dict(Q1=Q1, D1=D1, D0=sh["D0"], spread=sh["spread"], n_shell=sh["n_shell"],
                Qc=Qc, slope_b=slope_b, n_points=int(m.sum()),
                change_max=float(change.max()), change_mean=float(change.mean()),
                change_min=float(change.min()), node_change=node_change,
                above_next=over, bnorm=b)
    if verbose:
        u = (lambda x: f"{x * b:.4f} 1/A") if b else (lambda x: f"{x:.4f} |b|")
        print(f"  bright exchange{(' (' + label + ')') if label else ''}: {cfg.describe()}")
        print(f"    BSE splitting: {sh['D0'] * 1e3:.3f} meV at Gamma, "
              f"{D1 * 1e3:.2f} meV on the first shell (|Q1| {u(Q1)}, {sh['n_shell']} "
              f"points, spread {sh['spread'] * 1e3:.2f} meV)")
        if np.isfinite(Qc):
            Ld = (f", 1/Qc = {0.1 / (Qc * b):.2f} nm" if b else "")
            print(f"    Delta = s0 |Q| / (1 + |Q|/Qc): Qc = {u(Qc)}{Ld}; Delta at Q1/2 "
                  f"{float(splitting(Q1 / 2, Q1, D1, slope_b)[0]) * 1e3:.1f} meV, at Q1/10 "
                  f"{float(splitting(Q1 / 10, Q1, D1, slope_b)[0]) * 1e3:.2f} meV")
        else:
            print(f"    Delta = Delta1 |Q| / Q1; at Q1/2 {D1 * 500:.1f} meV")
        print(f"    state {hi + 1} raised at {int(m.sum())} fine points within |Q1|: "
              f"mean {change.mean() * 1e3:+.2f}, largest {change.max() * 1e3:+.2f} meV; "
              f"mesh nodes moved by at most {node_change * 1e3:.3f} meV")
    return out, info


def from_meta(d):
    """BrightExchange from as_meta() (e.g. a sweep's worker configuration)."""
    v = d["bright_exchange"]
    alat = d.get("alat")
    alat = None if alat is None or not np.isfinite(float(alat)) else float(alat)
    pair = (int(d["bright_pair"][0]) - 1, int(d["bright_pair"][1]) - 1)
    return BrightExchange(None if str(v) == "linear" else float(v), pair, alat)


def add_arguments(p):
    """--bright-exchange, --bright-states, --alat on a subcommand parser."""
    p.add_argument("--bright-exchange", metavar="S0", default=None,
                   help="put the linear exchange onset of the bright doublet into the "
                        "refined energies near Gamma: S0 is the Q -> 0 slope of the "
                        "splitting E_L - E_T, eV A (2A in Mocatti et al. 2026: "
                        "MoS2 1.0-1.4), or 'linear' for the line through the first-shell "
                        "splitting; see xphd.exchange")
    p.add_argument("--bright-states", type=int, nargs=2, metavar=("I", "J"), default=None,
                   help="the bright degenerate pair at Gamma, 1-based (MoS2 4v4c: 3 4)")
    p.add_argument("--alat", type=float, default=None,
                   help="hexagonal lattice constant, A, for --bright-exchange in eV A "
                        "(MoS2 here: 3.186)")


def from_args(a):
    """BrightExchange from parsed arguments, or None."""
    v = getattr(a, "bright_exchange", None)
    if v is None:
        if getattr(a, "bright_states", None) is not None:
            raise SystemExit("--bright-states without --bright-exchange")
        return None
    if a.bright_states is None:
        raise SystemExit("--bright-exchange needs --bright-states I J (the bright pair at "
                         "Gamma, 1-based)")
    pair = (a.bright_states[0] - 1, a.bright_states[1] - 1)
    if str(v).strip().lower() == "linear":
        return BrightExchange(None, pair, a.alat)
    try:
        s0 = float(v)
    except ValueError:
        raise SystemExit(f"--bright-exchange {v!r}: a slope in eV A, or 'linear'")
    if a.alat is None:
        raise SystemExit("--bright-exchange with a slope in eV A needs --alat (A)")
    try:
        return BrightExchange(s0, pair, a.alat)
    except ValueError as e:
        raise SystemExit(f"--bright-exchange: {e}")
