"""The exchange onset of the bright doublet near Gamma (xphd.exchange)."""
import argparse

import numpy as np
import pytest

import xphd
from xphd import bte, exchange
from xphd.core.interp import fine_band
from xphd.core.mesh import hex_norm

A_LAT = 3.186
B = exchange.B_TIMES_ALAT / A_LAT
S0, QC = 1.36, 0.0217
KB = 8.617333262e-5


def _grid(n):
    i, j = np.meshgrid(np.arange(n) / n, np.arange(n) / n, indexing="ij")
    return np.stack([i, j], -1)


def _bands(n):
    """dark pair, transverse, longitudinal, a far state; |Q| in 1/A."""
    Q = hex_norm(_grid(n)) * B
    T = 1.800 + 3.81 * Q ** 2
    L = T + S0 * Q / (1 + Q / QC)
    D = 1.790 + 3.81 * Q ** 2 / 1.15
    return np.stack([D, D + 1e-4, T, L, 2.2 + 0.5 * Q ** 2], -1), Q / B


CFG = exchange.BrightExchange(S0, (2, 3), A_LAT)


def test_the_curve_starts_with_s0_and_passes_through_the_mesh():
    Q1, D1 = 1 / 18, 0.0251
    s_b = S0 * B
    D, Qc = exchange.splitting(np.array([1e-7, Q1]), Q1, D1, s_b)
    assert D[0] / 1e-7 == pytest.approx(s_b, rel=1e-4)
    assert D[1] == pytest.approx(D1)
    L, Qinf = exchange.splitting(np.array([Q1 / 2, Q1]), Q1, D1, None)
    assert np.isinf(Qinf) and L == pytest.approx([D1 / 2, D1])


def test_the_refined_longitudinal_branch_is_recovered():
    Ec, _ = _bands(18)
    Etrue, q = _bands(180)
    Ef0 = fine_band(Ec, 10, "local", cells="hex")
    Ef, info = exchange.correct(Ef0, Ec, CFG, verbose=False)
    m = q <= info["Q1"] * (1 + 1e-9)
    assert info["Qc"] * B == pytest.approx(QC, rel=1e-9)
    assert np.abs(Ef0[m][:, 3] - Etrue[m][:, 3]).max() > 5e-3
    assert np.abs(Ef[m][:, 3] - Etrue[m][:, 3]).max() < 1e-12
    assert np.array_equal(np.delete(Ef, 3, axis=-1), np.delete(Ef0, 3, axis=-1))
    assert np.array_equal(Ef[~m], Ef0[~m])
    assert info["node_change"] < 1e-12


def test_an_archive_at_finite_Q_is_corrected_around_Gamma():
    Ec, _ = _bands(18)
    Ef, _ = exchange.correct(fine_band(Ec, 10, "local", cells="hex"), Ec, CFG, verbose=False)
    a, b = 3, 5
    Ec_o = np.roll(Ec, (-a, -b), axis=(0, 1))
    Ef_o, _ = exchange.correct(fine_band(Ec_o, 10, "local", cells="hex"), Ec_o, CFG,
                               offset=(a / 18, b / 18), verbose=False)
    assert np.abs(np.roll(Ef, (-10 * a, -10 * b), axis=(0, 1)) - Ef_o).max() < 1e-12


def test_a_single_precision_Q_is_snapped_onto_the_mesh():
    """yambo stores Q in single precision (1/18 -> 0.0555555634): the archive must still find
    Gamma, and give what the exact Q gives; a Q off the mesh is refused."""
    Ec, _ = _bands(18)
    a, b = 0, 1
    Ec_o = np.roll(Ec, (-a, -b), axis=(0, 1))
    Ef0 = fine_band(Ec_o, 10, "local", cells="hex")
    exact, _ = exchange.correct(Ef0, Ec_o, CFG, offset=(0.0, 1 / 18), verbose=False)
    yambo, _ = exchange.correct(Ef0, Ec_o, CFG, offset=(0.0, 0.0555555634), verbose=False)
    assert np.array_equal(exact, yambo)
    with pytest.raises(SystemExit, match="not a point of the 18x18 mesh"):
        exchange.correct(Ef0, Ec_o, CFG, offset=(0.0, 0.06), verbose=False)


def test_what_is_not_the_bright_pair_is_refused():
    Ec, _ = _bands(18)
    Ef = fine_band(Ec, 10, "local")
    with pytest.raises(SystemExit, match="not a degenerate pair"):
        exchange.correct(Ef, Ec, exchange.BrightExchange(S0, (1, 2), A_LAT), verbose=False)
    flat = Ec.copy()
    flat[..., 3] = flat[..., 2]
    with pytest.raises(SystemExit, match="not split"):
        exchange.correct(fine_band(flat, 10, "local"), flat, CFG, verbose=False)
    chi = np.ones(Ec.shape)
    chi[0, 0, 3] = -1
    with pytest.raises(SystemExit, match="not both even"):
        exchange.correct(Ef, Ec, CFG, parity=chi.reshape(18 * 18, -1), verbose=False)
    with pytest.raises(SystemExit, match="steeper slope"):
        exchange.correct(Ef, Ec, exchange.BrightExchange(0.1, (2, 3), A_LAT), verbose=False)
    low = Ec.copy()
    low[..., 4] = Ec[..., 3] + 1e-3
    with pytest.raises(SystemExit, match="reorder"):
        exchange.correct(fine_band(low, 10, "local"), low, CFG, verbose=False)
    with pytest.raises(ValueError):
        exchange.BrightExchange(S0, (2, 4), A_LAT)
    with pytest.raises(ValueError):
        exchange.BrightExchange(S0, (2, 3), None)


def _archives(tmp_path, E, hw, seed=1):
    n, _, ne = E.shape
    nm = hw.shape[-1]
    i = np.arange(n)
    kx, ky = np.meshgrid(i / n, i / n, indexing="ij")
    qr = np.stack([kx.ravel(), ky.ravel(), np.zeros(n * n)], 1)
    rng = np.random.default_rng(seed)
    d = tmp_path / "arc"
    d.mkdir()
    for a in range(n):
        for b in range(n):
            sx, sy = (i + a) % n, (i + b) % n
            Em = E[np.ix_(sx, sy)]
            g2 = np.abs(rng.standard_normal((n, n, nm, ne, ne))) * 4e-6
            np.savez(d / f"Q{a:02d}{b:02d}.npz", g2_grid=g2.reshape(n * n, nm, ne, ne),
                     E_m_grid=Em.reshape(n * n, ne), hw_grid=hw.reshape(n * n, nm),
                     E_n_grid=Em[0, 0], q_red=qr, Q_red=np.array([a / n, b / n, 0.0]),
                     mesh=np.array([n, n, 1]))
    return xphd.load_archives(str(d / "Q*.npz"), verbose=False)


def test_the_windowed_rates_take_the_corrected_energies(tmp_path):
    n, f = 9, 4
    E = _bands(n)[0][..., :4]
    hw = np.stack([np.full((n, n), 0.008), np.full((n, n), 0.012)], -1)
    arcs = _archives(tmp_path, E, hw)
    T = 150.0
    kw = dict(refine=f, bose="crossing", deg_tol=0.0, verbose=False)
    rm0 = bte.windowed_rates(arcs, T, 0.4, **kw)
    rm = bte.windowed_rates(arcs, T, 0.4, exchange=CFG, **kw)
    assert np.array_equal(rm.meta["band"], rm0.meta["band"])
    qf = hex_norm(rm.meta["Q_red"]) * B
    Q1 = B / n
    inner = (rm.meta["band"] == 3) & (qf <= Q1 * (1 + 1e-9)) & (qf > 1e-9)
    moved = np.abs(rm.E - rm0.E) > 1e-12
    assert inner.any() and np.array_equal(moved, inner & moved) and moved.any()
    E3 = {tuple(np.round(Qr[:2], 9)): e for Qr, e, bb in
          zip(rm.meta["Q_red"], rm.E, rm.meta["band"]) if bb == 2}
    D1 = float(E[1, 0, 3] - E[1, 0, 2])
    s_b = S0 * B
    for k in np.nonzero(inner)[0]:
        x = hex_norm(rm.meta["Q_red"][k]) * 1.0
        want = E3[tuple(np.round(rm.meta["Q_red"][k][:2], 9))] + exchange.splitting(
            np.array([x]), 1 / n, D1, s_b)[0][0]
        assert rm.E[k] == pytest.approx(want, abs=1e-12)
    p = np.exp(-(rm.E - rm.E.min()) / (KB * T))
    flux = p[:, None] * rm.P
    assert np.abs(flux - flux.T).max() < 1e-8 * flux.max()
    assert rm.meta["bright_exchange"] == S0 and rm.meta["bright_pair"] == [3, 4]


def _args(**kw):
    a = argparse.Namespace(bright_exchange=None, bright_states=None, alat=None)
    a.__dict__.update(kw)
    return a


def test_command_line_options():
    assert exchange.from_args(_args()) is None
    with pytest.raises(SystemExit, match="needs --bright-states"):
        exchange.from_args(_args(bright_exchange="1.36"))
    with pytest.raises(SystemExit, match="needs --alat"):
        exchange.from_args(_args(bright_exchange="1.36", bright_states=[3, 4]))
    with pytest.raises(SystemExit, match="without --bright-exchange"):
        exchange.from_args(_args(bright_states=[3, 4]))
    c = exchange.from_args(_args(bright_exchange="linear", bright_states=[3, 4]))
    assert c.slope is None and c.pair == (2, 3)
    c = exchange.from_args(_args(bright_exchange="1.36", bright_states=[3, 4], alat=3.186))
    assert exchange.from_meta(c.as_meta()) == c
    from xphd import cli
    with pytest.raises(SystemExit, match="refined energies"):
        cli._exchange(_args(bright_exchange="linear", bright_states=[3, 4]), r=1)
