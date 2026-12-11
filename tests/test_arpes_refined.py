"""xphd arpes on a windowed snapshot (xphd bte --window), each refined state drawn at its own
momentum (the default since 20 Nov 2026)."""
import numpy as np
import pytest

from xphd import arpes
from xphd.arpes import _shifted_valence, interp_matrix
from xphd.excsym import shift_map

from test_arpes_path import band, mesh
from test_arpes_valence import _mock, _setup
from test_arpes_exph import _on_bin, _snapshot

KB = 8.617333262e-5


def _windowed(path, kf, rows, E_fn, g=None, t=(0.0, 10.0)):
    """rows."""
    k_ = np.array([r[0] for r in rows])
    s_ = np.array([r[1] for r in rows])
    off = np.array([[*r[2], 0.0] for r in rows])
    F1 = np.array([r[3] for r in rows], float)
    E = np.array([E_fn(r[0], r[1]) if r[4] is None else r[4] for r in rows], float)
    gw = np.full(len(rows), 0.0 if g is None else g) if np.ndim(g) == 0 else np.asarray(g)
    np.savez(path, t=np.array(t), F=np.stack([0 * F1, F1]), Q_red=kf[k_] + off,
             Q_coarse_red=kf[k_], band=s_, E=E, T=np.array(77.0),
             fwhm_exph_t=np.stack([gw, gw]).astype(np.float32),
             fwhm_exph0=gw.astype(np.float32))
    return path


def test_shifted_valence_follows_a_smooth_band():
    for n in (6, 24):
        kf = mesh(n)
        ev = np.column_stack([band(kf), band(kf) - 1.0])
        assert np.array_equal(_shifted_valence(kf, ev, (0.0, 0.0), {}), ev)
        d = np.array([0.3 / n, -0.2 / n])
        got = _shifted_valence(kf, ev, d, {})
        assert np.allclose(got, interp_matrix(kf, kf[:, :2] - d) @ ev, atol=1e-12)
        if n == 24:
            exact = np.column_stack([band(kf[:, :2] - d), band(kf[:, :2] - d) - 1.0])
            assert np.abs(got - exact).max() < 5e-3


def test_states_on_their_parents_give_the_plain_map(monkeypatch, tmp_path):
    kf, A, E, ev, base = _setup(monkeypatch, tmp_path)
    nS = A.shape[1]
    run = base + ["--box", "G", "0.8", "--time", "10"]
    st = ((3, 0.6), (len(kf) + 10, 0.4))
    p = tmp_path / "plain.npz"
    _snapshot(p, kf, nS, 0.0, states=st)
    arpes.main(run + ["--snapshots", str(p), "-o", str(tmp_path / "p0.npz")])
    om = np.load(tmp_path / "p0.npz")["omega"]
    g = float(np.float32(_on_bin(om, 25)))
    _snapshot(p, kf, nS, np.float32(g), states=st)
    arpes.main(run + ["--snapshots", str(p), "-o", str(tmp_path / "p.npz")])
    arpes.main(run + ["--snapshots", str(p), "--eta-exph", "-o", str(tmp_path / "pe.npz")])
    w = _windowed(tmp_path / "w.npz", kf, [(3, 0, (0, 0), 0.6, None), (10, 1, (0, 0), 0.4, None),
                                          (5, 2, (0, 0), 0.0, None)],
                  lambda k, s: E[k, s], g=np.float32(g))
    arpes.main(run + ["--snapshots", str(w), "-o", str(tmp_path / "w1.npz")])
    arpes.main(run + ["--snapshots", str(w), "--eta-exph", "-o", str(tmp_path / "we.npz")])
    for a_, b_ in (("p.npz", "w1.npz"), ("pe.npz", "we.npz")):
        P, W = np.load(tmp_path / a_), np.load(tmp_path / b_)
        assert bool(W["refined"]) and not bool(W["at_parent"])
        for key in ("I", "I_fine", "edc_box", "fh"):
            ref = P[key] * P["I_norm"] if key in ("I", "I_fine") else P[key]
            got = W[key] * W["I_norm"] if key in ("I", "I_fine") else W[key]
            assert np.allclose(got, ref, rtol=1e-6, atol=1e-9 * np.abs(ref).max()), (b_, key)


def test_a_state_off_its_parent_draws_its_own_replica(monkeypatch, tmp_path):
    kf, A, E, ev, base = _setup(monkeypatch, tmp_path)
    n = int(round(np.sqrt(len(kf))))
    kp, S, Ei = 7, 0, float(E[7, 0]) + 0.02
    d = (0.3 / n, 0.1 / n)
    w = _windowed(tmp_path / "w.npz", kf, [(kp, S, d, 1.0, Ei)], lambda k, s: E[k, s])
    run = [x for x in base if x != "--valence"] + ["--time", "10", "--sigma", "0.01",
                                                   "--ne", "1500"]
    arpes.main(run + ["--snapshots", str(w), "--series", str(tmp_path / "s.npz"),
                      "-o", str(tmp_path / "w.npz.map.npz")])
    M = np.load(tmp_path / "w.npz.map.npz")
    om, I = M["omega"], M["I"] * M["I_norm"]
    W = np.sum(np.abs(A[kp, S]) ** 2, axis=2)
    kq, _ = shift_map(kf, kf[kp])
    H = Ei + (interp_matrix(kf, kf[:, :2] - np.array(d)) @ ev)[kq]
    ref = (W[:, :, None] * np.exp(-(om[None, None, :] - H[:, :, None]) ** 2
                                  / (2 * 0.01 ** 2))).sum(axis=1)
    assert np.allclose(I, ref, rtol=1e-7, atol=1e-10 * ref.max())
    Hp = E[kp, S] + ev[kq]
    refp = (W[:, :, None] * np.exp(-(om[None, None, :] - Hp[:, :, None]) ** 2
                                   / (2 * 0.01 ** 2))).sum(axis=1)
    assert not np.allclose(I, refp, rtol=1e-3, atol=1e-3 * refp.max())
    s = np.load(tmp_path / "s.npz")
    assert float(s["E_mean_t"][0]) == pytest.approx(Ei, abs=1e-12)


def test_degenerate_parents_do_not_depend_on_the_split(monkeypatch, tmp_path):
    n, nS, nv, nc = 6, 3, 2, 2
    kf = mesh(n)
    rng = np.random.default_rng(5)
    A = rng.normal(size=(len(kf), nS, len(kf), nv, nc)) + 0j
    E = 5.0 + 0.3 * rng.random((len(kf), nS))
    E[4, 1] = E[4, 0]
    _mock(monkeypatch, kf, A, E)
    ev = np.column_stack([band(kf), band(kf) - 1.0])
    np.save(tmp_path / "ev.npy", ev)
    run = ["--nstates", str(nS), "--valence-npy", str(tmp_path / "ev.npy"), "--fine", "40",
           "--ne", "200", "--min-occ", "0", "--time", "10"]
    outs = []
    for f0, f1 in ((0.8, 0.2), (0.2, 0.8)):
        w = _windowed(tmp_path / f"w{f0}.npz", kf, [(4, 0, (0.1 / n, 0), f0, 5.12),
                                                     (4, 1, (0.1 / n, 0), f1, 5.12)],
                      lambda k, s: E[k, s])
        o = tmp_path / f"o{f0}.npz"
        arpes.main(run + ["--snapshots", str(w), "-o", str(o)])
        d = np.load(o)
        outs.append((d["I"] * d["I_norm"], d["I_fine"] * d["I_norm"]))
    for x, y in zip(*outs):
        assert np.allclose(x, y, rtol=1e-10, atol=1e-14 * np.abs(x).max())


def test_boltzmann_on_the_snapshot_states(monkeypatch, tmp_path):
    kf, A, E, ev, base = _setup(monkeypatch, tmp_path)
    n = int(round(np.sqrt(len(kf))))
    rows = [(3, 0, (0, 0), 0.0, 5.05), (3, 0, (0.2 / n, 0), 0.0, 5.07),
            (10, 1, (0, -0.2 / n), 0.0, 5.10), (20, 2, (0.4 / n, 0.2 / n), 0.0, 5.21)]
    T = 150.0
    gw = np.array([0.004, 0.006, 0.008, 0.010], np.float32)
    w = _windowed(tmp_path / "w.npz", kf, rows, lambda k, s: E[k, s], g=gw)
    run = [x for x in base if x != "--valence"]
    arpes.main(run + ["--snapshots", str(w), "--boltzmann", str(T), "--eta-exph", "full",
                      "-o", str(tmp_path / "b.npz")])
    Es = np.array([r[4] for r in rows])
    B = np.exp(-(Es - Es.min()) / (KB * T))
    rows_b = [(r[0], r[1], r[2], float(b), r[4]) for r, b in zip(rows, B)]
    w2 = _windowed(tmp_path / "w2.npz", kf, rows_b, lambda k, s: E[k, s], g=gw)
    arpes.main(run + ["--snapshots", str(w2), "--time", "10", "--eta-exph", "full",
                      "-o", str(tmp_path / "s.npz")])
    Bm, Sm = np.load(tmp_path / "b.npz"), np.load(tmp_path / "s.npz")
    assert float(Bm["T"]) == T and np.isnan(float(Bm["time"]))
    for key in ("I", "I_fine"):
        assert np.allclose(Bm[key] * Bm["I_norm"], Sm[key] * Sm["I_norm"], rtol=1e-9,
                           atol=1e-12)
    assert float(Bm["E_mean"]) == pytest.approx(float(B @ Es / B.sum()), abs=1e-12)
    with pytest.raises(SystemExit):
        arpes.main(run + ["--temperature", "77", "--boltzmann", "77", "-o",
                          str(tmp_path / "x.npz")])
    with pytest.raises(SystemExit, match="--times"):
        arpes.main(run + ["--snapshots", str(w), "--boltzmann", "77", "--times", "0", "10",
                          "-o", str(tmp_path / "x{t}.npz")])
