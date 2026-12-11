"""Refined out-rates at many temperatures in one pass (11 Dec)."""
import json

import numpy as np
import pytest

from xphd import bte
from xphd.core.interp import fourier_refine
from xphd.core.mesh import blockwise
from xphd.core.stats import KB_EV
from xphd.tetra import _tri_weights, _tri_weights3, triangle_weights

from test_bte_window import _archives, _model


@pytest.mark.parametrize("fw", [0.0, 2.4e-3 / 18, 1e-3])
def test_tri_weights3_is_tri_weights_bitwise(fw):
    rng = np.random.default_rng(3)
    e = rng.standard_normal((60000, 3)) * 1e-3
    e[::7, 1] = e[::7, 0]
    e[::11, 2] = e[::11, 1]
    e[::13] = 1e-4 * rng.standard_normal((len(e[::13]), 3))
    e[::17] = 0.0
    e[::19, 0] = 0.0
    e[::23, 2] = 0.0
    ref = _tri_weights(e, 0.37, fw)
    new = np.stack(_tri_weights3(e[:, 0], e[:, 1], e[:, 2], 0.37, fw), -1)
    assert np.array_equal(ref, new, equal_nan=True)


def _reference_worker(arc, T, f, acoustic_cut, fw):
    """The out-rate worker as it was before 11 Dec: full arrays, one T."""
    n1, n2, ne, nmod = arc.n1, arc.n2, arc.nexc, arc.nmod
    m1, m2 = n1 * f, n2 * f
    kT = max(KB_EV * T, 1e-12)
    tri = bte._triangulate(m1, m2)
    area = 1.0 / len(tri)
    pref = 2.0 * np.pi / bte.HBAR_EV_FS
    Ef = fourier_refine(arc.grid("E_m"), f).reshape(m1 * m2, ne)
    hf = np.maximum(fourier_refine(arc.grid("hw"), f), 0.0).reshape(m1 * m2, nmod)
    gf = blockwise(np.maximum(arc.grid("g2"), 0.0), f).reshape(m1 * m2, nmod, ne, ne)
    live = hf > acoustic_cut
    N = np.zeros_like(hf)
    N[live] = 1.0 / np.expm1(np.clip(hf[live] / kT, 0.0, 200.0))
    gf = np.where(live[:, :, None, None], gf, 0.0)
    Et = np.transpose(Ef[tri], (1, 0, 2))
    Wt = np.transpose(hf[tri], (1, 0, 2))
    Nt = np.transpose(N[tri], (1, 0, 2))
    gt = np.transpose(gf[tri], (1, 0, 2, 3, 4))
    dE = arc.E_n[None, None, :, None] - Et[:, :, None, :]
    Wb = Wt[:, :, :, None, None]
    Wa = triangle_weights(dE[:, :, None, :, :] + Wb, area, fw)
    We = triangle_weights(dE[:, :, None, :, :] - Wb, area, fw)
    acc = np.zeros(ne)
    for v in range(3):
        Nv = Nt[v][:, :, None, None]
        acc += (pref * gt[v] * (Wa[v] * Nv + We[v] * (1.0 + Nv))).sum(axis=(0, 1, 3))
    return acc


@pytest.fixture
def arcs(tmp_path):
    return _archives(tmp_path, *_model())


@pytest.mark.parametrize("chunk", [None, 37])
def test_worker_equals_full_array_sum(arcs, chunk):
    f, cut = 3, 1e-4
    fw = 2.4e-3 / (6 * f)
    Ts = [10.0, 77.0, 150.0, 300.0]
    for arc in list(arcs.values())[:5]:
        cfg = dict(T=Ts, refine=f, acoustic_cut=cut, flat_width=fw, g2_mode="const",
                   mesh=(6, 6), hw_fine=None, chunk=chunk)
        q, acc = bte._outrate_worker((arc.path, cfg))
        assert acc.shape == (len(Ts), 3)
        for t, T in enumerate(Ts):
            ref = _reference_worker(arc, T, f, cut, fw)
            assert np.abs(acc[t] - ref).max() <= 1e-12 * np.abs(ref).max()
            q1, one = bte._outrate_worker((arc.path, dict(cfg, T=T)))
            assert one.shape == (3,) and q1 == q
            assert np.abs(one - ref).max() <= 1e-12 * np.abs(ref).max()


def test_list_of_T_equals_one_T_at_a_time(arcs):
    Ts = [20.0, 120.0, 290.0]
    many = bte.refined_out_rates(arcs, Ts, refine=3, verbose=False)
    assert many.shape == (3, 6 * 6 * 3)
    for t, T in enumerate(Ts):
        one = bte.refined_out_rates(arcs, T, refine=3, verbose=False)
        assert one.shape == (6 * 6 * 3,)
        assert np.abs(many[t] - one).max() <= 1e-12 * one.max()
    assert np.all(np.diff(many.sum(axis=1)) > 0)


def test_cli_temps_files_read_back(tmp_path):
    from xphd.cli import main
    _archives(tmp_path, *_model())
    pat = str(tmp_path / "S" / "Q*.npz")
    out = str(tmp_path / "out_{T}K.npz")
    main(["--no-report", "bte", pat, "--refine", "3", "--temps", "30", "150", "300",
          "--refine-only", "--save-outrates", out])
    one = str(tmp_path / "single_150K.npz")
    main(["--no-report", "bte", pat, "--refine", "3", "--T", "150",
          "--refine-only", "--save-outrates", one])
    a = np.load(str(tmp_path / "out_150K.npz"))
    b = np.load(one)
    assert json.loads(str(a["meta"])) == json.loads(str(b["meta"]))
    assert np.abs(a["out"] - b["out"]).max() <= 1e-12 * b["out"].max()
    for T in ("30", "300"):
        assert json.loads(str(np.load(str(tmp_path / f"out_{T}K.npz"))["meta"]))["T"] == float(T)
    snap = str(tmp_path / "snaps_150K.npz")
    main(["--no-report", "bte", pat, "--refine", "3", "--T", "150", "--outrates",
          str(tmp_path / "out_150K.npz"), "--inject", "uniform", "--state", "1",
          "--t-end", "100", "--nt", "2", "--snapshots", snap])
    assert "fwhm_exph0" in np.load(snap).files
    with pytest.raises(SystemExit, match="different settings"):
        main(["--no-report", "bte", pat, "--refine", "3", "--T", "77", "--outrates",
              str(tmp_path / "out_150K.npz"), "--inject", "uniform", "--state", "1",
              "--t-end", "100", "--nt", "2"])


def test_cli_temps_needs_a_T_pattern(tmp_path):
    from xphd.cli import main
    _archives(tmp_path, *_model())
    pat = str(tmp_path / "S" / "Q*.npz")
    with pytest.raises(SystemExit):
        main(["--no-report", "bte", pat, "--refine", "3", "--temps", "30", "300",
              "--refine-only", "--save-outrates", str(tmp_path / "out.npz")])
    with pytest.raises(SystemExit):
        main(["--no-report", "bte", pat, "--refine", "3", "--temps", "30", "300",
              "--save-outrates", str(tmp_path / "out_{T}K.npz"), "--nt", "2"])
