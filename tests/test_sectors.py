"""xphd sectors and xphd sector-flux on a model with two mirror-parity sectors."""
import json

import numpy as np
import pytest

from xphd import cli, report, sectors


def _model(d, n=6, odd_scale=0.02, seed=5):
    from xphd.core.mesh import hex_norm
    d.mkdir()
    i = np.arange(n)
    kx, ky = np.meshgrid(i / n, i / n, indexing="ij")
    c = (np.cos(2 * np.pi * kx) + np.cos(2 * np.pi * ky) + np.cos(2 * np.pi * (kx + ky))) / 3
    pert = 0.003 * np.sin(2 * np.pi * kx + 0.3) * np.cos(2 * np.pi * ky + 1.1)
    EA = 2.400 + 0.20 * (1 - c) + pert
    EB = 2.408 + 0.08 * (1 - c) - pert
    E = np.sort(np.stack([EA, EB], -1), axis=-1)
    chi = np.where(np.stack([EA, EB], -1).argsort(axis=-1) == 0, 1.0, -1.0)
    s_ = np.sqrt(np.clip((1 - c) / 1.5, 0, None))
    hw = np.stack([0.020 * s_, 0.008 * s_ ** 2, np.full_like(c, 0.025),
                   np.full_like(c, 0.034)], -1)
    odd = np.array([False, True, False, True])
    qn = hex_norm(np.stack([kx, ky], -1))
    qr = np.stack([kx.ravel(), ky.ravel(), np.zeros(n * n)], 1)
    rng = np.random.default_rng(seed)
    for a in range(n):
        for b in range(n):
            sx, sy = (i + a) % n, (i + b) % n
            Em, cm = E[np.ix_(sx, sy)], chi[np.ix_(sx, sy)]
            same = chi[a, b][None, None, :, None] == cm[:, :, None, :]
            g2 = np.abs(rng.standard_normal((n, n, 4, 2, 2))) * 4e-6
            for m in range(4):
                g2[:, :, m] *= (~same if odd[m] else same)
                if odd[m]:
                    g2[:, :, m] *= odd_scale
            g2[:, :, :2] *= (qn / qn.max())[:, :, None, None, None]
            np.savez(d / f"Q{a:02d}{b:02d}.npz", g2_grid=g2.reshape(n * n, 4, 2, 2),
                     E_m_grid=Em.reshape(n * n, 2), hw_grid=hw.reshape(n * n, 4),
                     E_n_grid=Em[0, 0], q_red=qr, Q_red=np.array([a / n, b / n, 0.0]),
                     mesh=np.array([n, n, 1]), osc_Q0=np.array([1.0, 0.0]))
    np.savez(d / "parity.npz", Q_red=qr, chi=chi.reshape(n * n, 2), E=E.reshape(n * n, 2))
    return E, chi


WINDOW = ["--window", "10", "--refine", "4", "--acoustic-model", "shell",
          "--acoustic-scaling", "omega"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The model, a windowed BTE run from the even minimum, both analyses."""
    mp = pytest.MonkeyPatch()
    mp.setenv("XPHD_REPORT", "0")
    mp.setenv("XPHD_NO_BANNER", "1")
    d = tmp_path_factory.mktemp("sectors") / "m"
    _model(d)
    pat, par = str(d / "Q*.npz"), str(d / "parity.npz")
    snaps = str(d / "snaps.npz")
    cli.main(["bte", pat, "--T", "150", *WINDOW, "--parity", par, "--inject", "uniform",
              "--state", "1", "--t-end", "2000000", "--nt", "400", "--snapshots", snaps])
    cli.main(["sectors", snaps, "--parity", par, "-o", str(d / "sec.npz")])
    cli.main(["sector-flux", pat, "--parity", par, "--T", "150", *WINDOW,
              "-o", str(d / "flux.npz")])
    chi0 = np.load(par)["chi"][0]
    dip = np.zeros((3, 2), complex)
    for n, c in enumerate(chi0):
        dip[:, n] = (1 / np.sqrt(2), 1j / np.sqrt(2), 0) if c > 0 else (0, 0, 0.3)
    np.save(d / "dip.npy", dip)
    cli.main(["sectors", snaps, "--parity", par, "--dipoles", str(d / "dip.npy"),
              "-o", str(d / "sec_dip.npz")])
    yield d
    mp.undo()


def test_two_stages_and_the_exchange_time(run):
    s = np.load(run / "sec.npz")
    f = np.load(run / "flux.npz")
    assert np.isfinite(s["t_in"]) and np.isfinite(s["t_x"]) and s["t_x"] > 3 * s["t_in"]
    assert s["share_even"][0] == pytest.approx(1.0)
    assert s["share_odd"][-1] == pytest.approx(s["share_eq"][1], abs=1e-3)
    assert float(s["tau_x"]) == pytest.approx(float(f["tau_ex"][0]), rel=5e-3)
    assert float(f["slow_overlap"][0]) > 0.95
    assert float(f["tau2"][0]) <= float(f["tau_ex"][0])


def test_sector_mean_energies_add_up_to_the_gas(run):
    """The saved mean energies: the shares weight the two sector means into the mean of the
    whole gas, and each sector's settling time is saved."""
    s = np.load(run / "sec.npz")
    E_odd = np.nan_to_num(s["E_mean_odd"])
    mix = s["share_even"] * s["E_mean_even"] + s["share_odd"] * E_odd
    ok = np.isfinite(s["E_mean_even"])
    assert np.allclose(mix[ok], s["E_mean"][ok], rtol=0, atol=1e-9)
    assert np.isfinite(s["t_in_even"]) and np.isfinite(s["t_in_odd"])
    assert float(s["t_in"]) == pytest.approx(max(float(s["t_in_even"]), float(s["t_in_odd"])))


def test_only_odd_phonons_cross_and_the_shares_add_up(run):
    f = np.load(run / "flux.npz")
    share = f["by_branch"][0]
    assert share[[0, 2]].sum() == 0.0
    assert share.sum() == pytest.approx(1.0)
    assert f["hist"][0].sum() == pytest.approx(1.0)
    assert 0.0 < float(f["em_share"][0]) < 1.0
    assert float((share * f["branch_em"][0]).sum()) == pytest.approx(float(f["em_share"][0]))
    assert list(f["region_names"]) == ["G", "K", "K'", "M", "other"]
    assert f["branch_region"].shape == (1, 4, 5) and not f["branch_region"].any()


def test_parity_tables_of_other_runs_are_refused(run, tmp_path):
    d = np.load(run / "parity.npz")
    bad = tmp_path / "shifted.npz"
    np.savez(bad, Q_red=d["Q_red"], chi=d["chi"], E=d["E"] + 0.01)
    with pytest.raises(SystemExit, match="differ"):
        sectors.run_analysis(str(run / "snaps.npz"), str(bad))
    few = tmp_path / "few.npz"
    np.savez(few, Q_red=d["Q_red"], chi=d["chi"][:, :1], E=d["E"][:, :1])
    with pytest.raises(SystemExit, match="nstates"):
        sectors.run_analysis(str(run / "snaps.npz"), str(few))
    with pytest.raises(SystemExit, match="one file per temperature"):
        sectors.outrates_for(["a.npz"], [77.0, 300.0])


def test_emission_polarization_reads_the_chemical_potential(run):
    s = np.load(run / "sec_dip.npz")
    sel = json.loads(str(s["selection"]))
    assert sel["par_on_even"] == pytest.approx(1.0) and sel["z_on_odd"] == pytest.approx(1.0)
    rho, dmu, t = s["rho"], s["dmu"], s["t"]
    after = t >= float(s["t_in"])
    assert np.allclose(np.log(rho[after]), dmu[after], atol=0.15)
    near = after & (np.abs(dmu) < 0.5)
    assert np.allclose(np.log(rho[near]), dmu[near], atol=0.05)
    assert rho[-1] == pytest.approx(1.0, abs=1e-2)
    assert rho[1] < 0.1
    assert float(s["tau_rho"]) == pytest.approx(float(s["tau_x"]), rel=0.1)
    plain = np.load(run / "sec.npz")
    assert np.array_equal(plain["dmu"], s["dmu"], equal_nan=True) and "rho" not in plain.files


def test_report_draws_both(run):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    notes = []
    figs = report.plot_outputs("sectors", [str(run / "sec.npz"), str(run / "flux.npz")], notes)
    assert len(figs) == 2 and not notes
    titles = [report._figure_text(fg)[0] for fg in figs]
    assert any("parity sectors" in t for t in titles)
    assert any("exchange between" in t for t in titles)
    for fg in figs:
        plt.close(fg)
    fd = report.plot_outputs("sectors", [str(run / "sec_dip.npz")], notes)
    assert len(fd) == 1 and not notes
    head, panels, cap = report._figure_text(fd[0])
    assert any("Polarization of the emission" in p for p in panels)
    plt.close(fd[0])
    assert report.command_title("sectors") == "Parity sectors"
    assert report.PIPE_BOX["sector-flux"] == "bte"


def test_empty_sector_drains_and_near_unit_parities_are_snapped(capsys):
    """Model of GaN at 77 K: one even level 385 meV above ten odd levels (0-45 meV)."""
    T, tau = 77.0, 20.0
    kT = sectors.KB * T
    E = np.r_[0.385, np.linspace(0.0, 0.045, 10)]
    chi = np.r_[1 - 2e-5, -np.ones(10) + 2e-5]
    t = np.linspace(0.0, 3000.0, 3001)
    pe = np.exp(-t / tau)
    b = np.exp(-E[1:] / kT)
    b /= b.sum()
    h = np.exp(-t / 300.0)[:, None]
    odd = (1 - h) * b[None, :] + h * np.full(10, 0.1)[None, :]
    F = 1e-3 * np.c_[pe, (1 - pe)[:, None] * odd]
    r = sectors.analyse(t, F, E, chi, T)
    assert r["share_eq"]["even"] < 1e-20
    raw = sectors.analyse(t, F, E, chi, T, chi_snap=1.5)
    assert raw["share_eq"]["even"] > 1e-6
    d = r["drain"]["even"]
    assert abs(d["tau"] - tau) < 0.01 * tau
    assert d["t50"] == pytest.approx(tau * np.log(2), abs=1.0)
    assert d["t1"] == pytest.approx(tau * np.log(100), abs=1.0)
    assert r["t_x"] is None and r["t_x_fit"] is None
    sectors.print_analysis(r)
    out = capsys.readouterr().out
    assert "empty in equilibrium" in out
    assert r["t_in_s"]["odd"] > d["t1"]
    assert "one stage: the even sector empties" in out


def test_near_unit_parities_carry_no_even_phonon_flux(run, tmp_path):
    """sector-flux with the model's parities shortened to +-(1 - 2e-5), as single-precision BSE
    vectors give them: the even branches still carry exactly nothing between the sectors."""
    d = np.load(run / "parity.npz")
    np.savez(tmp_path / "parity_sp.npz", Q_red=d["Q_red"], E=d["E"],
             chi=d["chi"] * (1 - 2e-5))
    out = tmp_path / "flux_sp.npz"
    cli.main(["sector-flux", str(run / "Q*.npz"), "--parity", str(tmp_path / "parity_sp.npz"),
              "--T", "150", "-o", str(out)])
    share = np.load(out)["by_branch"][0]
    assert share[[0, 2]].sum() == 0.0
    assert share.sum() == pytest.approx(1.0)


def test_sector_that_stays_empty_means_nothing_crosses(capsys):
    """Model of hBN at 77 K: the even states hold the ground state, the odd ones lie 140 meV up
    and never fill; the even sector warms from its lowest state to the lattice temperature in
    300 fs."""
    T = 77.0
    kT = sectors.KB * T
    E = np.r_[np.linspace(0.0, 0.030, 8), 0.140, 0.150]
    chi = np.r_[np.ones(8) - 2e-5, -np.ones(2) + 2e-5]
    t = np.linspace(0.0, 3000.0, 3001)
    b = np.exp(-E[:8] / kT)
    b /= b.sum()
    h = np.exp(-t / 300.0)[:, None]
    start = np.r_[1.0, np.zeros(7)]
    F = 1e-3 * np.c_[(1 - h) * b[None, :] + h * start[None, :], np.zeros((len(t), 2))]
    r = sectors.analyse(t, F, E, chi, T)
    assert r["share_eq"]["odd"] < 1e-6
    sectors.print_analysis(r)
    out = capsys.readouterr().out
    assert "nothing crosses" in out
    assert "bottleneck" not in out
