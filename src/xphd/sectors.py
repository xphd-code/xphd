"""Mirror-parity sectors of an exciton gas."""
import json
import os

import numpy as np

KB = 8.617333262e-5
RY_EV = 13.605693122994


def load_parity(path):
    """(Q_red (nQ, 2), chi (nQ, nstates), E (nQ, nstates)) from a parity.npz."""
    d = np.load(path)
    return (np.mod(np.asarray(d["Q_red"], float)[:, :2], 1.0),
            np.real(np.asarray(d["chi"])), np.asarray(d["E"], float))


def mesh_index(Q_red, n1, n2):
    """Index a*n2 + b of the mesh point nearest each reduced Q."""
    q = np.mod(np.asarray(Q_red, float)[:, :2], 1.0)
    return (np.rint(q[:, 0] * n1).astype(int) % n1) * n2 + np.rint(q[:, 1] * n2).astype(int) % n2


def parity_lookup(parity, n1, n2, name="parity file"):
    """Row of the parity table for every point of the n1 x n2 mesh."""
    pq, chi_all, _ = parity
    off = np.abs(pq * [n1, n2] - np.rint(pq * [n1, n2])).max()
    if off > 1e-4:
        raise SystemExit(f"{name} is not on the {n1}x{n2} mesh (off by {off:.1e})")
    pidx = mesh_index(pq, n1, n2)
    lookup = np.full(n1 * n2, -1)
    lookup[pidx] = np.arange(len(pidx))
    if (lookup < 0).any() or len(np.unique(pidx)) != len(pidx):
        raise SystemExit(f"{name} does not hold every point of the {n1}x{n2} mesh exactly once")
    return lookup


def state_parities(parity, Q_red, band, E, n1, n2, on_node=None, e_tol=2e-3,
                   name="parity file"):
    """chi of every state (band at the BSE-mesh point nearest its Q) and the largest energy
    difference of the matched states (on mesh points only)."""
    pq, chi_all, E_all = parity
    band = np.asarray(band, int)
    if chi_all.shape[1] < int(band.max()) + 1:
        raise SystemExit(f"{name} has {chi_all.shape[1]} states per Q, the run "
                         f"{int(band.max()) + 1}: rerun xphd parity with --nstates "
                         f"{int(band.max()) + 1} or more")
    row = parity_lookup(parity, n1, n2, name)[mesh_index(Q_red, n1, n2)]
    chi = np.clip(chi_all[row, band], -1.0, 1.0)
    on = np.ones(len(E), bool) if on_node is None else np.asarray(on_node, bool)
    dE = float(np.abs(E_all[row, band] - np.asarray(E, float))[on].max())
    if dE > e_tol:
        raise SystemExit(f"energies of matched states differ by up to {dE * 1e3:.2f} meV "
                         f"(> {e_tol * 1e3:g} meV): the files come from different BSE "
                         f"runs or orderings")
    return chi, dE


def _settle_time(t, values, tol):
    """First time after which values stay below tol to the end (None if never)."""
    bad = ~(np.asarray(values) < tol)
    if bad[-1]:
        return None
    idx = np.nonzero(bad)[0]
    return float(t[0] if len(idx) == 0 else t[idx[-1] + 1])


def analyse(t, F, E, chi, T, d_tol=0.02, dmu_tol=0.1, separation=3.0,
            gap_floor=1e-2, overlap_level=0.99, min_share=1e-3, chi_snap=0.9,
            drain_floor=1e-6, share_floor=1e-6):
    """Sector populations, their settling and the exchange time from BTE snapshots F (nt,
    nstates) at times t (fs)."""
    t, F, E = np.asarray(t, float), np.asarray(F, float), np.asarray(E, float)
    chi = np.asarray(chi, float)
    chi = np.where(np.abs(chi) >= chi_snap, np.sign(chi), chi)
    kT = KB * T
    x = E - E.min()
    w = {"even": (1 + chi) / 2, "odd": (1 - chi) / 2}
    xm = {s: float(x[w[s] > 0].min()) if (w[s] > 0).any() else 0.0 for s in w}
    boltz = {s: w[s] * np.exp(-(x - xm[s]) / kT) for s in w}
    Z = {s: boltz[s].sum() for s in w}
    lnZ = {s: (np.log(Z[s]) - xm[s] / kT) if Z[s] > 0 else -np.inf for s in w}
    N = F.sum(axis=1)
    Ns = {s: F @ w[s] for s in w}
    share = {s: Ns[s] / N for s in w}
    share_eq = {s: float(1.0 / (1.0 + np.exp(lnZ[o] - lnZ[s])))
                for s, o in (("even", "odd"), ("odd", "even"))}

    def mean_energy(ws, temp):
        m = ws > 0
        xs = x[m]
        b = ws[m] * np.exp(-(xs - xs.min()) / (KB * temp))
        return float((b * xs).sum() / b.sum())

    def t_eff(ws, m):
        lo, hi = 1.0, 1e5
        if m <= mean_energy(ws, lo):
            return lo
        if m >= mean_energy(ws, hi):
            return hi
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if mean_energy(ws, mid) < m else (lo, mid)
        return np.sqrt(lo * hi)

    D, Teff = {}, {}
    for s in w:
        q = boltz[s] / Z[s]
        D[s] = np.full(len(t), np.nan)
        Teff[s] = np.full(len(t), np.nan)
        for k in range(len(t)):
            if Ns[s][k] <= min_share * N[k]:
                continue
            p = F[k] * w[s] / Ns[s][k]
            m = p > 0
            D[s][k] = max(float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-300))).sum()), 0.0)
            Teff[s][k] = t_eff(w[s], float((p * x).sum()))

    with np.errstate(divide="ignore", invalid="ignore"):
        dmu = (np.log(Ns["odd"]) - lnZ["odd"]) - (np.log(Ns["even"]) - lnZ["even"])
        dmu = np.where((share["even"] > share_floor) & (share["odd"] > share_floor), dmu, np.nan)
        E_mean = (F @ E) / N
        E_mean_s = {s: np.where(Ns[s] > min_share * N, (F @ (w[s] * E)) / Ns[s], np.nan)
                    for s in w}

    fitted = [s for s in w if share[s][-1] > min_share]
    t_in_s = {s: _settle_time(t, D[s], d_tol) for s in fitted}
    t_in = None if any(v is None for v in t_in_s.values()) else max(t_in_s.values())
    t_x = _settle_time(t, np.abs(dmu), dmu_tol)

    gap = np.abs(share["odd"] - share_eq["odd"])
    settled = [v for v in t_in_s.values() if v is not None]
    t_fit0 = t_in if t_in is not None else (min(settled) if settled else None)
    tau_x = t_x_fit = fit_dev = None
    if t_fit0 is not None:
        sel = (t >= t_fit0) & (gap > gap_floor)
        if sel.sum() >= 3:
            slope, icpt = np.polyfit(t[sel], np.log(gap[sel]), 1)
            if slope < 0:
                tau_x = -1.0 / slope
                fit_dev = float(np.abs(np.log(gap[sel]) - (slope * t[sel] + icpt)).max())
                odds_eq = share_eq["odd"] / share_eq["even"]
                sgn = np.sign(np.median(share["odd"][sel] - share_eq["odd"])) or -1.0
                r = odds_eq * np.exp(sgn * dmu_tol)
                gap_tol = abs(r / (1 + r) - share_eq["odd"])
                t_x_fit = float((np.log(gap_tol) - icpt) / slope)

    drain = {}
    for s in w:
        if share_eq[s] >= drain_floor or share[s][0] < 0.5:
            continue
        lo = max(100.0 * share_eq[s], share_floor)
        sel = (share[s] < 0.5) & (share[s] > lo)
        d = dict(share_eq=share_eq[s], tau=None, fit_dev=None,
                 t50=_settle_time(t, share[s], 0.5), t1=_settle_time(t, share[s], 1e-2),
                 t01=_settle_time(t, share[s], 1e-3))
        if sel.sum() >= 3:
            slope, icpt = np.polyfit(t[sel], np.log(share[s][sel]), 1)
            if slope < 0:
                d["tau"] = -1.0 / slope
                d["fit_dev"] = float(np.abs(np.log(share[s][sel]) - (slope * t[sel] + icpt)).max())
                d["fit_range"] = (float(t[sel][0]), float(t[sel][-1]))
        drain[s] = d
    if drain:
        t_x_fit = None

    p_eq = np.exp(-x / kT)
    p_eq /= p_eq.sum()
    fB = N[:, None] * p_eq[None, :]
    dot = (F * fB).sum(axis=1)
    overlap = {"cosine": dot / np.maximum(np.linalg.norm(F, axis=1) * np.linalg.norm(fB, axis=1), 1e-300),
               "ratio": dot / np.maximum((fB * fB).sum(axis=1), 1e-300)}
    t_ov = {k: _settle_time(t, np.abs(1 - v), 1 - overlap_level) for k, v in overlap.items()}
    t_ov_s = {}
    for s in fitted:
        Fs = F * w[s]
        fs = Ns[s][:, None] * (boltz[s] / Z[s])[None, :]
        c = (Fs * fs).sum(axis=1) / np.maximum(np.linalg.norm(Fs, axis=1) * np.linalg.norm(fs, axis=1), 1e-300)
        t_ov_s[s] = _settle_time(t, 1 - c, 1 - overlap_level)

    t_floor = float(t[t > 0][0]) if (t > 0).any() else 1.0
    t_x_use = t_x if t_x is not None else t_x_fit
    ratio = (t_x_use / max(t_in, t_floor)) if (t_in is not None and t_x_use is not None) else None
    return dict(t=t, T=T, N=N, share=share, share_eq=share_eq, D=D, Teff=Teff, dmu=dmu,
                E_mean=E_mean, E_mean_s=E_mean_s,
                t_in_s=t_in_s, t_in=t_in, t_x=t_x, tau_x=tau_x, t_x_fit=t_x_fit,
                fit_dev=fit_dev, t_fit0=t_fit0, overlap=overlap, t_ov=t_ov, t_ov_s=t_ov_s,
                fitted=fitted, ratio=ratio, two_stage=(ratio is not None and ratio >= separation),
                drain=drain,
                F_last_max=float(F[-1].max()),
                settings=dict(d_tol=d_tol, dmu_tol=dmu_tol, separation=separation,
                              gap_floor=gap_floor, overlap_level=overlap_level,
                              min_share=min_share, chi_snap=chi_snap, share_floor=share_floor,
                              drain_floor=drain_floor))


def light_cone(Q_red, tol=1e-6):
    """Mask of the states at Q = 0, the light cone of the mesh."""
    q = np.asarray(Q_red, float)[:, :2]
    return np.all(np.abs((q + 0.5) % 1.0 - 0.5) < tol, axis=1)


def emission(r, F, E, chi, band, Q_red, dipoles, gap_floor=1e-2, rho_window=0.5):
    """Polarization of the emission from the light cone, from the populations."""
    d = np.asarray(dipoles)
    if d.ndim != 2 or d.shape[0] != 3:
        raise SystemExit(f"dipoles have shape {d.shape}: expected (3, nstates) from xphd dipoles")
    lc = light_cone(Q_red)
    if not lc.any():
        raise SystemExit("no state at Q = 0 in the snapshots: the light cone is empty")
    b = np.asarray(band, int)[lc]
    if b.max() >= d.shape[1]:
        raise SystemExit(f"the run has state {b.max() + 1} at Q = 0, the dipole file only "
                         f"{d.shape[1]} (run xphd dipoles on the same BSE)")
    w_par = (np.abs(d[0, b]) ** 2 + np.abs(d[1, b]) ** 2)
    w_z = np.abs(d[2, b]) ** 2
    c = np.asarray(chi, float)[lc]
    if w_par.sum() <= 0:
        raise SystemExit("no in-plane dipole on any light-cone state")
    sel = dict(par_on_even=float(w_par[c > 0].sum() / w_par.sum()),
               z_on_odd=float(w_z[c < 0].sum() / w_z.sum()) if w_z.sum() > 0 else np.nan)
    Fl = np.asarray(F, float)[:, lc]
    I_par, I_z = Fl @ w_par, Fl @ w_z
    kT = KB * r["T"]
    p = np.exp(-(np.asarray(E, float)[lc] - np.asarray(E, float).min()) / kT)
    R_eq = float((p @ w_z) / (p @ w_par))
    t = r["t"]
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (I_z / I_par) / R_eq if R_eq > 0 else np.full(len(t), np.nan)
    out = dict(I_par=I_par, I_z=I_z, R_eq=R_eq, rho=rho, n_light_cone=int(lc.sum()),
               selection=sel, tau_rho=None, rho_dev=None)
    if R_eq > 0 and r["t_in"] is not None:
        after = (t >= r["t_in"]) & np.isfinite(rho) & (rho > 0)
        if after.any():
            out["rho_dev"] = float(np.abs(np.log(rho[after]) - r["dmu"][after]).max())
        g = np.abs(rho - 1)
        fit = after & (g > gap_floor) & (g < rho_window)
        if fit.sum() >= 3:
            slope, _ = np.polyfit(t[fit], np.log(g[fit]), 1)
            if slope < 0:
                out["tau_rho"] = -1.0 / slope
    return out


def print_emission(e, r):
    """The polarization block of the printout."""
    s = e["selection"]
    print(f"\npolarization of the light-cone emission ({e['n_light_cone']} states at Q = 0)")
    print(f"   selection rule: {100 * s['par_on_even']:.3f}% of the in-plane strength on even "
          f"states, " + (f"{100 * s['z_on_odd']:.3f}% of the z strength on odd states"
                         if np.isfinite(s["z_on_odd"]) else "no z strength at all"))
    if not e["R_eq"] > 0:
        print("   no out-of-plane dipole in the light cone: the odd sector does not emit "
              "directly, and I_z / I_par is zero throughout")
        return
    print(f"   I_z / I_par at Boltzmann ({r['T']:.0f} K): R_eq = {e['R_eq']:.3e}")
    t, rho, dmu = r["t"], e["rho"], r["dmu"]
    print(f"\n{'t (fs)':>10} {'R/R_eq':>10} {'exp(dmu/kT)':>12}")
    tpos = t > 0
    for k in np.unique(np.rint(np.geomspace(max(1, np.argmax(tpos)), len(t) - 1, 10)).astype(int)):
        print(f"{t[k]:10.4g} {rho[k]:10.4g} {np.exp(dmu[k]):12.4g}")
    if e["rho_dev"] is not None:
        print(f"   from t_in = {r['t_in']:.4g} fs: R/R_eq = exp(dmu/kT) to {e['rho_dev']:.2e} in ln "
              f"(exact when both sectors are internally Boltzmann)")
    if e["tau_rho"] is not None:
        tx = r["tau_x"]
        print(f"   R/R_eq - 1 decays with {e['tau_rho']:.4g} fs"
              + (f" (tau_x = {tx:.4g} fs)" if tx is not None else ""))


def print_analysis(r):
    """The table, the settling times, tau_x, the overlap times and the verdict."""
    t, s_ = r["t"], r["settings"]
    share, D, Teff, dmu = r["share"], r["D"], r["Teff"], r["dmu"]
    print(f"\nparticle number: {r['N'][0]:.6g} -> {r['N'][-1]:.6g} "
          f"(drift {abs(r['N'][-1] / r['N'][0] - 1):.1e})")
    print(f"Boltzmann shares at {r['T']:.0f} K: even {100 * r['share_eq']['even']:.4g}%, "
          f"odd {100 * r['share_eq']['odd']:.4g}%")
    print(f"\n{'t (fs)':>10} {'odd share':>10} {'D even':>9} {'D odd':>9} {'T_eff even':>11} "
          f"{'T_eff odd':>10} {'dmu/kT':>8}")
    tpos = t > 0
    def cell(v, spec, width, unit=""):
        return f"{format(v, spec) + unit:>{width}}" if np.isfinite(v) else f"{'-':>{width}}"
    blank_D = blank_mu = False
    for k in np.unique(np.rint(np.geomspace(max(1, np.argmax(tpos)), len(t) - 1, 12)).astype(int)):
        blank_D |= not (np.isfinite(D['even'][k]) and np.isfinite(D['odd'][k]))
        blank_mu |= not np.isfinite(dmu[k])
        print(f"{t[k]:10.4g} {100 * share['odd'][k]:9.2f}% {cell(D['even'][k], '.3g', 9)} "
              f"{cell(D['odd'][k], '.3g', 9)} {cell(Teff['even'][k], '.1f', 11, 'K')} "
              f"{cell(Teff['odd'][k], '.1f', 10, 'K')} {cell(dmu[k], '.3f', 8)}")
    if blank_D:
        print(f"   -  D, T_eff: the sector holds less than {100 * s_['min_share']:g} % of the "
              f"excitons, too few for a distribution")
    if blank_mu:
        print(f"   -  dmu: a sector's share is below {s_['share_floor']:g}, the solver's "
              f"numerical floor")

    def fs_text(v):
        return f"{v:.4g} fs" if v is not None else "not by the end of the run"

    print("\nsettling times")
    for s in r["fitted"]:
        print(f"   inside the {s:4s} sector (D < {s_['d_tol']}): {fs_text(r['t_in_s'][s])}")
    if r["t_x"] is not None:
        print(f"   between the sectors (|dmu|/kT < {s_['dmu_tol']}): {r['t_x']:.4g} fs")
    elif r.get("drain"):
        print(f"   between the sectors (|dmu|/kT < {s_['dmu_tol']}): not reachable -- "
              f"a sector is empty in equilibrium (below)")
    else:
        print(f"   between the sectors (|dmu|/kT < {s_['dmu_tol']}): not by the end "
              f"(dmu/kT = {dmu[-1]:+.3f})")
    print(f"   end: odd share {100 * share['odd'][-1]:.2f}% against Boltzmann "
          f"{100 * r['share_eq']['odd']:.2f}%")
    if np.isfinite(dmu[-1]):
        print(f"   end: |dmu|/kT = {abs(dmu[-1]):.1e}; largest occupation {r['F_last_max']:.1e} "
              f"(Bose-Einstein differs from Boltzmann by about this)")
    else:
        print("   end: dmu undefined (a sector's population is at the numerical zero)")

    for s, d in r.get("drain", {}).items():
        print(f"\nthe {s} sector is empty in equilibrium (share {d['share_eq']:.2g}): "
              f"|dmu|/kT < {s_['dmu_tol']} would need that share, so the crossing is read "
              f"from how the sector empties")
        if d["tau"] is not None:
            print(f"   {s} share ~ exp(-t/tau), tau = {d['tau']:.4g} fs  (fit from "
                  f"{d['fit_range'][0]:.4g} to {d['fit_range'][1]:.4g} fs; worst deviation "
                  f"{d['fit_dev']:.2f} in ln)")
        print(f"   below 50 %: {fs_text(d['t50'])}   below 1 %: {fs_text(d['t1'])}   "
              f"below 0.1 %: {fs_text(d['t01'])}")

    print("\nexchange time")
    if r.get("drain"):
        print("   read from the emptying of the sector above")
    elif r["tau_x"] is None:
        print(f"   not fitted: the sectors are not internally Boltzmann while the gap is above "
              f"{s_['gap_floor']} (run longer, or lower --gap-floor)")
    else:
        print(f"   tau_x = {r['tau_x']:.4g} fs  (exp fit of |odd share - Boltzmann| from "
              f"{r['t_fit0']:.4g} fs while the gap > {s_['gap_floor']}; worst deviation from "
              f"the line {r['fit_dev']:.2f} in ln)")
        print(f"   t_x from the fit: {r['t_x_fit']:.4g} fs"
              + (f"   (measured {r['t_x']:.4g} fs)" if r["t_x"] is not None
                 else "   (the run ends before t_x)"))
        if r["fit_dev"] > 0.1:
            print("   [warn] the approach is not a single exponential over the fitted range: "
                  "read tau_x as an average")

    print(f"\noverlap with Boltzmann (Chan et al.'s measure) reaching {s_['overlap_level']}")
    for k in r["overlap"]:
        print(f"   whole gas, {k:6s} reading: {fs_text(r['t_ov'][k])}")
    for s in r["fitted"]:
        print(f"   {s:4s} sector alone (cosine):  {fs_text(r['t_ov_s'][s])}")

    print("\nVERDICT")
    t_in, t_x = r["t_in"], r["t_x"]
    floor = s_.get("share_floor", 1e-6)
    for s, o in (("odd", "even"), ("even", "odd")):
        if r["share_eq"][s] < floor and np.nanmax(share[s]) < floor:
            print(f"   nothing crosses: the excitons start in the {o} sector, which holds the "
                  f"ground state; the {s} sector holds {r['share_eq'][s]:.1e} of them in "
                  f"equilibrium and stays below {floor:g} throughout the run")
            if t_in is not None:
                print(f"   the {o} sector settles internally by {t_in:.4g} fs")
            else:
                print(f"   the {o} sector has not settled internally by {t[-1]:.4g} fs: run longer")
            return
    t_x_use = t_x if t_x is not None else r["t_x_fit"]
    dr = [(s, d) for s, d in r.get("drain", {}).items() if d["t1"] is not None]
    if dr and t_in is not None:
        s, d = dr[0]
        q = d["t1"] / max(t_in, float(t[t > 0][0]) if (t > 0).any() else 1.0)
        if q >= s_["separation"]:
            print(f"   two-stage relaxation: the populated sector settles by {t_in:.4g} fs, "
                  f"the {s} sector empties (below 1 %) only by {d['t1']:.4g} fs ({q:.1f} times later)")
        else:
            print(f"   one stage: the {s} sector empties (below 1 % by {d['t1']:.4g} fs"
                  + (f", tau = {d['tau']:.3g} fs" if d["tau"] is not None else "")
                  + (f") before the other has settled internally ({t_in:.4g} fs)" if q < 1
                     else f") on the time scale on which the other settles ({t_in:.4g} fs; "
                          f"ratio {q:.1f} < {s_['separation']})"))
        return
    if t_in is None:
        print("   at least one sector is not internally Boltzmann by the end of the run: run "
              "longer before reading anything into the sector times")
    elif t_x_use is None:
        print(f"   each sector is internally Boltzmann from {t_in:.4g} fs, but the two have not "
              f"equilibrated with each other by {t[-1]:.4g} fs (dmu/kT = {dmu[-1]:+.3f}):")
        print("   a sector-resolved quasi-equilibrium that outlasts the run -- the parity "
              "bottleneck; run longer to find t_x")
    else:
        tag = "" if t_x is not None else " (t_x extrapolated from tau_x)"
        if r["two_stage"]:
            print(f"   two-stage relaxation: the sectors settle internally by {t_in:.4g} fs and "
                  f"with each other only by {t_x_use:.4g} fs ({r['ratio']:.1f} times later){tag}")
        else:
            print(f"   one stage: the sectors settle internally ({t_in:.4g} fs) and with each "
                  f"other ({t_x_use:.4g} fs) on the same time scale (ratio {r['ratio']:.1f} "
                  f"< {s_['separation']}){tag}")


def save_analysis(r, path):
    """The time series and the times, for plotting (np.nan where undefined)."""
    nan = lambda v: np.nan if v is None else float(v)
    np.savez(path, t=r["t"], T=float(r["T"]),
             share_even=r["share"]["even"], share_odd=r["share"]["odd"],
             share_eq=np.array([r["share_eq"]["even"], r["share_eq"]["odd"]]),
             D_even=r["D"]["even"], D_odd=r["D"]["odd"],
             Teff_even=r["Teff"]["even"], Teff_odd=r["Teff"]["odd"], dmu=r["dmu"],
             E_mean=r["E_mean"], E_mean_even=r["E_mean_s"]["even"],
             E_mean_odd=r["E_mean_s"]["odd"],
             t_in=nan(r["t_in"]), t_in_even=nan(r["t_in_s"].get("even")),
             t_in_odd=nan(r["t_in_s"].get("odd")), t_x=nan(r["t_x"]), tau_x=nan(r["tau_x"]),
             t_x_fit=nan(r["t_x_fit"]), overlap_cosine=r["overlap"]["cosine"],
             drain=json.dumps({s: {k: v for k, v in d.items()}
                               for s, d in r.get("drain", {}).items()}),
             overlap_ratio=r["overlap"]["ratio"],
             settings=json.dumps(r["settings"]),
             **({} if "emission" not in r else dict(
                 I_par=r["emission"]["I_par"], I_z=r["emission"]["I_z"],
                 R_eq=r["emission"]["R_eq"], rho=r["emission"]["rho"],
                 tau_rho=nan(r["emission"]["tau_rho"]),
                 selection=json.dumps(r["emission"]["selection"]))))


def reciprocal_metric(save):
    """In-plane metric of (b1, b2) and the reciprocal vectors from a yambo SAVE."""
    from .yambo import lattice
    ylat = lattice(save)
    lat = np.asarray(ylat.lat, float)
    B = 2 * np.pi * np.linalg.inv(lat).T
    return ylat, lat, B, B[:2, :2] @ B[:2, :2].T


class Regions:
    """Zone regions G, K, K', M or 'other' within `radius` |b| of a point."""
    NAMES = ["G", "K", "K'", "M", "other"]

    def __init__(self, G2, radius=0.12):
        self.G2, self.radius = G2, radius
        self.bnorm = float(np.sqrt(G2[0, 0]))
        cands = np.array([[u, v] for u in (0, 1 / 3, 1 / 2, 2 / 3) for v in (0, 1 / 3, 1 / 2, 2 / 3)])
        cn = self.norm(cands)
        K = cands[np.isclose(cn, self.bnorm / np.sqrt(3), rtol=1e-3)]
        M = cands[np.isclose(cn, self.bnorm / 2, rtol=1e-3)]
        if len(K) != 2 or len(M) != 3:
            raise SystemExit(f"found {len(K)} K and {len(M)} M points: is the lattice hexagonal?")
        self.points = {"G": np.zeros(2), "K": K[0], "K'": K[1], "M": M[0], "M2": M[1], "M3": M[2]}

    def norm(self, d):
        """|d| in Cartesian units for reduced in-plane d, over the nearest images."""
        best = np.full(np.shape(d)[:-1], np.inf)
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                e = np.asarray(d) - np.array([s1, s2])
                best = np.minimum(best, np.sqrt(np.einsum("...i,ij,...j->...", e, self.G2, e)))
        return best

    def of(self, red):
        names = list(self.points)
        dist = np.stack([self.norm(np.mod(red, 1.0) - p) for p in self.points.values()], -1) / self.bnorm
        near = np.argmin(dist, axis=1)
        return np.array([("M" if names[k].startswith("M") else names[k])
                         if dist[i, k] < self.radius else "other" for i, k in enumerate(near)])


def phonon_labels(elph, perm, n1, n2, hw_coarse, B, names_odd, names_even, acoustic_cut):
    """Parity, out-of-plane weight w_z, longitudinal fraction L and a name by energy rank within
    the parity class, at every mesh q and branch, from the el-ph database behind the
    archives."""
    from netCDF4 import Dataset
    from .mirror import phonon_parity
    db = Dataset(elph)
    q_db = np.mod(np.asarray(db.variables["qpoints"][:], float)[:, :2], 1.0)
    freq = np.abs(np.asarray(db.variables["FREQ"][...].data, float)) * RY_EV
    ev = db.variables["POLARIZATION_VECTORS"][:]
    ev = np.asarray(ev[..., 0]) + 1j * np.asarray(ev[..., 1])
    db.close()
    qi = np.rint(q_db * [n1, n2]).astype(int)
    if np.abs(q_db * [n1, n2] - qi).max() > 1e-3:
        raise SystemExit(f"{elph}: q-points are not on the {n1}x{n2} mesh")
    m_db = (qi[:, 0] % n1) * n2 + qi[:, 1] % n2
    if len(np.unique(m_db)) != n1 * n2:
        raise SystemExit(f"{elph} does not hold every mesh q exactly once")
    order = np.argsort(m_db)
    freq, ev = freq[order], ev[order]
    dfreq = np.abs(freq - hw_coarse).max() * 1e3
    print(f"el-ph modes vs the archives' phonons: max difference {dfreq:.4f} meV"
          + ("" if dfreq < 0.5 else "   <-- NOT the same order: names unreliable"))
    par = phonon_parity(ev, perm)
    nrm = (np.abs(ev) ** 2).sum((-1, -2))
    wz = (np.abs(ev[..., 2]) ** 2).sum(-1) / nrm
    grid_red = np.stack(np.meshgrid(np.arange(n1) / n1, np.arange(n2) / n2, indexing="ij"),
                        -1).reshape(-1, 2)
    qc = grid_red @ B[:2, :2]
    qn = np.linalg.norm(qc, axis=1)
    qh = np.where(qn[:, None] > 1e-9, qc / np.maximum(qn[:, None], 1e-300), 0.0)
    L = np.abs(np.einsum("qmad,qd->qm", ev[..., :2], qh)) ** 2 / np.maximum(
        (np.abs(ev[..., :2]) ** 2).sum((-1, -2)), 1e-300)
    name = np.full((n1 * n2, hw_coarse.shape[1]), "?", dtype=object)
    for q in range(n1 * n2):
        for odd, names in ((True, names_odd), (False, names_even)):
            idx = [m for m in np.argsort(hw_coarse[q]) if (par[q, m] < 0) == odd]
            for r, m in enumerate(idx):
                name[q, m] = names[r] if r < len(names) else f"{'odd' if odd else 'even'}{r + 1}"
            if not odd and len(idx) >= 2 and "TA" in names[:2] and "LA" in names[:2]:
                lo2 = idx[:2]
                ta, la = (lo2 if L[q, lo2[0]] <= L[q, lo2[1]] else lo2[::-1])
                name[q, ta], name[q, la] = "TA", "LA"
    print(f"phonon parity from the atom permutation {[int(p) for p in perm]}: "
          f"{100 * np.mean(np.abs(np.abs(par) - 1) < 0.1):.1f}% of (q, branch) are clean +-1")
    ac0 = np.nonzero(hw_coarse[0] <= acoustic_cut)[0]
    r1 = qn[qn > 1e-9].min()
    sh1 = np.nonzero(np.abs(qn - r1) < 1e-6 * r1)[0]
    for m in ac0:
        par[0, m] = par[sh1, m].mean()
        wz[0, m] = wz[sh1, m].mean()
        L[0, m] = L[sh1, m].mean()
        name[0, m] = name[sh1[0], m]
    print("  q = 0 acoustic labels taken from the first shell: "
          + ", ".join(f"branch {m + 1} {name[0, m]} ({par[0, m]:+.2f})" for m in ac0))
    return par, name, wz, L


def flux(rm, chi, T, n1, n2, hw_coarse, hwq, acoustic, scale=None, regions=None,
         labels=None, top=10, window=None, chi_snap=0.9, share_floor=1e-6):
    """Exchange time and the decomposition of the even -> odd equilibrium flux for the rate
    matrix rm (with channels) of `xphd bte`."""
    from .bte import state_labels
    nm = hw_coarse.shape[1]
    m1, m2, _ = rm.dims
    Q_red, s_band = state_labels(rm)
    s_band = np.asarray(s_band, int)
    nst = len(rm.E)
    s_i = np.rint(np.mod(Q_red[:, 0], 1.0) * m1).astype(int) % m1
    s_j = np.rint(np.mod(Q_red[:, 1], 1.0) * m2).astype(int) % m2
    s_qf = s_i * m2 + s_j
    Qc = rm.meta.get("Q_coarse_red", Q_red)
    chi = np.asarray(chi, float)
    chi = np.where(np.abs(chi) >= chi_snap, np.sign(chi), chi)
    w_e, w_o = (1 + chi) / 2, (1 - chi) / 2
    x = rm.E - rm.E.min()
    region = regions.of(Q_red[:, :2]) if regions is not None else np.full(nst, "-")
    qgrid = np.stack(np.meshgrid(np.arange(m1) / m1, np.arange(m2) / m2, indexing="ij"),
                     -1).reshape(-1, 2)
    q_region = regions.of(qgrid) if regions is not None else np.full(len(qgrid), "-")
    q_shell = (regions.norm(qgrid) / (regions.bnorm / n1) if regions is not None else None)
    qpair = (((s_i[None, :] - s_i[:, None]) % m1) * m2 + (s_j[None, :] - s_j[:, None]) % m2)
    s_pc = mesh_index(Qc, n1, n2)
    pa, pb = s_pc // n2, s_pc % n2
    qcpair = (((pa[None, :] - pa[:, None]) % n1) * n2 + (pb[None, :] - pb[:, None]) % n2)

    kT = KB * T
    p = np.exp(-x / kT)
    p /= p.sum()
    s_e, s_o = float(p @ w_e), float(p @ w_o)
    P = rm.P
    fl = p[:, None] * P
    J_eo = float(w_e @ fl @ w_o)
    J_oe = float(w_o @ fl @ w_e)
    print(f"phonon occupations: bose = {rm.meta.get('bose', '?')}")
    print(f"Boltzmann shares: even {100 * s_e:.4g}%, odd {100 * s_o:.4g}%")
    empty = [n for n, s in (("even", s_e), ("odd", s_o)) if s < share_floor]
    if not (J_eo > 0 and s_e > 0 and s_o > 0):
        print("no flux between the sectors at this temperature: no exchange time, nothing "
              "to decompose")
        nreg = len(Regions.NAMES)
        nan = float("nan")
        bins0 = np.arange(0.0, 1e3 * hwq.max() + 1.5, 1.0)
        return dict(T=T, J=0.0, s_even=s_e, s_odd=s_o, tau2=float("inf"),
                    tau_ex=float("inf"), slow_overlap=nan, em_share=nan, tau_opt=float("inf"),
                    sub1=nan, sub05=nan, same1=nan, hw_mean=nan,
                    hw_pct={10: nan, 50: nan, 90: nan}, by_branch=np.zeros(nm),
                    branch_names=["-"] * nm, branch_region=np.zeros((nm, nreg)),
                    branch_em=np.zeros(nm), region_names=list(Regions.NAMES), even_leak=nan,
                    hist=np.zeros(len(bins0) - 1), bins=bins0, empty=empty)
    tau2 = 1.0 / (J_eo * (1 / s_e + 1 / s_o))

    sq = np.sqrt(p)
    Ssym = fl / np.maximum(np.outer(sq, sq), 1e-300)
    Ssym = 0.5 * (Ssym + Ssym.T)
    Ssym[np.diag_indices(nst)] -= P.sum(axis=1)
    lam, U = np.linalg.eigh(Ssym)
    del Ssym
    v = sq * (w_o / s_o - w_e / s_e)
    c2 = (U.T @ v) ** 2 / (v @ v)
    del U
    slow = lam < -1e-12 * np.abs(lam).max()
    k_dom = int(np.argmax(np.where(slow, c2, -1.0)))
    tau_ex = -1.0 / lam[k_dom]

    print(f"inter-sector flux J = {J_eo:.4e} per fs per exciton   "
          f"(detailed balance: |J_eo - J_oe| / J = {abs(J_eo - J_oe) / J_eo:.1e})")
    print(f"exchange time   two-sector estimate {tau2 / 1e3:9.3f} ps")
    print(f"                slowest mode        {tau_ex / 1e3:9.3f} ps   "
          f"(carries {100 * c2[k_dom]:.1f}% of the sector imbalance)")
    for n in empty:
        print(f"   the {n} sector holds {s_e if n == 'even' else s_o:.1e} of the excitons in "
              f"equilibrium (below {share_floor:g}): there is no exchange between two populated "
              f"sectors, and these times describe how a vanishing population relaxes. If light "
              f"fills the {n} sector, read its emptying from xphd sectors (the drain); if light "
              f"leaves it empty, nothing crosses. The decomposition below is still the "
              f"equilibrium flux, carried by odd phonons only.")

    nq = m1 * m2
    Jqc = np.zeros((2, nq, nm))
    Jcc = np.zeros((2, n1 * n2, nm))
    pair = np.zeros((nst, nst))
    best = np.zeros((nst, nst))
    best_c = np.zeros((nst, nst), np.int16)
    wi = p * w_e
    for tt in (0, 1):
        for c in range(nm):
            M = rm.channels[tt, c].astype(float)
            if scale is not None:
                M = M * scale
            f = wi[:, None] * M * w_o[None, :]
            Jqc[tt, :, c] = np.bincount(qpair.ravel(), f.ravel(), minlength=nq)
            Jcc[tt, :, c] = np.bincount(qcpair.ravel(), f.ravel(), minlength=n1 * n2)
            pair += f
            upd = f > best
            best[upd] = f[upd]
            best_c[upd] = tt * nm + c
    del fl
    Jtot = Jqc.sum()
    print(f"decomposition closes: sum over channels / J = {Jtot / J_eo:.6f}")
    em_share = Jqc[1].sum() / Jtot
    print(f"even -> odd: {100 * em_share:.1f}% by phonon emission, "
          f"{100 * (1 - em_share):.1f}% by absorption")

    J_opt = float(Jqc[:, :, ~acoustic].sum())
    tau_opt = 1.0 / (J_opt * (1 / s_e + 1 / s_o)) if J_opt > 0 else float("inf")
    print(f"optical phonons alone: {100 * J_opt / Jtot:.1f}% of J -> tau_x (two-sector) "
          f"{tau_opt / 1e3:.3f} ps")
    sub1 = sub05 = np.nan
    if q_shell is not None:
        J_ac = Jqc[:, :, acoustic].sum(axis=(0, 2))
        sub1, sub05 = float(J_ac[q_shell < 1 - 1e-9].sum()), float(J_ac[q_shell < 0.5].sum())
        print(f"acoustic phonons with |q| below the first {n1}x{n2} shell: {100 * sub1 / Jtot:.1f}% "
              f"of J ({100 * sub05 / Jtot:.1f}% below half of it)"
              + ("  <- carried below the mesh by the acoustic scaling"
                 if window is not None and sub1 > 0.05 * Jtot else ""))
    same1 = float(Jcc[:, 0][:, acoustic].sum())
    if window is not None:
        print(f"  of which pairs with the same parent (the cell around q = 0): "
              f"{100 * same1 / Jtot:.1f}% of J")

    hw_w = Jqc.sum(axis=0).ravel()
    hw_e = (hwq * 1e3).ravel()
    order_e = np.argsort(hw_e)
    cdf = np.cumsum(hw_w[order_e]) / hw_w.sum()
    pct = {k: hw_e[order_e][np.searchsorted(cdf, k / 100)] for k in (10, 50, 90)}
    hw_mean = float((hw_w * hw_e).sum() / hw_w.sum())
    print(f"phonon energy of the crossing (flux-weighted): mean {hw_mean:.1f} meV, "
          f"median {pct[50]:.1f}, 10-90% {pct[10]:.1f}-{pct[90]:.1f} meV")

    by_branch = Jqc.sum(axis=(0, 1)) / Jtot
    names_branch = ["-"] * nm
    reg_names = Regions.NAMES
    branch_region = np.zeros((nm, len(reg_names)))
    branch_em = np.zeros(nm)
    print(f"\n  {'branch':>6} {'name':>9} {'parity':>7} {'share':>7} {'mean hw':>8} {'w_z':>5} "
          f"{'L':>5}  " + " ".join(f"{r:>6}" for r in reg_names) + "   em/abs")
    for c in np.argsort(by_branch)[::-1]:
        wq = Jqc[:, :, c].sum(axis=0)
        mean_hw = float((wq * hwq[:, c]).sum() / max(wq.sum(), 1e-300)) * 1e3
        reg = [wq[q_region == r].sum() / max(wq.sum(), 1e-300) for r in reg_names]
        branch_region[c] = reg
        branch_em[c] = Jqc[1, :, c].sum() / max(Jqc[:, :, c].sum(), 1e-300)
        if labels is not None:
            par, name, wz_, L_ = labels
            wc = Jcc[:, :, c].sum(axis=0)
            dom = {}
            for q in np.nonzero(wc > 1e-3 * wc.max())[0]:
                dom[name[q, c]] = dom.get(name[q, c], 0.0) + wc[q]
            names_branch[c] = max(dom, key=dom.get) if dom else "?"
            pv = float((wc * par[:, c]).sum() / max(wc.sum(), 1e-300))
            wzv = float((wc * wz_[:, c]).sum() / max(wc.sum(), 1e-300))
            Lv = float((wc * L_[:, c]).sum() / max(wc.sum(), 1e-300))
            extra, extra2 = f"{names_branch[c]:>9} {pv:+7.2f}", f"{wzv:5.2f} {Lv:5.2f}"
        else:
            extra, extra2 = f"{'-':>9} {'-':>7}", f"{'-':>5} {'-':>5}"
        if by_branch[c] < 1e-3:
            continue
        emab = Jqc[1, :, c].sum() / max(Jqc[:, :, c].sum(), 1e-300)
        print(f"  {c + 1:6d} {extra} {100 * by_branch[c]:6.1f}% {mean_hw:7.1f}  {extra2}  "
              + " ".join(f"{100 * r:5.1f}%" for r in reg) + f"   {100 * emab:3.0f}/{100 * (1 - emab):3.0f}")

    even_leak = np.nan
    if labels is not None:
        par, name = labels[0], labels[1]
        Jq = Jcc.sum(axis=0)
        even_leak = float(Jq[par > 0.1].sum() / Jtot)
        by_name = {}
        for q, c in zip(*np.nonzero(Jq > 0)):
            by_name[name[q, c]] = by_name.get(name[q, c], 0.0) + Jq[q, c] / Jtot
        print("\n  by phonon character: " + ", ".join(
            f"{k} {100 * v:.1f}%" for k, v in sorted(by_name.items(), key=lambda kv: -kv[1]) if v > 1e-3))
        print(f"  carried by EVEN phonons (forbidden by the selection rule): {100 * even_leak:.2e}%")

    fi, fj = pair.sum(axis=1), pair.sum(axis=0)

    def state_groups(fs):
        out = {}
        for i in np.nonzero(fs > 0)[0]:
            key = f"{region[i]} band {s_band[i] + 1}"
            out[key] = out.get(key, 0.0) + fs[i] / Jtot
        return sorted(out.items(), key=lambda kv: -kv[1])[:6]
    print("\n  leaves from (even):  " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in state_groups(fi)))
    print("  arrives at (odd):    " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in state_groups(fj)))

    print(f"\n  top {top} transitions even -> odd (share of J):")
    print(f"  {'share':>6}  {'from':>14} {'E-Emin':>7}   {'to':>14} {'E-Emin':>7}   "
          f"{'branch':>6} {'name':>6} {'hw meV':>7}  em/ab")
    for flat in np.argsort(pair.ravel())[::-1][:top]:
        i, j = divmod(int(flat), nst)
        tt, c = divmod(int(best_c[i, j]), nm)
        q = qpair[i, j]
        nmq = labels[1][qcpair[i, j], c] if labels is not None else "-"
        print(f"  {100 * pair[i, j] / Jtot:5.2f}%  {region[i]:>5} b{s_band[i] + 1} Q{s_qf[i]:<5d}"
              f"{x[i] * 1e3:7.2f}   {region[j]:>5} b{s_band[j] + 1} Q{s_qf[j]:<5d}{x[j] * 1e3:7.2f}   "
              f"{c + 1:6d} {nmq:>6} {hwq[q, c] * 1e3:7.2f}  {'em' if tt == 1 else 'ab'}")

    bins = np.arange(0.0, 1e3 * hwq.max() + 1.5, 1.0)
    hist, _ = np.histogram(hw_e, bins=bins, weights=hw_w / hw_w.sum())
    return dict(T=T, J=J_eo, s_even=s_e, s_odd=s_o, tau2=tau2, tau_ex=tau_ex,
                slow_overlap=float(c2[k_dom]), em_share=float(em_share), tau_opt=tau_opt,
                sub1=sub1 / Jtot, sub05=sub05 / Jtot, same1=same1 / Jtot, hw_mean=hw_mean,
                hw_pct=pct, by_branch=by_branch, branch_names=names_branch,
                branch_region=branch_region, branch_em=branch_em, region_names=list(reg_names),
                even_leak=even_leak, hist=hist, bins=bins, empty=empty)


def save_flux(results, path, meta):
    """Per temperature: times, shares and the decomposition, for plotting."""
    Ts = sorted(results)
    r0 = results[Ts[0]]
    np.savez(path, T=np.array(Ts, float),
             tau2=np.array([results[T]["tau2"] for T in Ts]),
             tau_ex=np.array([results[T]["tau_ex"] for T in Ts]),
             tau_opt=np.array([results[T]["tau_opt"] for T in Ts]),
             slow_overlap=np.array([results[T]["slow_overlap"] for T in Ts]),
             J=np.array([results[T]["J"] for T in Ts]),
             s_odd=np.array([results[T]["s_odd"] for T in Ts]),
             em_share=np.array([results[T]["em_share"] for T in Ts]),
             sub_shell=np.array([results[T]["sub1"] for T in Ts]),
             same_cell=np.array([results[T]["same1"] for T in Ts]),
             even_leak=np.array([results[T]["even_leak"] for T in Ts]),
             hw_mean=np.array([results[T]["hw_mean"] for T in Ts]),
             by_branch=np.array([results[T]["by_branch"] for T in Ts]),
             branch_names=np.array(r0["branch_names"], dtype=str),
             branch_region=np.array([results[T]["branch_region"] for T in Ts]),
             branch_em=np.array([results[T]["branch_em"] for T in Ts]),
             region_names=np.array(r0["region_names"], dtype=str),
             hist=np.array([results[T]["hist"] for T in Ts]), hw_bins=r0["bins"],
             meta=json.dumps(meta))


def load_outrates(path, T, acoustic_cut, nexc):
    """Refined out-rates written by xphd bte --save-outrates, settings checked."""
    d = np.load(path)
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    bad = {k: (meta.get(k), v) for k, v in
           (("T", float(T)), ("acoustic_cut", float(acoustic_cut)), ("nexc", nexc))
           if k in meta and meta.get(k) != v}
    if bad:
        raise SystemExit(f"{path} was computed with different settings: {bad}")
    return np.asarray(d["out"], float)


def outrates_for(paths, Ts):
    """{T: path} from one --outrates file per temperature, in the order of --T."""
    if not paths:
        return {}
    if len(paths) != len(Ts):
        raise SystemExit(f"--outrates: give one file per temperature ({len(Ts)}), "
                         f"in the order of --T")
    for p in paths:
        if not os.path.isfile(p):
            raise SystemExit(f"--outrates: {p} not found")
    return dict(zip(Ts, paths))


def run_analysis(snapshots, parity, T=None, e_tol=2e-3, dipoles=None, **kw):
    """`xphd sectors`: read the snapshots and the parity table, match the states, analyse and
    print."""
    d = np.load(snapshots)
    t, F, E = d["t"], d["F"], d["E"]
    Q, band, mesh = d["Q_red"], d["band"].astype(int), d["mesh"]
    if T is None:
        T = float(d["T"]) if "T" in d.files and np.isfinite(d["T"]) else None
    if T is None:
        raise SystemExit("no temperature in the snapshots: give --T")
    n1, n2 = int(mesh[0]), int(mesh[1])
    ne = int(band.max()) + 1
    if "Q_coarse_red" in d.files:
        Qm, on_node = d["Q_coarse_red"], d["on_node"].astype(bool)
        c1, c2 = int(d["coarse_mesh"][0]), int(d["coarse_mesh"][1])
        print(f"{snapshots}: {F.shape[1]} states in a {float(d['window']) * 1e3:.0f} meV window "
              f"of the {n1}x{n2} refined mesh (BSE mesh {c1}x{c2}, refine {int(d['refine'])}, "
              f"bose {d['bose']}), {len(t)} snapshots, t = {t[0]:.4g} .. {t[-1]:.4g} fs, "
              f"T = {T:.1f} K")
    else:
        Qm, on_node, c1, c2 = Q, None, n1, n2
        print(f"{snapshots}: {F.shape[1]} states ({n1}x{n2} Q, {ne} per Q), {len(t)} snapshots, "
              f"t = {t[0]:.4g} .. {t[-1]:.4g} fs, T = {T:.1f} K")
    par = load_parity(parity)
    chi, dE = state_parities(par, Qm, band, E, c1, c2, on_node, e_tol, parity)
    print(f"{parity}: {par[1].shape[0]} Q x {par[1].shape[1]} states; matched states agree in "
          f"energy to {dE * 1e3:.3f} meV"
          + (f" (the {int(on_node.sum())} states on BSE mesh points)" if on_node is not None else ""))
    print(f"states with |chi| below 0.9 (solver-mixed or two-sector): "
          f"{int((np.abs(np.abs(chi) - 1) > 0.1).sum())} of {len(chi)}")
    r = analyse(t, F, E, chi, T, **kw)
    print_analysis(r)
    if dipoles is not None:
        dip = np.load(dipoles) if isinstance(dipoles, str) else np.asarray(dipoles)
        r["emission"] = emission(r, F, E, chi, band, Q, dip,
                                 gap_floor=kw.get("gap_floor", 1e-2))
        print_emission(r["emission"], r)
    return r


def run_flux(pattern, parity, Ts, mesh=None, window=None, refine=1, hw_fine=None,
             band_interp="local", acoustic_model="none", n_shell=3,
             acoustic_scaling="none", acoustic_power=None, acoustic_cut=1e-4,
             deg_tol=1e-4, flat_width=None, bose=None, workers=1, outrates=None,
             save=None, elph=None, perm=None, names_odd=None, names_even=None,
             region_radius=0.12, top=10, e_tol=2e-3, exchange=None):
    """`xphd sector-flux`: build the rate matrix as `xphd bte` does, at each temperature, and
    decompose the inter-sector flux."""
    from . import bte
    from .io.excph import load_archives
    arcs = load_archives(pattern, mesh=mesh)
    first = next(iter(arcs.values()))
    n1, n2, ne, nm = first.n1, first.n2, first.nexc, first.nmod
    hw_coarse = np.asarray(first.grid("hw"), float).reshape(n1 * n2, nm)
    par = load_parity(parity)
    parity_lookup(par, n1, n2, parity)
    regions = labels = B = None
    if save:
        ylat, lat, B, G2 = reciprocal_metric(save)
        regions = Regions(G2, region_radius)
        k1, k2 = regions.points["K"], regions.points["K'"]
        print(f"zone regions within {region_radius} |b|: K = {np.round(k1, 3)}, "
              f"K' = {np.round(k2, 3)}")
    if elph:
        if B is None:
            raise SystemExit("--elph needs --save (the reciprocal lattice, and the atom "
                             "permutation unless --perm)")
        if perm is None:
            from .mirror import sigma_h_permutation
            perm = sigma_h_permutation(np.asarray(ylat.car_atomic_positions, float),
                                       np.asarray(ylat.atomic_numbers), lat, tol=1e-2)
        labels = phonon_labels(elph, np.asarray(perm, int), n1, n2, hw_coarse, B,
                               list(names_odd or ["ZA"]), list(names_even or ["TA", "LA"]),
                               acoustic_cut)
    outr = outrates_for(outrates, Ts)
    bose = bose or ("crossing" if window is not None else "node")
    if exchange is not None and window is None:
        raise SystemExit("the bright exchange acts on refined energies: use it with --window")
    pgrid = bte.parity_grid(parity, arcs)
    acoustic = hw_coarse[0] <= acoustic_cut
    results, hwq = {}, None
    for T in Ts:
        print(f"\n{'=' * 78}\nT = {T:g} K\n{'=' * 78}")
        scale = None
        if window is not None:
            rm = bte.windowed_rates(arcs, T, window, refine=refine, hw_fine=hw_fine,
                                    acoustic_cut=acoustic_cut, flat_width=flat_width, bose=bose,
                                    band_interp=band_interp, acoustic_model=acoustic_model,
                                    n_shell=n_shell, acoustic_scaling=acoustic_scaling,
                                    acoustic_power=acoustic_power, parity=pgrid, deg_tol=deg_tol,
                                    exchange=exchange, channels=True, workers=workers,
                                    verbose=True)
        else:
            rm = bte.build_rates(arcs, T=T, acoustic_cut=acoustic_cut,
                                 flat_width=flat_width or 0.0, channels=True, verbose=False,
                                 bose=bose, deg_tol=deg_tol, parity=pgrid)
            if T in outr:
                rm, s = bte.rescale_rows(rm, load_outrates(outr[T], T, acoustic_cut, ne),
                                         verbose=False)
                print(f"rates rescaled with the refined out-rates of {outr[T]}: row scale median "
                      f"{np.median(s):.3f}, 10-90% {np.percentile(s, 10):.3f}-"
                      f"{np.percentile(s, 90):.3f} (near 1 = the mesh matrix already had the "
                      f"right totals)")
                scale = np.sqrt(np.outer(s, s))
            else:
                print("no refined out-rates for this temperature: UNREFINED matrix -- absolute "
                      "times will differ from the BTE's (shares less so)")
        if hwq is None:
            m1, m2, _ = rm.dims
            if window is not None and hw_fine:
                _, hwq, _ = bte._fine_factor(n1, refine, hw_fine)
            elif window is not None:
                from .core.interp import fourier_refine
                hwq = np.maximum(fourier_refine(first.grid("hw"), m1 // n1), 0.0).reshape(m1 * m2, nm)
            else:
                hwq = hw_coarse
        Q_red, band = bte.state_labels(rm)
        Qc = rm.meta.get("Q_coarse_red", Q_red)
        on_node = rm.meta.get("on_node")
        chi, dE = state_parities(par, Qc, band, rm.E, n1, n2, on_node, e_tol, parity)
        nmix = int((np.abs(np.abs(chi) - 1) > 0.1).sum())
        if window is not None:
            m1, m2, _ = rm.dims
            print(f"{len(rm.E)} states in a {window * 1e3:.0f} meV window of the {m1}x{m2} refined "
                  f"mesh; parity of the nearest {n1}x{n2} point (energies agree to "
                  f"{dE * 1e3:.3f} meV at the {int(np.asarray(on_node, bool).sum())} states on "
                  f"it), {nmix} mixed")
        else:
            print(f"{len(rm.E)} states ({n1}x{n2} Q, {ne} per Q), {nm} phonon branches; parity "
                  f"matched (energies agree to {dE * 1e3:.3f} meV), {nmix} mixed")
        if regions is not None:
            reg = regions.of(np.asarray(Q_red)[:, :2])
            print("zone regions of the exciton states: "
                  + ", ".join(f"{r} {int((reg == r).sum())}" for r in Regions.NAMES))
        results[T] = flux(rm, chi, T, n1, n2, hw_coarse, hwq, acoustic, scale, regions, labels,
                          top, window)
        del rm
    tag = (f"window {window * 1e3:.0f} meV, refine {refine}, bose {bose}, acoustic "
           f"{acoustic_scaling}, cell {acoustic_model}, cut {acoustic_cut * 1e3:g} meV"
           if window is not None else f"{n1}x{n2} mesh matrix, bose {bose}")
    print(f"\n{tag}")
    print(f"{'T (K)':>6} {'two-sector':>11} {'slowest':>9} {'optical only':>13}   {'mean hw':>8} "
          f"{'ac. sub-shell':>14} {'same cell':>10}   (times in ps)")
    for T, r in results.items():
        print(f"{T:6g} {r['tau2'] / 1e3:11.3f} {r['tau_ex'] / 1e3:9.3f} {r['tau_opt'] / 1e3:13.3f}   "
              f"{r['hw_mean']:7.1f} meV {100 * r['sub1']:13.1f}% {100 * r['same1']:9.1f}%")
    return results, dict(tag=tag, window=window, refine=refine, bose=bose,
                         acoustic_scaling=acoustic_scaling, acoustic_model=acoustic_model,
                         acoustic_cut=acoustic_cut, deg_tol=deg_tol,
                         **({} if exchange is None else exchange.as_meta()))
