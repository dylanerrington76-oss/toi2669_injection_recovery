#!/usr/bin/env python3
"""
TOI-2669 (TIC 348835438): seismology + transit injection-recovery experiment
=============================================================================

Arm A  Baseline: BLS transit search -> seismic nu_max / Delta_nu -> R_star ->
       planet radius (sqrt(depth) AND a limb-darkened fit), compared to the
       published values (Grunblatt et al. 2022, AJ 163, 120).
Arm B  Injection-recovery: inject synthetic limb-darkened transits into the
       light curve (real transits masked out), then measure how often BLS
       recovers them.
Arm C  Noise mitigation: repeat Arm B while varying the flatten() window and
       the time-binning, and compare the 50%-recovery depth to a white-noise
       expectation.

Installs: pip install lightkurve batman-package astropy numpy scipy matplotlib pandas

synthetic test: python toi2669_injection_recovery.py --synthetic --quick --outdir out_test

Real run: python toi2669_injection_recovery.py --outdir out_toi2669 --n-jobs 4
"""
import argparse
import json
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import constants as const
from astropy import units as u
from astropy.timeseries import BoxLeastSquares
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
import batman  # noqa: E402
import lightkurve as lk  # noqa: E402

# Constants
NUMAX_SUN, DNU_SUN, TEFF_SUN = 3090.0, 135.1, 5777.2  # same as Lightkurve
G_SI = const.G.value
MSUN, RSUN = const.M_sun.value, const.R_sun.value

PUBLISHED = dict(
    period=6.2034, period_err=0.0001,        # d
    rp_rj=1.76, rp_rj_err=0.16,              # R_Jup
    numax=210.0, numax_err=30.0,             # uHz
    rstar=4.10, rstar_err=0.04,              # R_sun
    mstar=1.19, mstar_err=0.16,              # M_sun
    teff=4800.0, teff_err=100.0,             # K
    b=0.858,
)

DURATIONS = np.array([0.10, 0.20, 0.30, 0.40, 0.60, 0.80])  # BLS durations (d)

# helper functions
def robust_sigma(y):
    y = np.asarray(y)
    return 1.4826 * np.median(np.abs(y - np.median(y)))


def p2p_sigma(y):
    d = np.diff(np.asarray(y))
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)

def window_cadences(window_days, cadence_days):
    """flatten() wants an odd number of cadences."""
    n = int(round(window_days / cadence_days))
    return n + 1 if n % 2 == 0 else n

def transit_mask(t, period, t0, halfwidth):
    phase = (t - t0 + 0.5 * period) % period - 0.5 * period
    return np.abs(phase) < halfwidth

def stellar_density(mstar, rstar):
    return mstar * MSUN / (4.0 / 3.0 * np.pi * (rstar * RSUN) ** 3)

def a_over_rstar(period_days, rho_kgm3):
    return (G_SI * rho_kgm3 * (period_days * 86400.0) ** 2 / (3.0 * np.pi)) ** (1.0 / 3.0)

def a_over_rstar_from_mr(period_days, mstar, rstar):
    a_m = (G_SI * mstar * MSUN * (period_days * 86400.0) ** 2 / (4 * np.pi ** 2)) ** (1.0 / 3.0)
    return a_m / (rstar * RSUN)

def make_period_grid(baseline, pmin, pmax, dmin, oversample=3.0, nmax=20000):
    step = dmin / (baseline * oversample)
    n = int(min(nmax, np.ceil(np.log(pmax / pmin) / step) + 1))
    return np.exp(np.linspace(np.log(pmin), np.log(pmax), n))

# Data loading
def _harmonise(lc, cadence_min):
    """NaN removal, normalisation, and bin to a common cadence if finer."""
    lc = lc.remove_nans().normalize()
    native = np.nanmedian(np.diff(lc.time.value)) * 1440.0
    if native < 0.75 * cadence_min:
        lc = lc.bin(time_bin_size=cadence_min * u.min).remove_nans().normalize()
    return lc


def load_hlsp(target, authors, cadence_min, sectors=None):
    """Pre-made FFI light curves via search_lightcurve."""
    sr = lk.search_lightcurve(target, mission="TESS")
    print(sr)
    chosen = None
    for a in authors:
        sub = sr[np.asarray(sr.author) == a]
        if len(sub) > 0:
            chosen = (a, sub)
            break
    if chosen is None:
        raise RuntimeError(
            f"No light curves from {authors} for {target}. "
        )
    author, sub = chosen
    if sectors:
        keep = [int(re.search(r"(\d+)", m).group(1)) in sectors for m in sub.mission]
        sub = sub[np.array(keep)]
    print(f"Using author={author}: {len(sub)} light curve(s)")
    # QLP's default KSPSAP flux is smoothed (0.3 d) and can dilute transits
    kw = {"flux_column": "sap_flux"} if author == "QLP" else {}
    coll = sub.download_all(**kw)
    out = []
    for lc in coll:
        sec = int(lc.meta.get("SECTOR", lc.meta.get("sector", -1)))
        out.append((sec, _harmonise(lc, cadence_min)))
    return out


def load_tesscut(target, cadence_min, sectors=None, size=11):
    sr = lk.search_tesscut(target)
    if sectors:
        keep = [int(re.search(r"(\d+)", m).group(1)) in sectors for m in sr.mission]
        sr = sr[np.array(keep)]
    out = []
    for tpf in sr.download_all(cutout_size=size):
        try:
            ap = tpf.create_threshold_mask(threshold=10, reference_pixel="center")
            raw = tpf.to_lightcurve(aperture_mask=ap).remove_nans()
            bkg = ~tpf.create_threshold_mask(threshold=0.01, reference_pixel=None)
            flux = np.nan_to_num(np.asarray(tpf.flux.value)[:, bkg])
            dm = lk.DesignMatrix(flux, name="bkg").pca(5).append_constant()
            lc = lk.RegressionCorrector(raw).correct(dm)
            out.append((int(tpf.sector), _harmonise(lc, cadence_min)))
        except Exception as exc:  # keep going if one sector fails
            print(f"  tesscut sector failed: {exc}")
    return out

def make_synthetic(cadence_min=30.0, seed=42):
    """For testing only."""
    rng = np.random.default_rng(seed)
    cad = cadence_min / 1440.0
    out = []
    for s, start in enumerate([0.0, 29.0]):
        t = np.arange(start, start + 26.0, cad)
        t = t[~((t > start + 12.5) & (t < start + 13.6))]  # orbit gap
        n = t.size
        white = 250e-6 * rng.standard_normal(n)
        phi = np.exp(-cad * 24.0 / 2.0)
        gr = np.zeros(n)
        for i in range(1, n):
            gr[i] = phi * gr[i - 1] + 130e-6 * np.sqrt(1 - phi ** 2) * rng.standard_normal()
        osc = np.zeros(n)
        for nu in 210.0 + 18.3 * np.arange(-3, 4) + rng.uniform(-1.0, 1.0, 7):
            amp = 60e-6 * np.exp(-((nu - 210.0) ** 2) / (2 * 25.0 ** 2))
            osc += amp * np.sin(2 * np.pi * nu * 1e-6 * t * 86400.0 + rng.uniform(0, 2 * np.pi))
        sysm = 1.0 + 1e-3 * np.sin(2 * np.pi * t / 8.0 + s) + 1e-3 * (t - t.mean()) / 13.0
        flux = sysm * (1 + white + gr + osc)
        flux, _ = inject_transit(t, flux, cad, 6.2034, 2.5, 0.0441, 0.86,
                                 a_over_rstar_from_mr(6.2034, 1.19, 4.10), (0.5, 0.2))
        lc = lk.LightCurve(time=t, flux=flux, flux_err=np.full(n, 250e-6))
        out.append((100 + s, lc.normalize()))
    return out


def select_block(sector_lcs, gap_days, block_index=None):
    """Group sectors into contiguous blocks"""
    items = sorted(sector_lcs, key=lambda x: x[1].time.value.min())
    blocks = [[items[0]]]
    for it in items[1:]:
        prev_end = max(l.time.value.max() for _, l in blocks[-1])
        if it[1].time.value.min() - prev_end > gap_days:
            blocks.append([it])
        else:
            blocks[-1].append(it)
    sizes = [sum(len(l) for _, l in b) for b in blocks]
    idx = int(np.argmax(sizes)) if block_index is None else block_index
    print("\nContiguous blocks of sectors:")
    for i, b in enumerate(blocks):
        span = max(l.time.value.max() for _, l in b) - min(l.time.value.min() for _, l in b)
        print(f"  block {i}: sectors {[s for s, _ in b]}, {sizes[i]} cadences, span {span:.1f} d"
              + ("   <-- using" if i == idx else ""))
    lcs = [l for _, l in blocks[idx]]
    return lk.LightCurveCollection(lcs).stitch(), [s for s, _ in blocks[idx]]

# Processing, BLS, injection
def preprocess(t, f, window_days, bin_hours, cadence_days, mask=None):
    """flatten -> clip upward outliers only -> optional binning. Returns (t, y)."""
    lc = lk.LightCurve(time=t, flux=f, flux_err=np.full_like(f, 1e-3))
    lc = lc.flatten(window_length=window_cadences(window_days, cadence_days),
                    break_tolerance=10, mask=mask)
    lc = lc.remove_outliers(sigma_upper=4, sigma_lower=50)  # never clip dips
    if bin_hours and bin_hours > 0:
        lc = lc.bin(time_bin_size=bin_hours * u.hour).remove_nans()
    return np.asarray(lc.time.value, float), np.asarray(lc.flux.value, float)

def run_bls(t, y, periods, durations=DURATIONS, oversample=5):
    sig = robust_sigma(y)
    bls = BoxLeastSquares(t, y, dy=np.full_like(y, sig))
    res = bls.power(periods, durations, objective="likelihood", oversample=oversample)
    p = res.power
    i = int(np.argmax(p))
    return dict(period=float(res.period[i]), t0=float(res.transit_time[i]),
                duration=float(res.duration[i]), depth=float(res.depth[i]),
                depth_snr=float(res.depth_snr[i]),
                sde=float((p[i] - p.mean()) / p.std()), power=p, periods=res.period)

def inject_transit(t, f, cadence_days, period, t0, k, b, a, ld):
    """Multiply a batman quadratic-limb-darkened transit into f. Returns (flux, T14 in d)."""
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a = t0, period, k, a
    pm.inc = float(np.degrees(np.arccos(b / a)))
    pm.ecc, pm.w, pm.u, pm.limb_dark = 0.0, 90.0, list(ld), "quadratic"
    model = batman.TransitModel(pm, t, supersample_factor=3, exp_time=cadence_days)
    arg = np.sqrt(max((1 + k) ** 2 - b ** 2, 0.0)) / (a * np.sin(np.radians(pm.inc)))
    t14 = period / np.pi * np.arcsin(min(arg, 1.0))
    return f * model.light_curve(pm), float(t14)

# Arm A: seismology and planet radius
def seismology(t, y, teff, fmin, fmax, gap=1.0, min_seg_days=8.0):
    """Lightkurve ACF nu_max / Delta_nu on the full light curve, plus per-orbit
    nu_max estimates whose scatter gives a CRUDE uncertainty."""
    lc = lk.LightCurve(time=t, flux=y, flux_err=np.full_like(y, 1e-4))
    out = dict(numax=np.nan, numax_err=np.nan, dnu=np.nan, dnu_expected=np.nan,
               orbit_numax=[], pg=None, seis=None, notes=[])
    pg = lc.to_periodogram(normalization="psd", minimum_frequency=fmin, maximum_frequency=fmax)
    snr = pg.flatten()
    seis = snr.to_seismology()
    out["pg"], out["seis"] = pg, seis
    try:
        out["numax"] = float(seis.estimate_numax().value)
    except Exception as exc:
        out["notes"].append(f"numax failed: {exc}")
        return out
    # per-orbit estimates
    breaks = np.where(np.diff(t) > gap)[0] + 1
    for seg in np.split(np.arange(len(t)), breaks):
        if len(seg) < 2 or t[seg[-1]] - t[seg[0]] < min_seg_days:
            continue
        try:
            sl = lk.LightCurve(time=t[seg], flux=y[seg], flux_err=np.full(len(seg), 1e-4))
            ps = sl.to_periodogram(normalization="psd", minimum_frequency=fmin,
                                   maximum_frequency=fmax).flatten().to_seismology()
            out["orbit_numax"].append(float(ps.estimate_numax().value))
        except Exception:
            pass
    on = np.array(out["orbit_numax"])
    if len(on) >= 3:
        out["numax_err"] = max(float(np.std(on, ddof=1)), 0.05 * out["numax"])
    else:
        out["numax_err"] = 0.10 * out["numax"]
        out["notes"].append("fewer than 3 per-orbit estimates: using 10% numax error")
    out["dnu_expected"] = 0.294 * out["numax"] ** 0.772
    try:
        dnu = float(seis.estimate_deltanu(numax=out["numax"]).value)
        if abs(dnu - out["dnu_expected"]) / out["dnu_expected"] < 0.25:
            out["dnu"] = dnu
        else:
            out["notes"].append(f"Delta_nu={dnu:.1f} uHz disagrees with expected "
                                f"{out['dnu_expected']:.1f}; rejected (likely noise)")
    except Exception as exc:
        out["notes"].append(f"deltanu failed: {exc}")
    return out


def seismic_radius_mc(sd, teff, teff_err, mstar, mstar_err, dnu_frac_err=0.10, n=20000, seed=1):
    """Monte-Carlo scaling relations. With Delta_nu: R from (numax, dnu, Teff).
    Without it: R from g(numax, Teff) and a MASS PRIOR."""
    rng = np.random.default_rng(seed)
    nm = rng.normal(sd["numax"], sd["numax_err"], n)
    tf = rng.normal(teff, teff_err, n)
    if np.isfinite(sd["dnu"]):
        dn = rng.normal(sd["dnu"], dnu_frac_err * sd["dnu"], n)
        r = (nm / NUMAX_SUN) * (dn / DNU_SUN) ** -2 * (tf / TEFF_SUN) ** 0.5
        m = (nm / NUMAX_SUN) ** 3 * (dn / DNU_SUN) ** -4 * (tf / TEFF_SUN) ** 1.5
        method = "numax+dnu scaling relations"
    else:
        ms = rng.normal(mstar, mstar_err, n)
        g = (nm / NUMAX_SUN) * (tf / TEFF_SUN) ** 0.5
        r = np.sqrt(np.clip(ms, 0.1, None) / g)
        m = ms
        method = "numax-only + mass prior (partly circular)"
    ok = np.isfinite(r) & (r > 0) & np.isfinite(m) & (m > 0)
    return r[ok], m[ok], method


def fit_transit(t, y, period, t0, k0, b0, a, ld, cadence_days, halfwin):
    """Fit (dt, k, b) with period, a/R* and limb darkening fixed. Returns dict."""
    phase = (t - t0 + 0.5 * period) % period - 0.5 * period
    sel = np.abs(phase) < halfwin
    ts, ys = t[sel], y[sel]
    sig = robust_sigma(y)

    def model(theta):
        dt, k, b = theta
        pm = batman.TransitParams()
        pm.t0, pm.per, pm.rp, pm.a = t0 + dt, period, k, a
        pm.inc = float(np.degrees(np.arccos(min(b / a, 0.999))))
        pm.ecc, pm.w, pm.u, pm.limb_dark = 0.0, 90.0, list(ld), "quadratic"
        return batman.TransitModel(pm, ts, supersample_factor=3,
                                   exp_time=cadence_days).light_curve(pm)

    best = None
    for b_start in (0.2, 0.5, 0.8):  # b-k degeneracy: try several starts
        r = least_squares(lambda th: (ys - model(th)) / sig,
                          x0=[0.0, k0, b_start], bounds=([-0.3, 0.005, 0.0], [0.3, 0.6, 1.2]))
        if best is None or r.cost < best.cost:
            best = r
    cov = np.linalg.pinv(best.jac.T @ best.jac)
    err = np.sqrt(np.diag(cov))
    return dict(dt=best.x[0], k=best.x[1], b=best.x[2], k_err=err[1], b_err=err[2],
                chi2_red=2 * best.cost / max(len(ys) - 3, 1), t=ts, y=ys, model=model(best.x),
                t0=t0 + best.x[0])


def run_baseline(t, f, args, cad, outdir):
    print("\n=== Arm A: baseline ===")
    baseline = t.max() - t.min()
    pmax = min(args.pmax, baseline / 2.0)
    grid = make_period_grid(baseline, args.pmin, pmax, DURATIONS.min())
    # pass 1: blind BLS on flattened data
    tt, yy = preprocess(t, f, args.baseline_window, 0, cad)
    b1 = run_bls(tt, yy, grid)
    print(f"BLS pass 1: P={b1['period']:.4f} d  depth={b1['depth']*1e6:.0f} ppm  SDE={b1['sde']:.1f}")
    # pass 2: re-flatten with transits masked, refine around the peak
    m = transit_mask(t, b1["period"], b1["t0"], b1["duration"])
    tt, yy = preprocess(t, f, args.baseline_window, 0, cad, mask=m)
    fine = np.linspace(b1["period"] - 0.05, b1["period"] + 0.05, 4001)
    dfine = np.linspace(0.1, 0.6, 11)
    b2 = run_bls(tt, yy, fine, dfine)
    P, T0, dur, depth = b2["period"], b2["t0"], b2["duration"], b2["depth"]
    print(f"BLS pass 2: P={P:.5f} d  T0={T0:.4f}  dur={dur*24:.1f} h  depth={depth*1e6:.0f} ppm  "
          f"(published P={PUBLISHED['period']})")

    # seismology on a transit-removed, flattened light curve
    keep = ~transit_mask(tt, P, T0, dur)
    sd = seismology(tt[keep], yy[keep], args.teff, args.fmin, args.fmax)
    print(f"nu_max = {sd['numax']:.1f} +/- {sd['numax_err']:.1f} uHz (published 210 +/- 30); "
          f"Delta_nu = {sd['dnu']:.2f} uHz (expected ~{sd['dnu_expected']:.1f})")
    for n in sd["notes"]:
        print("  note:", n)
    if not np.isfinite(sd["numax"]):
        print("  seismology failed; using catalog R* only")
        rs_samples = None
        method = "none"
    else:
        rs_samples, ms_samples, method = seismic_radius_mc(
            sd, args.teff, args.teff_err, args.mstar, args.mstar_err)
        q = np.percentile(rs_samples, [16, 50, 84])
        print(f"R* (seismic, {method}) = {q[1]:.2f} +{q[2]-q[1]:.2f} -{q[1]-q[0]:.2f} Rsun "
              f"(catalog {args.rstar} +/- {args.rstar_err})")

    ld = tuple(args.ld)
    rs_med = float(np.median(rs_samples)) if rs_samples is not None else args.rstar
    a_fit = a_over_rstar_from_mr(P, args.mstar, rs_med)
    fit = fit_transit(tt, yy, P, T0, np.sqrt(max(depth, 1e-6)), 0.5, a_fit, ld, cad,
                      halfwin=max(3 * dur, 0.75))
    k_sqrt = np.sqrt(max(depth, 0.0))
    print(f"k = Rp/R*: sqrt(depth)={k_sqrt:.4f}   limb-darkened fit={fit['k']:.4f} +/- {fit['k_err']:.4f} "
          f"(b={fit['b']:.2f}, chi2_red={fit['chi2_red']:.2f})")

    rng = np.random.default_rng(3)
    rj = (1 * u.Rsun).to(u.Rjup).value

    def rp_dist(k, k_err, rstar_samples):
        ks = rng.normal(k, k_err, len(rstar_samples))
        return ks * rstar_samples * rj

    rows = {}
    cat = rng.normal(args.rstar, args.rstar_err, 20000)
    for label, k, ke in (("sqrt_depth", k_sqrt, 0.1 * k_sqrt), ("LD_fit", fit["k"], fit["k_err"])):
        for rlabel, rsamp in (("catalog_R*", cat), ("seismic_R*", rs_samples)):
            if rsamp is None:
                continue
            d = rp_dist(k, ke, rsamp)
            q = np.percentile(d, [16, 50, 84])
            rows[f"{label}__{rlabel}"] = dict(rp_rj=float(q[1]), lo=float(q[1] - q[0]), hi=float(q[2] - q[1]))
            print(f"  Rp [{label:10s} + {rlabel:10s}] = {q[1]:.2f} +{q[2]-q[1]:.2f} -{q[1]-q[0]:.2f} R_Jup "
                  f"(published {PUBLISHED['rp_rj']} +/- {PUBLISHED['rp_rj_err']})")

    # figures
    ph = (tt - T0 + 0.5 * P) % P - 0.5 * P
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ph * 24, yy, ".", ms=2, color="0.7")
    bins = np.linspace(ph.min(), ph.max(), 200)
    idx = np.digitize(ph, bins)
    bx = [ph[idx == i].mean() for i in range(1, len(bins)) if np.any(idx == i)]
    by = [yy[idx == i].mean() for i in range(1, len(bins)) if np.any(idx == i)]
    ax.plot(np.array(bx) * 24, by, "k.", ms=5, label="binned")
    pf = (fit["t"] - fit["t0"] + 0.5 * P) % P - 0.5 * P
    oo = np.argsort(pf)
    ax.plot(pf[oo] * 24, fit["model"][oo], "r-", label=f"LD fit, k={fit['k']:.3f}")
    ax.axhline(1 - depth, color="b", ls=":", label=f"BLS depth {depth*1e6:.0f} ppm")
    ax.set_xlim(-24, 24)
    ax.set_xlabel("hours from mid-transit")
    ax.set_ylabel("normalised flux")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "baseline_transit.png"), dpi=150)
    plt.close(fig)
    if sd["pg"] is not None:
        fig, ax = plt.subplots(figsize=(8, 4))
        sd["pg"].plot(ax=ax, alpha=0.5)
        sd["pg"].smooth(filter_width=1).plot(ax=ax, color="g", lw=2)
        if np.isfinite(sd["numax"]):
            ax.axvline(sd["numax"], color="r", ls="--", label=f"numax={sd['numax']:.0f} uHz")
            ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "baseline_psd.png"), dpi=150)
        plt.close(fig)

    res = dict(period=P, t0=T0, duration_d=dur, depth_ppm=depth * 1e6, sde=b2["sde"],
               numax=sd["numax"], numax_err=sd["numax_err"], dnu=sd["dnu"],
               dnu_expected=sd["dnu_expected"], orbit_numax=sd["orbit_numax"],
               radius_method=method, k_sqrt=k_sqrt, k_fit=fit["k"], k_fit_err=fit["k_err"],
               b_fit=fit["b"], rp=rows, published=PUBLISHED, notes=sd["notes"])
    if rs_samples is not None:
        q = np.percentile(rs_samples, [16, 50, 84])
        res["rstar_seismic"] = dict(median=float(q[1]), lo=float(q[1] - q[0]), hi=float(q[2] - q[1]))
    with open(os.path.join(outdir, "baseline.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    return res

# Arm B/C: injection-recovery
def _task(task):
    """One injection evaluated under every processing config.
    Top-level so it can be pickled for multiprocessing."""
    t, f = task["t"], task["f"]
    cad = task["cad"]
    rng = np.random.default_rng(task["seed"])
    rows = []
    if task["kind"] == "control":
        f = np.roll(f, int(rng.integers(len(f) // 10, len(f) - len(f) // 10)))
        info = dict(depth_ppm=0.0, period=np.nan, t0=np.nan, b=np.nan, t14=np.nan)
    else:
        P, depth_ppm = task["period"], task["depth_ppm"]
        t0 = t.min() + rng.uniform(0, P)
        b = rng.uniform(0, task["b_max"])
        a = a_over_rstar(P, task["rho"])
        f, t14 = inject_transit(t, f, cad, P, t0, np.sqrt(depth_ppm * 1e-6), b, a, task["ld"])
        info = dict(depth_ppm=depth_ppm, period=P, t0=t0, b=b, t14=t14)
    for (w, bh) in task["configs"]:
        try:
            tt, yy = preprocess(t, f, w, bh, cad)
            r = run_bls(tt, yy, task["grid"])
        except Exception:
            continue
        row = dict(kind=task["kind"], window=w, bin_hours=bh, sde=r["sde"], p_rec=r["period"],
                   t0_rec=r["t0"], dur_rec=r["duration"], depth_rec_ppm=r["depth"] * 1e6, **info)
        if task["kind"] == "inject":
            P = info["period"]
            row["period_ok"] = abs(r["period"] - P) / P < 0.01
            dphi = (r["t0"] - info["t0"] + 0.5 * P) % P - 0.5 * P
            row["epoch_ok"] = abs(dphi) < 0.5 * info["t14"]
            ratio = r["period"] / P
            row["alias"] = (abs(ratio - 2) < 0.02) or (abs(ratio - 0.5) < 0.01)
        rows.append(row)
    return rows


def run_injection(t, f, args, cad, outdir, tag=""):
    print(f"\n=== Arms B/C: injection-recovery{' (' + tag.strip('_') + ')' if tag else ''} ===")
    baseline = t.max() - t.min()
    pmax = min(args.pmax, baseline / 2.0)
    grid = make_period_grid(baseline, args.pmin, pmax, DURATIONS.min())
    rho = stellar_density(args.mstar, args.rstar)
    configs = [(w, bh) for w in args.windows for bh in args.bins]
    periods = [p for p in args.periods if p <= pmax]
    if len(periods) < len(args.periods):
        print(f"  dropped injection periods > {pmax:.1f} d (need >= 2 transits in baseline)")
    ss = np.random.SeedSequence(args.seed)
    tasks, count = [], 0
    for d in args.depths:
        for P in periods:
            for _ in range(args.n_epochs):
                tasks.append(dict(kind="inject", t=t, f=f, cad=cad, period=P, depth_ppm=d,
                                  b_max=args.bmax, rho=rho, ld=tuple(args.ld), grid=grid,
                                  configs=configs, seed=int(ss.generate_state(1)[0]) + count))
                count += 1
    for _ in range(args.n_control):
        tasks.append(dict(kind="control", t=t, f=f, cad=cad, grid=grid, configs=configs,
                          seed=int(ss.generate_state(1)[0]) + count))
        count += 1
    print(f"  {len(tasks)} tasks x {len(configs)} configs; grid has {len(grid)} trial periods")
    rows = []
    if args.n_jobs > 1:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            for i, r in enumerate(ex.map(_task, tasks, chunksize=1), 1):
                rows += r
                if i % 20 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)} tasks done", flush=True)
    else:
        for i, tk in enumerate(tasks, 1):
            rows += _task(tk)
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} tasks done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, f"recovery_runs{tag}.csv"), index=False)
    return df, configs, grid


def analyse_injection(df, configs, t, f, args, cad, outdir, tag=""):
    ctrl = df[df.kind == "control"]
    inj = df[df.kind == "inject"].copy()
    # detection threshold per config from the control runs
    thr = {}
    for (w, bh) in configs:
        c = ctrl[(ctrl.window == w) & (ctrl.bin_hours == bh)].sde.values
        thr[(w, bh)] = max(args.sde_min, float(np.quantile(c, args.fap_quantile))) if len(c) else args.sde_min
    inj["sde_thr"] = [thr[(w, bh)] for w, bh in zip(inj.window, inj.bin_hours)]
    inj["recovered"] = inj.period_ok & inj.epoch_ok & (inj.sde >= inj.sde_thr)

    # white-noise reference: point-to-point scatter of the *unbinned* flattened curve
    sig0 = {w: p2p_sigma(preprocess(t, f, w, 0, cad)[1]) for w in args.windows}
    npts = {w: len(preprocess(t, f, w, 0, cad)[1]) for w in args.windows}
    t14_med = inj.groupby("period").t14.median().to_dict()

    rec = (inj.groupby(["window", "bin_hours", "period", "depth_ppm"]).recovered.mean()
           .rename("frac").reset_index())
    out = []
    dmin, dmax = min(args.depths), max(args.depths)
    for (w, bh, P), g in rec.groupby(["window", "bin_hours", "period"]):
        g = g.sort_values("depth_ppm")
        fr = np.maximum.accumulate(g.frac.values)
        dd = g.depth_ppm.values
        if fr[-1] < 0.5:
            d50, flag = np.nan, ">max"
        elif fr[0] >= 0.5:
            d50, flag = np.nan, "<min"
        else:
            d50, flag = float(10 ** np.interp(0.5, fr, np.log10(dd))), "ok"
        n_in = npts[w] * t14_med[P] / P
        d_wn = args.snr_threshold * sig0[w] / np.sqrt(n_in) * 1e6
        out.append(dict(window=w, bin_hours=bh, period=P, depth50_ppm=d50, flag=flag,
                        depth_whitenoise_ppm=d_wn, ratio=d50 / d_wn if np.isfinite(d50) else np.nan,
                        ratio_plot=(d50 if flag == "ok" else (dmax if flag == ">max" else dmin)) / d_wn,
                        sde_thr=thr[(w, bh)], sigma0_ppm=sig0[w] * 1e6))
    summ = pd.DataFrame(out)

    # red-noise factor beta = sigma_binned / (sigma0 / sqrt(n_per_bin))
    beta_rows = []
    for w in args.windows:
        tt, yy = preprocess(t, f, w, 0, cad)
        for bh in args.bins:
            if bh <= 0:
                beta_rows.append(dict(window=w, bin_hours=bh, beta=1.0))
                continue
            _, yb = preprocess(t, f, w, bh, cad)
            n = bh * 60.0 / (cad * 1440.0)
            beta_rows.append(dict(window=w, bin_hours=bh,
                                  beta=robust_sigma(yb) / (p2p_sigma(yy) / np.sqrt(n))))
    beta = pd.DataFrame(beta_rows)
    summ = summ.merge(beta, on=["window", "bin_hours"])
    summ.to_csv(os.path.join(outdir, f"depth50_summary{tag}.csv"), index=False)

    # ---- figures
    ws, bs = sorted(args.windows), sorted(args.bins)
    fig, axs = plt.subplots(len(ws), len(bs), figsize=(3.4 * len(bs), 2.8 * len(ws)),
                            sharex=True, sharey=True, squeeze=False)
    for i, w in enumerate(ws):
        for j, bh in enumerate(bs):
            ax = axs[i, j]
            for P, g in rec[(rec.window == w) & (rec.bin_hours == bh)].groupby("period"):
                ax.plot(g.depth_ppm, g.frac, "o-", ms=3, label=f"P={P:g} d")
            ax.axhline(0.5, color="0.6", ls="--", lw=0.8)
            ax.set_xscale("log")
            ax.set_title(f"window {w:g} d, bin {bh:g} h", fontsize=8)
            if i == len(ws) - 1:
                ax.set_xlabel("injected depth (ppm)")
            if j == 0:
                ax.set_ylabel("recovery fraction")
    axs[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"recovery_curves{tag}.png"), dpi=150)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for w in ws:
        g = summ[summ.window == w].groupby("bin_hours")
        a1.plot(g.ratio_plot.median().index, g.ratio_plot.median().values, "o-", label=f"window {w:g} d")
        a2.plot(g.beta.first().index, g.beta.first().values, "o-", label=f"window {w:g} d")
    a1.axhline(1, color="k", ls=":")
    a1.set_xlabel("bin size (h)")
    a1.set_ylabel("50%-recovery depth / white-noise depth")
    a1.legend()
    a2.axhline(1, color="k", ls=":")
    a2.set_xlabel("bin size (h)")
    a2.set_ylabel("beta = sigma_binned / (sigma_0/sqrt(n))")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"noise_summary{tag}.png"), dpi=150)
    plt.close(fig)

    print("\nMedian over periods (ratio = empirical 50%-depth / white-noise depth; H2 predicts > 1,"
          " H3 predicts it falls with binning):")
    tab = summ.groupby(["window", "bin_hours"]).agg(
        depth50_ppm=("depth50_ppm", "median"), ratio=("ratio", "median"), beta=("beta", "first"),
        sde_thr=("sde_thr", "first"), n_limits=("flag", lambda s: int((s != "ok").sum())))
    print(tab.round(2).to_string())
    return summ


# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default="TIC 348835438")
    p.add_argument("--source", choices=["hlsp", "tesscut"], default="hlsp")
    p.add_argument("--author", nargs="+", default=["TESS-SPOC", "QLP", "GSFC-ELEANOR-LITE"],
                   help="light-curve authors to try, in order")
    p.add_argument("--sectors", type=int, nargs="+", default=None)
    p.add_argument("--block", type=int, default=None, help="index of the contiguous sector block")
    p.add_argument("--block-gap", type=float, default=60.0, help="days of gap that start a new block")
    p.add_argument("--cadence-min", type=float, default=30.0, help="common cadence (minutes)")
    p.add_argument("--synthetic", action="store_true", help="use fake data (code test only)")
    p.add_argument("--outdir", default="out_toi2669")
    # stellar inputs (published values; used as priors / for the catalog comparison)
    p.add_argument("--teff", type=float, default=PUBLISHED["teff"])
    p.add_argument("--teff-err", type=float, default=PUBLISHED["teff_err"])
    p.add_argument("--rstar", type=float, default=PUBLISHED["rstar"])
    p.add_argument("--rstar-err", type=float, default=PUBLISHED["rstar_err"])
    p.add_argument("--mstar", type=float, default=PUBLISHED["mstar"])
    p.add_argument("--mstar-err", type=float, default=PUBLISHED["mstar_err"])
    p.add_argument("--ld", type=float, nargs=2, default=[0.50, 0.20],
                   help="quadratic limb darkening u1 u2 (APPROXIMATE default; look up for your star)")
    # seismology / baseline
    p.add_argument("--fmin", type=float, default=50.0, help="uHz")
    p.add_argument("--fmax", type=float, default=280.0, help="uHz (30-min Nyquist is ~283)")
    p.add_argument("--baseline-window", type=float, default=2.0, help="flatten window (d) for Arm A")
    p.add_argument("--pmin", type=float, default=1.5)
    p.add_argument("--pmax", type=float, default=20.0)
    # injection grid
    p.add_argument("--depths", type=float, nargs="+", default=None,
                   help="injected depths in ppm; default = auto grid from the measured scatter "
                        "(0.5-8x the white-noise detection depth) so recovery spans 0 -> 100%%")
    p.add_argument("--periods", type=float, nargs="+", default=[3, 5, 8, 12])
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--n-control", type=int, default=50)
    p.add_argument("--bmax", type=float, default=0.9)
    p.add_argument("--windows", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    p.add_argument("--bins", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0])
    p.add_argument("--sde-min", type=float, default=6.0)
    p.add_argument("--fap-quantile", type=float, default=0.99)
    p.add_argument("--snr-threshold", type=float, default=7.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--quick", action="store_true", help="tiny grid for a fast smoke test")
    p.add_argument("--no-white-control", action="store_true",
                   help="skip the matched white-noise control run (saves half the runtime)")
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--skip-injection", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.depths, a.periods, a.n_epochs, a.n_control = [1000, 4000], [5.0], 3, 8
        a.windows, a.bins = [2.0], [0.0, 2.0]
    return a


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    if args.synthetic:
        print("*** SYNTHETIC DATA: results are a code test, not science ***")
        sector_lcs = make_synthetic(args.cadence_min)
    elif args.source == "hlsp":
        sector_lcs = load_hlsp(args.target, args.author, args.cadence_min, args.sectors)
    else:
        sector_lcs = load_tesscut(args.target, args.cadence_min, args.sectors)
    if not sector_lcs:
        sys.exit("No light curves loaded.")
    lc, secs = select_block(sector_lcs, args.block_gap, args.block)
    t = np.asarray(lc.time.value, float)
    f = np.asarray(lc.flux.value, float)
    cad = args.cadence_min / 1440.0
    print(f"\nAnalysing sectors {secs}: {len(t)} cadences, baseline {t.max()-t.min():.1f} d")

    if args.skip_baseline:
        # need an epoch to mask the real planet: do a quick blind BLS
        grid = make_period_grid(t.max() - t.min(), args.pmin, min(args.pmax, (t.max() - t.min()) / 2),
                                DURATIONS.min())
        tt, yy = preprocess(t, f, args.baseline_window, 0, cad)
        b = run_bls(tt, yy, grid)
        eph = dict(period=b["period"], t0=b["t0"], duration_d=b["duration"])
    else:
        eph = run_baseline(t, f, args, cad, args.outdir)
        eph = dict(period=eph["period"], t0=eph["t0"], duration_d=eph["duration_d"])

    if args.skip_injection:
        return
    # remove the real transits so injections are the only signal
    m = transit_mask(t, eph["period"], eph["t0"], 1.0 * eph["duration_d"])
    print(f"\nMasking real transits (P={eph['period']:.4f} d): removing {m.sum()} cadences")
    tm, fm = t[~m], f[~m]
    if args.depths is None:
        sig0 = p2p_sigma(preprocess(tm, fm, args.baseline_window, 0, cad)[1])
        p_mid = float(np.median(args.periods))
        n_in = len(tm) * eph["duration_d"] / p_mid
        d_wn = args.snr_threshold * sig0 / np.sqrt(n_in) * 1e6
        args.depths = [float(f"{d_wn * x:.2g}") for x in (0.5, 1, 2, 4, 8)]
        print(f"Auto depth grid (ppm): {args.depths}  [sigma_0={sig0*1e6:.0f} ppm/cadence, "
              f"white-noise {args.snr_threshold:g}-sigma depth at P={p_mid:g} d is {d_wn:.0f} ppm]")
    df, configs, _ = run_injection(tm, fm, args, cad, args.outdir)
    summ = analyse_injection(df, configs, tm, fm, args, cad, args.outdir)
    if not args.no_white_control:
        rng = np.random.default_rng(args.seed + 7)
        fw = 1.0 + rng.normal(0.0, p2p_sigma(fm), len(fm))
        dfw, _, _ = run_injection(tm, fw, args, cad, args.outdir, tag="_white")
        sw = analyse_injection(dfw, configs, tm, fw, args, cad, args.outdir, tag="_white")
        key = ["window", "bin_hours", "period"]
        both = summ.merge(sw[key + ["depth50_ppm", "ratio"]], on=key, suffixes=("", "_white"))
        both["excess"] = both.ratio / both.ratio_white
        both.to_csv(os.path.join(args.outdir, "excess_over_white.csv"), index=False)
        print("\nH2/H3 TEST: excess = (real 50%-depth ratio) / (white-noise-control ratio); "
              "H2 predicts > 1 (unbinned), H3 predicts it falls toward 1 with binning:")
        ex = both.groupby(["window", "bin_hours"]).agg(
            excess=("excess", "median"), n_valid=("excess", lambda s: int(s.notna().sum())))
        print(ex.round(2).to_string())
    print(f"\nDone. Files written to {args.outdir}/")

if __name__ == "__main__":
    main()
