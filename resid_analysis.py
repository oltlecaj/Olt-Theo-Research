"""
resid_analysis.py
=================
Can Im(d) -- the off-line residual -- be used to CORRECT the two-ended
distance estimate?

The two-ended formula returns an apparent impedance Z_AF (complex ohms).
Dividing by the line's per-km impedance z puts it in kilometres:

        d = Z_AF / z          (complex)

Dividing by z rotates the plane so the LINE's own R/X direction becomes the
real axis. After that rotation:
    Re(d) = component ALONG the line   -> the distance
    Im(d) = component PERPENDICULAR    -> "impedance that isn't this line"

Im(d) is exactly 0 for an ideal series section. It grows with measurement
noise, with tapped-load infeed between the PMUs, and with a wrong section.

Tested here:
  1. Is the error predictable from the residual at all? (correlation)
  2. What is the BEST POSSIBLE linear correction  Re(d) - beta*Im(d),
     using the ORACLE beta fitted on the truth? That is an upper bound on
     any fixed-coefficient correction.
  3. Is beta stable? A correction is only usable if one beta works
     everywhere; if beta swings by section / fault type / DG level, no fixed
     formula can apply it.
"""
import os
import numpy as np
import pandas as pd

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final"


def load(npmu=8, ndg=3, dpct=50):
    f = os.path.join(ROOT, f"{npmu}PMU", f"{ndg}DG", f"{dpct:03d}pct", "results.csv")
    df = pd.read_csv(f, low_memory=False)
    dc = [c for c in df.columns if c.startswith("d_") and c.endswith("_km")]
    rc = [c.replace("d_", "resid_") for c in dc]
    t = pd.to_numeric(df["true_dist_km"], errors="coerce").to_numpy()
    est = np.full(len(df), np.nan); res = np.full(len(df), np.nan)
    sec = np.full(len(df), "", dtype=object)
    for d_, r_ in zip(dc, rc):
        m = df[d_].notna().to_numpy()
        est[m] = pd.to_numeric(df[d_], errors="coerce").to_numpy()[m]
        res[m] = pd.to_numeric(df[r_], errors="coerce").to_numpy()[m]
        sec[m] = d_
    ok = ~np.isnan(est) & ~np.isnan(res) & ~np.isnan(t)
    return df[ok].reset_index(drop=True), est[ok], res[ok], t[ok], sec[ok]


if __name__ == "__main__":
    df, est, res, t, sec = load()
    err = est - t
    print(f"n = {len(err)} located faults (8 PMU, 3 DG, 50% dropout)\n")

    print("1. IS THE ERROR PREDICTABLE FROM THE RESIDUAL?")
    print(f"   corr( Im(d) ,  signed error ) = {np.corrcoef(res, err)[0,1]:+.3f}")
    print(f"   corr(|Im(d)|, |error|       ) = {np.corrcoef(np.abs(res), np.abs(err))[0,1]:+.3f}")
    q = np.percentile(np.abs(res), [25, 75])
    lo, hi = np.abs(res) <= q[0], np.abs(res) >= q[1]
    print(f"   low |Im(d)| quartile : median |error| = {np.median(np.abs(err[lo]))*1000:7.1f} m")
    print(f"   high|Im(d)| quartile : median |error| = {np.median(np.abs(err[hi]))*1000:7.1f} m")

    print("\n2. BEST POSSIBLE FIXED CORRECTION  Re(d) - beta*Im(d)   (ORACLE beta)")
    beta = float(np.sum(res*err)/np.sum(res*res))          # least squares on the TRUTH
    corr_est = est - beta*res
    mae0, mae1 = np.mean(np.abs(err))*1000, np.mean(np.abs(corr_est - t))*1000
    med0, med1 = np.median(np.abs(err))*1000, np.median(np.abs(corr_est - t))*1000
    r2 = 1 - np.sum((err - beta*res)**2)/np.sum(err**2)
    print(f"   oracle beta = {beta:+.4f}")
    print(f"   variance of the error explained by Im(d): {r2*100:5.1f}%")
    print(f"   MAE    {mae0:7.1f} m  ->  {mae1:7.1f} m   ({(mae1-mae0)/mae0*100:+.1f}%)")
    print(f"   median {med0:7.1f} m  ->  {med1:7.1f} m   ({(med1-med0)/med0*100:+.1f}%)")
    print("   (this is an UPPER BOUND -- beta was fitted using the answers)")

    print("\n3. IS beta STABLE? (a usable correction needs ONE beta everywhere)")
    print(f"   {'subset':<28}{'n':>6}{'beta':>10}{'var expl':>10}")
    def bshow(label, m):
        if m.sum() < 30:
            return
        b = float(np.sum(res[m]*err[m])/np.sum(res[m]*res[m]))
        r2s = 1 - np.sum((err[m]-b*res[m])**2)/np.sum(err[m]**2)
        print(f"   {label:<28}{m.sum():>6}{b:>+10.3f}{r2s*100:>9.1f}%")
    for s in sorted(set(sec)):
        bshow(f"section {s.replace('d_','').replace('_km','')}", sec == s)
    for ft in ("SLG_A","SLG_B","SLG_C","LL_AB","LLG_ABG","3PH"):
        bshow(f"fault type {ft}", df["fault_type"].to_numpy() == ft)
    for it in ("bolted","arc","dry_grass","wet_grass"):
        bshow(f"impedance {it}", df["impedance_type"].to_numpy() == it)

    print("\n4. CROSS-SECTION TEST: fit beta on one half, apply to the other")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(err)); h = len(err)//2
    a, b_ = idx[:h], idx[h:]
    bb = float(np.sum(res[a]*err[a])/np.sum(res[a]*res[a]))
    mae_before = np.mean(np.abs(err[b_]))*1000
    mae_after = np.mean(np.abs((est[b_] - bb*res[b_]) - t[b_]))*1000
    print(f"   beta fitted on half A = {bb:+.4f}")
    print(f"   applied to half B: MAE {mae_before:7.1f} -> {mae_after:7.1f} m "
          f"({(mae_after-mae_before)/mae_before*100:+.1f}%)")
