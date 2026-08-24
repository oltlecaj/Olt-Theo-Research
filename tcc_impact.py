"""
tcc_impact.py
=============
How much did switching the fuse model from a bare current threshold
(I > 2 x rating) to TCC time-based melting change the data and the results?

Everything else is held identical -- same events, same PMU features, same
SM-zone grouping, same dropout draw, same folds. The ONLY difference is which
fuses are recorded as having operated, which is what drives the smart-meter
outage channel.
"""
import os, csv, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

ROOT   = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Fuse2Level\3DG"
SRC    = os.path.join(ROOT, "Faulty")
BASECSV= os.path.join(ROOT, "B_consolidated", "results.csv")
FUSECSV= r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
ZONES  = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zones_2level.json"))
PARENT = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zone_parent.json"))
RATINGS= {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}
TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50]); TCC_T = np.array([300, 100, 10.1, 4, 1.4, 0.1, 0.02])
T_CLEAR, T_1547 = 0.5, 0.16
DG_FUSES = {"175038", "255473"}
DROP_PCT = 50
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT=-999.0; SEEDS=(0,1,2); NFOLD=5


def melt_time(cur, rating):
    c = np.asarray(cur, float)/rating; o = np.full(c.shape, np.inf)
    m = np.isfinite(c) & (c >= TCC_C[0])
    o[m] = np.exp(np.interp(np.log(c[m]), np.log(TCC_C), np.log(TCC_T)))
    return o

def ancestors(f):
    out, x = [], f
    while x: out.append(x); x = PARENT.get(x)
    return out


df = pd.read_csv(BASECSV, low_memory=False)
lc = pd.read_csv(os.path.join(SRC, "lateral_currents.csv")).set_index("fault_id").reindex(df["fault_id"].values)
sm_all = sorted({s for v in ZONES.values() for s in v})
sm_index = {s: j for j, s in enumerate(sm_all)}
n, m = len(df), len(sm_all)

def blown_map(rule):
    out = {}
    for ln, rate in RATINGS.items():
        if ln not in lc.columns:
            out[ln] = np.zeros(n, bool); continue
        a = pd.to_numeric(lc[ln], errors="coerce").to_numpy()
        if rule == "old":
            out[ln] = np.nan_to_num(a, nan=0.0) > 2*rate
        else:
            lim = min(T_CLEAR, T_1547) if ln in DG_FUSES else T_CLEAR
            out[ln] = melt_time(a, rate) < lim
    return out

def dark_matrix(blown):
    D = np.zeros((n, m), bool)
    for z, members in ZONES.items():
        cols = [sm_index[s] for s in members if s in sm_index]
        if not cols or z == "UNFUSED": continue
        chain = [f for f in ancestors(z) if f in blown]
        if not chain: continue
        kill = np.logical_or.reduce([blown[f] for f in chain])
        D[np.ix_(kill, cols)] = True
    return D

rng = np.random.default_rng(DROP_PCT*1000+1)
reporting = rng.random((n, m)) >= DROP_PCT/100.0

def sm_features(D):
    cols = {}
    for z, members in sorted(ZONES.items()):
        idx = [sm_index[s] for s in members if s in sm_index]
        if not idx: continue
        rep = reporting[:, idx]; drk = D[:, idx] & rep
        nrep = rep.sum(1); ndark = drk.sum(1)
        cols[f"smz_{z}_outage"] = np.where(nrep > 0, (ndark > 0).astype(float), np.nan)
    return pd.DataFrame(cols)

base_cols = [c for c in df.columns if c not in META and not c.startswith("smz_")]
Xbase = df[base_cols].apply(pd.to_numeric, errors="coerce")
y = df["zone"].to_numpy()

def acc(X):
    Xv = np.nan_to_num(X.to_numpy(float), nan=SENT, posinf=SENT, neginf=SENT)
    s = []
    for sd in SEEDS:
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(Xv, y):
            mdl = RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                         max_features="sqrt").fit(Xv[tr], y[tr])
            s.append((mdl.predict(Xv[te]) == y[te]).mean()*100)
    return np.array(s)

res = {}
print("="*70); print("DATA-LEVEL IMPACT"); print("="*70)
print(f"  {'':22}{'old (I>2x)':>14}{'TCC timed':>14}{'change':>12}")
stats = {}
for rule in ("old", "tcc"):
    b = blown_map(rule); D = dark_matrix(b)
    ops = sum(int(v.sum()) for v in b.values())
    ev  = np.logical_or.reduce(list(b.values())).sum()
    reports = int((D & reporting).sum())
    stats[rule] = dict(ops=ops, ev=ev, reports=reports, D=D, b=b)
o, t = stats["old"], stats["tcc"]
print(f"  {'fuse operations':22}{o['ops']:>14}{t['ops']:>14}{t['ops']-o['ops']:>+12}")
print(f"  {'events w/ any operation':22}{o['ev']:>14}{t['ev']:>14}{t['ev']-o['ev']:>+12}")
print(f"  {'meter outage reports':22}{o['reports']:>14}{t['reports']:>14}{t['reports']-o['reports']:>+12}")
print(f"  {'  -> phantom share':22}{'':>14}{'':>14}{(1-t['reports']/o['reports'])*100:>11.1f}%")

# pattern granularity
for rule in ("old", "tcc"):
    b = stats[rule]["b"]
    B = pd.DataFrame(b)
    sig = B.apply(lambda r: tuple(sorted(B.columns[r.values])), axis=1).astype(str)
    g = pd.DataFrame({"sig": sig, "zone": y})
    f = g[g.sig != "()"]
    gg = f.groupby("sig")["zone"].agg(["nunique", "count"])
    stats[rule]["pat"] = (len(gg), gg["nunique"].mean(), gg["nunique"].max())
print(f"\n  {'distinct patterns':22}{stats['old']['pat'][0]:>14}{stats['tcc']['pat'][0]:>14}")
print(f"  {'mean zones/pattern':22}{stats['old']['pat'][1]:>14.2f}{stats['tcc']['pat'][1]:>14.2f}")
print(f"  {'worst pattern spans':22}{stats['old']['pat'][2]:>14}{stats['tcc']['pat'][2]:>14}")

print("\n"+"="*70); print("MODEL-LEVEL IMPACT (zone ID, 19 classes)"); print("="*70)
a_base = acc(Xbase)
print(f"  no SM (baseline)          {a_base.mean():6.2f} +/- {a_base.std():4.2f} %")
for rule, lbl in (("old", "SM w/ OLD fuse model"), ("tcc", "SM w/ TCC fuse model")):
    X = pd.concat([Xbase, sm_features(stats[rule]["D"])], axis=1)
    a = acc(X); res[rule] = a
    d = a.mean()-a_base.mean()
    se = np.sqrt(a.std()**2+a_base.std()**2)/np.sqrt(len(a))
    print(f"  {lbl:26}{a.mean():6.2f} +/- {a.std():4.2f} %   SM gain {d:+5.2f} pts "
          f"({'SIG' if abs(d)>2*se else 'ns'})")
d = res["tcc"].mean()-res["old"].mean()
print(f"\n  TCC vs OLD fuse model: {d:+.2f} pts")
