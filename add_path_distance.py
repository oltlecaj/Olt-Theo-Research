"""
add_path_distance.py
====================
Adds two label columns to Custom_PMU_2_4_8_11_lines, derived purely from
`fault_line` + `fault_frac` + model topology (NO re-simulation):

  lateral_run_km  conductor distance from the chain TAP down to the actual
                  fault (0.0 for faults on the PMU2->PMU11 chain). This is
                  exactly the distance the two-ended impedance method cannot
                  observe from the trunk.
  true_path_km    total conductor distance from the faulted section's near
                  PMU to the ACTUAL fault  =  true_dist_km + lateral_run_km.

The existing `true_dist_km` (distance to the attachment point, i.e. what the
two-ended formula converges on) is kept unchanged so the classical estimate
can still be validated against it.

Columns are inserted directly after true_dist_km. Clean gets the same
columns as blanks so both branches keep one schema.
"""
import os
import numpy as np
import pandas as pd
from collections import defaultdict, deque
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

BASE = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Custom_PMU_2_4_8_11_lines"
CHAIN_PMUS = ("PMU2", "PMU4", "PMU8", "PMU11")


def topology():
    dss.Basic.Start(0)
    dss.Command(f'Redirect "{fs.MASTER}"')
    dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
    dss.Command("CalcVoltageBases")
    dss.Command("Solve")
    meta, adj = {}, defaultdict(list)
    i = dss.Lines.First()
    while i > 0:
        nm = dss.Lines.Name().upper()
        dss.Lines.Name(nm)                      # sync the Lines interface
        d = dict(L=dss.Lines.Length(), b1=dss.Lines.Bus1(), b2=dss.Lines.Bus2())
        dss.Circuit.SetActiveElement(f"Line.{nm}")
        d["en"] = dss.CktElement.Enabled()
        meta[nm] = d
        if d["en"]:
            a = d["b1"].split(".")[0].upper(); b = d["b2"].split(".")[0].upper()
            adj[a].append((b, nm)); adj[b].append((a, nm))
        i = dss.Lines.Next()

    dss.Meters.First()
    el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
    dss.Circuit.SetActiveElement(el)
    sub = dss.CktElement.BusNames()[tm - 1].split(".")[0].upper()
    parent = {sub: None}; q = deque([sub])
    while q:
        x = q.popleft()
        for nb, nm in adj[x]:
            if nb not in parent:
                parent[nb] = (x, nm); q.append(nb)

    def bus1_of(lbl):
        dss.Circuit.SetActiveElement(f"Line.{dict(fs.PMU_LINES)[lbl]}")
        return dss.CktElement.BusNames()[0].split(".")[0].upper()
    mp = {l: bus1_of(l) for l in CHAIN_PMUS}

    def bfs(a, b):
        prev = {a: None}; qq = deque([a])
        while qq:
            x = qq.popleft()
            if x == b: break
            for nb, nm in adj[x]:
                if nb not in prev:
                    prev[nb] = (x, nm); qq.append(nb)
        segs = []; x = b
        while prev[x] is not None:
            p, nm = prev[x]; segs.append((p, nm, x)); x = p
        return list(reversed(segs))

    km_at = {mp["PMU2"]: 0.0}; k = 0.0; chain_lines = set()
    for a, nm, b in bfs(mp["PMU2"], mp["PMU11"]):
        chain_lines.add(nm); k += meta[nm]["L"] / 1000.0; km_at[b] = k
    return meta, parent, km_at, chain_lines


def make_lateral_run(meta, parent, km_at, chain_lines):
    def upstream_end(nm):
        d = meta[nm]
        a = d["b1"].split(".")[0].upper(); b = d["b2"].split(".")[0].upper()
        if parent.get(b) and parent[b][0] == a: return a
        if parent.get(a) and parent[a][0] == b: return b
        da = 0; x = a
        while parent.get(x): x = parent[x][0]; da += 1
        db = 0; x = b
        while parent.get(x): x = parent[x][0]; db += 1
        return a if da <= db else b

    def run(nm, frac):
        nm = str(nm).strip().upper()
        if nm not in meta or not np.isfinite(frac):
            return np.nan
        if nm in chain_lines:
            return 0.0
        up = upstream_end(nm)
        b1 = meta[nm]["b1"].split(".")[0].upper()
        along = frac if b1 == up else (1.0 - frac)
        total = along * meta[nm]["L"] / 1000.0
        x = up
        while x is not None and x not in km_at:
            pr = parent.get(x)
            if pr is None:
                return np.nan
            total += meta[pr[1]]["L"] / 1000.0
            x = pr[0]
        return total
    return run


def patch(branch, run_fn):
    path = os.path.join(BASE, branch, "results.csv")
    df = pd.read_csv(path, low_memory=False)
    if branch == "Faulty":
        frac = pd.to_numeric(df["fault_frac"], errors="coerce").to_numpy()
        lat = np.array([run_fn(l, f) for l, f in zip(df["fault_line"].values, frac)])
        lat = np.where(df["true_dist_km"].isna().to_numpy(), np.nan, lat)
        total = df["true_dist_km"].to_numpy() + lat
    else:
        lat = np.full(len(df), np.nan)
        total = np.full(len(df), np.nan)

    for c in ("lateral_run_km", "true_path_km"):
        if c in df.columns:
            df = df.drop(columns=[c])
    pos = df.columns.get_loc("true_dist_km") + 1
    df.insert(pos, "lateral_run_km", lat)
    df.insert(pos + 1, "true_path_km", total)
    df.to_csv(path, index=False)

    n = np.isfinite(total).sum()
    print(f"{branch}: {len(df)} rows x {len(df.columns)} cols   labelled={n}")
    if branch == "Faulty":
        on = pd.to_numeric(df["fault_on_chain"], errors="coerce").fillna(0).to_numpy() == 1
        print(f"  lateral_run_km : on-chain all zero = {np.nanmax(np.abs(lat[on])) == 0}")
        print(f"                   off-chain median {np.nanmedian(lat[~on]):.3f} km, "
              f"max {np.nanmax(lat[~on]):.3f} km")
        print(f"  unique labels  : true_dist_km {pd.Series(df.true_dist_km).round(6).nunique()}"
              f"  ->  true_path_km {pd.Series(total).round(6).nunique()}")


if __name__ == "__main__":
    meta, parent, km_at, chain_lines = topology()
    run_fn = make_lateral_run(meta, parent, km_at, chain_lines)
    patch("Faulty", run_fn)
    patch("Clean",  run_fn)
    print("\nDONE")
