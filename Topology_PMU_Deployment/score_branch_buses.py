"""
score_branch_buses.py
=====================
Topology-based PMU candidate ranking for the EPRI Ckt7 feeder.

Candidates : every three-phase MV bus on the feeder (Line.333 subtree) with
             degree >= 3 that is fed by a three-phase line  -> 44 buses.
Score      : size of the SECOND-LARGEST child subtree at that bus.
             sizes = sorted(child subtree sizes, descending); score = sizes[1]
             At a degree-3 fork sizes[0] is the continuing trunk and sizes[1]
             the lateral, so the score reads "how big is the biggest thing that
             branches off here". Pass-through forks (e.g. 279/3) score low, which
             removes the bias toward the substation end that a plain
             "downstream count" score has.
Tiebreak   : total downstream bus count (descending).
Mount line : the line ENTERING the branch bus; this is where the PMU goes.
Output     : branch_bus_candidates.csv (next to this script).

NOTE the `amp`/`ct` columns here use L1 = 1.0 with feeder-only scaling and are
for orientation only. Authoritative CT ratings use the baseline rule and are
written by select_topology_deployment.py.
"""
import sys, csv, os; sys.path.insert(0, r"C:\EPRI_Ckt7_DER_Project")
from collections import defaultdict, deque
import numpy as np, opendssdirect as dss, advanced_pmu_fault_simulation as fs

dss.Basic.Start(0); dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115,12.47,0.48]"); dss.Command("CalcVoltageBases"); dss.Command("Solve")
ll=fs.capture_base_loads(); feeder,lump=fs.partition_loads(ll)
fs.set_event_loads(lump,1.0,np.ones(len(lump))); fs.set_event_loads(feeder,1.0,np.ones(len(feeder)))
dss.Command("set loadmult=1.0"); fs.disable_capcontrols()
dss.Command("set controlmode=static"); dss.Command("set maxcontroliter=100"); dss.Command("Solve")
mvs=set(fs.get_3phase_mv_buses()); fb,_=fs.feeder_subtree_buses()
adj=defaultdict(list); deg=defaultdict(int); nph={}
i=dss.Lines.First()
while i>0:
    nm=dss.Lines.Name().upper()
    b1=dss.Lines.Bus1().split(".")[0].upper(); b2=dss.Lines.Bus2().split(".")[0].upper()
    L=dss.Lines.Length()/1000.0
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append((b2,nm,L)); adj[b2].append((b1,nm,L)); deg[b1]+=1; deg[b2]+=1
        nph[nm]=dss.CktElement.NumPhases()
    i=dss.Lines.Next()
dss.Meters.First(); el=dss.Meters.MeteredElement(); tm=dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(el); SUB=dss.CktElement.BusNames()[tm-1].split(".")[0].upper()
par={SUB:None}; pl={}; km={SUB:0.0}; order=[SUB]; q=deque([SUB]); kids=defaultdict(list)
while q:
    x=q.popleft()
    for nb,nm,L in adj[x]:
        if nb not in par:
            par[nb]=x; pl[nb]=(nm,L); km[nb]=km[x]+L; order.append(nb); q.append(nb); kids[x].append(nb)
sub={b:1 for b in par}
for b in reversed(order):
    if par[b] is not None: sub[par[b]]=sub.get(par[b],1)+sub.get(b,1)
def amps(nm):
    dss.Circuit.SetActiveElement(f"Line.{nm}"); p=dss.CktElement.NumPhases()
    return max(dss.CktElement.CurrentsMagAng()[0:2*p:2])
STD=[50,100,200,400,600,800,1200,1500,2000,3000]
R=[]
for b,d in deg.items():
    if d<3 or b not in mvs or b not in fb or b not in pl: continue
    nm,_=pl[b]
    if nph.get(nm)!=3: continue
    sizes=sorted((sub.get(c,1) for c in kids[b]), reverse=True)
    if len(sizes)<2: continue
    a=amps(nm); ct=next((s for s in STD if s>=a/0.7), STD[-1])
    R.append(dict(bus=b,deg=d,down=sub.get(b,1),s0=sizes[0],s1=sizes[1],
                  score=sizes[1],line=nm,km=km[b],amp=a,ct=ct))
R.sort(key=lambda r:(-r['score'],-r['down']))
print(f"{len(R)} branching buses (degree >= 3), scored by SECOND-LARGEST child subtree\n")
print(f"{'#':>3}{'bus':>9}{'deg':>5}{'split (s0/s1)':>16}{'SCORE':>7}{'mount line':>12}{'km':>7}{'peak A':>9}{'CT':>6}")
print("-"*76)
for i,r in enumerate(R,1):
    print(f"{i:>3}{r['bus']:>9}{r['deg']:>5}{str(r['s0'])+'/'+str(r['s1']):>16}{r['score']:>7}"
          f"{r['line']:>12}{r['km']:>7.2f}{r['amp']:>8.1f}A{r['ct']:>6}")
old=sorted(R,key=lambda r:-r['deg']*r['down'])[:16]
new=R[:16]
print(f"\nkm spread of top 16:")
print(f"   old score (deg x down): {min(x['km'] for x in old):.2f} - {max(x['km'] for x in old):.2f} km"
      f"   median {np.median([x['km'] for x in old]):.2f}")
print(f"   new score (s1)        : {min(x['km'] for x in new):.2f} - {max(x['km'] for x in new):.2f} km"
      f"   median {np.median([x['km'] for x in new]):.2f}")
print(f"   shared buses: {len(set(x['bus'] for x in old) & set(x['bus'] for x in new))}/16")
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"branch_bus_candidates.csv")
with open(out,"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["rank","bus","deg","down","s0","s1","score","line","km","amp","ct"])
    w.writeheader()
    for i,r in enumerate(R,1): w.writerow({"rank":i,**r})
print(f"\nwritten to {out}")
