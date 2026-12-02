"""
junction_impedance.py
=====================
Three-phase-only geometry of the Ckt7 upside-down T: walks the 3-phase MV tree from the
substation, takes junction bus 181918, and prints cumulative Z1/Z0, length and bus counts for the
stem (substation -> junction) and each arm (junction -> farthest 3-phase bus). Source impedance
behind the substation bus is NOT included. Results are tabulated in CONTEXT_NEXT_CHAT.md section 9.
"""
import sys; sys.path.insert(0, r"C:\EPRI_Ckt7_DER_Project")
from collections import defaultdict, deque
import numpy as np, opendssdirect as dss, advanced_pmu_fault_simulation as fs
dss.Basic.Start(0); dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115,12.47,0.48]"); dss.Command("CalcVoltageBases"); dss.Command("Solve")
mvs=set(fs.get_3phase_mv_buses()); fb,_=fs.feeder_subtree_buses()
adj=defaultdict(list)
i=dss.Lines.First()
while i>0:
    nm=dss.Lines.Name().upper()
    b1=dss.Lines.Bus1().split(".")[0].upper(); b2=dss.Lines.Bus2().split(".")[0].upper()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled() and dss.CktElement.NumPhases()==3:
        Lm=dss.Lines.Length()
        z1=complex(dss.Lines.R1(),dss.Lines.X1())*Lm
        z0=complex(dss.Lines.R0(),dss.Lines.X0())*Lm
        adj[b1].append((b2,nm,Lm/1000,z1,z0)); adj[b2].append((b1,nm,Lm/1000,z1,z0))
    i=dss.Lines.Next()
dss.Meters.First(); el=dss.Meters.MeteredElement(); tm=dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(el); SUB=dss.CktElement.BusNames()[tm-1].split(".")[0].upper()
par={SUB:None}; e={}; order=[SUB]; q=deque([SUB]); kids=defaultdict(list)
while q:
    x=q.popleft()
    for nb,nm,L,z1,z0 in adj[x]:
        if nb not in par and (nb in fb or nb in mvs):
            par[nb]=x; e[nb]=(nm,L,z1,z0); order.append(nb); q.append(nb); kids[x].append(nb)
sub={b:1 for b in par}
for b in reversed(order):
    if par[b] is not None: sub[par[b]]+=sub[b]
def desc(b):
    out=[]; st=[b]
    while st:
        x=st.pop(); out.append(x); st+=kids[x]
    return out
def path(a,b):          # a is ancestor of b
    p=[b]
    while p[-1]!=a: p.append(par[p[-1]])
    return p[::-1]
def acc(p):
    L=z1=z0=0
    for b in p[1:]:
        _,l,a,c=e[b]; L+=l; z1+=a; z0+=c
    return L,z1,z0

J="181918"; STUBS={"318405","318414"}
PL={ln.upper():lb for lb,ln in fs.PMU_LINES}
OLD2NEW={"PMU2":"PMU16","PMU4":"PMU13","PMU5":"PMU11","PMU8":"PMU8","PMU9":"PMU5","PMU11":"PMU3","PMU17":"PMU17"}
def km_of(b): return acc(path(SUB,b))[0]
def arm(child):
    B=desc(child); far=max(B,key=km_of)
    p=path(J,far); L,z1,z0=acc(p)
    pm=sorted({OLD2NEW.get(PL[e[b][0]],PL[e[b][0]]) for b in B if b in e and e[b][0] in PL and PL[e[b][0]] in OLD2NEW})
    return dict(child=child,far=far,L=L,z1=z1,z0=z0,npath=len(p),ntot=len(B),pm=pm)
a,b=[arm(c) for c in kids[J]]
A,Bm=(a,b) if a["ntot"]>b["ntot"] else (b,a)
ps=path(SUB,J); Ls,z1s,z0s=acc(ps)
stem_region=[x for x in par if x not in set(desc(J)) and x not in STUBS and x!=SUB]
print("STEM", J, Ls, z1s, z0s, len(ps)-1, len(stem_region)+1)
for n,r in (("A",A),("B",Bm)):
    print(n, r)
