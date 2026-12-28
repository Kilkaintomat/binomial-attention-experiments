"""One NFS queue for the jobs after the 27 December checkpoints."""
import os, json
from pathlib import Path
ROOT=Path(os.environ["LINKS"])
OUT=ROOT/"results"
V=OUT/"links"
D=Path(os.environ["DIST"])
STATE=D/"state"
P=D/"phrases"
LV=Path(os.environ["LV"])
S=(11,22,33)
LOOP=(11,23,37,53,71)
EX=(83,97,109,127,139)
MODELS=("Loop16x4","Loop4x16")
EXTRA=("R64-one","Loop4x16","F4-graph")
STAGES=('06_tied','07_gate','08_legacy','09_neighbors','10_extrapolate','11_phrases','12_repeats','12a_ov')
def read(f,default=None):
    try:return json.loads(f.read_text())
    except FileNotFoundError:return default
def plan():
    rows={}
    def add(k,p,needs=(),lane=None):
        assert k not in rows
        rows[k]=(p,tuple(needs),lane)
        return k
    # Stage 05 runs alone on the original instance after stage 04.
    pilot=add("06.pilots",16)
    trains=[add(f"06.fit.{m}.{s}",30,[pilot]) for s in LOOP for m in MODELS]
    b=add("06_tied",19,trains)
    gate=add("07_gate",14,["@04"])
    old=add("08_legacy",17)
    grid=[add(f"09.fit.{a}.{s}",39,[old]) for s in S for a in ('5e','5d','5b','5c','5a')]
    text=add("09_neighbors",25,grid)
    # This job uses the original supervisor's file descriptors 8 and 9.
    er=add("10_extrapolate",10,[b,"@05"],"main")
    phrases=[]
    for i in (4,2,5,1,3):
        prefix="11."+str(i)
        zero=add(prefix+".zero",21)
        pre=[add(f"{prefix}.before.{s}",28,[zero]) for s in S]
        fits=[add(f"{prefix}.tune.{s}",24,pre) for s in S]
        pick=add(prefix+".pick",12,fits)
        phrases.extend(add(f"{prefix}.after.{s}",27,[pick]) for s in S)
    finalvt=add("11_phrases",12,phrases+[gate,text,"@04"])
    short=add("12.short",15,[er])
    reps=[add(f"12.fit.{m}.{s}",29,[er]) for s in EX for m in EXTRA]
    repeat=add("12_repeats",11,reps+[short,finalvt])
    add("12a_ov",10,[repeat],"main")
    return rows
JOBS=plan()
def complete():
    keys={p.stem for p in (STATE/"done").glob("*.json")}
    for n,name in [("04","04_fractions"),("05","05_cost")]:
        if (OUT/(name+".done")).is_file():keys.add("@"+n)
    return keys
def trained(a,n):
    return all((V/f"{a}_{s}_{n}/done.json").exists() for s in S)
def step(a,s,n):
    d=V/f"{a}_{s}_{n}"
    if (d/"done.json").exists():return n
    return read(d/"progress.json",{}).get("step",0)
def assists():
    # The unmodified, already running vt27 process owns 2b and its
    # continuation. Only offer future work sufficiently far ahead of it.
    if (OUT/"04_fractions.done").exists():return []
    ext=read(V/"extend.json")
    jobs=[]
    if ext is None:
        for a in ("2c","2d"):
            if not trained(a,500):continue
            if not (V/f"{a}_500_r.json").exists():
                if step("2b",33,500)<240:jobs.append(f"04.choose.{a}.500")
            elif not (V/"2b_22_500/v1_0_0.json").exists():
                for s in S:
                    if not (V/f"{a}_{s}_500/v32_1_96.json").exists():jobs.append(f"04.eval.{a}.500.{s}")
    elif ext["arms"]:
        low=ext["arms"]
        assert low in (["2a"],["2b"],["2a","2b"])
        order=[(a,s) for a in ["ctrl"]+low for s in S]
        # Leave both leading control seeds with the serial learner.
        # Require at least 1.65 full runs before the incumbent reaches this seed.
        current=next((i for i,(a,s) in enumerate(order) if step(a,s,2000)<2000),len(order))
        if current<len(order):
            a,s=order[current]
            progress=(step(a,s,2000)-500)/1500 if (V/f"{a}_{s}_2000/progress.json").exists() else 0
            remaining=1-max(0,progress)
            for i,(a,s) in enumerate(order):
                if i<=current:continue
                if (V/f"{a}_{s}_2000/done.json").exists():continue
                # Only count work reserved for the incumbent, not other helpers.
                if i>=2 and current==0 and remaining+1>1.65:
                    jobs.append(f"04.fit.{a}.2000.{s}")
        # A non-control arm can be evaluated while the main worker is
        # still fitting controls. No overlap with its validation pass.
        for a in low:
            if not trained(a,2000) or step('ctrl',22,2000)>1050:continue
            if not (V/f"{a}_2000_r.json").exists():jobs.append(f"04.choose.{a}.2000")
            else:
                for s in S:
                    if not (V/f"{a}_{s}_2000/v32_1_96.json").exists():jobs.append(f"04.eval.{a}.2000.{s}")
    return jobs
def candidates(lane,done=None,help4=None):
    if done is None:done=complete()
    if help4 is None:help4=assists()
    items=[]
    for i,k in enumerate(help4):
        if k not in done:items.append((0,i,k))
    for j,(k,(p,needs,only)) in enumerate(JOBS.items()):
        if k in done or only and only!=lane or not all(v in done for v in needs):continue
        if lane=="pair" and k.startswith(("06.","12.")):p-=5
        if lane=="main" and k=="07_gate":p-=2
        if lane.startswith("quad") and k.startswith("11."):p-=2
        if lane=="solo" and k.startswith("09."):p-=10
        items.append((p,j,k))
    return [k for p,i,k in sorted(items)]
