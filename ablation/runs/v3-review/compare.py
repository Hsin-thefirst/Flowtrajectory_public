from pathlib import Path
import numpy as np
from experiment import load,atomic

root=Path("runs")
out=root/"v3-review"
rows=["# V3 同预算配对筛选","", "正值表示改动降低 minFDE 或 ActorMR。区间为逐场景配对 bootstrap，仅覆盖种子 19。","","| 对照 | 改动 | 基线 minFDE (m) | 改动 minFDE (m) | 改善 (m) | 95% 区间 (m) | ActorMR 改善 (百分点) |","|---|---|---:|---:|---:|---:|---:|"]
specs=[
 ("v3-coverage",25000,"W00",["W10","W01","W11"]),
 ("v3-next",25000,"A00",["A10","A01","A11","G1"]),
 ("v3-screen",5000,"C0",["C4","C5","Q1"]),
 ("v3-screen",10000,"R0",["R1"]),
]
def paired(delta):
    rng=np.random.default_rng(19)
    return np.percentile([rng.choice(delta,len(delta)).mean() for _ in range(1000)],[2.5,97.5])
for directory,step,control,arms in specs:
    b=load(root/directory/control/f"dev-{step}.pt")
    base=b["values"].double().numpy()
    vals={}
    for arm in arms:
        p=root/directory/arm/f"dev-{step}.pt"
        if not p.exists():
            p=root/"v3-next"/arm/f"dev-{step}.pt"
        data=load(p)
        assert data["indices"]==b["indices"]
        v=vals[arm]=data["values"].double().numpy()
        delta=base-v
        lo,hi=paired(delta[:,0])
        rows.append(f"| {control} | {arm} | {base[:,0].mean():.4f} | {v[:,0].mean():.4f} | {delta[:,0].mean():.4f} | [{lo:.4f}, {hi:.4f}] | {100*delta[:,3].mean():.3f} |")
    if control in ("W00","A00"):
        prefix=control[0]
        interaction=vals[prefix+"10"][:,0]+vals[prefix+"01"][:,0]-base[:,0]-vals[prefix+"11"][:,0]
        lo,hi=paired(interaction)
        rows.append(f"| {control} | 交互作用 | — | — | {interaction.mean():.4f} | [{lo:.4f}, {hi:.4f}] | — |")
atomic(out/"paired-summary.md",lambda f:f.write("\n".join(rows)+"\n"),"w")
