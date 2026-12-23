from pathlib import Path
import fcntl
import numpy as np
from experiment import load,atomic
root=Path("runs/t3-screen")
with (root/"summary.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    rows=["# T3 首轮固定预算比较","", "单种子 19。以下采用同预算末次评估，正值表示新配置改善。区间为场景配对 bootstrap；独立重训波动待复验。","","| 对比 | Δ minFDE m | 95% 区间 m | Δ minADE m | Δ ActorMR 百分点 | Δ top1 m |","|---|---:|---:|---:|---:|---:|"]
    arrays={}
    for arm in ("C0","C1","C2","R0","R2","F0","F1","F2"):
        n=5000 if arm[0]=="C" else 10000
        p=root/arm/f"dev-{n}.pt"
        if p.exists():
            x=load(p)
            arrays[arm]=(x["indices"],x["values"].double().numpy())
    def report(name,delta):
        rng=np.random.default_rng(19)
        lo,hi=np.percentile([rng.choice(delta[:,0],len(delta)).mean() for _ in range(1000)],[2.5,97.5])
        m=delta.mean(0)
        rows.append(f"| {name} | {m[0]:.4f} | [{lo:.4f}, {hi:.4f}] | {m[1]:.4f} | {100*m[3]:.3f} | {m[4]:.4f} |")
    for baseline,new in (("C0","C1"),("C0","C2"),("R0","R2"),("R0","F0"),("F0","F1"),("R2","F1"),("F1","F2")):
        if baseline in arrays and new in arrays:
            assert arrays[baseline][0]==arrays[new][0]
            report(new+" 相对 "+baseline,arrays[baseline][1]-arrays[new][1])
    if all(k in arrays for k in ("R0","R2","F0","F1")):
        report("上下文 × 解码器交互", arrays["R2"][1]+arrays["F0"][1]-arrays["R0"][1]-arrays["F1"][1])
    atomic(root/"decisions.md",lambda f:f.write("\n".join(rows)+"\n"),"w")
