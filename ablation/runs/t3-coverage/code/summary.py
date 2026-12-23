from pathlib import Path
import fcntl
import numpy as np
from experiment import atomic,load
root=Path("runs/t3-coverage")
with (root/"summary.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    rows=["# W 组 25,000 步开发集结果","", "| 配置 | minFDE m | minADE m | ActorMR | 逐车选优 m | 联合差距 m | 重复率 |","|---|---:|---:|---:|---:|---:|---:|"]
    values={}
    indices=None
    for arm in ("W00","W10","W01","W11"):
        p=root/arm/"dev-25000.pt"
        if not p.exists(): continue
        d=load(p)
        assert indices is None or indices==d["indices"]
        indices=d["indices"]
        values[arm]=d["values"][:,0].double().numpy()
        m=d["metrics"];actor,gap,dup,_=d["coverage"].mean(0).tolist()
        rows.append(f"| {arm} | {m['minFDE']:.4f} | {m['minADE']:.4f} | {m['actorMR']:.2%} | {actor:.4f} | {gap:.4f} | {dup:.2%} |")
    if len(values)==4:
        rows.extend(["","正值表示 minFDE 改善。括号为 1,000 次逐场景配对 bootstrap 的 95% 区间。",""])
        for name,d in (("模式注意力",values["W00"]-values["W10"]),("逐车辅助损失",values["W00"]-values["W01"]),("交互",values["W10"]+values["W01"]-values["W00"]-values["W11"])):
            rng=np.random.default_rng(19)
            lo,hi=np.percentile([rng.choice(d,len(d)).mean() for _ in range(1000)],[2.5,97.5])
            rows.append(f"- {name} {d.mean():.4f} m [{lo:.4f}, {hi:.4f}]")
    atomic(root/"decisions.md",lambda f:f.write("\n".join(rows)+"\n"),"w")
