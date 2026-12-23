import json
from pathlib import Path
from statistics import mean,stdev
import numpy as np
from experiment import atomic,load
root=Path("runs/v3-confirm")
selected=json.loads((root/"selection.json").read_text())["selection"]
manifest=load(Path("runs/terminal-v1/baseline.pt"))
dev=set(manifest["dev"])
lines=["# V3 确定性正式对照","",f"入选配方 {selected}。配对使用不参与本轮开发集选模的 20,823 个验证场景。","","| 种子 | 对照 minFDE m | 入选 minFDE m | 改善 m | 95% 场景配对区间 m | ActorMR 改善百分点 |","|---|---:|---:|---:|---:|---:|"]
gains=[];miss=[]
for seed in (19,42,73):
    baseline=load(root/f"control-{seed}/full.pt")
    trial=load(root/f"candidate-{seed}/full.pt")
    assert baseline["indices"]==trial["indices"]
    keep=np.asarray([i not in dev for i in baseline["indices"]])
    assert keep.sum()==20823
    a=baseline["values"].double().numpy()[keep]
    b=trial["values"].double().numpy()[keep]
    d=a-b
    gains.append(d[:,0].mean());miss.append(100*d[:,3].mean())
    rng=np.random.default_rng(seed)
    lo,hi=np.percentile([rng.choice(d[:,0],len(d)).mean() for _ in range(1000)],[2.5,97.5])
    lines.append(f"| {seed} | {a[:,0].mean():.4f} | {b[:,0].mean():.4f} | {gains[-1]:.4f} | [{lo:.4f}, {hi:.4f}] | {miss[-1]:.3f} |")
lines.extend(["",f"三种子平均改善 {mean(gains):.4f} m，种子间标准差 {stdev(gains):.4f} m。ActorMR 平均改善 {mean(miss):.3f} 个百分点。含开发集的完整验证指标及最佳检查点步数位于各组 result.json。"])
atomic(root/"formal-summary.md",lambda f:f.write("\n".join(lines)+"\n"),"w")
