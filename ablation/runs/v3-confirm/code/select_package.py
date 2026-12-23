import numpy as np
from pathlib import Path
from experiment import load,save_json

root=Path("runs")
paths={
    "A00": root/"v3-next/A00/dev-25000.pt",
    "A01": root/"v3-next/A01/dev-25000.pt",
    "G1": root/"v3-next/G1/dev-25000.pt",
    "A01G1":root/"v3-confirm/A01G1/dev-25000.pt",
}
items={arm:load(path) for arm,path in paths.items()}
assert all(x["indices"]==items["G1"]["indices"] for x in items.values())
arrays={arm:x["values"].double().numpy() for arm,x in items.items()}
delta=arrays["G1"]-arrays["A01G1"]
rng=np.random.default_rng(19)
ci=np.percentile([rng.choice(delta[:,0],len(delta)).mean() for _ in range(1000)],[2.5,97.5])
margin=delta.mean(0)
promote=margin[0]>=.03 and ci[0]>0 and margin[3]>=-.005
out=dict(selection="A01G1" if promote else "G1",joint_minFDE={k:v[:,0].mean() for k,v in arrays.items()},
         combo_gain_over_G1=margin[0], paired_ci95=ci.tolist(),combo_actorMR_gain_pp=margin[3]*100,
         rule="Combination must improve minFDE by ≥0.03 m vs G1 with paired CI above zero and ≤0.5 pp ActorMR regression. Otherwise use G1.",
         primary_seeds=[19,42,73])
save_json(root/"v3-confirm/selection.json",out)
print(out,flush=True)
