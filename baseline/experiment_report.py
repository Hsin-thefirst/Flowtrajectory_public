
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import torch


def render(root):
    rows = json.loads((root / "summary.json").read_text())
    full = [r for r in rows if r["split"] == "full"]
    seeds = sorted({r["seed"] for r in full})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    colors = ["#2864a1", "#a34022"]
    body = [
        "# 最终六候选终点监督与推理噪声",
        "",
        "从同一三轮权重分别继续训练 512 步，每组 16,384 个场景。每次继续训练使用新 AdamW、恒定学习率 0.0001、温度 0.03。逐场景结果存于每组 full.pt。时间包含取数、前向、反向和更新，排除验证。",
        "",
        "|种子|终点监督|噪声幅度|完整验证 minFDE (m)|minADE (m)|ActorMR|top-1 FDE (m)|本地 Brier-FDE|训练秒数|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    times = [[], []]
    for term in (0, 1):
        label = ["Original loss", "Terminal supervision"][term]
        sweep = [r for r in full if r["terminal"] == term and r["seed"] == seeds[0]]
        axes[0].plot(
            [r["scale"] for r in sweep], [r["minFDE"] for r in sweep], "o-", color=colors[term], label=label
        )
        for seed in seeds:
            folder = root / f"seed-{seed}-terminal-{term}"
            logs = [json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines()]
            train = {x["step"]: x for x in logs if x["event"] == "train"}
            last = train[max(train)]
            times[term].append(last["seconds"])
            if seed == seeds[0]:
                axes[2].plot(
                    list(train),
                    [r["terminal"] * 10 for r in train.values()],
                    color=colors[term],
                    label=label,
                )
            for r in full:
                if (r["terminal"], r["seed"]) == (term, seed):
                    body.append(
                        f"|{seed}|{term}|{r['scale']}|{r['minFDE']:.4f}|{r['minADE']:.4f}|{r['actorMR']:.2%}|{r['top1_FDE']:.3f}|{r['Brier_at_minFDE']:.3f}|{last['seconds']:.1f}|"
                    )
        axes[1].bar(
            [x + term * 0.36 for x in range(len(seeds))], times[term], width=0.34, color=colors[term]
        )
    axes[0].axhline(3.466, ls="--", color="gray", lw=1)
    axes[0].set(
        xlabel="Inference noise amplitude",
        ylabel="Full validation joint minFDE@6 (m)",
        title="Seed 19 · noise sweep",
    )
    axes[0].legend(fontsize=8)
    axes[1].set(
        xticks=[x + 0.18 for x in range(len(seeds))],
        xticklabels=seeds,
        xlabel="Continuation seed",
        ylabel="Training time (s)",
        title="512 optimizer updates",
    )
    axes[2].set(
        xlabel="Optimizer update", ylabel="Rollout terminal error (m)", title="Seed 19 · training batches"
    )
    fig.savefig(root / "accuracy-cost.png", dpi=165)
    plt.close(fig)
    body += [
        "",
        "## 开发集选定噪声后的配对比较",
        "",
        "差值为加终点监督减原损失，负数表示改善。95% 区间衡量验证场景抽样差异；最后一行的标准差衡量继续训练种子间差异。三组从同一旧模型出发。",
        "",
        "|种子|对照 / 终点监督噪声|全验证差值 [95% 区间] (m)|预留确认集差值 (m)|",
        "|---:|---|---:|---:|",
    ]
    ref = torch.load(root / "baseline.pt", weights_only=True)
    deltas = []
    for seed in seeds:
        errors = []
        scales = []
        for term in (0, 1):
            r = next(r for r in full if (r["seed"], r["terminal"], r["selected"]) == (seed, term, True))
            artifact = torch.load(root / f"seed-{seed}-terminal-{term}" / "full.pt", weights_only=True)
            errors.append(artifact["values"][:, artifact["scales"].index(r["scale"]), 0].double())
            scales.append(r["scale"])
        delta = errors[1] - errors[0]
        mu = delta.mean().item()
        half = 1.96 * delta.std().item() / len(delta) ** 0.5
        deltas.append(mu)
        body.append(
            f"|{seed}|{scales[0]} / {scales[1]}|{mu:+.4f} [{mu - half:+.4f}, {mu + half:+.4f}]|{delta[ref['confirm']].mean().item():+.4f}|"
        )
    body.extend(
        [
            "",
            f"配对均值 {statistics.mean(deltas):+.4f} 米，种子间样本标准差 {statistics.stdev(deltas):.4f} 米。",
            "",
            "![训练成本与全验证误差](accuracy-cost.png)",
        ]
    )
    finalists = [r for r in full if r["selected"] and r["terminal"] == 1]
    absolute = statistics.mean(r["minFDE"] for r in finalists)
    reference = ref["values"][:, 1, 0].double().mean().item()
    body[2:2] = [
        f"复现的旧权重零噪声基线为 {reference:.4f} 米。加入终点监督后的三个继续训练种子平均为 {absolute:.4f} 米，差值 {absolute-reference:+.4f} 米。"
        "种子 19 和 73 低于旧基线，种子 42 高于旧基线。继续训练不同种子带来的变动超过平均改善，当前不足以把终点监督列为稳定的精度提升。",
        "",
    ]
    (root / "report.md").write_text("\n".join(body) + "\n")


if __name__ == "__main__":
    render(Path("runs/terminal-v1"))


def render_scaling(root, completed):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    headers = [
        "# 容量对照与训练进度",
        "",
        "数值来自各组实际完成的运行。开发集按场景计分人数分层固定；表内最优值使用开发集选择，正式模型的全验证结果另列在 formal.json。",
        "",
        "|阶段|配置|种子|有效参数|训练场景访问次数|更新|训练秒数|最佳开发集 minFDE (m)|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in completed:
        cfg = run["config"]
        mode = "screen" if cfg["sample_budget"] < cfg["train_scenes"] else "formal"
        name = f"{mode}-{cfg['preset']}-{cfg['variant']}-{cfg['seed']}"
        logs = [json.loads(line) for line in (root / name / "metrics.jsonl").read_text().splitlines()]
        samples = {r["step"]: r["terminal"] * 10 for r in logs if r["event"] == "update"}
        val = {r["step"]: r["minFDE"] for r in logs if r["event"] == "validation"}
        legend = f"{cfg['preset']} {cfg['variant']} ({cfg['seed']})"
        if cfg["seed"] == 19 and mode == "screen":
            axes[0].plot(list(samples), list(samples.values()), lw=1, alpha=0.8, label=legend)
            axes[1].scatter(run["seconds"] / 60, val[max(val)], label=legend)
        headers.append(
            f"|{mode}|{cfg['preset']} {cfg['variant']}|{cfg['seed']}|{run['params']:,}|{run['seen']:,}|{run['steps']:,}|{run['seconds']:.1f}|{run['best_dev_minFDE']:.4f}|"
        )
    axes[0].set(title="Seed 19 screening", xlabel="Optimizer update", ylabel="Batch terminal error (m)")
    axes[1].set(
        title="Accuracy and measured training cost",
        xlabel="Training minutes",
        ylabel="Development joint minFDE@6 (m)",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    from experiment import atomic

    atomic(root / "accuracy-cost.png", lambda f: fig.savefig(f, format="png", dpi=160))
    plt.close(fig)
    headers += ["", "![容量对照和训练曲线](accuracy-cost.png)"]
    atomic(root / "report.md", lambda f: f.write("\n".join(headers) + "\n"), "w")
