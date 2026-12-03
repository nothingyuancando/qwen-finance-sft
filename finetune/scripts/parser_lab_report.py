"""Export actual completed-run diagnostics to CSV, optionally render scientific curves."""

import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--plot", action="store_true", help="Requires matplotlib; never fabricates missing curves"
    )
    a = p.parse_args()
    summaries, curves, identities = [], [], set()
    for directory in a.runs:
        summary = json.loads((directory / "summary.json").read_text())
        if summary["status"] != "complete":
            raise ValueError(f"Incomplete experiment: {directory}")
        record = {
            "run": str(directory),
            "wall_seconds": summary.get(
                "wall_seconds", summary.get("wall_seconds_including_validation")
            ),
            "mlx_peak_memory_bytes": summary["mlx_peak_memory_bytes"],
        }
        if (directory / "protocol.json").exists():
            protocol = json.loads((directory / "protocol.json").read_text())
            keys = [
                "model",
                "initial_adapter_sha256",
                "data_sha256",
                "seed",
                "group_size",
                "prompts_per_batch",
                "max_seq_length",
                "max_new_tokens",
                "temperature",
                "beta",
                "policy_epochs",
                "batches",
                "max_sampled_tokens",
                "budget_mode",
                "max_attempts",
            ]
            identities.add(tuple(str(protocol[k]) for k in keys))
            record.update(
                algorithm=protocol["variant"],
                actual_updates=summary["updates"],
                sampled_groups=summary["attempted_groups"],
                sampled_tokens=summary["sampled_tokens"],
                mixed_group_fraction=summary["mixed_group_fraction"],
                zero_reward_variance_fraction=summary["zero_reward_variance_fraction"],
            )
            curves.append(
                (
                    directory.name,
                    json.loads((directory / "metrics.json").read_text()),
                    json.loads((directory / "sampling.json").read_text()),
                )
            )
        else:
            record.update(algorithm="sft", actual_updates=summary["optimizer_updates"])
        summaries.append(record)
    if len(identities) > 1:
        raise ValueError(
            "Compare algorithms sharing model, initial SFT, data, seed, generation and budget; report other sweeps separately"
        )
    a.output.mkdir(parents=True, exist_ok=False)
    columns = sorted(set().union(*(r.keys() for r in summaries)))
    with (a.output / "training.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summaries)
    (a.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    if a.plot:
        if not curves:
            raise ValueError(
                "No completed RL curves supplied; SFT summaries were exported as CSV only"
            )
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for name, metrics, samples in curves:
            valid = [m for m in metrics if "entropy" in m]
            axes[0, 0].plot([m["batch"] for m in valid], [m["entropy"] for m in valid], label=name)
            epochs = [e for m in metrics for e in m["epochs"]]
            axes[0, 1].plot(range(len(epochs)), [e["kl"] for e in epochs], label=name)
            axes[1, 0].plot(
                range(1, len(samples) + 1),
                [
                    sum(s["reward_std"] < 1e-8 for s in samples[:i]) / i
                    for i in range(1, len(samples) + 1)
                ],
                label=name,
            )
            axes[1, 1].plot(
                range(len(samples)),
                [sum(s["lengths"]) / len(s["lengths"]) for s in samples],
                label=name,
            )
        for ax, title, x, y in [
            (axes[0, 0], "Policy entropy", "Batch", "nats / generated token"),
            (axes[0, 1], "Reference KL", "Policy epoch", "sampled k3 / token"),
            (axes[1, 0], "Cumulative zero-variance groups", "Sampled groups", "fraction"),
            (axes[1, 1], "Trajectory lengths", "Sampled group", "generated tokens"),
        ]:
            ax.set(title=title, xlabel=x, ylabel=y)
            ax.grid(alpha=0.25)
            if curves:
                ax.legend(fontsize=7)
        fig.savefig(a.output / "diagnostics.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
