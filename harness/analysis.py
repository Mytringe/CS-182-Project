"""Checkpoint evaluation, seed summaries, and plots for training runs."""

import json
from dataclasses import asdict, fields
from hashlib import sha1
from pathlib import Path

import pandas as pd


REGIME_LABELS = {
    "clean": "Clean",
    "uniform": "Uniform FCM",
    "uniform_mrd": "Uniform FCM + MRD",
    "pos": "POS-weighted FCM",
    "pos_mrd": "POS + decay FCM",
}


def _experiment_label(name, regime, seed):
    """Extract a leading custom label from the standard run name format."""
    name = str(name)
    marker = f"{regime}-data"
    position = name.rfind(marker)
    if position < 0 or not name.endswith(f"-seed{seed}"):
        return name
    return name[:position].rstrip("-")


def discover_run_checkpoints(run_root, model_revision, data_revision):
    """Discover saved runs and merge their checkpoint trajectories across folders.

    The run identity is the saved training configuration, data budget, masking
    regime, and seed. ``train_targets`` is excluded so base and continuation
    folders for the same experiment are treated as one trajectory.
    """
    from training_fcm import TrainConfig

    config_fields = {field.name for field in fields(TrainConfig)}
    families = {}
    for settings_path in Path(run_root).glob("*/settings.json"):
        run_dir = settings_path.parent
        try:
            saved = json.loads(settings_path.read_text())
            if (saved.get("model") != model_revision or
                    saved.get("dataset") != data_revision):
                continue
            cfg = TrainConfig(**{key: saved[key] for key in config_fields if key in saved})
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue

        checkpoints = {}
        for path in run_dir.glob("step-*.pt"):
            try:
                checkpoints[int(path.stem.removeprefix("step-"))] = path
            except ValueError:
                continue
        if not checkpoints:
            continue

        signature = asdict(cfg)
        for key in ("name", "seed", "train_targets"):
            signature.pop(key, None)
        experiment_label = _experiment_label(cfg.name, cfg.regime, cfg.seed)
        if experiment_label:
            signature["experiment_label"] = experiment_label
        setup_id = sha1(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:8]
        comparison_signature = dict(signature)
        comparison_signature.pop("regime", None)
        comparison_id = sha1(json.dumps(comparison_signature, sort_keys=True).encode()).hexdigest()[:8]
        family_key = (setup_id, cfg.regime, cfg.unique_train_tokens, cfg.seed)
        families.setdefault(family_key, []).append({
            "cfg": cfg, "saved": saved, "run_dir": run_dir,
            "checkpoints": checkpoints,
            "source_steps": saved.get("continuation_source_steps"),
            "comparison_id": comparison_id,
            "modified": max(path.stat().st_mtime for path in checkpoints.values()),
        })

    runs = []
    for family_key, records in families.items():
        # Use the longest saved config as the run descriptor and retain every
        # checkpoint from its matching base/continuation folders.
        target = max(records, key=lambda item: (item["cfg"].steps, item["modified"]))
        merged = {}
        for record in records:
            for step, path in record["checkpoints"].items():
                previous = merged.get(step)
                if previous is not None and previous != path:
                    # Identical checkpoints can occur in pre-consolidation
                    # extension folders. Refuse to silently choose if contents differ.
                    import hashlib

                    def digest(file_path):
                        value = hashlib.sha256()
                        with file_path.open("rb") as stream:
                            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                                value.update(chunk)
                        return value.digest()

                    if digest(previous) != digest(path):
                        raise RuntimeError(
                            f"Conflicting step-{step} checkpoints for {family_key}: "
                            f"{previous} and {path}")
                    if path.stat().st_mtime > previous.stat().st_mtime:
                        merged[step] = path
                else:
                    merged[step] = path

        cfg = target["cfg"]
        explicit_sources = [record["source_steps"] for record in records
                            if isinstance(record["source_steps"], int)
                            and record["source_steps"] > 0]
        reference_steps = [record["saved"].get("checkpoint_reference_steps")
                           for record in records
                           if isinstance(record["saved"].get("checkpoint_reference_steps"), int)
                           and record["saved"]["checkpoint_reference_steps"] > 0]
        source_steps = (min(explicit_sources) if explicit_sources else
                        min(reference_steps) if reference_steps else
                        min(record["cfg"].steps for record in records))
        runs.append({**target, "setup_id": family_key[0],
                     "comparison_id": target["comparison_id"], "source_steps": source_steps,
                     "checkpoints": merged, "trajectory_steps": sorted(merged),
                     "folders": sorted({record["run_dir"] for record in records})})
    return sorted(runs, key=lambda run: (run["cfg"].unique_train_tokens or 0,
                                         run["cfg"].regime, run["cfg"].seed,
                                         run["setup_id"]))


def evaluate_run_checkpoints(candidates, train_ids, test_ids,
                             model_config, device,
                             train_eval_blocks=512, test_eval_blocks=512,
                             eval_batch_size=32, progress_path=None):
    """Score every saved checkpoint, showing progress and saving each result."""
    import torch
    import torch.nn.functional as F
    import numpy as np
    from transformers import LlamaForCausalLM
    from tqdm.auto import tqdm

    if device.type != "cuda":
        raise RuntimeError("Select a Colab GPU runtime before evaluating checkpoints")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rows, missing = [], []
    progress_path = Path(progress_path) if progress_path is not None else None
    if progress_path is not None and progress_path.exists():
        rows = pd.read_csv(progress_path).to_dict("records")
    allowed = {}
    for run in candidates:
        cfg = run["cfg"]
        for step in run["trajectory_steps"]:
            checkpoint = run["checkpoints"].get(step)
            if checkpoint is None:
                continue
            stat = checkpoint.stat()
            key = (str(run["setup_id"]), str(cfg.name), int(cfg.seed), int(step),
                   str(checkpoint), int(stat.st_size), int(stat.st_mtime_ns))
            allowed[key] = run
    current_rows = []
    for row in rows:
        key = (str(row.get("setup_id")), str(row.get("name")), int(row.get("seed", -1)),
               int(row.get("step", -1)), str(row.get("checkpoint_path")),
               int(row.get("checkpoint_size", -1)), int(row.get("checkpoint_mtime_ns", -1)))
        run = allowed.get(key)
        if run is not None:
            row["source_steps"] = run["source_steps"]
            row["exposure_pct"] = 100 * int(row["step"]) / run["source_steps"]
            row["comparison_id"] = run["comparison_id"]
            current_rows.append(row)
    rows = current_rows
    completed = {
        (str(row["setup_id"]), str(row["name"]), int(row["seed"]), int(row["step"]),
         str(row["checkpoint_path"]), int(row["checkpoint_size"]), int(row["checkpoint_mtime_ns"]))
        for row in rows if "checkpoint_path" in row
    }

    jobs = []
    for run in sorted(candidates, key=lambda item: (item["cfg"].name, item["cfg"].seed)):
        cfg = run["cfg"]
        for step in run["trajectory_steps"]:
            checkpoint = run["checkpoints"].get(step)
            if checkpoint is None:
                missing.append((cfg.name, run["run_dir"].name, step))
                continue
            stat = checkpoint.stat()
            key = (run["setup_id"], cfg.name, cfg.seed, step, str(checkpoint),
                   stat.st_size, stat.st_mtime_ns)
            if key not in completed:
                jobs.append((run, step, checkpoint, stat, key))

    progress = tqdm(total=len(jobs), desc="Checkpoint evaluations", unit="checkpoint")
    if rows:
        print(f"Resuming evaluation: {len(completed)} checkpoint results already saved; "
              f"{len(jobs)} remain.")

    eval_cache = {}

    def eval_arrays(ids, blocks, length):
        key = (id(ids), blocks, length)
        if key not in eval_cache:
            flat = torch.as_tensor(
                np.asarray(ids[:blocks * length + 1], dtype=np.int64), device=device)
            eval_cache[key] = (flat[:-1].view(blocks, length),
                               flat[1:].view(blocks, length))
        return eval_cache[key]

    @torch.inference_mode()
    def score(model, ids, blocks, cfg, label):
        model.eval()
        x_all, y_all = eval_arrays(ids, blocks, cfg.sequence_length)
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        correct_sum = torch.zeros((), device=device, dtype=torch.long)
        count = blocks * cfg.sequence_length
        batch_size = max(1, int(eval_batch_size))
        starts = range(0, blocks, batch_size)
        for start in tqdm(starts, total=(blocks + batch_size - 1) // batch_size,
                          desc=label, leave=False, position=1, unit="batch"):
            stop = min(start + batch_size, blocks)
            x, y = x_all[start:stop], y_all[start:stop]
            with torch.autocast("cuda", dtype=dtype):
                logits = model(input_ids=x, use_cache=False).logits
            loss_sum += F.cross_entropy(
                logits.float().flatten(0, 1), y.flatten(), reduction="sum")
            correct_sum += (logits.argmax(-1) == y).sum()
            del logits
        return {"loss": (loss_sum / count).item(),
                "accuracy": (correct_sum / count).item()}

    active_run = None
    model = None
    for run, step, checkpoint, stat, key in jobs:
        cfg = run["cfg"]
        run_key = (run["setup_id"], cfg.name, cfg.seed)
        if run_key != active_run:
            if model is not None:
                del model
                torch.cuda.empty_cache()
            model = LlamaForCausalLM(model_config).to(device)
            active_run = run_key
        progress.set_postfix_str(f"{cfg.name} · step {step}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state.get("step") != step or state.get("seed") != cfg.seed or
                state.get("regime") != cfg.regime):
            raise RuntimeError(f"Checkpoint metadata mismatch: {checkpoint}")
        model.load_state_dict(state["model"], strict=True)
        if any(value.is_floating_point() and not torch.isfinite(value).all().item()
               for value in state["model"].values() if torch.is_tensor(value)):
            raise RuntimeError(f"Checkpoint contains non-finite model weights: {checkpoint}")
        del state

        train_blocks = (cfg.unique_train_blocks if train_eval_blocks is None
                        else min(train_eval_blocks, cfg.unique_train_blocks))
        train_blocks = min(train_blocks, max(0, (len(train_ids) - 1) // cfg.sequence_length))
        test_blocks = min(test_eval_blocks,
                          max(0, (len(test_ids) - 1) // cfg.sequence_length))
        if train_blocks < 1 or test_blocks < 1:
            raise ValueError(f"Evaluation sample is too short for {cfg.sequence_length}-token blocks")
        train_score = score(model, train_ids, train_blocks, cfg,
                            f"Train · {cfg.name} · {step}")
        test_score = score(model, test_ids, test_blocks, cfg,
                           f"Test · {cfg.name} · {step}")
        rows.append({
            "name": cfg.name, "seed": cfg.seed, "regime": cfg.regime,
            "unique_train_tokens": cfg.unique_train_tokens,
            "source_steps": run["source_steps"], "step": step,
            "exposure_pct": 100 * step / run["source_steps"],
            "training_targets": step * cfg.batch_size * cfg.sequence_length,
            "train_eval_tokens": train_blocks * cfg.sequence_length,
            "test_eval_tokens": test_blocks * cfg.sequence_length,
            "train_loss": train_score["loss"], "train_accuracy": train_score["accuracy"],
            "test_loss": test_score["loss"], "test_accuracy": test_score["accuracy"],
            "generalization_gap": test_score["loss"] - train_score["loss"],
            "setup_id": run["setup_id"], "comparison_id": run["comparison_id"],
            "folder": str(run["run_dir"]),
            "checkpoint_path": str(checkpoint), "checkpoint_size": stat.st_size,
            "checkpoint_mtime_ns": stat.st_mtime_ns,
        })
        if progress_path is not None:
            progress_rows = pd.DataFrame(rows)
            temporary = progress_path.with_suffix(progress_path.suffix + ".tmp")
            progress_rows.to_csv(temporary, index=False)
            temporary.replace(progress_path)
        progress.update(1)

    if model is not None:
        del model
        torch.cuda.empty_cache()
    progress.close()
    if progress_path is not None:
        progress_rows = pd.DataFrame(rows)
        temporary = progress_path.with_suffix(progress_path.suffix + ".tmp")
        progress_rows.to_csv(temporary, index=False)
        temporary.replace(progress_path)
    return pd.DataFrame(rows), missing


def merge_score_logs(output_path, input_paths):
    """Combine prior score logs once before incremental checkpoint evaluation."""
    output_path = Path(output_path)
    frames = []
    for path in dict.fromkeys(Path(p) for p in input_paths):
        if path.is_file():
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    scores = pd.concat(frames, ignore_index=True)
    identity = ["setup_id", "name", "seed", "step", "checkpoint_path",
                "checkpoint_size", "checkpoint_mtime_ns"]
    if all(column in scores.columns for column in identity):
        scores = scores.drop_duplicates(identity, keep="last")
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    scores.to_csv(temporary, index=False)
    temporary.replace(output_path)
    return scores


def summarize_seed_scores(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate independent seeds with sample SD and two-sided 95% t intervals."""
    t95 = {df: value for df, value in enumerate((
        None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
        2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110,
        2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042), start=0) if value is not None}
    metrics = ["train_loss", "test_loss", "generalization_gap",
               "train_accuracy", "test_accuracy"]
    groups = ["setup_id", "regime", "unique_train_tokens", "step", "exposure_pct"]
    rows = []
    for keys, group in raw.groupby(groups, dropna=False):
        row = dict(zip(groups, keys))
        for metric in metrics:
            values = group[metric].dropna().astype(float)
            n = len(values)
            mean = values.mean()
            sd = values.std(ddof=1) if n > 1 else float("nan")
            critical = t95.get(n - 1, 1.96) if n > 1 else float("nan")
            ci95 = critical * sd / (n ** 0.5) if n > 1 else float("nan")
            row.update({f"{metric}_mean": mean, f"{metric}_sd": sd,
                        f"{metric}_ci95": ci95, f"{metric}_n": n})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_loss_differences(raw: pd.DataFrame,
                            variants=("uniform", "uniform_mrd")) -> pd.DataFrame:
    """Return per-seed variant-minus-clean loss differences at matched checkpoints."""
    pair_keys = ["comparison_id", "seed", "unique_train_tokens", "source_steps", "step"]
    required = set(pair_keys + ["regime", "train_loss", "test_loss"])
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Per-seed scores lack columns required for paired comparison: {missing}")

    clean = raw[raw["regime"] == "clean"][pair_keys + ["train_loss", "test_loss"]]
    if clean.empty:
        raise ValueError("No clean baseline scores are available for paired comparisons")
    rows = []
    t95 = {df: value for df, value in enumerate((
        None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
        2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110,
        2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042), start=0) if value is not None}

    for regime in variants:
        condition = raw[raw["regime"] == regime]
        if condition.empty:
            continue
        condition = condition[pair_keys + ["train_loss", "test_loss"]]
        paired = condition.merge(clean, on=pair_keys, suffixes=("_variant", "_clean"),
                                 validate="one_to_one")
        for metric in ("train_loss", "test_loss"):
            paired[f"{metric}_difference"] = (paired[f"{metric}_variant"] -
                                               paired[f"{metric}_clean"])
        rows.extend(paired.assign(regime=regime).to_dict("records"))
    if not rows:
        raise ValueError("No matched uniform or uniform_mrd scores were found against Clean")

    paired = pd.DataFrame(rows)
    summary_rows = []
    group_keys = ["comparison_id", "regime", "unique_train_tokens", "step", "source_steps"]
    for keys, group in paired.groupby(group_keys, dropna=False):
        comparison_id, regime, budget, step, source_steps = keys
        exposure = 100 * step / source_steps
        row = {"comparison_id": comparison_id, "regime": regime,
               "unique_train_tokens": budget, "step": step,
               "source_steps": source_steps, "exposure_pct": exposure}
        for metric in ("train_loss", "test_loss"):
            values = group[f"{metric}_difference"].dropna().astype(float)
            n = len(values)
            mean = values.mean()
            sd = values.std(ddof=1) if n > 1 else float("nan")
            ci95 = t95.get(n - 1, 1.96) * sd / (n ** 0.5) if n > 1 else float("nan")
            row.update({f"{metric}_difference_mean": mean,
                        f"{metric}_difference_sd": sd,
                        f"{metric}_difference_ci95": ci95,
                        f"{metric}_difference_n": n})
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def plot_paired_loss_differences(raw: pd.DataFrame, output_dir):
    """Plot both masking variants' paired loss differences from Clean with CIs."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    differences = paired_loss_differences(raw)
    budgets = list(differences["unique_train_tokens"].dropna().unique())
    budgets.sort(reverse=True)
    if differences["unique_train_tokens"].isna().any():
        budgets.append(None)
    plots = [
        ("train_loss", "Training-sample loss difference vs Clean (nats/token)",
         "train_loss_difference_vs_clean.png"),
        ("test_loss", "Test loss difference vs Clean (nats/token)",
         "test_loss_difference_vs_clean.png"),
    ]
    for metric, ylabel, filename in plots:
        fig, axes = plt.subplots(1, len(budgets), figsize=(5 * len(budgets), 4),
                                 sharex=False, sharey=True, layout="constrained")
        if len(budgets) == 1:
            axes = [axes]
        for ax, budget in zip(axes, budgets):
            subset = (differences[differences["unique_train_tokens"].isna()] if budget is None
                      else differences[differences["unique_train_tokens"] == budget])
            for (regime, comparison_id), group in subset.groupby(["regime", "comparison_id"]):
                group = group.sort_values("exposure_pct")
                multiple = subset.loc[subset["regime"] == regime, "comparison_id"].nunique() > 1
                label = REGIME_LABELS.get(regime, regime)
                if multiple:
                    label = f"{label} ({comparison_id})"
                ax.errorbar(group["exposure_pct"], group[f"{metric}_difference_mean"],
                            yerr=group[f"{metric}_difference_ci95"], marker="o",
                            capsize=3, label=label)
            ax.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.7,
                       label="Clean baseline")
            ax.set_title("Full-data stream" if budget is None else
                         f"{budget / 2**20:g} Mi unique tokens")
            ax.set_xlabel("Training exposure (% of original target)")
            max_exposure = (max(150, int((subset["exposure_pct"].max() + 24) // 25 * 25))
                            if not subset.empty else 150)
            ax.set_xlim(22, max_exposure + 3)
            ax.set_xticks(range(25, max_exposure + 1, 25))
            ax.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(loc="best", fontsize=8)
        fig.suptitle(f"Paired mean loss difference from Clean ± 95% CI")
        fig.savefig(output_dir / filename, dpi=160)
        plt.show()
    return differences


def plot_seed_score_curves(summary: pd.DataFrame, output_dir):
    """Plot mean curves with 95% seed-level t intervals."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    budgets = list(summary["unique_train_tokens"].dropna().unique())
    budgets.sort(reverse=True)
    if summary["unique_train_tokens"].isna().any():
        budgets.append(None)
    plots = [
        ("train_loss", "Train-sample loss (nats/token)", "train_loss_by_run.png",
         "Training-sample loss across seeds"),
        ("test_loss", "Test loss (nats/token)", "test_loss_by_run.png",
         "Test loss across seeds"),
        ("generalization_gap", "Test loss − train-sample loss",
         "generalization_gap_by_run.png", "Generalization gap across seeds"),
    ]
    for metric, ylabel, filename, title in plots:
        fig, axes = plt.subplots(1, len(budgets), figsize=(5 * len(budgets), 4),
                                 sharey=metric != "generalization_gap",
                                 layout="constrained")
        if len(budgets) == 1:
            axes = [axes]
        for ax, budget in zip(axes, budgets):
            subset = (summary[summary["unique_train_tokens"].isna()] if budget is None
                      else summary[summary["unique_train_tokens"] == budget])
            for (regime, setup_id), group in subset.groupby(["regime", "setup_id"]):
                group = group.sort_values("exposure_pct")
                has_variants = subset.loc[subset["regime"] == regime, "setup_id"].nunique() > 1
                label = REGIME_LABELS.get(regime, regime)
                if has_variants:
                    label = f"{label} ({setup_id})"
                ax.errorbar(group["exposure_pct"], group[f"{metric}_mean"],
                            yerr=group[f"{metric}_ci95"], marker="o", capsize=3,
                            label=label)
            ax.set_title("Full-data stream" if budget is None else
                         f"{budget / 2**20:g} Mi unique tokens")
            ax.set_xlabel("Training exposure (% of original target)")
            max_exposure = int(subset["exposure_pct"].max()) if not subset.empty else 100
            ax.set_xticks(range(25, max_exposure + 1, 25))
            if metric == "generalization_gap" and not subset.empty:
                means = subset[f"{metric}_mean"].astype(float)
                intervals = subset[f"{metric}_ci95"].fillna(0).astype(float)
                bounds = pd.concat([means - intervals, means + intervals]).dropna()
                if not bounds.empty:
                    span = bounds.max() - bounds.min()
                    padding = max(span * 0.08, 0.005)
                    ax.set_ylim(bounds.min() - padding, bounds.max() + padding)
            ax.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(loc="best", fontsize=8)
        fig.suptitle(title + " (mean ± 95% t interval across seeds)")
        fig.savefig(output_dir / filename, dpi=160)
        plt.show()
