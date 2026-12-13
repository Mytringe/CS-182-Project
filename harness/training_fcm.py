"""Training and evaluation with Forgetful Causal Masking (FCM).

FCM preserves the causal next-token objective. During training, sampled input
positions are hidden as attention keys/values, so later positions cannot use
them as context. Evaluation uses ordinary, unmasked causal attention.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import uuid
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, LlamaForCausalLM
from tqdm.notebook import tqdm

from data import (DATA_PIPELINE_REV, DATA_REV, MODEL_CONFIG_ID, MODEL_CONFIG_REV,
                  START, fingerprint)
from masking import (
    DEFAULT_BASE_MASK_RATE, DEFAULT_CONTENT_WEIGHT, DEFAULT_OTHER_WEIGHT,
    mask_rate, word_mask,
)


SEED_LOCK = threading.Lock()
MASK_REGIMES = frozenset({"uniform", "uniform_mrd", "pos", "pos_mrd"})
DEFAULT_SEED = 182
DEFAULT_SEQUENCE_LENGTH = 512
DEFAULT_BATCH_SIZE = 128
DEFAULT_TEST_BLOCKS = 512
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_WEIGHT_DECAY = 0.1
DEFAULT_WARMUP_STEPS = 100
DEFAULT_CHECKPOINT_EVERY = 500
CHECKPOINT_FRACTIONS = (0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class TrainConfig:
    name: str
    seed: int
    regime: str
    train_targets: int = 110_000_000
    # Unique token budget. None means use a fresh block for every training example.
    unique_train_tokens: int | None = None
    test_blocks: int = DEFAULT_TEST_BLOCKS
    batch_size: int = DEFAULT_BATCH_SIZE  # paper batch size
    micro_batch_size: int = 64  # gradient accumulation retains effective batch size
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    learning_rate: float = DEFAULT_LEARNING_RATE
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    warmup_steps: int = DEFAULT_WARMUP_STEPS
    base_mask_rate: float = DEFAULT_BASE_MASK_RATE
    attention_dropout: float = 0.0
    content_weight: float = DEFAULT_CONTENT_WEIGHT
    other_weight: float = DEFAULT_OTHER_WEIGHT
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY
    evaluation_interval_steps: int | None = None

    @property
    def steps(self):
        return math.ceil(self.train_targets / (self.batch_size * self.sequence_length))

    @property
    def train_blocks(self):
        return self.steps * self.batch_size

    @property
    def unique_train_blocks(self):
        if self.unique_train_tokens is None:
            return self.train_blocks
        if self.unique_train_tokens % self.sequence_length:
            raise ValueError("unique_train_tokens must be divisible by sequence_length")
        blocks = self.unique_train_tokens // self.sequence_length
        if blocks < self.batch_size or blocks % self.batch_size:
            raise ValueError("unique_train_tokens must contain a whole number of batches")
        return blocks

    @property
    def effective_epochs(self):
        return self.train_blocks / self.unique_train_blocks


def _new_model(config, seed, device):
    # Construct from config, never from a pretrained checkpoint. This gives each
    # run fresh random weights, with the paper's residual-scaled attention outputs.
    with SEED_LOCK:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = LlamaForCausalLM(config)
        expected_std = 0.02
        if not math.isclose(config.initializer_range, expected_std):
            raise ValueError(f"Expected SimpleStories initializer_range={expected_std}")
        output_std = expected_std / math.sqrt(2 * config.num_hidden_layers)
        for layer in model.model.layers:
            torch.nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=output_std)
    return model.to(device)


def _lr(step, cfg):
    warm = max(1, cfg.warmup_steps)
    if step < warm:
        return cfg.learning_rate * (step + 1) / warm
    progress = (step - warm) / max(1, cfg.steps - warm - 1)
    return cfg.learning_rate * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def _continuation_lr(step, start_step, end_step, start_lr, end_lr):
    progress = min(1.0, max(0.0, (step - start_step) / max(1, end_step - start_step - 1)))
    return end_lr + (start_lr - end_lr) * (1 + math.cos(math.pi * progress)) / 2


def _batch(ids, blocks, length, device, codes=None):
    ix = np.asarray(blocks)[:, None] * length + np.arange(length)
    x = torch.as_tensor(ids[ix].astype(np.int64), device=device)
    y = torch.as_tensor(ids[ix + 1].astype(np.int64), device=device)
    pos = None if codes is None else torch.as_tensor(codes[ix], device=device)
    return x, y, pos


def run_spec(cfg: TrainConfig, model_rev: str = MODEL_CONFIG_REV,
             data_rev: str = DATA_REV) -> dict:
    spec = asdict(cfg)
    # Keep identities of pre-dropout runs stable; zero dropout is the historical default.
    if spec["attention_dropout"] == 0.0:
        spec.pop("attention_dropout")
    # Checkpoint cadence affects saved/evaluated milestones, not model training;
    # normalize it so changing the schedule reuses the same run directory.
    spec["evaluation_interval_steps"] = None
    spec["model"] = model_rev
    spec["dataset"] = data_rev
    spec["data_pipeline"] = DATA_PIPELINE_REV
    return spec


def run_directory(cfg: TrainConfig, run_root: str | Path,
                  model_rev: str = MODEL_CONFIG_REV, data_rev: str = DATA_REV) -> Path:
    spec = run_spec(cfg, model_rev, data_rev)
    return Path(run_root) / f"{cfg.name}-{fingerprint(spec)}"


def plan_saved_run_extensions(run_root, *, base_train_targets, current_multiplier,
                             target_multiplier, unique_train_tokens,
                             regimes, seeds, config_match=None):
    """Resolve selected saved runs and preflight their checkpoint families."""
    if not 1 <= current_multiplier < target_multiplier:
        raise ValueError("Require 1 <= current_multiplier < target_multiplier")
    config_fields = {field.name for field in fields(TrainConfig)}
    families = {}
    for folder in Path(run_root).iterdir():
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        saved = _read_json_file(folder / "settings.json")
        if not isinstance(saved, dict):
            continue
        if (saved.get("unique_train_tokens") != unique_train_tokens
                or saved.get("regime") not in regimes
                or saved.get("seed") not in seeds
                or any(saved.get(key) != value for key, value in (config_match or {}).items())
                or saved.get("model") != MODEL_CONFIG_REV
                or saved.get("dataset") != DATA_REV):
            continue
        run_id = saved.get("run_id")
        if not run_id or not folder.name.endswith(run_id):
            continue
        try:
            values = {key: saved[key] for key in config_fields if key in saved}
            values["train_targets"] = base_train_targets
            cfg = TrainConfig(**values)
        except (TypeError, ValueError):
            continue
        signature = json.dumps(run_spec(cfg), sort_keys=True, separators=(",", ":"))
        families.setdefault((cfg.regime, cfg.seed), {}).setdefault(signature, []).append(
            {"cfg": cfg, "dir": folder, "settings": saved})

    plans, errors = [], []
    for regime in regimes:
        for seed in seeds:
            variants = families.get((regime, seed), {})
            if len(variants) != 1:
                errors.append(f"{regime}, seed {seed}: found {len(variants)} matching configs")
                continue
            family = next(iter(variants.values()))
            cfg = family[0]["cfg"]
            base_steps, interval = cfg.steps, cfg.steps // 4
            start_step = round(base_steps * current_multiplier)
            target_step = round(base_steps * target_multiplier)
            if (base_steps % 4 or start_step % interval or target_step % interval
                    or target_step <= start_step):
                errors.append(f"{cfg.name}: targets must align to 25% checkpoint intervals")
                continue

            base_ids = {item["settings"].get("base_run_id") for item in family}
            base_ids.discard(None)
            base_ids.update(item["settings"].get("run_id") for item in family
                            if item["settings"].get("train_targets") == base_train_targets)
            resumed_from = {Path(item["settings"]["resumed_from"]).parent.name
                            for item in family if item["settings"].get("resumed_from")}
            canonical_items = [item for item in family
                               if item["settings"].get("train_targets") == base_train_targets
                               or item["settings"].get("run_id") in base_ids
                               or item["dir"].name in resumed_from]
            if len(canonical_items) != 1:
                errors.append(f"{cfg.name}: cannot uniquely identify the original run folder")
                continue
            canonical_item = canonical_items[0]
            canonical = canonical_item["dir"]
            base_run_id = canonical_item["settings"].get("base_run_id") or canonical_item["settings"].get("run_id")

            checkpoints, metrics, conflicts = {}, {}, []
            for item in family:
                folder = item["dir"]
                for path in folder.glob("step-*.pt"):
                    try:
                        step = int(path.stem.removeprefix("step-"))
                    except ValueError:
                        continue
                    previous = checkpoints.get(step)
                    if previous and _file_sha256(previous) != _file_sha256(path):
                        conflicts.append(f"step {step} checkpoints differ")
                    else:
                        checkpoints.setdefault(step, path)
                for row in _read_metrics_rows(folder / "metrics.json"):
                    previous = metrics.get(row["step"])
                    if previous and _json_row(previous) != _json_row(row):
                        conflicts.append(f"step {row['step']} metrics differ")
                    else:
                        metrics.setdefault(row["step"], row)

            latest_step = max(checkpoints, default=0)
            if start_step not in checkpoints or not start_step <= latest_step <= target_step:
                conflicts.append(f"expected step {start_step} through {target_step}, latest is {latest_step}")
            if conflicts:
                errors.extend(f"{cfg.name}: {message}" for message in sorted(set(conflicts)))
                continue

            checkpoint = checkpoints[latest_step]
            try:
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                valid = (state.get("step") == latest_step and state.get("seed") == cfg.seed
                         and state.get("regime") == cfg.regime)
                for row in state.get("history", []):
                    previous = metrics.get(row.get("step"))
                    if previous and _json_row(previous) != _json_row(row):
                        errors.append(f"{cfg.name}: checkpoint and metrics disagree at step {row.get('step')}")
                    else:
                        metrics[row["step"]] = row
            except Exception as exc:
                errors.append(f"{cfg.name}: cannot load latest checkpoint ({exc})")
                continue
            if not valid:
                errors.append(f"{cfg.name}: latest checkpoint metadata does not match")
                continue
            latest_settings = max(family, key=lambda item: item["settings"].get("train_targets", 0))["settings"]
            plans.append({
                "cfg": cfg,
                "target_cfg": replace(cfg, train_targets=target_step * cfg.batch_size * cfg.sequence_length),
                "current_step": latest_step, "schedule_start_step": start_step,
                "base_steps": base_steps, "interval": interval, "checkpoint": checkpoint,
                "canonical": canonical, "base_run_id": base_run_id, "family": family,
                "checkpoints": checkpoints, "metrics": [metrics[i] for i in sorted(metrics)],
                "settings": latest_settings, "complete": latest_step == target_step,
            })
    if errors:
        raise RuntimeError("Extension preflight failed; no runs were started:\n - " +
                           "\n - ".join(errors))
    return plans

def _file_sha256(path):
    import hashlib
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _read_metrics_rows(path):
    if not Path(path).is_file():
        return []
    try:
        rows = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read saved metrics {path}: {exc}") from exc
    if isinstance(rows, dict):
        rows = rows.get("history", [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) or
                                         not isinstance(row.get("step"), int)
                                         for row in rows):
        raise RuntimeError(f"Unrecognized metrics format: {path}")
    return rows


def _read_json_file(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _json_row(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=True)


def _write_json_with_backup(path, value, backup_root):
    path = Path(path)
    if path.exists():
        backup = backup_root / path.parent.name / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(path, backup)
    temporary = path.with_name(path.name + ".continue-" + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _consolidate_saved_run(source, backup_root):
    canonical = source["canonical"]
    # All collisions were checked during planning; copy without replacing files.
    for step, checkpoint in sorted(source["checkpoints"].items()):
        destination = canonical / checkpoint.name
        if destination.exists():
            if _file_sha256(destination) != _file_sha256(checkpoint):
                raise RuntimeError(f"Checkpoint changed since preflight: {destination}")
            continue
        with checkpoint.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        if _file_sha256(destination) != _file_sha256(checkpoint):
            raise IOError(f"Checkpoint copy verification failed: {destination}")

    target_cfg = source["target_cfg"]
    settings = dict(source["settings"])
    settings.update(run_spec(target_cfg))
    settings["run_id"] = source["base_run_id"]
    settings["base_run_id"] = source["base_run_id"]
    settings["resumed_from"] = str(canonical / source["checkpoint"].name)
    settings["continuation_source_steps"] = source["base_steps"]

    _write_json_with_backup(canonical / "settings.json", settings, backup_root)
    _write_json_with_backup(canonical / "metrics.json", source["metrics"], backup_root)


def extend_saved_runs(sources, train_ids, test_ids, train_pos, run_root,
                      max_workers=1, lr_start_scale=0.01, lr_end_scale=0.001):
    """Consolidate legacy hash folders, then continue each saved run in-place."""
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    if not sources:
        raise ValueError("No saved runs were selected for extension")
    incomplete = [source for source in sources if not source["complete"]]
    backup_root = Path(run_root) / (".extension_backup_" + uuid.uuid4().hex[:12])
    # Discovery checked every checkpoint and metric collision for every run
    # before this first write. Old source directories are retained as a backup.
    for source in sources:
        canonical = source["canonical"]
        existing_settings = _read_json_file(canonical / "settings.json")
        existing_metrics = _read_metrics_rows(canonical / "metrics.json")
        needs_consolidation = (
            not source["complete"]
            or any(item["dir"] != canonical for item in source["family"])
            or not isinstance(existing_settings, dict)
            or existing_settings.get("train_targets") != source["target_cfg"].train_targets
            or [_json_row(row) for row in existing_metrics]
               != [_json_row(row) for row in source["metrics"]]
        )
        if needs_consolidation:
            _consolidate_saved_run(source, backup_root)

    results = {}
    for source in sources:
        if source["complete"]:
            results[source["cfg"].name] = source["metrics"]
    if not incomplete:
        print("All selected runs already meet the requested target; nothing to train.")
        return [results[source["cfg"].name] for source in sources]

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        worker_positions = {}
        position_lock = threading.Lock()

        def continue_one(source):
            cfg = source["cfg"]
            worker_id = threading.get_ident()
            with position_lock:
                position = worker_positions.setdefault(worker_id, len(worker_positions))
            checkpoint = source["canonical"] / source["checkpoint"].name
            return cfg.name, fit(
                source["target_cfg"], train_ids, test_ids, train_pos, run_root,
                progress_position=position, resume_from=checkpoint,
                continuation_start_step=source["current_step"],
                continuation_source_steps=source["base_steps"],
                checkpoint_interval_steps=source["interval"],
                output_dir=source["canonical"],
                continuation_run_id=source["base_run_id"],
                continuation_lr_start=cfg.learning_rate * lr_start_scale,
                continuation_lr_end=cfg.learning_rate * lr_end_scale,
                continuation_lr_schedule_start_step=source["schedule_start_step"])

        futures = [pool.submit(continue_one, source) for source in incomplete]
        completed = tqdm(as_completed(futures), total=len(futures),
                         desc="Extension runs complete", unit="run",
                         position=min(max_workers, len(sources)))
        for future in completed:
            name, rows = future.result()
            results[name] = rows
    return [results[source["cfg"].name] for source in sources]


def sample_fcm_attention_mask(codes, regime, base_rate, step, steps, generator,
                              content_weight=DEFAULT_CONTENT_WEIGHT,
                              other_weight=DEFAULT_OTHER_WEIGHT):
    """Sample old whole-word distributions, then hide selected keys via FCM attention."""
    if regime == "clean":
        return None, 0.0, 0.0
    if regime not in MASK_REGIMES:
        raise ValueError(f"regime must be clean or one of {sorted(MASK_REGIMES)}")
    rate = mask_rate(regime, step, steps, base_rate)
    pos_weights = ({regime: (content_weight, other_weight)}
                   if regime.startswith("pos") else None)
    hidden = word_mask(codes, regime, rate, generator, pos_weights,
                       protect_first=True)
    eligible_count = (codes % START != 0).sum().clamp_min(1)
    realized_rate = (hidden.sum() / eligible_count).item()
    return ~hidden, rate, realized_rate


def _forward(model, x, key_keep_mask=None):
    if key_keep_mask is None:
        return model(input_ids=x, use_cache=False).logits
    # A 2D attention mask marks keys that remain visible. The Llama model
    # combines it with its built-in causal mask; masked positions remain in
    # the sequence and are still prediction targets, but cannot be attended to.
    return model(input_ids=x, attention_mask=key_keep_mask.to(torch.long),
                 use_cache=False).logits


@torch.inference_mode()
def _evaluate(model, ids, blocks, cfg, device, autocast_dtype):
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    for i in range(0, blocks, cfg.micro_batch_size):
        x, y, _ = _batch(ids, np.arange(i, min(i + cfg.micro_batch_size, blocks)),
                         cfg.sequence_length, device)
        with torch.autocast("cuda", dtype=autocast_dtype) if device.type == "cuda" else nullcontext():
            logits = _forward(model, x)
        loss_sum += F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum").item()
        correct += (logits.argmax(-1) == y).sum().item()
        count += y.numel()
    model.train()
    return {"test_loss": loss_sum / count, "test_accuracy": correct / count}


def _runtime(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = AutoConfig.from_pretrained(MODEL_CONFIG_ID, revision=MODEL_CONFIG_REV)
    model_config.use_cache = False
    model_config.attention_dropout = cfg.attention_dropout
    assert cfg.sequence_length <= model_config.max_position_embeddings
    return device, model_config


def profile_peak_memory(cfg: TrainConfig, train_ids, train_pos) -> dict:
    """Measure one paper-sized forward/backward/update on the current GPU."""
    device, model_config = _runtime(cfg)
    if device.type != "cuda":
        raise RuntimeError("GPU profiling requires a Colab GPU runtime")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = _new_model(model_config, cfg.seed, device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.95))
    x, y, codes = _batch(train_ids, np.arange(cfg.micro_batch_size), cfg.sequence_length,
                          device, train_pos)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    keep_mask, _, _ = sample_fcm_attention_mask(
        codes, cfg.regime, cfg.base_mask_rate, 0, cfg.steps, generator,
        cfg.content_weight, cfg.other_weight)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast("cuda", dtype=dtype):
        logits = _forward(model, x, keep_mask)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    del model, opt, x, y, keep_mask, logits, loss
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    return {"peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
            "free_bytes_after_profile": free, "total_bytes": total, "dtype": str(dtype)}


def recommend_workers(profile: dict, reserve_gib: float = 5.0, max_workers: int = 4) -> int:
    """Conservative memory cap: leave reserve for CUDA/runtime and cap at four jobs."""
    budget = profile["free_bytes_after_profile"] - int(reserve_gib * 1024**3)
    one_job = max(profile["peak_reserved_bytes"], profile["peak_allocated_bytes"] * 1.25)
    return max(1, min(max_workers, budget // max(1, one_job)))


def fit(cfg: TrainConfig, train_ids, test_ids, train_pos, run_root: str | Path,
        progress_position: int = 0, resume_from: str | Path | None = None,
        continuation_start_step: int | None = None,
        continuation_source_steps: int | None = None,
        checkpoint_interval_steps: int | None = None,
        output_dir: str | Path | None = None,
        continuation_run_id: str | None = None,
        continuation_lr_start: float | None = None,
        continuation_lr_end: float | None = None,
        continuation_lr_schedule_start_step: int | None = None):
    if cfg.regime != "clean" and cfg.regime not in MASK_REGIMES:
        raise ValueError(f"regime must be clean or one of {sorted(MASK_REGIMES)}")
    if not 0.0 <= cfg.base_mask_rate <= 0.5:
        raise ValueError("base_mask_rate must be in [0, 0.5]")
    if not 0.0 <= cfg.attention_dropout < 1.0:
        raise ValueError("attention_dropout must be in [0, 1)")
    if len(train_pos) != len(train_ids):
        raise ValueError("train_pos must contain one POS code per training token")
    device, model_config = _runtime(cfg)
    length, batch, steps = cfg.sequence_length, cfg.batch_size, cfg.steps
    micro = cfg.micro_batch_size
    if batch < 1 or micro < 1 or cfg.sequence_length < 1:
        raise ValueError("batch size, micro batch size, and sequence length must be positive")
    if batch % micro:
        raise ValueError("batch_size must be divisible by micro_batch_size")
    if cfg.checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if cfg.evaluation_interval_steps is not None and cfg.evaluation_interval_steps < 1:
        raise ValueError("evaluation_interval_steps must be positive")
    if checkpoint_interval_steps is not None and checkpoint_interval_steps < 1:
        raise ValueError("checkpoint_interval_steps must be positive")
    accumulation = batch // micro
    spec = run_spec(cfg)
    run = Path(output_dir) if output_dir is not None else run_directory(cfg, run_root)
    run.mkdir(parents=True, exist_ok=True)
    settings = run / "settings.json"
    final = run / "metrics.json"
    if final.exists() and resume_from is None:
        return json.loads(final.read_text())
    settings_info = {"run_id": fingerprint(spec), **spec}
    if resume_from is not None:
        # Keep the original run identity while recording the longer target and
        # continuation metadata in the same directory as the base checkpoints.
        if settings.is_file():
            try:
                settings_info = json.loads(settings.read_text())
            except (OSError, json.JSONDecodeError):
                raise RuntimeError(f"Cannot safely update run settings: {settings}")
        settings_info.update(spec)
        settings_info["run_id"] = continuation_run_id or settings_info.get("run_id", fingerprint(spec))
        settings_info["base_run_id"] = settings_info["run_id"]
        settings_info["resumed_from"] = str(resume_from)
        settings_info["continuation_source_steps"] = continuation_source_steps
    chosen_interval = checkpoint_interval_steps or cfg.evaluation_interval_steps
    reference_steps = (continuation_source_steps or
                       (chosen_interval * 4 if chosen_interval is not None else None) or
                       settings_info.get("checkpoint_reference_steps"))
    if reference_steps is not None:
        settings_info["checkpoint_reference_steps"] = reference_steps
    # Record the explicit value for experiment reports while retaining legacy run IDs.
    settings_info["attention_dropout"] = cfg.attention_dropout
    settings.write_text(json.dumps(settings_info, indent=2))
    model = _new_model(model_config, cfg.seed, device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.95),
                            weight_decay=cfg.weight_decay)
    use_amp = device.type == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)
    unique_blocks = cfg.unique_train_blocks
    if len(train_ids) < unique_blocks * length + 1:
        raise ValueError("Prepared training corpus is smaller than unique_train_tokens")
    rng = torch.Generator(device=device)
    records, start_step = [], 0
    checkpoints = sorted(run.glob("step-*.pt"))
    local_checkpoint = checkpoints[-1] if checkpoints else None
    external_checkpoint = Path(resume_from) if resume_from is not None else None
    state_path = None
    if (external_checkpoint is not None and
            (local_checkpoint is None or
             int(external_checkpoint.stem.removeprefix("step-")) >
             int(local_checkpoint.stem.removeprefix("step-")))):
        state = torch.load(resume_from, map_location="cpu", weights_only=True)
        expected_resume_step = (continuation_start_step if continuation_start_step is not None
                                else int(external_checkpoint.stem.removeprefix("step-")))
        if state["step"] != expected_resume_step:
            raise ValueError("Resume checkpoint step does not match continuation start step")
        state_path = external_checkpoint
    elif local_checkpoint is not None:
        state = torch.load(local_checkpoint, map_location="cpu", weights_only=True)
        state_path = local_checkpoint
    else:
        state = None
    if state is not None:
        expected_state_step = int(state_path.stem.removeprefix("step-"))
        if (state.get("step") != expected_state_step or state.get("seed") != cfg.seed
                or state.get("regime") != cfg.regime):
            raise RuntimeError("Resume checkpoint metadata does not match this run")
        if any(value.is_floating_point() and not torch.isfinite(value).all().item()
               for value in state["model"].values() if torch.is_tensor(value)):
            raise RuntimeError("Resume checkpoint contains non-finite model weights")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_step = state["step"]
        records = list(state["history"])
    steps_per_epoch = unique_blocks // batch
    epoch = start_step // steps_per_epoch
    order = np.random.default_rng(cfg.seed + epoch).permutation(unique_blocks)
    if checkpoint_interval_steps is None:
        if cfg.evaluation_interval_steps is None:
            milestones = {max(1, round(steps * f)) for f in CHECKPOINT_FRACTIONS}
        else:
            interval = cfg.evaluation_interval_steps
            milestones = set(range(interval, steps + 1, interval))
            milestones.add(steps)
    else:
        milestones = set(range(checkpoint_interval_steps, steps + 1,
                               checkpoint_interval_steps))
    if resume_from is None and start_step:
        saved_steps = {int(path.stem.removeprefix("step-"))
                       for path in run.glob("step-*.pt")}
        missing_prior = sorted(step for step in milestones
                               if step <= start_step and step not in saved_steps)
        if missing_prior:
            raise RuntimeError(
                f"Saved run is missing scheduled checkpoint steps {missing_prior}; "
                "restore the missing milestones before resuming."
            )
    for t in tqdm(range(start_step, steps), initial=start_step, total=steps,
                  desc=cfg.name, position=progress_position, leave=False):
        # Each pass is a deterministic shuffle of the full corpus. Deriving the
        # permutation from its epoch also makes interrupted runs resume correctly.
        if t > start_step and t % steps_per_epoch == 0:
            epoch += 1
            order = np.random.default_rng(cfg.seed + epoch).permutation(unique_blocks)
        batch_in_epoch = t % steps_per_epoch
        lo = batch_in_epoch * batch
        batch_blocks = order[lo:lo + batch]
        x, y, codes = _batch(train_ids, batch_blocks, length, device, train_pos)
        rng.manual_seed(cfg.seed * 1000000007 + t)
        mask_steps = continuation_source_steps or steps
        mask_step = min(t, mask_steps - 1)
        keep_mask, scheduled_rate, realized_rate = sample_fcm_attention_mask(
            codes, cfg.regime, cfg.base_mask_rate, mask_step, mask_steps, rng,
            cfg.content_weight, cfg.other_weight)
        if continuation_start_step is None:
            current_lr = _lr(t, cfg)
        else:
            current_lr = _continuation_lr(
                t, (continuation_lr_schedule_start_step or continuation_start_step), steps,
                continuation_lr_start if continuation_lr_start is not None else cfg.learning_rate * 0.1,
                continuation_lr_end if continuation_lr_end is not None else cfg.learning_rate * 0.01)
        opt.param_groups[0]["lr"] = current_lr
        opt.zero_grad(set_to_none=True)
        for lo in range(0, batch, micro):
            hi = lo + micro
            with torch.autocast("cuda", dtype=dtype) if use_amp else nullcontext():
                logits = _forward(model, x[lo:hi], keep_mask[lo:hi] if keep_mask is not None else None)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y[lo:hi].flatten())
                loss = loss / accumulation
            scaler.scale(loss).backward()
            del logits, loss
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step = t + 1
        if step in milestones:
            row = {"name": cfg.name, "seed": cfg.seed, "regime": cfg.regime,
                   "step": step, "targets": step * batch * length,
                   "unique_train_tokens": unique_blocks * length,
                   "effective_epochs": step * batch / unique_blocks,
                   "scheduled_rate": scheduled_rate,
                   "realized_rate": realized_rate,
                   **_evaluate(model, test_ids, cfg.test_blocks, cfg, device, dtype)}
            records.append(row)
        if step in milestones or step % cfg.checkpoint_every == 0:
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scaler": scaler.state_dict(), "step": step, "seed": cfg.seed,
                     "regime": cfg.regime, "history": records}
            tmp = run / f"step-{step:08d}.pt.tmp"
            torch.save(state, tmp)
            current = run / f"step-{step:08d}.pt"
            tmp.replace(current)
            for old in run.glob("step-*.pt"):
                if old != current and int(old.stem.split("-")[1]) not in milestones:
                    old.unlink(missing_ok=True)
    tmp = final.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, indent=2))
    tmp.replace(final)
    return records


def run_many(configs, train_ids, test_ids, train_pos, run_root, max_workers=1):
    """Run listed experiments concurrently on one GPU, bounded by the profile recommendation."""
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        worker_positions = {}
        position_lock = threading.Lock()

        def run_config(cfg):
            worker_id = threading.get_ident()
            with position_lock:
                position = worker_positions.setdefault(worker_id, len(worker_positions))
            return fit(cfg, train_ids, test_ids, train_pos, run_root, position)

        futures = [pool.submit(run_config, cfg) for cfg in configs]
        completed = tqdm(as_completed(futures), total=len(futures),
                         desc="Runs complete", unit="run",
                         position=min(max_workers, len(configs)))
        for future in completed:
            results.append(future.result())
    return results
