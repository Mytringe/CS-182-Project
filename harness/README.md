# SimpleStories Context Masking Experiments

A small Colab harness for training the SimpleStories 5M causal language model with clean causal attention or Forgetful Causal Masking (FCM). Training checkpoints and metrics are written directly to Google Drive.

## Quickstart

1. Open `masking_experiments.ipynb` in Colab and connect to a GPU runtime.
2. Make the `harness` folder available at `/content/harness`; run the setup cells.
3. Add the configurations you want to `RUN_PLAN` for fresh or partial runs. For continuations, leave `RUN_PLAN` empty and fill `EXTENSION_PLAN`. These are explicit run lists; there are no presets.
4. Run the notebook from the top. It prepares or reuses the corpus, profiles GPU memory, and runs the configured jobs.
5. Checkpoints and per-run metrics are saved under `MyDrive/CS182_masking_harness/runs`.
6. After training, open `evaluate_runs.ipynb` to score newly saved checkpoints and update the consolidated CSVs. Use `sample_generation.ipynb` to generate continuations from selected saved runs.

The corpus cache ZIP is saved in Drive after preparation and read directly on later sessions. Existing compatible cache bundles are reused without extraction. The training notebook may tokenize only if no compatible cache is available.

## Experiment setup

- Dataset: [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), with the `train` split used for training and the held-out `test` split used for test evaluation.
- Model: SimpleStories 5M Llama architecture and tokenizer configuration. New runs initialize from the model configuration; no pretrained weights are loaded.
- Objective: causal next-token prediction. FCM hides sampled whole-word input positions as attention keys during training while retaining all next-token targets. Evaluation and generation use ordinary causal attention.
- Available regimes: `clean`, `uniform`, `uniform_mrd`, `pos`, and `pos_mrd`. Training settings such as token budget, target count, seed, batch sizes, learning rate, and weight decay are set in each `RUN_PLAN` entry or `COMMON_TRAINING`.
- Extensions are selected from saved run settings. The extension planner checks that requested runs match existing configurations before training continues.

## Evaluation outputs

`evaluate_runs.ipynb` discovers checkpoints across hash-suffixed folders, scores fixed train and test samples, and writes these files to `CS182_masking_harness/reports/all_run_evaluation/`:

- `per_seed_checkpoint_scores.csv`: one row per run seed and checkpoint. This is also the resumable score log; rerunning evaluation skips checkpoints that have not changed and adds newly saved checkpoints.
- `seed_summary_mean_sd_ci95.csv`: mean, sample SD, and 95% t confidence interval across seeds for each training setup and checkpoint.
- `train_loss_by_run.png`, `test_loss_by_run.png`, and `generalization_gap_by_run.png`.

The summary is recalculated from the accumulated per-seed scores after each evaluation pass. This is inexpensive compared with model scoring.

## Files

| File | Purpose |
| --- | --- |
| `masking_experiments.ipynb` | Training control center: environment setup, explicit run plans, corpus loading, GPU worker selection, fresh training, and continuation. |
| `evaluate_runs.ipynb` | Incremental fixed-sample train/test scoring and seed-level summaries across saved runs. |
| `sample_generation.ipynb` | Prompt-based generation from one seed of MRD runs across available data budgets. |
| `training_fcm.py` | Model initialization, FCM training, test metrics, checkpoints, run discovery, and continuation. |
| `data.py` | SimpleStories loading, tokenization, POS alignment, cache fingerprints, and corpus reads. |
| `masking.py` | Whole-word uniform and POS-weighted mask sampling, including MRD schedules. |
| `analysis.py` | Checkpoint discovery, incremental scoring, seed summaries, and plots. |
| `sample_generations.py` | Loads saved checkpoints and generates comparable continuations from a prompt. |
| `requirements.txt` | Python package versions used by the notebooks. |
| `training.py` | Archived legacy trainer; current runs use `training_fcm.py`. |

## References

- Finke et al., [Parameterized Synthetic Text Generation with SimpleStories](https://arxiv.org/abs/2504.09184), 2025.
- Liu et al., [Towards Better Few-Shot and Finetuning Performance with Forgetful Causal Language Models](https://arxiv.org/abs/2210.13432), 2022.
- Yang, Zhang, and Zhao, [Learning Better Masking for Better Language Model Pre-training](https://aclanthology.org/2023.acl-long.400/), ACL 2023. This harness adapts masking schedules to FCM; it does not reproduce the paper's bidirectional masked-language-model objective.
