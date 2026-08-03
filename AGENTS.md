# AGENTS.md

Research repo: extract graphs (adjacency matrices) from trained PyTorch MLPs, then analyze them as networks. No tests, no CI, no linter, no formatter — "verification" means running the scripts successfully. Python 3.13 venv at `.venv/`.

## Pipeline

1. **Train**: `python mlp/train.py` → writes a timestamped folder like `Dataset-UCI-<ds>__Sparsity-<NN>%__Pruning-<Name>__<ts>/` under `-M` dir (default `./model_checkpoints`) containing `model_epoch_N.pth`, `best_model.pth`, `model.json`.
2. **Extract graph**: `python main.py -F <folder-of-.pth> -D <dataset>` → writes `<model_name>.csv`, `<model_name>_adj_list.json`, `<model_name>.json` (graph stats), `*_degree_distribution.png`, `*_gephi.gexf` next to the checkpoint.
3. **Analyze**: `adj_list_analyzer.py` (graph metrics from `_adj_list.json`), `adj_list_neurons_layers_analyzer.py` (per-layer metrics), `similarity.py` (jaccard/union/deltacon between epoch adj-lists), `analysis_script.py` (plots from similarity results). All use `-P <path to adj_list.json>` or similar flags.

Key CLI facts (train.py): `-D dataset` in `[breast, mnist, dermatology, fmnist]`; `-P pruning_type` in `[before, after, manual, erdos, l1-erdos, fuzzy, none]`; `-S sparsity`; `-E epochs`; `-B batch`; `-F set_fraction` (SET rewiring); `-H history_len` (fuzzy); `--min_active_rate`/`--max_active_rate` (fuzzy activity thresholds, defaults 0.05/0.20); `--w_small_q1`/`--w_small_q2` (fuzzy small-weight quantiles, defaults 0.2/0.6). `manual`/`erdos`/`l1-erdos` rewire weights each epoch via `modify_weights_with_set` (`mlp/pruning_methods.py`); `fuzzy` uses `modify_weights_with_fuzzy` + `ActivityTracker` (`mlp/fuzzy_pruning.py`) — ERK init, removes connections whose weight is small AND source node rarely active (min t-norm), random revival, warm-up of `-H` epochs, shows in output as `FuzzySet`.

Key CLI facts (main.py): `-P <single .pth>` OR `-F <folder>` (loops all `.pth` files); `-D dataset` must match what the checkpoint was trained on (input/output sizes are derived from the dataset, and the model is always built as `Main9000MLP`); `-W 0/1` weighted graph (default 1); `-J -L -C -V` output flags.

## Gotchas

- **`requirements.txt` is a UTF-16 pip freeze**, pinned to `torch 2.2.0+cuda118` (will NOT install on macOS/Apple Silicon — use `pip install torch` CPU build there). It is also missing runtime imports: `yaspin`, `codecarbon`, `ucimlrepo` (and `pyRAPL`, x86-Linux only, needed for energy metrics). The repo `.venv` lacks `yaspin` today — install missing deps before running `main.py`/`train.py`.
- **Data loaders need network**: UCI sets (`breast` id 17, `dermatology` id 33) via `ucimlrepo.fetch_ucirepo`; MNIST/FashionMNIST auto-download to `./Datasets` or the hard-coded HPC path `/data/users/adouzandehzenoozi/Datasets` in `mlp/dataset.py`. Offline runs fail.
- **Checkpoints contain pruning masks**: state dicts saved by `train.py` include `weight_orig`/`weight_mask` (torch prune). Always pass through `pmethods.mlp_mask_remover(state_dict, False)` before `load_state_dict` — `main.py` already does this.
- **`-D` mismatch is a silent-shape failure**: model is reconstructed from the dataset's shape, so a checkpoint trained with dataset X loaded with `-D Y` crashes or loads garbage.
- **HPC leftovers**: `train.py` sets `os.environ["CUDA_VISIBLE_DEVICES"] = "0"` at import; `mlp/inference_runner.sh` hard-codes `/home/amir/projects/ann-to-graph` paths; `dataset.py` has the cluster data path above.
- **Outputs are gitignored**: `*.json`, `*.csv`, `*.pth`, `*.png`, `mlp/models/*`, `mlp/results/*` are all ignored — track experimental results with `git add -f` only if intended.
- **`csv_exporter.py` is stale** — imports a `mnist_mlp` package that no longer exists in the repo. Don't use it as a reference.
- `deprecated_codes/` holds old MNIST/dog_vs_cat experiments — ignore. `mlp/toyC.py` + `mlp/train_mt.py` are untracked experimental variants.
