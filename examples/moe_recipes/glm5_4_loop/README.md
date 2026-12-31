# GLM-5.4 two-pass text training on GB300

This benchmark uses the GLM-5.2 training stack with a 26-block prelude, two visits to a shared 28-block core and a 24-block coda. Each visit has its own biased residual gate with an unscaled RMS normalization. The second pass reads the first pass's sparse selections and latent keys and adds a 128-token causal window to the same softmax. Seven TV drafts reuse one physical MTP block.

These are throughput experiments with synthetic packed documents and randomly initialized weights. They use a trained MXFP8 indexer, forced expert balancing, LayerWise Muon, and FP32 accumulation and reduction of weight gradients. The results do not establish convergence or reference-model accuracy.

## Choose a recipe

Run commands from the repository root. A dry run needs Python and PyYAML only.

```bash
R=examples/moe_recipes/glm5_4_loop/release
python3 "$R/run.py" pp4 128k epco --layout margin --profile --dry-run --rank 128
```

| Schedule and arguments to run.py | GBS | Dense GTP | Valid tokens per document | Local rows |
|---|---:|---:|---:|---:|
| `pp4 4k mok --layout balance` | 2,048 | 1 | 3,969 | 4,096 |
| `pp1 4k mok` | 2,048 | 8 | 3,969 | 4,096 |
| `pp4 128k epco --layout margin` | 64 | 1 | 126,977 | 4,096 |
| `pp1 128k epco` | 64 | 8 | 126,977 | 4,096 |
| `pp4 1m epco --gtp 8 --live 21 --selective --kv-prefetch` | 8 | 8 | 1,015,809 | 16,384 |
| `pp1 1m epco --r2-live 17` | 8 | 32 | 1,015,809 | 16,384 |

All six use 256 ranks, TP1, EP64, expert GTP1 and MBS1. The dynamic CP scheduler assigns 1, 32 or 64 ranks per document at 4K, 128K or 1M. This is distinct from the size of the pool passed to the launcher. Each rank owns one shard of a packed THD input with dummy tail padding.

PP1 uses visit-ordered weight gathers and early TV backward. Ring PP4 maps four logical visits to three physical chunks per stage, splits drafts 5+2 and overlaps point-to-point communication with retained sends. The two shorter lengths use selective recomputation with no whole-block checkpointing. At 1M the two schedules retain 17 and 21 of 106 trunk visits respectively. The other visits replay whole blocks. Retained blocks offload MoE activations and prefetch latent KV for backward. `--r2-live 16` is a lower-memory PP1 variant. PP1 at 1M runs eagerly. The other five recipes use full-iteration CUDA graphs.

## Runtime and placement

Use Linux aarch64 on GB300 with the [GLM-5.2 dependencies](../glm5_2/README.md), including MoK, Emerging Optimizers, DeepSelect and DeepGEMM. The reference environment uses Python 3.12, PyTorch 2.12.0a0 (NV 26.04), CUDA 13.2, cuDNN 9.21, cuDNN frontend 1.35.1, CUTLASS DSL 4.9.0 and NCCL 2.32.3. Build [Transformer Engine](https://github.com/NVIDIA/TransformerEngine/tree/d86ae3f0eb59ec22bd104b9d46bc18e50448d4e5) with its pinned [NCCL EP](https://github.com/NVIDIA/nccl-extensions/tree/0bf23f10afa5c9ea7e39172aca38a571a8d2624f) submodule, `NVTE_FRAMEWORK=pytorch`, `NVTE_WITH_NCCL_EP=1`, `NVTE_WITH_CUTEDSL=1` and `NVTE_CUDA_ARCHS=100`. Set `NCCL_EP_HOME` to the extension build. Check the runtime NCCL library matches the build. Build the dataset helpers with `make -C megatron/core/datasets`. The repository does not supply the binary dependencies.

Allocate 64 nodes with four GPUs each. Place every consecutive group of 16 nodes in a single NVLink domain. Set `NODE_RANK` on each host and share the same rendezvous address, port, unique run ID and writable output root across all nodes of one run. Install W&B and Nsight Systems. Run the following once per node, substituting one command from the table and setting the environment variables in the launcher.

```bash
set -eu
R=examples/moe_recipes/glm5_4_loop/release
export WANDB_MODE=offline
export GLM_RUN_DIR="${OUTPUT_ROOT:?}/${RUN_ID:?}"
mkdir -p "$GLM_RUN_DIR"
torchrun --nnodes=64 --nproc-per-node=4 --node-rank="${NODE_RANK:?}" \
  --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:?}" \
  "$R/run.py" pp4 128k epco --layout margin --profile \
  --wandb-entity "${WANDB_ENTITY:?}" --wandb-project "${WANDB_PROJECT:?}" \
  --wandb-exp-name "$RUN_ID" >"$GLM_RUN_DIR/node-$NODE_RANK.log" 2>&1
```

Use a fresh run ID for each invocation. Sync the one completed offline journal from an authenticated host with `wandb sync "$GLM_RUN_DIR"/wandb/wandb/offline-run-*`. Check that loss, gradient norm and step times are present. Use `WANDB_MODE=online` for direct logging on connected workers.

## Measure

The 32 training updates include warmup and graph capture. The benchmark uses every update from 13 through 32, including garbage collection. With `--profile` the workers run a separate update 33 and save reports under `$GLM_RUN_DIR/nsys`. Default PP4 sampling covers ranks 0, 64, 128 and 192. PP1 samples two ranks at 4K and four ranks at the longer lengths.

```bash
cat "$GLM_RUN_DIR"/node-*.log >"$GLM_RUN_DIR/training.log"
python3 "$R/summarize.py" 128k "$GLM_RUN_DIR/training.log"
```

The median is the median of 20 per-update useful rates. The pooled rate divides total useful work by total elapsed time. Both count forward and backward on valid tokens, including repeated visits and the trained indexer. Padding, checkpoint replay and the profiling update are excluded. The standalone summary uses the fixed document distributions above.
