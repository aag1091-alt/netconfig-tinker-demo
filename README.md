# Train a small adapter with Tinker

[NetConfig research](https://www.avinashgosavi.com/netconfig/) by [Avinash Gosavi](https://www.avinashgosavi.com/about/) ([aag1091](https://huggingface.co/aag1091))

This example shows the training workflow behind [NetConfig](https://github.com/aag1091-alt/netconfig-slm). To compare models without training, use the [648-case benchmark](https://github.com/aag1091-alt/netconfig-stateful-bench/blob/main/NETCONFEVAL.md).

## Prepare

Use Python 3.10 or newer and a [Tinker account](https://tinker-docs.thinkingmachines.ai/). Set TINKER_API_KEY in your environment. Never commit a key. The training script requests the free Inkling 2 Mini model and stops if that tier is unavailable.

```sh
python -m pip install -r requirements.txt
```

## Train and check

Read [sample_data.jsonl](sample_data.jsonl) first. Each line is a conversation. The model learns from the assistant answers. Check your examples and keep evaluation cases separate.

```sh
python train_tinker.py --data sample_data.jsonl
```

This starts a hosted training run with one epoch, LoRA rank 32 and batches of 32. Use [sample_model.py](sample_model.py) with your sampler path to try an answer. Test the changes with [the edit demo](https://github.com/aag1091-alt/netconfig-demo) or a matching evaluation set before sharing results.

## Optional publication

Export your adapter and review every file in its folder. The script fills in a missing base model name in adapter_config.json. Outside managed NetConfig releases it uploads the entire folder to an existing Hugging Face model repository. Sign in to Hugging Face and replace both example arguments before running it.

```sh
python publish_to_hf.py --adapter ./adapter --repo your-name/your-model
```

### Automatic NetConfig releases

For a public aag1091/netconfig-* repository, uploading an adapter at the root is a stable release. Use --path-in-repo checkpoints/<name> for experiments. This bypasses release tagging. Existing experimental, retired and prerelease tags block stable publication.

The managed upload publishes adapter_model.safetensors, adapter_config.json, the local README.md if supplied (otherwise the existing card), a version manifest and any generated comparison CSV in one commit. It derives a build label from the adapter and config, preserves the date on retries, and sets the stable, version and release date tags. Use --version v72 only if you want a particular label.

The uploader looks for scores.json in the adapter folder. Use --scores for a saved aggregate file elsewhere. Supply only scores for this evaluation. The supported structure is {"results":{"v72":{"schema":{"correct":2,"total":3}}}}. Identity metadata and raw predictions stay out of the managed upload. Without saved scores, no new comparison is published. The [benchmark workflow](https://github.com/aag1091-alt/netconfig-stateful-bench/actions/workflows/comparisons.yml) imports public release tables every six hours before the [site refresh](https://slm.aag1091.com/).

Document your data, scores and limitations. Passing a schema check does not prove a switch will accept the change.

[Walkthrough](https://www.avinashgosavi.com/post/training-a-model-with-tinker/) · [Published adapters](https://huggingface.co/aag1091/netconfig-yang-inkling-2-mini) · Apache 2.0 · Independent personal research.

## Related results for NetConfig YANG · Inkling 2 Mini

Each NetConfig YANG adapter answered the same 648 public cases in Stateful Bench v0.2.0. Each column shows the percentage of cases passed. **Bold** marks the best score in that column.

| Checkpoint | YANG (300) | Conflicts (148) | Reconciliation (96) | Composition (104) |
|---|---:|---:|---:|---:|
| v71 | **94.3%** | 11.5% | 33.3% | 46.2% |
| v98 | 86.0% | **41.9%** | **53.1%** | 83.7% |
| v143 | 89.3% | 3.4% | 49.0% | **89.4%** |
| v247-control† | 92.7% | 18.9% | 16.7% | 20.2% |
| v247-blend† | 91.0% | 13.5% | 0.0% | 23.1% |
| v270 | 83.3% | 7.4% | 7.3% | 72.1% |
| v371† | 83.7% | 6.8% | 40.6% | 70.2% |

† We matched these three names using Tinker timestamps, training order and upload dates. Their weight hashes were not verified.

v71 led on YANG. v98 led on exact conflict detection and reconciliation. v143 led on composition. All seven missed every one of the 32 reconciliation cases that required edits.

[Results and method](https://github.com/aag1091-alt/netconfig-stateful-bench/blob/main/results/inkling-648/REPORT.md) · [Score table CSV](https://github.com/aag1091-alt/netconfig-stateful-bench/blob/main/results/inkling-648/comparison.csv)
