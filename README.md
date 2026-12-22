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

Export your adapter and review every file in its folder. The upload script sends the entire folder to an existing Hugging Face model repository and may fill in a missing base model name in adapter_config.json. Sign in to Hugging Face and replace both example arguments before running it.

```sh
python publish_to_hf.py --adapter ./adapter --repo your-name/your-model
```

Document your data, scores and limitations. Passing a schema check does not prove a switch will accept the change.

[Walkthrough](https://www.avinashgosavi.com/post/training-a-model-with-tinker/) · [Published adapters](https://huggingface.co/aag1091/netconfig-yang-inkling-2-mini) · Apache 2.0 · Independent personal research.
