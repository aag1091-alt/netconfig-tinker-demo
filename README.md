# NetConfig Tinker Demo — train and publish a LoRA model with Tinker

[NetConfig research](https://www.avinashgosavi.com/netconfig/) by [Avinash Gosavi](https://www.avinashgosavi.com/about/) ([aag1091](https://huggingface.co/aag1091))

A minimal, copyable version of the workflow from the blog post
[Training a model with Tinker](https://www.avinashgosavi.com/post/training-a-model-with-tinker/):
make checked data → train a LoRA adapter on
[Thinking Machines' Tinker](https://tinker-docs.thinkingmachines.ai/)
→ bench it → publish the adapter on Hugging Face.

This is the *shape* of the real NetConfig pipeline, shrunk to a page.
The full project — a 239,139-record corpus generated from the IOS XE
YANG schema and verified with yangson — lives in
[aag1091-alt/netconfig-slm](https://github.com/aag1091-alt/netconfig-slm),
the published model is
[aag1091/netconfig-yang-inkling-2-mini](https://huggingface.co/aag1091/netconfig-yang-inkling-2-mini),
and the real-world test harness for those checkpoints is
[aag1091-alt/netconfig-demo](https://github.com/aag1091-alt/netconfig-demo).

## What you need

- A Tinker account and API key (`TINKER_API_KEY`)
- Python 3.10+
- No GPU. Tinker's GPUs run the model; your machine runs the loop.

```bash
pip install -r requirements.txt
export TINKER_API_KEY=...   # your key; never commit it
```

## 1. Data

`sample_data.jsonl` shows the format: one chat conversation per line,
loss is computed on assistant messages only. Replace it with your own
prompt → *checked* answer pairs. The checking is the important part —
in NetConfig every label is verified by yangson against the YANG
schema before it is allowed in.

## 2. Train

```bash
python train_tinker.py --data sample_data.jsonl
```

Defaults are the exact NetConfig recipe:

| Setting | Value |
| --- | --- |
| Base model | `thinkingmachines/Inkling-2-Mini:peft:65536:free` (free tier, $0) |
| LoRA rank / alpha | 32 / 32 |
| Batch size | 32 |
| Learning rate | 5.4e-4, linear decay |
| Epochs | 1 |
| Max length | 4096 |

There is **no paid fallback**: if the free model ID is rejected, the
script stops instead of spending money.

## 3. Bench before you publish

Do not skip this. Freeze a test set before your first run, never train
on it, and grade every checkpoint on it mechanically before publishing
anything. In NetConfig, later checkpoints trained on 2× the data did
*not* beat the 105k-record v71 — mixture composition was the lever,
not scale. You only learn that if you bench.

## 4. Publish

Download the finished checkpoint (it exports as a standard PEFT
adapter: `adapter_model.safetensors` + `adapter_config.json`), make
sure `base_model_name_or_path` in `adapter_config.json` names the base
model, then:

```bash
python publish_to_hf.py --adapter ./adapter --repo your-name/your-model
```

Put your scores *and your caveats* on the model card. In NetConfig's
case the big one is: schema-valid is not device-accepted.

## 5. Try a published checkpoint

`sample_model.py` shows how to sample a checkpoint hosted on Tinker —
the same way the netconfig-demo harness tests the published NetConfig
checkpoints without needing 32 GB+ of local RAM for the base model.

## License

Apache 2.0. This is a personal research project — not a product, and
not the author's employer's work.
