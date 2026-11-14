# 01 · Where to get GPUs

## Free tiers (try in this order)

| Source | What you get | Catches |
|---|---|---|
| **Kaggle notebooks** | ~30 GPU h/week on **2× T4** or **1× P100** (16 GB each), plus a weekly **TPU v5e-8** allowance (around 20 h) | TPU sessions are often unavailable at busy times. Sessions time out (~9–12 h). Your current quota is shown in the notebook sidebar. |
| **Google Colab (free)** | 1× T4 (16 GB) | No fixed quota: you can be cut off without warning. Disconnects when idle. |
| **TRC (Google TPU Research Cloud)** | Free Cloud TPU time for approved researchers | You have to apply. Uses JAX / TPU tooling (e.g. Tunix, MaxText), not CUDA. |
| **Modal / Lightning AI / GitHub Student Pack** | Monthly or one-time credits | Terms change often, so check what is on offer right now. |

**Kaggle TPU v5e-8** = 8 TPU v5e chips, 16 GB HBM each, 128 GB total. Recent Gemma hackathons were designed around it (the Tunix hackathon winners trained on a single v5e-8). It needs JAX/Flax tooling; Unsloth and bitsandbytes are CUDA-only.

## Paid: speed per dollar (late-2026 snapshot, prices move daily)

| GPU | VRAM | Vast.ai | RunPod |
|---|---|---|---|
| RTX 4090 | 24 GB | ~$0.15–0.50/h | ~$0.34/h (Community) |
| A100 80GB | 80 GB | ~$0.50–0.80/h | ~$1.19–1.39/h |
| H100 | 80 GB | ~$0.90–2.15/h | ~$2.89/h (Secure) |

- **Vast.ai** is a peer-to-peer marketplace: individual hosts rent out their machines. It is the cheapest option and reliability varies by host.
- **RunPod** is more managed, has ready-made templates (Unsloth, Axolotl, vLLM), and bills per second.
- **Lambda / AWS / GCP / Azure** are real datacenters: more reliable and more expensive on demand.

A fast GPU is cheap *per experiment*: a 10-minute run on a $2/h H100 costs about $0.35.

### Host reliability score (Vast.ai)

Every Vast.ai host has a **reliability score**, roughly the share of time the machine stayed up and reachable. Low-score hosts can disappear mid-run. In the search filters:
- set reliability to **> 0.98**
- prefer hosts marked **verified** or **datacenter** (Secure Cloud)
- check the advertised **internet download speed**, because a slow host spends your paid minutes downloading the model

## Azure credits ($150/month)

1. **Request GPU quota first.** New subscriptions start at 0. Portal → *Quotas* → *Compute* → request vCPUs for `NCADS_H100_v5` (H100), `NCADS_A100_v4` (A100), and the matching **Spot** quota, which is separate.
2. Approximate prices: H100 (`NC40ads_H100_v5`) is about $7/h on demand or $2–3/h Spot. A100 80GB (`NC24ads_A100_v4`) is about $3.7/h on demand or $1–1.5/h Spot. Check the Azure pricing calculator for your region.
3. **Use Spot.** Runs under 15 minutes are rarely evicted, and if one is, you rerun it.
4. **Credit killers:** a VM that is stopped but not *deallocated* still bills compute, and disks bill even while the VM is off. Set auto-shutdown plus a budget alert at $100.
5. If the credits come from a Visual Studio subscription through an employer, check that personal projects are allowed.

## Persistent volume

**Storage that outlives the machine.** A GPU instance's own disk is deleted when you terminate it, so the next session downloads the model and pip packages again, and you pay GPU prices to wait for downloads.

| Platform | What to use |
|---|---|
| RunPod | **Network Volume** (mounted at `/workspace`), reusable across pods |
| Vast.ai | **Volumes**, or *stop* the instance instead of destroying it (storage still bills) |
| Azure | A separate **managed data disk**, or keep the OS disk and deallocate the VM |
| Colab | Mount Google Drive |
| Kaggle | Save outputs (`/kaggle/working`) as a Kaggle Dataset and attach it to the next notebook |

Then point every cache at it:
```bash
export HF_HOME=/workspace/hf-cache       # models + datasets
export PIP_CACHE_DIR=/workspace/pip-cache
```

## Saving checkpoints often

A checkpoint is a snapshot of the adapter weights, optimizer state and step counter. With one, a crash or Spot eviction costs you minutes instead of the whole run.

```python
SFTConfig(
    output_dir="/workspace/runs/exp1",  # on the persistent volume
    save_strategy="steps",
    save_steps=50,                      # every 50 optimizer steps
    save_total_limit=2,                 # keep only the last 2 (they add up fast)
)
trainer.train(resume_from_checkpoint=True)  # picks up the latest checkpoint-*/ folder
```

`train/train_lora_*.py --resume` does this for you. Lab 4 has you kill a run on purpose and resume it.

LoRA checkpoints are small (tens of MB, plus optimizer state), so saving often costs almost nothing.
