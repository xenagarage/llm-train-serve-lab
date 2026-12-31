# Training material

Study notes and lab exercises. The code the labs run lives in the package under `src/` and is started
through the commands shown in each lab. Run every command from the repository root.

| File | What it covers |
|---|---|
| [LABS.md](LABS.md) | Eleven step-by-step labs (0 to 10) with blank result tables to fill in with your own measurements |
| [notes/01-compute-options.md](notes/01-compute-options.md) | Where to get GPUs: free tiers, marketplaces, Azure credits, persistent volumes, checkpoints |
| [notes/02-gpu-memory-math.md](notes/02-gpu-memory-math.md) | What "4B" means, bf16 and fp16 number formats, memory needed for training and serving |
| [notes/03-training-speed.md](notes/03-training-speed.md) | Seven training speed tips and how Unsloth gets its speed |
| [notes/04-serving.md](notes/04-serving.md) | Inference engineering, from a naive server to vLLM |
| [notes/glossary.md](notes/glossary.md) | Short definitions of every term used in the notes |
| [notes/sources.md](notes/sources.md) | Links to pricing pages, documentation and further reading |

Suggested order: read note 01 and 02, do Labs 0 and 1 on a laptop, read note 03, do Labs 2 to 4 on a GPU,
read note 04, then do Labs 5 to 10.
