#!/usr/bin/env python3
"""The same LoRA fine-tune with Unsloth (tip 1). Flags match train_lora_hf.py.

    python train/train_lora_unsloth.py --data data/subset.jsonl --max-steps 60

For multimodal Gemma 3 (4B and up), Unsloth's Gemma 3 notebooks use `FastModel`;
recent Unsloth versions route FastLanguageModel to it automatically.
"""

from __future__ import annotations

from collections.abc import Sequence

# Nothing imported at module level may import torch, transformers or trl: `unsloth` has to
# be imported before them (see main), because Unsloth patches them at import time.
from llm_lab.train.args import build_parser
from llm_lab.train.config import build_sft_config, has_checkpoint, pick_precision, run_dir, torch_dtype
from llm_lab.train.data import load_chat_dataset
from llm_lab.train.report import PhaseTimer, report

SCRIPT = "unsloth"


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser(__doc__).parse_args(argv)

    import unsloth  # noqa: F401, I001  (must be imported before transformers / trl / torch)
    from unsloth import FastLanguageModel

    import torch
    from trl import SFTTrainer

    precision = pick_precision(args.precision)
    out_dir = run_dir(args, SCRIPT)
    timer = PhaseTimer()
    print(f"precision={precision}  run_dir={out_dir}")

    with timer.phase("load"):
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_length,
            dtype=torch_dtype(precision),
            load_in_4bit=args.load_in_4bit,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.rank,
            lora_alpha=args.alpha or args.rank,
            lora_dropout=args.dropout,   # 0 enables Unsloth's fastest path
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            # "unsloth" = async offload of activations to CPU RAM (less memory, little slowdown)
            use_gradient_checkpointing="unsloth" if args.grad_ckpt else False,
            random_state=args.seed,
        )

    with timer.phase("data"):
        train_ds = load_chat_dataset(args.data)
        eval_ds = load_chat_dataset(args.eval_data) if args.eval_data else None

    # Unsloth already set up gradient checkpointing on the model, so the trainer must not do it again.
    cfg = build_sft_config(args, out_dir, precision, grad_ckpt_in_trainer=False,
                           has_eval=eval_ds is not None)

    with timer.phase("setup"):
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds,
                             processing_class=tokenizer)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with timer.phase("train"):
        trainer.train(resume_from_checkpoint=args.resume and has_checkpoint(out_dir))

    model.save_pretrained(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    report(timer, trainer, args, out_dir, SCRIPT, precision)


if __name__ == "__main__":
    main()
