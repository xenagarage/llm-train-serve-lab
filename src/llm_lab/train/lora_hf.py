#!/usr/bin/env python3
"""Baseline LoRA fine-tune with plain Transformers + PEFT + TRL.

Run the same flags with train_lora_unsloth.py and compare the RUN REPORTs.

    python train/train_lora_hf.py --data data/subset.jsonl --max-steps 60
    python train/train_lora_hf.py --data data/subset.jsonl --no-packing --max-steps 60   # tip 2 ablation
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from llm_lab.cli import setup_logging
from llm_lab.train.args import build_parser, parse_args
from llm_lab.train.config import build_sft_config, has_checkpoint, pick_precision, run_dir, torch_dtype
from llm_lab.train.data import load_datasets
from llm_lab.train.report import PhaseTimer, report

SCRIPT = "hf"
log = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(build_parser(__doc__), argv)
    setup_logging(args.log_level)

    # Imported here so --help and the tests work on a machine without the GPU stack.
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTTrainer

    precision = pick_precision(args.precision)
    out_dir = run_dir(args, SCRIPT)
    timer = PhaseTimer()
    log.info("precision=%s  run_dir=%s", precision, out_dir)

    with timer.phase("load"):  # includes the download on a fresh machine
        quant = None
        if args.load_in_4bit:
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype(precision),
                bnb_4bit_use_double_quant=True,
            )
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch_dtype(precision),
            quantization_config=quant,
            # Packing works best with flash-attention (examples can't attend to each other).
            # Install flash-attn and switch to "flash_attention_2" on Ampere+ GPUs.
            attn_implementation="sdpa",
            device_map={"": 0} if torch.cuda.is_available() else None,
        )

    with timer.phase("data"):
        train_ds, eval_ds = load_datasets(args.data, args.eval_data)

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha or args.rank,
        lora_dropout=args.dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    cfg = build_sft_config(args, out_dir, precision, grad_ckpt_in_trainer=args.grad_ckpt, has_eval=eval_ds is not None)

    with timer.phase("setup"):  # tokenization + packing happen here
        trainer = SFTTrainer(
            model=model,
            args=cfg,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            peft_config=lora,
        )
        trainer.model.print_trainable_parameters()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with timer.phase("train"):
        trainer.train(resume_from_checkpoint=args.resume and has_checkpoint(out_dir))

    trainer.save_model(str(out_dir / "final"))  # LoRA adapter only (a few MB)
    report(timer, trainer, args, out_dir, SCRIPT, precision)


if __name__ == "__main__":
    main()
