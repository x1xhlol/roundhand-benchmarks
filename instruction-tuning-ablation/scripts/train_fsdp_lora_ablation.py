"""Multi-GPU BF16 FSDP LoRA trainer for google/gemma-4-31B (zero 4-bit quantization loss, 4096 context!).

Designed for 4x L40S 48GB (g6e.12xlarge) or 8x A100 80GB (p4de.24xlarge):
  - Loads google/gemma-4-31B in pure bfloat16 (no NF4 quantization noise!).
  - Applies high-rank LoRA (default r=128, alpha=128) to all language_model linear projections.
  - Wraps each transformer decoder layer with FSDP (FULL_SHARD, use_orig_params=True) + activation checkpointing.
  - Uses chunked vocabulary cross-entropy loss so 262k-vocab logits never OOM at max_len=4096.
  - Loss is computed strictly on the human-written [Text] tokens (+ EOS), NEVER on the [Brief].
  - Saves standard PEFT adapter checkpoints compatible with merge_adapter.py and serve_vllm.py.

Usage:
  torchrun --nproc_per_node=4 train_fsdp_lora.py --model google/gemma-4-31B --data sft_v6.jsonl --out adapters/gemma4-v6-sft \
      --rank 128 --lr 8e-5 --max_len 4096 --epochs 1.5 --accum 8
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def setup_dist():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world


def find_decoder_layer_cls(model):
    # Locate the language model decoder layer class (works for Gemma4 multimodal or text-only models)
    for name, mod in model.named_modules():
        if name.endswith("layers.0") and "vision" not in name and "audio" not in name:
            return type(mod)
    raise RuntimeError("Could not locate transformer decoder layer class for FSDP wrapping")


def save_lora_fsdp(fsdp_model, peft_config, tok, out_dir: str, rank: int):
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, cfg):
        full_sd = fsdp_model.state_dict()
    if rank == 0:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        lora_sd = {}
        for k, v in full_sd.items():
            if "lora_A" in k or "lora_B" in k:
                # Strip FSDP wrapper prefixes if any
                clean_k = k.replace("_fsdp_wrapped_module.", "")
                # PEFT save format drops '.default' from adapter name
                clean_k = clean_k.replace(".default.", ".")
                lora_sd[clean_k] = v.to(torch.bfloat16).contiguous()
        save_file(lora_sd, str(out / "adapter_model.safetensors"))
        peft_config.save_pretrained(str(out))
        tok.save_pretrained(str(out))
        print(f"[save] saved {len(lora_sd)} LoRA tensors to {out_dir}", flush=True)
    dist.barrier()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--accum", type=int, default=8, help="micro-batches per optimizer step per rank")
    ap.add_argument("--tok_budget", type=int, default=4096, help="max padded tokens per micro-batch per GPU")
    ap.add_argument("--targets", default=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    ap.add_argument("--init_adapter", default=None)
    ap.add_argument("--min_label", type=int, default=32)
    ap.add_argument("--save_epochs", default="1.0", help="comma-separated fractional epochs to save intermediate checkpoints")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop_after_epoch", type=float, default=0.0, help="exit cleanly right after saving this fractional epoch")
    a = ap.parse_args()

    rank, local_rank, world = setup_dist()
    torch.manual_seed(a.seed + rank)
    random.seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    if rank == 0:
        print(f"[init] world={world} model={a.model} rank={a.rank} lr={a.lr} max_len={a.max_len} epochs={a.epochs}", flush=True)

    # Load model on CPU (rank-staggered or low_cpu_mem_usage) then shard via FSDP
    kw = dict(dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
    try:
        from transformers import AutoModelForImageTextToText
        base = AutoModelForImageTextToText.from_pretrained(a.model, **kw)
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(a.model, **kw)

    base.config.use_cache = False
    if a.init_adapter:
        model = PeftModel.from_pretrained(base, a.init_adapter, is_trainable=True)
        peft_cfg = model.peft_config["default"]
    else:
        peft_cfg = LoraConfig(
            r=a.rank,
            lora_alpha=a.alpha,
            lora_dropout=0.05,
            target_modules=a.targets,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, peft_cfg)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.to(torch.bfloat16)

    if rank == 0:
        model.print_trainable_parameters()

    # Capture hidden states right before lm_head so we can do chunked cross-entropy over 262k vocab!
    # Keep lm_head unsharded on each GPU (~2.8GB on 80GB H100) so chunked CE can call _orig_head after FSDP forward.
    head = model.get_output_embeddings()
    head.to(local_rank)
    _orig_head = head.forward
    _cap: dict[str, torch.Tensor] = {}

    def _capture(x, *args, **kwargs):
        _cap["h"] = x
        return x[..., :1]

    head.forward = _capture
    cfg = model.config
    softcap = getattr(cfg, "final_logit_softcapping", None) or getattr(getattr(cfg, "text_config", None), "final_logit_softcapping", None)
    if rank == 0:
        print(f"[init] final_logit_softcapping={softcap}", flush=True)

    layer_cls = find_decoder_layer_cls(model)
    if rank == 0:
        print(f"[init] FSDP wrap layer class: {layer_cls.__name__}", flush=True)

    wrap_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls})
    mp_policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16)

    fsdp_model = FSDP(
        model,
        auto_wrap_policy=wrap_policy,
        mixed_precision=mp_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        forward_prefetch=True,
        device_id=local_rank,
        use_orig_params=True,
        limit_all_gathers=True,
        sync_module_states=True,
        ignored_modules=[head],
    )

    def _chunk_loss(h, y):
        logits = _orig_head(h).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits, y, reduction="sum")

    def lm_loss(ids, att, lab):
        out = fsdp_model(input_ids=ids, attention_mask=att)
        h = _cap.pop("h")[:, :-1]
        y = lab[:, 1:]
        keep = y != -100
        h, y = h[keep], y[keep]
        dummy = out.logits.float().sum() * 0.0
        if y.numel() == 0:
            return dummy
        total = h.new_zeros((), dtype=torch.float32)
        for i in range(0, h.shape[0], 1024):
            total = total + checkpoint(_chunk_loss, h[i : i + 1024], y[i : i + 1024], use_reentrant=False)
        return total / y.numel() + dummy

    # Tokenize dataset identically across ranks
    rows = [json.loads(l) for l in open(a.data)]
    if a.limit:
        rows = rows[: a.limit]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    examples = []
    truncated = 0
    for r in rows:
        p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        t = tok(r["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(bos) + len(p) + len(t) > a.max_len:
            truncated += 1
        ids = (bos + p + t)[: a.max_len]
        labels = ([-100] * (len(bos) + len(p)) + t)[: a.max_len]
        if sum(x != -100 for x in labels) >= a.min_label:
            examples.append((ids, labels))

    # Build length-bucketed micro-batches (identical across ranks, then shard batches evenly by rank)
    examples.sort(key=lambda e: len(e[0]))
    base_batches = []
    cur = []
    for e in examples:
        if cur and (len(cur) + 1) * len(e[0]) > a.tok_budget:
            base_batches.append(cur)
            cur = []
        cur.append(e)
    if cur:
        base_batches.append(cur)

    # Group consecutive length-sorted micro-batches into world-sized lockstep groups so all 4 GPUs
    # always process matching sequence lengths on every micro-batch (ZERO straggler idle time!)
    n_groups = len(base_batches) // world
    base_groups = [base_batches[g * world : (g + 1) * world] for g in range(n_groups)]

    all_groups = []
    full_ep = int(math.floor(a.epochs))
    frac_ep = a.epochs - full_ep
    rng = random.Random(a.seed)
    for ep in range(full_ep):
        gcopy = list(base_groups)
        rng.shuffle(gcopy)
        all_groups.extend(gcopy)
    if frac_ep > 1e-6:
        gcopy = list(base_groups)
        rng.shuffle(gcopy)
        all_groups.extend(gcopy[: int(round(len(gcopy) * frac_ep))])

    my_batches = [grp[rank] for grp in all_groups]
    total_opt_steps = math.ceil(len(my_batches) / a.accum)

    save_steps = set()
    for s in a.save_epochs.split(","):
        s = s.strip()
        if s:
            ef = float(s)
            if 0 < ef < a.epochs:
                st = max(1, int(round(ef * len(base_groups) / a.accum)))
                save_steps.add((st, s))

    if rank == 0:
        print(
            f"[data] kept={len(examples)}/{len(rows)} truncated={truncated} "
            f"base_mbs={len(base_batches)} my_mbs={len(my_batches)} opt_steps={total_opt_steps} "
            f"eff_batch_tokens≈{world * a.accum * a.tok_budget} save_steps={sorted(save_steps)}",
            flush=True,
        )

    opt = torch.optim.AdamW([p for p in fsdp_model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(10, total_opt_steps // 20), total_opt_steps)

    fsdp_model.train()
    # Probe BOTH max-token batch and longest-sequence batch so any OOM shows in 10s!
    probe_batches = [
        max(base_batches, key=lambda b: len(b) * max(len(e[0]) for e in b)),
        max(base_batches, key=lambda b: max(len(e[0]) for e in b)),
    ]
    for probe_b in probe_batches:
        pL = ((max(len(e[0]) for e in probe_b) + 7) // 8) * 8
        pids = torch.full((len(probe_b), pL), tok.pad_token_id, dtype=torch.long)
        plab = torch.full((len(probe_b), pL), -100, dtype=torch.long)
        patt = torch.zeros((len(probe_b), pL), dtype=torch.long)
        for j, (x, y) in enumerate(probe_b):
            pids[j, : len(x)] = torch.tensor(x, dtype=torch.long)
            plab[j, : len(y)] = torch.tensor(y, dtype=torch.long)
            patt[j, : len(x)] = 1
        lm_loss(pids.cuda(), patt.cuda(), plab.cuda()).backward()
        fsdp_model.zero_grad(set_to_none=True)
        del pids, plab, patt
        torch.cuda.empty_cache()
        if rank == 0:
            print(f"[probe ok] batch=({len(probe_b)}, {pL}) peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)

    t0 = time.time()
    seen = 0
    run_loss = 0.0
    run_cnt = 0
    opt_step = 0

    for i, b in enumerate(my_batches):
        L = max(len(e[0]) for e in b)
        # Pad to multiple of 8 for Tensor Core efficiency
        L = ((L + 7) // 8) * 8
        ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(b), L), -100, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for j, (x, y) in enumerate(b):
            ids[j, : len(x)] = torch.tensor(x, dtype=torch.long)
            lab[j, : len(y)] = torch.tensor(y, dtype=torch.long)
            att[j, : len(x)] = 1

        sync_now = ((i + 1) % a.accum == 0) or (i == len(my_batches) - 1)
        # Never use FSDP1 no_sync() with FULL_SHARD — it keeps unsharded grads/params in VRAM (+40GB)!
        # Over NVLink SXM, per-micro-batch LoRA grad reduce-scatter takes ~2ms and keeps peak VRAM ~38GiB.
        loss = lm_loss(ids.cuda(non_blocking=True), att.cuda(non_blocking=True), lab.cuda(non_blocking=True))
        (loss / a.accum).backward()

        run_loss += loss.item()
        run_cnt += 1
        seen += int(att.sum()) * world

        if sync_now:
            fsdp_model.clip_grad_norm_(1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_step += 1

            if rank == 0 and (opt_step % 10 == 0 or opt_step == total_opt_steps):
                el = time.time() - t0
                eta = el / max(1, opt_step) * (total_opt_steps - opt_step) / 60.0
                lr_cur = sched.get_last_lr()[0]
                mem_gb = torch.cuda.max_memory_allocated() / 2**30
                print(
                    f"step {opt_step:4d}/{total_opt_steps} | loss {run_loss/max(1,run_cnt):.4f} | "
                    f"lr {lr_cur:.2e} | tok/s {seen/el:.0f} | peak {mem_gb:.1f}GiB | eta {eta:.1f}m",
                    flush=True,
                )
                run_loss = 0.0
                run_cnt = 0

            stopped_early = False
            for st, ep_label in list(save_steps):
                if opt_step == st:
                    head.forward = _orig_head
                    save_lora_fsdp(fsdp_model, peft_cfg, tok, f"{a.out}-ep{ep_label}", rank)
                    head.forward = _capture
                    if a.stop_after_epoch > 0 and abs(float(ep_label) - a.stop_after_epoch) < 1e-4:
                        stopped_early = True
            if stopped_early:
                if rank == 0:
                    print(f"STOP_EARLY: saved {a.out}-ep{a.stop_after_epoch} in {(time.time()-t0)/60:.1f}m", flush=True)
                dist.destroy_process_group()
                return

    head.forward = _orig_head
    save_lora_fsdp(fsdp_model, peft_cfg, tok, a.out, rank)
    if rank == 0:
        print(f"DONE: saved {a.out} in {(time.time()-t0)/60:.1f}m", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
