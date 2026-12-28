#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Greedy local inference framework for the six model configurations.

Examples:
  # only build prompts and check parsing without loading weights
  python code/inference.py --model-config qwen25_7b --task direct \
      --input samples.jsonl --output-dir out --dry-run

  # real inference from a local snapshot directory
  python code/inference.py --model-config qwen25_7b --task direct \
      --input samples.jsonl --output-dir out --model-dir /path/to/snapshot

The input JSONL schema is intentionally small and visible-only:
  {"sample_id": "...", "patient_profile": "...", "drug": "...",
   "documents": [{"text": "..."}, {"text": "..."}]}
Optional fields used by selectors:
  extraction cache JSONL rows: {"sample_id": "...", "docs": [{"p_bind_ext": 0.9}, ...]}
  alias dictionary TSV: columns variant_id, gene, variant, variant_aliases, hgvs_descriptions
Model weights, restricted clinical text and the alias dictionary are not included.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from extraction import build_extraction_prompt, parse_extraction_fields
from model_configs import GENERATION_DEFAULTS, MODEL_CONFIGS, get_config, list_configs
from prompts import (build_direct_prompt, build_single_document_prompt,
                     build_structured_prompt, parse_rule_id)
from evidence_selectors import (FrozenDictionary, alias_lex_keep, keep_all_keep,
                       lex_strict_keep, neural_keep)
from stage2_decision import parse_final_answer


def load_jsonl(path):
    rows = []
    if not path or not Path(path).exists():
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def messages_digest(messages):
    return sha256_text(json.dumps(messages, ensure_ascii=False, sort_keys=True))


def doc_text(doc):
    return doc["text"] if isinstance(doc, dict) else str(doc)


def select_kept(sample, selector, args, dictionary, extraction_cache):
    documents = [doc_text(d) for d in sample.get("documents", [])]
    if selector == "keep_all":
        return keep_all_keep(documents)
    if selector == "lex_strict":
        return lex_strict_keep(sample["patient_profile"], documents)
    if selector == "alias_lex":
        if dictionary is None:
            raise ValueError("--dictionary is required for selector alias_lex")
        return alias_lex_keep(sample["patient_profile"], documents, dictionary,
                             require_gene_visible=args.require_gene_visible)
    if selector == "neural":
        rec = extraction_cache.get(sample["sample_id"])
        if rec is None:
            raise ValueError(f"missing extraction cache for sample {sample['sample_id']}")
        cfg = get_config(args.model_config)
        scores = [d.get("p_bind_ext") if isinstance(d, dict) else None
                  for d in rec.get("docs", [])]
        kept = neural_keep(scores, cfg["tau"])
        return kept, []
    raise ValueError(f"unknown selector: {selector}")


def build_jobs(samples, args, cfg):
    extraction_cache = {}
    if args.extraction_cache:
        extraction_cache = {r["sample_id"]: r for r in load_jsonl(args.extraction_cache)}
    dictionary = None
    if args.selector == "alias_lex":
        if not args.dictionary:
            raise ValueError("--dictionary is required for selector alias_lex")
        dictionary = FrozenDictionary(args.dictionary)
    rule_id = parse_rule_id(args.rule_id) if args.rule_id is not None else int(cfg["rule_id"])
    jobs = []
    for sample in samples:
        sid = sample["sample_id"]
        if args.task == "extraction":
            for j, doc in enumerate(sample.get("documents", [])):
                messages = build_extraction_prompt(sample["patient_profile"], doc_text(doc),
                                                   reasoning=args.extraction_reasoning)
                jobs.append({"sample_id": sid, "doc_index": j, "kept_indices": [j],
                             "messages": messages, "rule_id": rule_id})
            continue
        kept, gates = select_kept(sample, args.selector, args, dictionary, extraction_cache)
        if args.task == "direct":
            if len(kept) == 2:
                messages = build_direct_prompt(sample, rule_id)
            elif len(kept) == 1:
                messages = build_single_document_prompt(sample, kept[0], rule_id, style="direct")
            else:
                messages = [{"role": "system", "content": ""}, {"role": "user", "content": ""}]
        elif args.task == "structured":
            if len(kept) == 2:
                messages = build_structured_prompt(sample, rule_id)
            elif len(kept) == 1:
                messages = build_single_document_prompt(sample, kept[0], rule_id, style="direct")
            else:
                messages = [{"role": "system", "content": ""}, {"role": "user", "content": ""}]
        else:
            raise ValueError(f"unknown task: {args.task}")
        jobs.append({"sample_id": sid, "kept_indices": kept,
                     "gate_reasons": [g.get("reason") for g in gates] if gates else [],
                     "messages": messages, "rule_id": rule_id})
    return jobs


def render_messages(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return messages[0]["content"] + "\n\n" + messages[-1]["content"] + "\n"


def load_generator(model_path, cfg, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = GENERATION_DEFAULTS["padding_side"]
    dtype = torch.bfloat16 if GENERATION_DEFAULTS["dtype"] == "bfloat16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype,
        attn_implementation=GENERATION_DEFAULTS["attn_implementation"],
        low_cpu_mem_usage=True)
    model.to(device)
    model.eval()
    return tok, model


def generate_batch(tok, model, prompts, max_new_tokens, device):
    import torch
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=False).to(device)
    prompt_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=int(max_new_tokens),
            do_sample=GENERATION_DEFAULTS["do_sample"],
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    gen = out[:, prompt_len:]
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    eos_flags = [bool((g == tok.eos_token_id).any()) for g in gen]
    n_tokens = [int((g != tok.pad_token_id).sum()) for g in gen]
    return texts, n_tokens, eos_flags


def output_record(job, cfg, args, max_new_tokens, raw_text=None, n_tokens=None,
                  ended_eos=None, prompt_sha=None):
    rec = {
        "model_config": args.model_config,
        "repo_id": cfg["repo_id"],
        "task": args.task,
        "selector": args.selector,
        "sample_id": job["sample_id"],
        "kept_indices": job.get("kept_indices", []),
        "rule_id": job.get("rule_id"),
        "max_new_tokens": int(max_new_tokens),
        "prompt_sha256": prompt_sha or messages_digest(job["messages"]),
        "dry_run": bool(args.dry_run),
    }
    if "doc_index" in job:
        rec["doc_index"] = job["doc_index"]
    if args.dry_run:
        rec["messages"] = job["messages"]
        return rec
    rec.update({"raw_text": raw_text, "n_gen_tokens": n_tokens,
                "ended_eos": ended_eos})
    if args.task == "extraction":
        parsed = parse_extraction_fields(raw_text)
        rec.update({"target": parsed["target"], "present": parsed["present"],
                    "polarity": parsed["polarity"], "complete": parsed["complete"]})
    else:
        pred, source = parse_final_answer(raw_text)
        rec.update({"pred": pred, "pred_source": source})
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description="Greedy inference for the published method configurations.")
    ap.add_argument("--model-config", required=True, choices=list_configs())
    ap.add_argument("--task", required=True, choices=["extraction", "direct", "structured"])
    ap.add_argument("--selector", default="keep_all",
                    choices=["keep_all", "lex_strict", "alias_lex", "neural"])
    ap.add_argument("--input", required=True, help="visible sample JSONL (schema in module docstring)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-dir", default=None, help="local model snapshot; defaults to repo_id")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda:0, ...")
    ap.add_argument("--dictionary", default=None, help="frozen variant-synonym TSV for alias_lex")
    ap.add_argument("--require-gene-visible", action="store_true",
                    help="same-gene-visible sensitivity variant of alias_lex")
    ap.add_argument("--extraction-cache", default=None,
                    help="JSONL with extraction docs and p_bind_ext for selector neural")
    ap.add_argument("--extraction-reasoning", default="none",
                    choices=["none", "short", "primed"])
    ap.add_argument("--rule-id", default=None, help="override rule id 0/1/2 (otherwise from config)")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="write prompt records only; no weights loaded")
    args = ap.parse_args(argv)

    cfg = get_config(args.model_config)
    samples = load_jsonl(args.input)
    if args.limit is not None:
        samples = samples[:args.limit]
    jobs = build_jobs(samples, args, cfg)
    out_path = Path(args.output_dir) / f"{args.model_config}.{args.task}.{args.selector}.jsonl"
    if args.dry_run:
        rows = []
        for job in jobs:
            rec = output_record(job, cfg, args, 0)
            rows.append(rec)
        append_jsonl(out_path, rows)
        print(f"dry-run wrote {len(rows)} records to {out_path}")
        return 0

    model_path = args.model_dir or cfg["repo_id"]
    device = args.device
    if device == "auto":
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = load_generator(model_path, cfg, device)
    max_new = args.max_new_tokens if args.max_new_tokens is not None else int(cfg["max_new_tokens"])
    bsz = args.batch_size if args.batch_size is not None else int(cfg["batch_size"])
    rows = []
    t0 = time.time()
    for i in range(0, len(jobs), bsz):
        batch = jobs[i:i + bsz]
        rendered = [render_messages(tok, j["messages"]) for j in batch]
        raw_list, ntok_list, eos_list = generate_batch(tok, model, rendered, max_new, device)
        for j, rendered_text, raw, ntok, eos in zip(batch, rendered, raw_list, ntok_list, eos_list):
            rows.append(output_record(j, cfg, args, max_new, raw, ntok, eos,
                                      sha256_text(rendered_text)))
        print(f"generated {min(i + bsz, len(jobs))}/{len(jobs)} elapsed={time.time() - t0:.1f}s")
    append_jsonl(out_path, rows)
    print(f"wrote {len(rows)} records to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
