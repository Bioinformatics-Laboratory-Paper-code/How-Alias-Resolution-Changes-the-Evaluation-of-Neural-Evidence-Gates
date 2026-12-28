#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Open-weight model configurations used in the evaluation.

Six evaluation configurations cover five public model checkpoints
(Qwen2.5-7B-Instruct is run once in direct answer style and once in
long chain-of-thought style).  Weight files are not redistributed; pass a
local snapshot directory to inference.py with --model-dir.
"""
from copy import deepcopy

MODEL_CONFIGS = {
    "qwen25_7b": {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "style": "direct",
        "batch_size": 24,
        "tau": 0.6,
        "rule_id": 2,
        "max_new_tokens": 384,
        "extraction_max_new_tokens": 160,
    },
    "qwen25_7b_cot": {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "style": "cot",
        "batch_size": 16,
        "tau": 0.5,
        "rule_id": 0,
        "max_new_tokens": 1024,
        "extraction_max_new_tokens": 160,
    },
    "r1_qwen_7b": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "style": "cot",
        "batch_size": 16,
        "tau": 0.3,
        "rule_id": 1,
        "max_new_tokens": 2048,
        "extraction_max_new_tokens": 768,
    },
    "llama31_8b": {
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "style": "cot",
        "batch_size": 16,
        "tau": 0.7,
        "rule_id": 0,
        "max_new_tokens": 1024,
        "extraction_max_new_tokens": 160,
    },
    "r1_llama_8b": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "style": "cot",
        "batch_size": 16,
        "tau": 0.3,
        "rule_id": 2,
        "max_new_tokens": 2048,
        "extraction_max_new_tokens": 768,
    },
    "r1_qwen_14b": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "style": "cot",
        "batch_size": 8,
        "tau": 0.3,
        "rule_id": 0,
        "max_new_tokens": 2048,
        "extraction_max_new_tokens": 768,
    },
}

GENERATION_DEFAULTS = {
    "dtype": "bfloat16",
    "attn_implementation": "sdpa",
    "do_sample": False,
    "padding_side": "left",
}


def get_config(name):
    if name not in MODEL_CONFIGS:
        raise KeyError(f"unknown model configuration: {name}")
    return deepcopy(MODEL_CONFIGS[name])


def list_configs():
    return list(MODEL_CONFIGS)
