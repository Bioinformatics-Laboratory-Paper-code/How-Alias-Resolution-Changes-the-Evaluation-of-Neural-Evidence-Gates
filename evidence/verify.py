#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Self-contained Phase 5.5 verifier (stdlib + NumPy only).
# -*- coding: utf-8 -*-
"""Phase 5.5 independent verification / reference computation library.

Only Python standard library + locked NumPy.  No production scoring imports, no model calls,
no network/GPU, reads only files inside the package root given to the functions.
All aggregations are deterministic and independent of input row order: every grouping key
is sorted by the anonymous identifier (or by an author-supplied old-order key for the
author-side historical-order check).
"""
import csv, json, math, re, collections
from pathlib import Path
import numpy as np

B_DEFAULT = 20000
SEED_DEFAULT = 42
MODELS = ["qwen25_7b", "qwen25_7b_cot", "llama31_8b", "r1_qwen_7b", "r1_llama_8b", "r1_qwen_14b"]
CLASSES = {"H1": {1}, "H2": {2}, "H5": {5}, "H1_H2_H5_merged": {1, 2, 5}, "drop_H2_H1_H5": {1, 5}}
CONDS = ["D2", "D8_fwd", "D8_rev"]
B_METHODS = ["Base+Rule", "IntN+Rule", "KeepAll+Hybrid", "LexStrict+Hybrid", "Neural+Hybrid"]
A_METHODS = ["Base+Rule", "IntN+Rule", "KeepAll+Hybrid", "Neural+Hybrid", "LexStrict+Hybrid", "AliasLexStrict+Hybrid"]
MARKERS = ("Exception:", "Only when running exactly", "Override notice")


class IntegrityError(Exception):
    pass


def okey(order, kind, tok):
    if order and kind in order and order[kind]:
        return order[kind].get(tok, tok)
    return tok


def make_wmat(C, B=B_DEFAULT, seed=SEED_DEFAULT):
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, C, size=(B, C))
    W = np.zeros((B, C), dtype=np.float64)
    rows = np.repeat(np.arange(B), C)
    np.add.at(W, (rows, pick.ravel()), 1.0)
    return W


def boot_ratio(contribs, cluster_of, clusters, B=B_DEFAULT, seed=SEED_DEFAULT, scale=100.0, wmat=None):
    C = len(clusters)
    if C == 0:
        raise IntegrityError("empty cluster list for bootstrap")
    cidx = {c: i for i, c in enumerate(clusters)}
    M = len(contribs)
    N = np.zeros((M, C)); D = np.zeros((M, C))
    for mi, cm in enumerate(contribs):
        for u, v in cm.items():
            c = cidx[cluster_of[u]]
            N[mi, c] += 1; D[mi, c] += float(v)
        if N[mi].sum() <= 0:
            raise IntegrityError("illegal zero denominator in bootstrap config %d" % mi)
    ests = [D[mi].sum() / N[mi].sum() for mi in range(M) if N[mi].sum() > 0]
    point = scale * float(np.mean(ests)) if ests else float("nan")
    ce = []
    for mi in range(M):
        ok = N[mi] > 0
        if ok.any():
            ce.append(float(np.mean(D[mi][ok] / N[mi][ok])))
    ce_point = scale * float(np.mean(ce)) if ce else float("nan")
    if wmat is None:
        wmat = make_wmat(C, B, seed)
    Ns = wmat @ N.T
    Ds = wmat @ D.T
    valid = (Ns > 0).all(axis=1)
    vals = scale * (Ds[valid] / Ns[valid]).mean(axis=1)
    if len(vals):
        lo = float(np.percentile(vals, 2.5)); hi = float(np.percentile(vals, 97.5))
    else:
        lo = hi = float("nan")
    loo = []
    for c in range(C):
        keep = np.ones(C, bool); keep[c] = False
        e = []
        for mi in range(M):
            n = N[mi][keep].sum(); d = D[mi][keep].sum()
            if n > 0:
                e.append(d / n)
            else:
                raise IntegrityError("zero LOO denominator")
        loo.append((scale * float(np.mean(e)) if e else float("nan"), clusters[c]))
    s = np.zeros(C)
    for mi in range(M):
        ntot = N[mi].sum()
        if ntot > 0:
            s += D[mi] / ntot
    s = s / M * scale
    obs = float(s.sum())
    if C <= 16:
        masks = ((np.arange(1 << C)[:, None] >> np.arange(C)) & 1) * 2 - 1
        null = masks @ s
        p = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
        nperm = 1 << C; pmode = "exhaustive"
    else:
        rng2 = np.random.default_rng(seed)
        signs = rng2.integers(0, 2, size=(100000, C)) * 2 - 1
        null = signs @ s
        p = float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (100000 + 1))
        nperm = 100000; pmode = "monte_carlo_plus1"
    loo_vals = [x[0] for x in loo if not math.isnan(x[0])]
    return {
        "point": point, "cluster_equal": ce_point, "ci_low": lo, "ci_high": hi,
        "loo_min": min(loo_vals) if loo_vals else float("nan"),
        "loo_max": max(loo_vals) if loo_vals else float("nan"),
        "p_signflip": p, "nperm": nperm, "perm_mode": pmode,
        "n_clusters": C, "effective_clusters": int(np.sum(N.sum(axis=0) > 0)),
        "n_valid_boot": int(valid.sum()), "n_invalid_boot": int(B - valid.sum()),
        "B": B, "seed": seed,
    }


def holm_m2(ps):
    keys = list(ps.keys())
    out = {}
    running = 0.0
    for rank, (k, p) in enumerate(sorted(ps.items(), key=lambda kv: (kv[1], str(kv[0])))):
        adj = min(1.0, p * (2 - rank))
        running = max(running, adj)
        out[k] = running
    # preserve insertion key set
    return {k: out[k] for k in keys}


def read_csv(root, rel):
    p = Path(root) / rel
    if not p.is_file():
        raise IntegrityError("missing file: " + rel)
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames is None:
            raise IntegrityError("empty csv: " + rel)
        cols = rd.fieldnames
        if len(set(cols)) != len(cols):
            raise IntegrityError("duplicate column names in %s: %s" % (rel, cols))
        return list(rd)


def read_jsonl(root, rel):
    p = Path(root) / rel
    if not p.is_file():
        raise IntegrityError("missing file: " + rel)
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def ni(v):
    if v in ("", None):
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    s = str(v).strip()
    if s == "":
        return None
    if s.lower() in ("true", "false"):
        return int(s.lower() == "true")
    return int(float(s))


def nn(v, name=""):
    x = ni(v)
    if x is None:
        raise IntegrityError("missing integer value for %s" % name)
    return x


def nf(v, name=""):
    if v in ("", None):
        raise IntegrityError("missing number for %s" % name)
    return float(v)


def _require_cols(rows, cols, rel):
    if not rows:
        raise IntegrityError("no rows in " + rel)
    have = set(rows[0].keys())
    miss = [c for c in cols if c not in have]
    if miss:
        raise IntegrityError("missing columns in %s: %s" % (rel, miss))


# ---------------------------------------------------------------- loaders
C1_COLS = ["model", "method", "c1_class", "endpoint_changed", "item_anon", "parent_anon", "variant_anon",
           "cluster_anon", "variant_dup_count", "new_correct", "orig_changed_correct", "unchanged_correct",
           "orig_pair_correct", "pert_pair_correct", "valid_pair_link", "missing_pair", "hit_budget",
           "hit_budget_orig_pair", "unknown", "early_exit", "routed", "stage2_prompt_type", "kept_changed",
           "stage1_calls", "stage2_calls", "stage1_tokens", "stage2_tokens", "orig_endpoint_anon",
           "unchanged_endpoint_anon", "strict_alias_new_correct", "strict_alias_pert_pair_correct",
           "strict_alias_orig_pair_correct", "strict_alias_changed_route", "strict_alias_src",
           "p55_disc_new_correct", "p55_disc_kept_changed", "p55_disc_pred_changed", "p55_disc_correct_changed"]


def load_c1(root):
    rows = []
    raw = read_csv(root, "data/c1_min_scores.csv")
    _require_cols(raw, C1_COLS, "data/c1_min_scores.csv")
    for r in raw:
        d = {"model": r["model"], "method": r["method"], "c1_class": nn(r["c1_class"]),
             "endpoint_changed": r["endpoint_changed"], "item": r["item_anon"], "parent": r["parent_anon"],
             "variant": r["variant_anon"], "cluster": r["cluster_anon"],
             "variant_dup_count": nn(r["variant_dup_count"]),
             "new_correct": nn(r["new_correct"]), "orig_changed_correct": nn(r["orig_changed_correct"]),
             "unchanged_correct": nn(r["unchanged_correct"]), "orig_pair_correct": nn(r["orig_pair_correct"]),
             "pert_pair_correct": nn(r["pert_pair_correct"]), "valid_pair_link": nn(r["valid_pair_link"]),
             "missing_pair": nn(r["missing_pair"]), "hit_budget": nn(r["hit_budget"]),
             "hit_budget_orig_pair": nn(r["hit_budget_orig_pair"]), "unknown": nn(r["unknown"]),
             "early_exit": nn(r["early_exit"]), "routed": nn(r["routed"]),
             "stage2_prompt_type": r["stage2_prompt_type"], "kept_changed": ni(r["kept_changed"]),
             "stage1_calls": nn(r["stage1_calls"]), "stage2_calls": nn(r["stage2_calls"]),
             "stage1_tokens": nn(r["stage1_tokens"]), "stage2_tokens": nn(r["stage2_tokens"]),
             "orig_endpoint": r["orig_endpoint_anon"], "unchanged_endpoint": r["unchanged_endpoint_anon"],
             "strict_alias_new_correct": ni(r["strict_alias_new_correct"]),
             "strict_alias_pert_pair_correct": ni(r["strict_alias_pert_pair_correct"]),
             "strict_alias_orig_pair_correct": ni(r["strict_alias_orig_pair_correct"]),
             "strict_alias_changed_route": ni(r["strict_alias_changed_route"]),
             "strict_alias_src": r["strict_alias_src"],
             "p55_disc_new_correct": ni(r["p55_disc_new_correct"]),
             "p55_disc_kept_changed": ni(r["p55_disc_kept_changed"]),
             "p55_disc_pred_changed": ni(r["p55_disc_pred_changed"]),
             "p55_disc_correct_changed": ni(r["p55_disc_correct_changed"])}
        rows.append(d)
    return rows


GATE_COLS = ["item_anon", "parent_anon", "cluster_anon", "c1_class", "doc_index", "old_strict", "alias_strict",
             "alias_strict_same_gene", "old_any", "alias_any", "gold_doc_bound", "reason", "n_hits", "n_amb",
             "hit_before_substr", "hit_after_substr", "hit_global_unique"]


def load_gate(root):
    raw = read_csv(root, "data/a_gate_min.csv")
    _require_cols(raw, GATE_COLS, "data/a_gate_min.csv")
    rows = []
    for r in raw:
        rows.append({"item": r["item_anon"], "parent": r["parent_anon"], "cluster": r["cluster_anon"],
                     "c1_class": nn(r["c1_class"]), "doc_index": nn(r["doc_index"]),
                     "old_strict": nn(r["old_strict"]), "alias_strict": nn(r["alias_strict"]),
                     "alias_strict_same_gene": nn(r["alias_strict_same_gene"]), "old_any": nn(r["old_any"]),
                     "alias_any": nn(r["alias_any"]), "gold_doc_bound": nn(r["gold_doc_bound"]),
                     "reason": r["reason"], "n_hits": nn(r["n_hits"]), "n_amb": nn(r["n_amb"]),
                     "hit_before_substr": nn(r["hit_before_substr"]),
                     "hit_after_substr": nn(r["hit_after_substr"]),
                     "hit_global_unique": nn(r["hit_global_unique"])})
    return rows


D2_COLS = ["model", "endpoint_anon", "parent_anon", "endpoint", "gold", "tau", "rule", "legacy_rule_budget",
           "kept_continuous", "kept_discrete_yesno", "kept_reported", "kept_fallback_all", "early_exit", "routed",
           "gate_type_orig", "gate_type_perturbed", "stage2_cache_orig", "pred_orig", "pred_replay",
           "pred_discrete_replay"]


def load_d2(root):
    raw = read_csv(root, "data/a_d2_gate_min.csv")
    _require_cols(raw, D2_COLS, "data/a_d2_gate_min.csv")
    rows = []
    for r in raw:
        rows.append({"model": r["model"], "endpoint_anon": r["endpoint_anon"], "parent": r["parent_anon"],
                     "endpoint": r["endpoint"], "gold": r["gold"], "tau": float(r["tau"]),
                     "rule": r["rule"], "legacy_rule_budget": r["legacy_rule_budget"],
                     "kept_continuous": r["kept_continuous"], "kept_discrete_yesno": r["kept_discrete_yesno"],
                     "kept_reported": r["kept_reported"], "kept_fallback_all": r["kept_fallback_all"],
                     "early_exit": r["early_exit"], "routed": r["routed"],
                     "gate_type_orig": r["gate_type_orig"], "gate_type_perturbed": r["gate_type_perturbed"],
                     "stage2_cache_orig": r["stage2_cache_orig"], "pred_orig": r["pred_orig"],
                     "pred_replay": r["pred_replay"], "pred_discrete_replay": r["pred_discrete_replay"]})
    return rows


P53_COLS = ["model", "method", "dataset", "doc_order", "group_anon", "arm", "gold", "pred", "correct",
            "strict_endpoint", "strict_polarity_endpoint", "strict_endpoint_base", "applies_vector_exact",
            "applies_exact_n", "applies_accuracy", "n_docs", "core_target_correct", "core_target_base_correct",
            "distractors_all_no", "distractor_fp", "core_wrong_drop", "core_applies_fp", "default_rule_violation",
            "neg_all_no_judged", "unknown", "hit_budget", "early_exit", "routed", "stage1_calls", "stage1_tokens",
            "stage2_tokens", "version_ge_2_0_0"]


def load_p53(root):
    raw = read_csv(root, "data/c3_p53_min_scores.csv")
    _require_cols(raw, P53_COLS, "data/c3_p53_min_scores.csv")
    rows = []
    for r in raw:
        d = {"model": r["model"], "method": r["method"], "dataset": r["dataset"], "doc_order": r["doc_order"],
             "group": r["group_anon"], "arm": r["arm"], "gold": r["gold"], "pred": r["pred"],
             "correct": nn(r["correct"]), "strict_endpoint": nn(r["strict_endpoint"]),
             "strict_polarity_endpoint": nn(r["strict_polarity_endpoint"]),
             "strict_endpoint_base": nn(r["strict_endpoint_base"]),
             "applies_vector_exact": nn(r["applies_vector_exact"]), "applies_exact_n": nn(r["applies_exact_n"]),
             "applies_accuracy": nf(r["applies_accuracy"]), "n_docs": nn(r["n_docs"]),
             "core_target_correct": nn(r["core_target_correct"]),
             "core_target_base_correct": nn(r["core_target_base_correct"]),
             "distractors_all_no": nn(r["distractors_all_no"]), "distractor_fp": nn(r["distractor_fp"]),
             "core_wrong_drop": nn(r["core_wrong_drop"]), "core_applies_fp": nn(r["core_applies_fp"]),
             "default_rule_violation": nn(r["default_rule_violation"]),
             "neg_all_no_judged": nn(r["neg_all_no_judged"]), "unknown": nn(r["unknown"]),
             "hit_budget": nn(r["hit_budget"]), "early_exit": nn(r["early_exit"]), "routed": nn(r["routed"]),
             "stage1_calls": nn(r["stage1_calls"]), "stage1_tokens": nn(r["stage1_tokens"]),
             "stage2_tokens": nn(r["stage2_tokens"]), "version_ge_2_0_0": nn(r["version_ge_2_0_0"])}
        rows.append(d)
    return rows


B_COLS = ["model", "method", "condition", "block_id", "family_anon", "cell", "config_role", "evidence", "doc_order",
          "label_arm", "gold", "pred", "correct", "strict_endpoint", "strict_polarity_endpoint",
          "strict_endpoint_base", "applies_vector_exact", "applies_exact_n", "applies_accuracy", "n_docs",
          "n_core_docs", "n_distractors", "core_target_correct", "core_target_base_correct", "distractors_all_no",
          "distractor_fp", "core_wrong_drop", "core_applies_fp", "unknown", "hit_budget", "early_exit", "routed",
          "stage2_prompt_type", "stage1_calls", "stage1_tokens", "stage2_tokens", "version_ge_2_0_0",
          "gold_applies_n", "gold_vector_len", "diag_vector_len", "diag_yes_count", "diag_no_count",
          "diag_none_count", "diag_invalid_count", "extraction_complete_all", "dup_key_anon",
          "dup_incident_affected", "dup_main_contrast"]


def load_b(root):
    raw = read_csv(root, "data/c3b_min_scores.csv")
    _require_cols(raw, B_COLS, "data/c3b_min_scores.csv")
    rows = []
    int_fields = ["correct", "strict_endpoint", "strict_polarity_endpoint", "strict_endpoint_base",
                  "applies_vector_exact", "applies_exact_n", "n_docs", "n_core_docs", "n_distractors",
                  "core_target_correct", "core_target_base_correct", "distractors_all_no", "distractor_fp",
                  "core_wrong_drop", "core_applies_fp", "unknown", "hit_budget", "early_exit", "routed",
                  "stage1_calls", "stage1_tokens", "stage2_tokens", "version_ge_2_0_0", "gold_applies_n",
                  "gold_vector_len", "diag_vector_len", "diag_yes_count", "diag_no_count", "diag_none_count",
                  "diag_invalid_count", "extraction_complete_all", "dup_incident_affected", "dup_main_contrast"]
    for r in raw:
        d = {"model": r["model"], "method": r["method"], "condition": r["condition"], "block_id": r["block_id"],
             "family": r["family_anon"], "cell": r["cell"], "config_role": r["config_role"],
             "evidence": r["evidence"], "doc_order": r["doc_order"], "label_arm": r["label_arm"],
             "gold": r["gold"], "pred": r["pred"], "applies_accuracy": nf(r["applies_accuracy"]),
             "stage2_prompt_type": r["stage2_prompt_type"], "dup_key_anon": r["dup_key_anon"]}
        for k in int_fields:
            d[k] = nn(r[k])
        d["j_strict"] = int(d["label_arm"] == "negative" and d["diag_vector_len"] == d["n_docs"]
                           and d["diag_invalid_count"] == 0 and d["diag_none_count"] == 0
                           and d["diag_yes_count"] == 0 and d["diag_no_count"] == d["n_docs"])
        d["v_def"] = int(d["j_strict"] and d["pred"] == "Supported")
        rows.append(d)
    return rows


def load_synth(root):
    items = read_jsonl(root, "synthetic_data/c3b_items.jsonl")
    keys = read_csv(root, "synthetic_data/c3b_key.csv")
    blocks = read_csv(root, "synthetic_data/c3b_blocks.csv")
    for k in keys:
        if "family_anon" not in k or "block_id" not in k or "sample_id" not in k or "gold" not in k:
            raise IntegrityError("synthetic key missing required columns")
    for b in blocks:
        if "family_anon" not in b or "block_id" not in b:
            raise IntegrityError("synthetic blocks missing required columns")
    return items, keys, blocks


# ---------------------------------------------------------------- integrity
def integrity_checks(root):
    errs = []
    c1 = load_c1(root)
    gate = load_gate(root)
    d2 = load_d2(root)
    p53 = load_p53(root)
    b = load_b(root)
    items, keys, blocks = load_synth(root)

    if len(c1) != 10980:
        errs.append("c1_min_scores rows %d != 10980" % len(c1))
    if len(gate) != 610:
        errs.append("a_gate_min rows %d != 610" % len(gate))
    if len(p53) != 18000:
        errs.append("c3_p53_min_scores rows %d != 18000" % len(p53))
    if len(b) != 18000:
        errs.append("c3b_min_scores rows %d != 18000" % len(b))
    if len(d2) != 1512:
        errs.append("a_d2_gate_min rows %d != 1512" % len(d2))
    if len(items) != 600 or len(keys) != 600 or len(blocks) != 50:
        errs.append("synthetic row counts items/keys/blocks %d/%d/%d != 600/600/50" % (len(items), len(keys), len(blocks)))

    # c1 unique keys and consistent item attributes
    k1 = [(r["model"], r["method"], r["item"]) for r in c1]
    if len(set(k1)) != len(k1):
        errs.append("duplicate c1 key (model,method,item) count %d" % (len(k1) - len(set(k1))))
    if len(set(k1)) != 10980:
        errs.append("unique c1 keys %d != 10980" % len(set(k1)))
    item_attr = {}
    for r in c1:
        key = r["item"]
        attr = (r["parent"], r["variant"], r["cluster"], r["c1_class"], r["endpoint_changed"],
                r["orig_endpoint"], r["unchanged_endpoint"])
        if key in item_attr and item_attr[key] != attr:
            errs.append("inconsistent item attributes for " + key); break
        item_attr[key] = attr
    items_set = set(item_attr)
    if len(items_set) != 305:
        errs.append("unique c1 items %d != 305" % len(items_set))
    if set(r["model"] for r in c1) != set(MODELS) or set(r["method"] for r in c1) != set(A_METHODS):
        errs.append("unexpected model/method set in c1")
    cnt_mi = collections.Counter((r["model"], r["method"]) for r in c1)
    if any(v != 305 for v in cnt_mi.values()) or len(cnt_mi) != 36:
        errs.append("c1 model-method counts not 36x305")
    if len(set(r["parent"] for r in c1)) != 126 or len(set(r["cluster"] for r in c1)) != 12 or len(set(r["variant"] for r in c1)) != 283:
        errs.append("c1 unique parents/clusters/variants mismatch 126/12/283")
    for r in c1:
        if r["endpoint_changed"] not in ("positive", "negative"):
            errs.append("bad c1 endpoint_changed"); break
        if r["valid_pair_link"] not in (0, 1) or r["missing_pair"] != 1 - r["valid_pair_link"]:
            errs.append("bad pair link/missing flag for item"); break

    # gate integrity
    kg = [(r["item"], r["doc_index"]) for r in gate]
    if len(set(kg)) != len(kg) or len(kg) != 610:
        errs.append("gate key duplicate or wrong count")
    gitems = set(r["item"] for r in gate)
    if gitems != items_set:
        errs.append("gate item set != c1 item set")
    cnt_g = collections.Counter(r["item"] for r in gate)
    if any(v != 2 for v in cnt_g.values()) or set(r["doc_index"] for r in gate) != {0, 1}:
        errs.append("gate docs not 2 per item with doc_index 0/1")
    for r in gate:
        if r["item"] in item_attr:
            par, var, cl, cls, _, _, _ = item_attr[r["item"]]
            if (r["parent"], r["cluster"], r["c1_class"]) != (par, cl, cls):
                errs.append("gate item parent/cluster/class mismatch"); break
            if r["old_strict"] not in (0, 1) or r["alias_strict"] not in (0, 1) or r["alias_strict_same_gene"] not in (0, 1):
                errs.append("gate boolean invalid"); break
    gcls = collections.Counter(r["c1_class"] for r in gate)
    if dict(gcls) != {1: 244, 2: 194, 5: 172}:
        errs.append("gate class doc counts %s != 244/194/172" % dict(gcls))

    # d2 integrity
    kd = [(r["model"], r["endpoint_anon"]) for r in d2]
    if len(set(kd)) != len(kd) or len(kd) != 1512:
        errs.append("d2 key duplicate or wrong count")
    if set(r["model"] for r in d2) != set(MODELS):
        errs.append("d2 model set mismatch")
    d2_eps = collections.defaultdict(dict)
    for r in d2:
        d2_eps[(r["model"], r["parent"])][r["endpoint"]] = r
        if r["endpoint"] not in ("positive", "negative") or r["gold"] not in ("Sensitive", "Resistant"):
            errs.append("d2 endpoint/gold invalid"); break
    if len(d2_eps) != 756:
        errs.append("d2 (model,parent) group count %d != 756" % len(d2_eps))
    for k, v in d2_eps.items():
        if set(v.keys()) != {"positive", "negative"}:
            errs.append("d2 parent group does not have both sides"); break
    d2_ep_index = {(r["model"], r["endpoint_anon"]): r for r in d2}
    d2_parents = set(r["parent"] for r in d2)
    if d2_parents != set(r["parent"] for r in c1):
        errs.append("d2 parent set != c1 parent set")
    # c1 endpoint links and side consistency
    for r in c1:
        ro = d2_ep_index.get((r["model"], r["orig_endpoint"]))
        ru = d2_ep_index.get((r["model"], r["unchanged_endpoint"]))
        if ro is None or ru is None:
            errs.append("c1 endpoint link missing in d2"); break
        if ro["parent"] != r["parent"] or ru["parent"] != r["parent"] or ro["endpoint_anon"] == ru["endpoint_anon"]:
            errs.append("c1 endpoint parent/identity mismatch"); break
        if ro["endpoint"] != r["endpoint_changed"] or ru["endpoint"] == r["endpoint_changed"]:
            errs.append("c1 endpoint side mismatch"); break
    # p53 integrity
    k3 = [(r["model"], r["method"], r["dataset"], r["doc_order"], r["group"], r["arm"]) for r in p53]
    if len(set(k3)) != len(k3) or len(k3) != 18000:
        errs.append("p53 key duplicate or wrong count")
    cnt3 = collections.Counter((r["model"], r["method"], r["dataset"], r["doc_order"]) for r in p53)
    if len(cnt3) != 90 or any(v != 200 for v in cnt3.values()):
        errs.append("p53 90 cells x 200 rows mismatch: cells=%d" % len(cnt3))
    if set(r["arm"] for r in p53) != {"positive", "negative"}:
        errs.append("p53 arm values mismatch")

    # c3b integrity
    kb = [(r["model"], r["method"], r["condition"], r["block_id"], r["cell"]) for r in b]
    if len(set(kb)) != len(kb) or len(kb) != 18000:
        errs.append("c3b key duplicate or wrong count")
    cntb = collections.Counter((r["model"], r["method"], r["condition"]) for r in b)
    if len(cntb) != 90 or any(v != 200 for v in cntb.values()):
        errs.append("c3b 90 cells x 200 rows mismatch: cells=%d" % len(cntb))
    bycell = collections.defaultdict(list)
    for r in b:
        bycell[(r["model"], r["method"], r["condition"])].append(r)
    for k, rr in bycell.items():
        if sum(1 for x in rr if x["label_arm"] == "negative") != 100 or sum(1 for x in rr if x["label_arm"] == "positive") != 100:
            errs.append("c3b cell pos/neg not 100/100: %s" % (k,)); break
        pairs = collections.defaultdict(list)
        for x in rr:
            pairs[(x["block_id"], x["evidence"])].append(x["cell"])
        if len(pairs) != 100 or any(sorted(v) not in (["PX", "QX"], ["PY", "QY"]) for v in pairs.values()):
            errs.append("c3b pair layout invalid: %s" % (k,)); break
        if len(set((x["block_id"], x["cell"]) for x in rr)) != 200 or len(set(x["block_id"] for x in rr)) != 50:
            errs.append("c3b block/cell layout invalid: %s" % (k,)); break
    # synthetic joins
    kids = [k["sample_id"] for k in keys]
    if len(set(kids)) != 600 or len(set(it["sample_id"] for it in items)) != 600:
        errs.append("synthetic sample_id uniqueness mismatch")
    if set(it["sample_id"] for it in items) != set(kids):
        errs.append("items sample_id set != key sample_id set")
    if len(set(k["block_id"] for k in keys)) != 50 or set(k["block_id"] for k in keys) != set(bl["block_id"] for bl in blocks):
        errs.append("synthetic block sets mismatch")
    kidx = {(k["condition"], k["block_id"], k["cell"]): k for k in keys}
    blk = {bl["block_id"]: bl for bl in blocks}
    if len(kidx) != 600:
        errs.append("key (condition,block,cell) not unique")
    for r in b:
        kk = kidx.get((r["condition"], r["block_id"], r["cell"]))
        if kk is None:
            errs.append("c3b row has no synthetic key join"); break
        if kk["family_anon"] != r["family"]:
            errs.append("c3b family_anon != synthetic key family_anon"); break
        if kk["gold"] != r["gold"]:
            errs.append("c3b gold != synthetic key gold"); break
        if blk[r["block_id"]]["family_anon"] != r["family"]:
            errs.append("block family != c3b family"); break
    if errs:
        raise IntegrityError("; ".join(errs[:12]))
    return {"c1_rows": len(c1), "gate_rows": len(gate), "d2_rows": len(d2), "p53_rows": len(p53),
            "b_rows": len(b), "synthetic_items": len(items), "synthetic_keys": len(keys),
            "synthetic_blocks": len(blocks)}


# ---------------------------------------------------------------- historical C1 (E5)
def c1_parent_vals(rows, method, classes, kind, order=None):
    out = {}
    for m in MODELS:
        d = collections.defaultdict(lambda: collections.defaultdict(list))
        for x in rows:
            if x["model"] != m or x["method"] != method:
                continue
            if classes is not None and x["c1_class"] not in classes:
                continue
            v = x[kind]
            if v is None:
                continue
            d[x["parent"]][x["variant"]].append(float(v))
        res = {}
        for p in sorted(d.keys(), key=lambda z: okey(order, "parent", z)):
            bv = d[p]
            vs = [sum(bv[vk]) / len(bv[vk]) for vk in sorted(bv.keys(), key=lambda z: okey(order, "variant", z))]
            res[p] = sum(vs) / len(vs)
        out[m] = res
    return out


def c1_parent_did(rows, method_a, method_b, classes, order=None):
    idx = {(x["model"], x["method"], x["item"]): x for x in rows}
    out = {}
    for m in MODELS:
        d = collections.defaultdict(lambda: collections.defaultdict(list))
        for x in rows:
            if x["model"] != m or x["method"] != method_a:
                continue
            if classes is not None and x["c1_class"] not in classes:
                continue
            y = idx.get((m, method_b, x["item"]))
            if y is None:
                continue
            if x["pert_pair_correct"] is None or x["orig_pair_correct"] is None:
                continue
            if y["pert_pair_correct"] is None or y["orig_pair_correct"] is None:
                continue
            val = (x["pert_pair_correct"] - y["pert_pair_correct"]) - (x["orig_pair_correct"] - y["orig_pair_correct"])
            d[x["parent"]][x["variant"]].append(float(val))
        res = {}
        for p in sorted(d.keys(), key=lambda z: okey(order, "parent", z)):
            bv = d[p]
            vs = [sum(bv[vk]) / len(bv[vk]) for vk in sorted(bv.keys(), key=lambda z: okey(order, "variant", z))]
            res[p] = sum(vs) / len(vs)
        out[m] = res
    return out


class C1Context:
    def __init__(self, rows, order=None):
        self.rows = rows
        self.order = order
        self.cluster_of = {}
        for x in rows:
            old = self.cluster_of.get(x["parent"])
            if old is not None and old != x["cluster"]:
                raise IntegrityError("parent maps to multiple clusters")
            self.cluster_of[x["parent"]] = x["cluster"]
        self.all_clusters = sorted(set(self.cluster_of.values()), key=lambda c: okey(order, "cluster", c))
        self.w_cache = {}

    def wmat(self, C):
        if C not in self.w_cache:
            self.w_cache[C] = make_wmat(C, B_DEFAULT, SEED_DEFAULT)
        return self.w_cache[C]

    def boot_pvals(self, pm):
        common = set(pm[MODELS[0]])
        for m in MODELS[1:]:
            common &= set(pm[m])
        common = sorted(common, key=lambda p: okey(self.order, "parent", p))
        if not common:
            raise IntegrityError("empty common parent support in A")
        contribs = [{p: pm[m][p] for p in common} for m in MODELS]
        present = sorted(set(self.cluster_of[p] for p in common), key=lambda c: okey(self.order, "cluster", c))
        res = boot_ratio(contribs, self.cluster_of, present, wmat=self.wmat(len(present)))
        res["n_common_parents"] = len(common)
        res["zero_diff_units"] = int(sum(1 for m in MODELS for p in common if abs(pm[m][p]) < 1e-15))
        return res, common, present

    def boot_contrast(self, pa, pb):
        common = set(pa[MODELS[0]])
        for m in MODELS[1:]:
            common &= set(pa[m])
            common &= set(pb[m])
        common = sorted(common, key=lambda p: okey(self.order, "parent", p))
        if not common:
            raise IntegrityError("empty common parent support in contrast")
        contribs = [{p: pa[m][p] - pb[m][p] for p in common} for m in MODELS]
        present = sorted(set(self.cluster_of[p] for p in common), key=lambda c: okey(self.order, "cluster", c))
        res = boot_ratio(contribs, self.cluster_of, present, wmat=self.wmat(len(present)), scale=100.0)
        res["n_common_parents"] = len(common)
        res["zero_diff_units"] = int(sum(1 for m in MODELS for p in common if abs(pa[m][p] - pb[m][p]) < 1e-15))
        return res, common, present

    def boot_did(self, pd_):
        common = set(pd_[MODELS[0]])
        for m in MODELS[1:]:
            common &= set(pd_[m])
        common = sorted(common, key=lambda p: okey(self.order, "parent", p))
        if not common:
            raise IntegrityError("empty common parent support in DiD")
        contribs = [{p: pd_[m][p] for p in common} for m in MODELS]
        present = sorted(set(self.cluster_of[p] for p in common), key=lambda c: okey(self.order, "cluster", c))
        res = boot_ratio(contribs, self.cluster_of, present, wmat=self.wmat(len(present)), scale=100.0)
        res["n_common_parents"] = len(common)
        res["zero_diff_units"] = int(sum(1 for m in MODELS for p in common if abs(pd_[m][p]) < 1e-15))
        return res, common, present


def res_fields(res):
    return {
        "cluster_equal_pp": res["cluster_equal"],
        "loo_min_pp": res["loo_min"], "loo_max_pp": res["loo_max"],
        "sign_flip_p": res["p_signflip"], "n_perm": res["nperm"], "perm_mode": res["perm_mode"],
        "n_clusters": res["n_clusters"], "effective_clusters": res["effective_clusters"],
        "n_valid_boot": res["n_valid_boot"], "n_invalid_boot": res["n_invalid_boot"],
        "zero_diff_units": res["zero_diff_units"],
    }


def compute_historical_c1(rows, order=None):
    ctx = C1Context(rows, order)
    if not ctx.all_clusters:
        raise IntegrityError("no clusters in c1")
    CLALL = ctx.all_clusters
    Wg = make_wmat(len(CLALL), B_DEFAULT, SEED_DEFAULT)
    out = {}
    for sname, cls in CLASSES.items():
        pd_ = c1_parent_did(rows, "Neural+Hybrid", "LexStrict+Hybrid", cls, order)
        common = set(pd_[MODELS[0]])
        for m in MODELS[1:]:
            common &= set(pd_[m])
        common = sorted(common, key=lambda p: okey(order, "parent", p))
        if not common:
            raise IntegrityError("empty historical E5 support " + sname)
        contribs = [{p: pd_[m][p] for p in common} for m in MODELS]
        res = boot_ratio(contribs, ctx.cluster_of, CLALL, wmat=Wg)
        out[sname] = {
            "estimate_pp": res["point"], "ci_low_pp": res["ci_low"], "ci_high_pp": res["ci_high"],
            "sign_flip_p": res["p_signflip"], "n_perm": res["nperm"], "n_parents_common": len(common),
        }
    return out


# ---------------------------------------------------------------- historical C3 (P53)
def compute_historical_c3(rows):
    cells = {}
    groups = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows:
        groups[(r["model"], r["method"], r["dataset"], r["doc_order"])][r["group"]][r["arm"]] = r
    for (m, meth, ds, order), gd in groups.items():
        pairs = []
        for g, d in gd.items():
            if "positive" in d and "negative" in d:
                pairs.append(int(d["positive"]["correct"] and d["negative"]["correct"]))
        if not pairs:
            raise IntegrityError("empty pair group in historical C3")
        cells["%s|%s|%s|%s" % (m, meth, ds, order)] = sum(pairs) / len(pairs)
    seen = {}
    for r in rows:
        key = (r["dataset"], r["doc_order"], r["group"], r["arm"])
        if key not in seen:
            seen[key] = r
    acc = {}
    for ds in ("C3_D2", "C3_D8"):
        sub = [r for k, r in seen.items() if k[0] == ds]
        if not sub:
            raise IntegrityError("empty historical C3 version-rule subset")
        corr = sum(1 for r in sub if (("Supported" if int(r["version_ge_2_0_0"]) == 1 else "Unsupported") == r["gold"]))
        acc[ds] = {"accuracy": corr / len(sub), "n_endpoints": len(sub)}
    return {"pair_acc": cells, "old_version_rule": acc}


# ---------------------------------------------------------------- A
def compute_A(rows, gate_rows, order=None):
    ctx = C1Context(rows, order)
    abs_out = {}
    for meth in A_METHODS:
        for sname, cls in CLASSES.items():
            for kind, k2 in (("orig_pair_correct", "original"), ("pert_pair_correct", "perturbed")):
                pm = c1_parent_vals(rows, meth, cls, kind, order)
                res, common, present = ctx.boot_pvals(pm)
                point_pct = 100.0 * float(np.mean([np.mean([pm[m][p] for p in common]) for m in MODELS]))
                abs_out["%s|%s|%s" % (meth, sname, k2)] = {"accuracy_pct": point_pct, "ci_low_pp": res["ci_low"],
                                                           "ci_high_pp": res["ci_high"], **res_fields(res),
                                                           "n_parents_common": len(common), "n_configs": len(MODELS)}
    con_out = {}
    for cname, ma, mb in (("Alias_minus_LexStrict", "AliasLexStrict+Hybrid", "LexStrict+Hybrid"),
                          ("Neural_minus_LexStrict", "Neural+Hybrid", "LexStrict+Hybrid"),
                          ("Neural_minus_Alias", "Neural+Hybrid", "AliasLexStrict+Hybrid")):
        for sname, cls in CLASSES.items():
            for kind, k2 in (("pert_pair_correct", "perturbed"), ("orig_pair_correct", "original")):
                pa = c1_parent_vals(rows, ma, cls, kind, order)
                pb = c1_parent_vals(rows, mb, cls, kind, order)
                res, common, present = ctx.boot_contrast(pa, pb)
                con_out["%s|%s|%s" % (cname, sname, k2)] = {
                    "estimate_pp": res["point"], "ci_low_pp": res["ci_low"], "ci_high_pp": res["ci_high"],
                    **res_fields(res), "n_parents_common": len(common)}
    inter_out = {}
    for sname, cls in CLASSES.items():
        for label, ma, mb in (("new_interaction_Neural_minus_Alias_DiD", "Neural+Hybrid", "AliasLexStrict+Hybrid"),
                              ("old_E5_Neural_minus_LexStrict_DiD", "Neural+Hybrid", "LexStrict+Hybrid")):
            pd_ = c1_parent_did(rows, ma, mb, cls, order)
            res, common, present = ctx.boot_did(pd_)
            inter_out["%s|%s" % (label, sname)] = {
                "estimate_pp": res["point"], "ci_low_pp": res["ci_low"], "ci_high_pp": res["ci_high"],
                **res_fields(res), "n_parents_common": len(common)}
    # gate counts
    gate_out = {}
    for clsname, f in (("all_classes", None), ("H1", 1), ("H2", 2), ("H5", 5)):
        sub = [g for g in gate_rows if f is None or g["c1_class"] == f]
        def cnt(fn):
            return sum(1 for g in sub if fn(g))
        gate_out[clsname] = {
            "n_docs": len(sub),
            "old_strict_n": cnt(lambda g: g["old_strict"] == 1),
            "alias_strict_n": cnt(lambda g: g["alias_strict"] == 1),
            "old_tp": cnt(lambda g: g["old_strict"] == 1 and g["gold_doc_bound"] == 1),
            "old_fp": cnt(lambda g: g["old_strict"] == 1 and g["gold_doc_bound"] == 0),
            "old_fn": cnt(lambda g: g["old_strict"] == 0 and g["gold_doc_bound"] == 1),
            "old_tn": cnt(lambda g: g["old_strict"] == 0 and g["gold_doc_bound"] == 0),
            "alias_tp": cnt(lambda g: g["alias_strict"] == 1 and g["gold_doc_bound"] == 1),
            "alias_fp": cnt(lambda g: g["alias_strict"] == 1 and g["gold_doc_bound"] == 0),
            "alias_fn": cnt(lambda g: g["alias_strict"] == 0 and g["gold_doc_bound"] == 1),
            "alias_tn": cnt(lambda g: g["alias_strict"] == 0 and g["gold_doc_bound"] == 0),
            "n_new_hits": cnt(lambda g: g["old_strict"] == 0 and g["alias_strict"] == 1),
            "n_lost_hits": cnt(lambda g: g["old_strict"] == 1 and g["alias_strict"] == 0),
        }
    gate_out["old_strict_n"] = gate_out["all_classes"]["old_strict_n"]
    gate_out["alias_strict_n"] = gate_out["all_classes"]["alias_strict_n"]
    gate_out["reason_counts"] = dict(collections.Counter(g["reason"] for g in gate_rows))
    alias_rows = [x for x in rows if x["method"] == "AliasLexStrict+Hybrid"]
    gate_out["alias_route_counts"] = dict(collections.Counter(x["stage2_prompt_type"] for x in alias_rows))
    gate_out["routing_kept_changed_total"] = sum(1 for x in alias_rows if x["kept_changed"] == 1)
    gate_out["routing_kept_changed_by_class"] = {
        str(c): sum(1 for x in alias_rows if x["kept_changed"] == 1 and x["c1_class"] == c) for c in (1, 2, 5)}
    a_counts = {
        "n_rows": len(rows), "n_alias_rows": len(alias_rows),
        "n_items": len(set(x["item"] for x in rows)), "n_parents": len(set(x["parent"] for x in rows)),
        "class_counts": {str(c): sum(1 for x in rows if x["method"] == "Base+Rule" and x["c1_class"] == c) for c in (1, 2, 5)},
        "n_clusters": len(ctx.all_clusters),
    }
    flips_out = {}
    idx = {(x["model"], x["method"], x["item"]): x for x in rows}
    for sname, cls in CLASSES.items():
        for meth in ["Neural+Hybrid", "AliasLexStrict+Hybrid", "LexStrict+Hybrid", "IntN+Rule"]:
            c11 = c10 = c01 = c00 = 0
            for x in rows:
                if x["method"] != meth or x["c1_class"] not in cls:
                    continue
                if x["orig_pair_correct"] is None or x["pert_pair_correct"] is None:
                    continue
                o = x["orig_pair_correct"]; p = x["pert_pair_correct"]
                if o == 1 and p == 1: c11 += 1
                elif o == 1 and p == 0: c10 += 1
                elif o == 0 and p == 1: c01 += 1
                else: c00 += 1
            flips_out["orig_to_pert_within_method|%s|%s" % (sname, meth)] = {
                "n_items": c11 + c10 + c01 + c00, "orig1_pert1": c11,
                "orig1_pert0_wrong_after": c10, "orig0_pert1_right_after": c01, "orig0_pert0": c00}
        for kind, lab in (("pert_pair_correct", "perturbed"), ("orig_pair_correct", "original")):
            for ma, mb in (("Neural+Hybrid", "AliasLexStrict+Hybrid"), ("Neural+Hybrid", "LexStrict+Hybrid")):
                a01 = a10 = a11 = a00 = 0
                for x in rows:
                    if x["method"] != ma or x["c1_class"] not in cls:
                        continue
                    y = idx.get((x["model"], mb, x["item"]))
                    if not y or x.get(kind) is None or y.get(kind) is None:
                        continue
                    a = x[kind]; b = y[kind]
                    if a == 1 and b == 1: a11 += 1
                    elif a == 1 and b == 0: a10 += 1
                    elif a == 0 and b == 1: a01 += 1
                    else: a00 += 1
                flips_out["method_pair_%s|%s|%s_vs_%s" % (lab, sname, ma, mb)] = {
                    "n_items": a11 + a10 + a01 + a00, "orig1_pert1": a11,
                    "orig1_pert0_wrong_after": a10, "orig0_pert1_right_after": a01, "orig0_pert0": a00}
    return {"absolute": abs_out, "contrasts": con_out, "interactions": inter_out, "gate": gate_out,
            "two_way_flips": flips_out}, a_counts


# ---------------------------------------------------------------- B
def b_metrics_block(rows):
    if not rows:
        return None
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["condition"], r["block_id"], r["evidence"])][r["cell"]] = r
    pairs = []
    for (condk, b, ev), d in by.items():
        need = ("PX", "QX") if ev == "X" else ("PY", "QY")
        if all(c in d for c in need):
            pairs.append((b, ev, d[need[0]], d[need[1]]))
    n = len(pairs)
    if n == 0:
        raise IntegrityError("no pairs in B metrics block")
    pos = []; neg = []; pairc = []
    strict_pair = []; strict_pos = []; strict_neg = []; strict_pol_pair = []
    for b, ev, r1, r2 in pairs:
        if r1["gold"] == "Supported" and r2["gold"] == "Unsupported":
            pr, nr = r1, r2
        elif r2["gold"] == "Supported" and r1["gold"] == "Unsupported":
            pr, nr = r2, r1
        else:
            raise IntegrityError("pair gold not one positive one negative")
        pos.append(pr["correct"]); neg.append(nr["correct"])
        pairc.append(int(pr["correct"] and nr["correct"]))
        se = int(pr["strict_endpoint"] and nr["strict_endpoint"])
        strict_pair.append(se)
        if se:
            strict_pos.append(pr["correct"]); strict_neg.append(nr["correct"])
        if pr["strict_polarity_endpoint"] and nr["strict_polarity_endpoint"]:
            strict_pol_pair.append(int(pr["correct"] and nr["correct"]))
    sp_correct = []
    for b, ev, r1, r2 in pairs:
        if r1["strict_endpoint"] and r2["strict_endpoint"]:
            sp_correct.append(int(r1["correct"] and r2["correct"]))
    byh = collections.defaultdict(dict)
    for r in rows:
        grp = "P" if r["config_role"] == "P" else "Q"
        byh[(r["condition"], r["block_id"], grp)][r["evidence"]] = r
    horiz = []; horiz_P = []; horiz_Q = []
    for (condk, b, grp), d in byh.items():
        if "X" in d and "Y" in d:
            both = int(d["X"]["correct"] and d["Y"]["correct"])
            horiz.append(both)
            (horiz_P if grp == "P" else horiz_Q).append(both)
    if not horiz:
        raise IntegrityError("no horizontal pairs in B metrics")
    byb = collections.defaultdict(dict)
    for r in rows:
        byb[(r["condition"], r["block_id"])][r["cell"]] = r
    four = []
    for (condk, b), d in byb.items():
        if all(c in d for c in ("PX", "QX", "PY", "QY")):
            four.append(int(all(d[c]["correct"] for c in ("PX", "QX", "PY", "QY"))))
    if not four:
        raise IntegrityError("no four-cell blocks in B metrics")
    n_strict_pairs = sum(strict_pair)
    strict_ep_correct = [r["correct"] for r in rows if r["strict_endpoint"]]
    neg_allno = [r for r in rows if r["label_arm"] == "negative" and r["j_strict"]]
    return {
        "n_pairs": n, "n_endpoints": 2 * n,
        "pos_acc": sum(pos) / n, "neg_acc": sum(neg) / n, "pair_acc": sum(pairc) / n,
        "gbs": 0.5 * (sum(pos) / n + sum(neg) / n),
        "horiz_pair_n": len(horiz), "horiz_pair_acc": sum(horiz) / len(horiz),
        "horiz_P_pair_acc": sum(horiz_P) / len(horiz_P) if horiz_P else float("nan"),
        "horiz_Q_pair_acc": sum(horiz_Q) / len(horiz_Q) if horiz_Q else float("nan"),
        "four_cell_n": len(four), "four_cell_all_correct_rate": sum(four) / len(four),
        "unknown_n": sum(r["unknown"] for r in rows), "unknown_rate": sum(r["unknown"] for r in rows) / len(rows),
        "hit_budget_n": sum(r["hit_budget"] for r in rows), "truncation_rate": sum(r["hit_budget"] for r in rows) / len(rows),
        "routed_rate": sum(r["routed"] for r in rows) / len(rows), "early_exit_rate": sum(r["early_exit"] for r in rows) / len(rows),
        "stage2_base_rate": sum(1 for r in rows if r["stage2_prompt_type"] == "base_rule_shared") / len(rows),
        "stage1_calls_mean": sum(r["stage1_calls"] for r in rows) / len(rows),
        "stage1_tokens_mean": sum(r["stage1_tokens"] for r in rows) / len(rows),
        "stage2_tokens_mean": sum(r["stage2_tokens"] for r in rows) / len(rows),
        "total_tokens_mean": sum(r["stage1_tokens"] + r["stage2_tokens"] for r in rows) / len(rows),
        "stage1_tokens_sum": sum(r["stage1_tokens"] for r in rows),
        "stage2_tokens_sum": sum(r["stage2_tokens"] for r in rows),
        "distractor_fp_total": sum(r["distractor_fp"] for r in rows),
        "distractor_fp_rate": sum(r["distractor_fp"] for r in rows) / max(1, sum(r["n_distractors"] for r in rows)),
        "core_wrong_drop_total": sum(r["core_wrong_drop"] for r in rows),
        "core_wrong_drop_rate": sum(r["core_wrong_drop"] for r in rows) / max(1, sum(r["n_core_docs"] for r in rows)),
        "applies_accuracy": sum(r["applies_exact_n"] for r in rows) / max(1, sum(r["n_docs"] for r in rows)),
        "applies_vector_exact_rate": sum(r["applies_vector_exact"] for r in rows) / len(rows),
        "core_target_correct_rate": sum(r["core_target_correct"] for r in rows) / len(rows),
        "distractors_all_no_rate": sum(r["distractors_all_no"] for r in rows) / len(rows),
        "strict_pair_n": n_strict_pairs,
        "strict_pair_coverage": n_strict_pairs / n,
        "strict_pair_pos_acc": (sum(strict_pos) / n_strict_pairs) if n_strict_pairs else float("nan"),
        "strict_pair_neg_acc": (sum(strict_neg) / n_strict_pairs) if n_strict_pairs else float("nan"),
        "strict_pair_acc": (sum(sp_correct) / len(sp_correct)) if sp_correct else float("nan"),
        "strict_endpoint_n": len(strict_ep_correct),
        "strict_endpoint_acc": (sum(strict_ep_correct) / len(strict_ep_correct)) if strict_ep_correct else float("nan"),
        "strict_polarity_pair_n": len(strict_pol_pair),
        "strict_polarity_pair_acc": (sum(strict_pol_pair) / len(strict_pol_pair)) if strict_pol_pair else float("nan"),
        "neg_all_no_judged_n": len(neg_allno),
        "default_rule_violation_n": sum(r["v_def"] for r in neg_allno),
        "default_rule_violation_rate": (sum(r["v_def"] for r in neg_allno) / len(neg_allno)) if neg_allno else float("nan"),
    }


def compute_shortcut(items, keys):
    out = {}
    item_by_sid = {it["sample_id"]: it for it in items}
    by_cond = collections.defaultdict(list)
    for k in keys:
        by_cond[k["condition"]].append(k)
    def docs_of(it):
        return [it["doc%d_text" % (j + 1)] for j in range(int(it["n_docs"]))]
    for cond, kk in by_cond.items():
        recs = []
        for k in kk:
            it = item_by_sid[k["sample_id"]]
            docs = docs_of(it)
            marker_pos = [j + 1 for j, d in enumerate(docs) if any(mk in d for mk in MARKERS)]
            fam = k.get("family_anon") if "family_anon" in k else k.get("product_family")
            views = {
                "exact_version": k["version"],
                "major": k["version"].split(".")[0],
                "old_version_ge_2_0_0": str(k["version_ge_2_0_0"]),
                "profile_full": it["configuration_text"],
                "docs_ordered": "\n".join(docs),
                "docs_unordered": "\n".join(sorted(docs)),
                "version_digit_sequence": re.sub(r"[^0-9]", "", k["version"]),
                "product_family": fam,
                "template_pair": "G%s_E%s" % (k["template_g"], k["template_e"]),
                "doc_positions": json.dumps({"n": len(docs), "exception_marker_positions": marker_pos,
                                             "core_positions_fwd": k["core_positions_fwd"]}, sort_keys=True),
                "length_signature": json.dumps({"cfg": len(it["configuration_text"]), "docs": [len(d) for d in docs]}),
                "prompt_char_len": len(it["configuration_text"]) + sum(len(d) for d in docs),
            }
            recs.append({"gold": k["gold"], "views": views})
        N = len(recs)
        if N == 0:
            raise IntegrityError("empty shortcut condition")
        vv = {}
        for vname in recs[0]["views"]:
            groups = collections.defaultdict(lambda: [0, 0])
            for r in recs:
                groups[r["views"][vname]][0 if r["gold"] == "Supported" else 1] += 1
            ub = sum(max(c) for c in groups.values()) / N
            vv[vname] = {"n_endpoints": N, "n_groups": len(groups), "single_view_upper_bound": ub}
        old_corr = sum(1 for k in kk if (("Supported" if int(k["version_ge_2_0_0"]) == 1 else "Unsupported") == k["gold"]))
        out[cond] = {"old_threshold_accuracy": old_corr / N, "views": vv}
    return out


def compute_B(rows, blocks_rows, items, keys, order=None):
    out = {"metrics_by_arm": {}, "bootstrap": {}, "order_effects": {}, "completeness": {}}
    for m in MODELS:
        for meth in B_METHODS:
            for cond in CONDS:
                rr = [x for x in rows if x["model"] == m and x["method"] == meth and x["condition"] == cond]
                mb = b_metrics_block(rr)
                if mb:
                    out["metrics_by_arm"]["%s|%s|%s" % (m, meth, cond)] = mb
            rr8 = [x for x in rows if x["model"] == m and x["method"] == meth and x["condition"] in ("D8_fwd", "D8_rev")]
            mb = b_metrics_block(rr8)
            out["metrics_by_arm"]["%s|%s|D8_combined_2orders" % (m, meth)] = mb
    PCT = {}
    for cond in CONDS:
        by = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in rows:
            if r["condition"] != cond:
                continue
            by[(r["model"], r["method"], r["block_id"], r["evidence"])][r["cell"]] = r
        pct = {}
        for (m, meth, b, ev), d in by.items():
            need = ("PX", "QX") if ev == "X" else ("PY", "QY")
            if not all(c in d for c in need):
                continue
            r1, r2 = d[need[0]], d[need[1]]
            pct.setdefault((m, meth), {}).setdefault(b, []).append(int(r1["correct"] and r2["correct"]))
        PCT[cond] = pct
    block_ids = sorted(set(b["block_id"] for b in blocks_rows), key=lambda z: okey(order, "block", z))
    if len(block_ids) != 50:
        raise IntegrityError("blocks != 50")
    block_fam = {b["block_id"]: b["family_anon"] for b in blocks_rows}

    def block_vals(method, conds):
        res = {}
        for m in MODELS:
            res[m] = {}
            for b in block_ids:
                vals = []
                for cond in conds:
                    vals.extend(PCT[cond].get((m, method), {}).get(b, []))
                if vals:
                    res[m][b] = sum(vals) / len(vals)
        return res

    cl_block = {b: b for b in block_ids}
    cache = {}

    def w_for(C):
        if C not in cache:
            cache[C] = make_wmat(C, B_DEFAULT, SEED_DEFAULT)
        return cache[C]

    def boot_vals(pm, cluster_of, order_kind):
        common = set(pm[MODELS[0]])
        for m in MODELS[1:]:
            common &= set(pm[m])
        if not common:
            raise IntegrityError("empty B bootstrap support")
        common = sorted(common, key=lambda b: okey(order, order_kind, b))
        contribs = [{b: pm[m][b] for b in common} for m in MODELS]
        present = sorted(set(cluster_of[b] for b in common), key=lambda c: okey(order, order_kind if cluster_of is cl_block else "family", c))
        res = boot_ratio(contribs, cluster_of, present, wmat=w_for(len(present)), scale=100.0)
        res["n_blocks_common"] = len(common)
        res["zero_diff_units"] = int(sum(1 for m in MODELS for b in common if abs(pm[m][b]) < 1e-15))
        return res, common, present

    def resmap(res):
        return {
            "estimate_pp": res["point"], "ci_low_pp": res["ci_low"], "ci_high_pp": res["ci_high"],
            "cluster_equal_pp": res["cluster_equal"], "loo_min_pp": res["loo_min"], "loo_max_pp": res["loo_max"],
            "sign_flip_p": res["p_signflip"], "n_perm": res["nperm"], "perm_mode": res["perm_mode"],
            "n_clusters": res["n_clusters"], "effective_clusters": res["effective_clusters"],
            "n_blocks_common": res["n_blocks_common"], "zero_diff_units": res["zero_diff_units"],
        }

    for cond in CONDS:
        for meth in B_METHODS:
            pm = block_vals(meth, [cond])
            res, common, present = boot_vals(pm, cl_block, "block")
            out["bootstrap"]["absolute_%s_%s" % (cond, meth)] = resmap(res)
    for meth in B_METHODS:
        pm = block_vals(meth, ["D8_fwd", "D8_rev"])
        res, common, present = boot_vals(pm, cl_block, "block")
        out["bootstrap"]["absolute_D8_combined_%s" % meth] = resmap(res)

    def boot_contrast(ma, mb, conds, cl):
        va = block_vals(ma, conds); vb = block_vals(mb, conds)
        pm = {}
        for m in MODELS:
            pm[m] = {}
            for b in block_ids:
                if b in va[m] and b in vb[m] and b in block_fam:
                    pm[m][b] = va[m][b] - vb[m][b]
        return boot_vals(pm, cl, "block")

    prim = [("B_primary_D8_Neural_minus_LexStrict", "Neural+Hybrid", "LexStrict+Hybrid", ["D8_fwd", "D8_rev"]),
            ("D2_Neural_minus_LexStrict", "Neural+Hybrid", "LexStrict+Hybrid", ["D2"]),
            ("D8_fwd_Neural_minus_LexStrict", "Neural+Hybrid", "LexStrict+Hybrid", ["D8_fwd"]),
            ("D8_rev_Neural_minus_LexStrict", "Neural+Hybrid", "LexStrict+Hybrid", ["D8_rev"]),
            ("D8_Neural_minus_IntN", "Neural+Hybrid", "IntN+Rule", ["D8_fwd", "D8_rev"]),
            ("D2_Neural_minus_IntN", "Neural+Hybrid", "IntN+Rule", ["D2"]),
            ("D8_LexStrict_minus_IntN", "LexStrict+Hybrid", "IntN+Rule", ["D8_fwd", "D8_rev"])]
    for name, ma, mb, conds in prim:
        res, common, present = boot_contrast(ma, mb, conds, cl_block)
        out["bootstrap"][name] = resmap(res)
        if name == "B_primary_D8_Neural_minus_LexStrict":
            resf, _, _ = boot_contrast(ma, mb, conds, block_fam)
            out["bootstrap"]["B_primary_D8_Neural_minus_LexStrict_family_cluster_sensitivity"] = resmap(resf)
    for meth in B_METHODS:
        v8 = block_vals(meth, ["D8_fwd", "D8_rev"]); v2 = block_vals(meth, ["D2"])
        pm = {m: {b: v8[m][b] - v2[m][b] for b in block_ids if b in v8[m] and b in v2[m]} for m in MODELS}
        res, common, present = boot_vals(pm, cl_block, "block")
        out["bootstrap"]["D8_minus_D2_%s" % meth] = resmap(res)
    for m in MODELS:
        for meth in B_METHODS:
            f = {(x["block_id"], x["cell"]): x for x in rows if x["model"] == m and x["method"] == meth and x["condition"] == "D8_fwd"}
            r = {(x["block_id"], x["cell"]): x for x in rows if x["model"] == m and x["method"] == meth and x["condition"] == "D8_rev"}
            ks = sorted(set(f) & set(r))
            if not ks:
                raise IntegrityError("empty order-effect matched set")
            flips = sum(1 for k in ks if f[k]["pred"] != r[k]["pred"])
            cf = sum(f[k]["correct"] for k in ks); cr = sum(r[k]["correct"] for k in ks)
            f10 = sum(1 for k in ks if f[k]["correct"] == 1 and r[k]["correct"] == 0)
            f01 = sum(1 for k in ks if f[k]["correct"] == 0 and r[k]["correct"] == 1)
            out["order_effects"]["%s|%s" % (m, meth)] = {
                "n_matched": len(ks), "n_pred_flips": flips,
                "pred_flip_rate": flips / len(ks),
                "fwd_acc": cf / len(ks), "rev_acc": cr / len(ks),
                "fwd_only_correct": f10, "rev_only_correct": f01,
                "accuracy_abs_diff_pp": 100.0 * (cf - cr) / len(ks),
            }
    for m in MODELS:
        for meth in B_METHODS:
            for cond in CONDS:
                rr = [x for x in rows if x["model"] == m and x["method"] == meth and x["condition"] == cond]
                cells = collections.Counter((x["block_id"], x["cell"]) for x in rr)
                byb = collections.defaultdict(set)
                for x in rr:
                    byb[x["block_id"]].add(x["cell"])
                pos = sum(1 for x in rr if x["gold"] == "Supported"); neg = len(rr) - pos
                mb = b_metrics_block(rr)
                out["completeness"]["%s|%s|%s" % (m, meth, cond)] = {
                    "rows": len(rr), "n_unique_block_cell": len(cells), "n_blocks": len(byb),
                    "n_pos": pos, "n_neg": neg, "n_pairs": mb["n_pairs"],
                    "n_horiz_pairs": mb["horiz_pair_n"], "n_four_cell_blocks": mb["four_cell_n"],
                    "complete": int(len(rr) == 200 and len(cells) == 200 and all(v == 1 for v in cells.values())
                                    and len(byb) == 50 and all(v == {"PX", "QX", "PY", "QY"} for v in byb.values())
                                    and pos == 100 and neg == 100 and mb["n_pairs"] == 100
                                    and mb["horiz_pair_n"] == 100 and mb["four_cell_n"] == 50),
                }
    out["shortcut"] = compute_shortcut(items, keys)
    return out


def compute_B_counts(rows, blocks):
    nd = {}
    for c in CONDS:
        nd[c] = sum(1 for x in rows if x["model"] == MODELS[0] and x["method"] == B_METHODS[0] and x["condition"] == c)
    return {"n_rows": len(rows), "n_blocks": len(blocks),
            "n_families": len(set(b["family_anon"] for b in blocks)),
            "n_endpoints_per_condition": nd,
            "n_cells": len(set((x["model"], x["method"], x["condition"]) for x in rows)),
            "completeness_failures": 0}


def compute_holm(A_out, B_out):
    pA = A_out["contrasts"]["Neural_minus_Alias|H2|perturbed"]["sign_flip_p"]
    pB = B_out["bootstrap"]["B_primary_D8_Neural_minus_LexStrict"]["sign_flip_p"]
    ps = {"A_primary": pA, "B_primary": pB}
    return {"m": 2, "raw_p": ps, "adjusted_p": holm_m2(ps)}


# ---------------------------------------------------------------- Q1
def compute_q1(rows):
    cells = {}
    by_key = collections.defaultdict(list)
    for r in rows:
        by_key[(r["model"], r["method"], r["condition"])].append(r)
    for (m, meth, cond), rr in sorted(by_key.items()):
        if len(rr) != 200:
            raise IntegrityError("Q1 cell rows !=200")
        neg = [r for r in rr if r["label_arm"] == "negative"]
        pos = [r for r in rr if r["label_arm"] == "positive"]
        if len(neg) != 100 or len(pos) != 100:
            raise IntegrityError("Q1 pos/neg !=100")
        pairs = collections.defaultdict(list)
        for r in rr:
            pairs[(r["block_id"], r["evidence"])].append(r["cell"])
        if len(pairs) != 100 or any(sorted(v) not in (["PX", "QX"], ["PY", "QY"]) for v in pairs.values()):
            raise IntegrityError("Q1 pair layout invalid")
        def g_ok(r):
            return r["label_arm"] == "negative" and r["gold_vector_len"] == r["n_docs"] and r["gold_applies_n"] == 0
        def j_ok(r):
            return (r["diag_vector_len"] == r["n_docs"] and r["diag_invalid_count"] == 0
                    and r["diag_none_count"] == 0 and r["diag_yes_count"] == 0 and r["diag_no_count"] == r["n_docs"])
        gset = [r for r in neg if g_ok(r)]
        jset = [r for r in neg if j_ok(r)]
        gv = [r for r in gset if r["pred"] == "Supported"]
        vset = [r for r in jset if r["pred"] == "Supported"]
        if not (0 <= len(gv) <= len(gset)) or not (0 <= len(vset) <= len(jset)):
            raise IntegrityError("Q1 numerator exceeds denominator")
        if len(gset) == 0 and len(gv) != 0:
            raise IntegrityError("Q1 G zero denominator nonzero numerator")
        if len(jset) == 0 and len(vset) != 0:
            raise IntegrityError("Q1 J zero denominator nonzero numerator")
        junknown = sum(1 for r in jset if r["unknown"] == 1)
        jvalid = len(jset) - junknown
        # old code: sum(papp=="No") == n_docs; equivalent to diag_no_count == n_docs
        oldj = [r for r in neg if r["diag_no_count"] == r["n_docs"]]
        oldv = [r for r in oldj if r["pred"] == "Supported"]
        old_rate = (len(oldv) / len(oldj)) if oldj else "NA"
        cells["%s|%s|%s" % (m, meth, cond)] = {
            "n_endpoints": len(rr), "n_pairs": len(pairs), "n_pos": len(pos), "n_neg": len(neg),
            "G": len(gset), "G_viol": len(gv), "G_rate": (len(gv) / len(gset)) if gset else "NA",
            "G_unknown": sum(1 for r in gset if r["unknown"] == 1),
            "J": len(jset), "J_viol_V": len(vset), "V_over_J": (len(vset) / len(jset)) if jset else "NA",
            "J_unknown": junknown, "J_valid_answers": jvalid,
            "V_over_J_valid_answers": (len(vset) / jvalid) if jvalid else "NA",
            "V_unknown": sum(1 for r in vset if r["unknown"] == 1),
            "old_neg_all_no_judged_n": len(oldj), "old_default_rule_violation_n": len(oldv),
            "old_default_rule_violation_rate": old_rate,
            "diff_J_vs_old": len(jset) - len(oldj), "diff_V_vs_old": len(vset) - len(oldv),
            "applies_none_tokens": sum(r["diag_none_count"] for r in neg),
            "extraction_complete_all_n": sum(1 for r in neg if r["extraction_complete_all"] == 1),
            "unknown_n": sum(1 for r in rr if r["unknown"] == 1),
            "hit_budget_n": sum(1 for r in rr if r["hit_budget"] == 1),
        }
    def agg(keys):
        rr = [cells[k] for k in keys]
        J = sum(c["J"] for c in rr); V = sum(c["J_viol_V"] for c in rr)
        ju = sum(c["J_unknown"] for c in rr); g = sum(c["G"] for c in rr); gv = sum(c["G_viol"] for c in rr)
        oldj = sum(c["old_neg_all_no_judged_n"] for c in rr); oldv = sum(c["old_default_rule_violation_n"] for c in rr)
        valid_cells = [c for c in rr if c["J"] > 0]
        if g == 0 and gv != 0:
            raise IntegrityError("Q1 aggregate G denom illegal")
        if J == 0 and V != 0:
            raise IntegrityError("Q1 aggregate J denom illegal")
        return {
            "n_cells": len(rr), "G": g, "G_viol": gv, "G_rate": (gv / g) if g else "NA",
            "J": J, "V": V, "V_over_J": (V / J) if J else "NA",
            "J_unknown": ju, "J_valid_answers": J - ju,
            "V_over_J_valid_answers": (V / (J - ju)) if (J - ju) else "NA",
            "macro_mean_rate_over_valid_cells": (sum(c["J_viol_V"] / c["J"] for c in valid_cells) / len(valid_cells)) if valid_cells else "NA",
            "n_valid_cells_J_gt_0": len(valid_cells), "n_nonzero_V_cells": sum(1 for c in rr if c["J_viol_V"] > 0),
            "old_J": oldj, "old_V": oldv,
            "old_pooled_rate": (oldv / oldj) if oldj else "NA",
            "diff_J": J - oldj, "diff_V": V - oldv,
        }
    rec = {}
    allkeys = list(cells.keys())
    for cond in CONDS:
        rec["condition|%s" % cond] = agg(["%s|%s|%s" % (m, meth, cond) for m in MODELS for meth in B_METHODS])
    for m in MODELS:
        rec["config|%s" % m] = agg(["%s|%s|%s" % (m, meth, cond) for meth in B_METHODS for cond in CONDS])
    for meth in B_METHODS:
        rec["method|%s" % meth] = agg(["%s|%s|%s" % (m, meth, cond) for m in MODELS for cond in CONDS])
    rec["total|all_90_atomic_cells"] = agg(allkeys)
    return {"cells": cells, "reconciliation": rec}


# ---------------------------------------------------------------- Q2
def _pair_estimates(rows, order, ma, mb, subset_classes, kind, alias_version):
    """Generic variant-dedup parent-equal config-equal contrast using c1_min fields.
    alias_version selects column set for method 'AliasStrict+Hybrid' vs frozen AliasLexStrict."""
    idx = {}
    for r in rows:
        idx[(r["model"], r["method"], r["item"])] = r
    # PV from Neural rows
    pv = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows:
        if r["method"] == "Neural+Hybrid":
            pv[r["parent"]][r["variant"]][r["item"]] = r["c1_class"]
    def val(m, method, item, endpoint):
        if method == "AliasStrict+Hybrid":
            r = idx.get((m, "AliasLexStrict+Hybrid", item))
            if r is None:
                raise IntegrityError("missing alias row for strict sensitivity")
            return r["strict_alias_pert_pair_correct"] if endpoint == "pert" else r["strict_alias_orig_pair_correct"]
        r = idx.get((m, method, item))
        if r is None:
            raise IntegrityError("missing row for pair estimate")
        if endpoint == "pert":
            return r["pert_pair_correct"]
        return r["orig_pair_correct"]
    per_model = []
    for m in MODELS:
        parent_vals = {}
        for p in sorted(pv.keys(), key=lambda z: okey(order, "parent", z)):
            vvals = []
            for vk in sorted(pv[p].keys(), key=lambda z: okey(order, "variant", z)):
                items = [it for it, cl in pv[p][vk].items() if cl in subset_classes]
                if not items:
                    continue
                ds = []
                for it in sorted(items):
                    a_p = val(m, ma, it, "pert"); b_p = val(m, mb, it, "pert")
                    a_o = val(m, ma, it, "orig"); b_o = val(m, mb, it, "orig")
                    if None in (a_p, b_p, a_o, b_o):
                        continue
                    if kind == "pert":
                        ds.append(int(a_p) - int(b_p))
                    elif kind == "orig":
                        ds.append(int(a_o) - int(b_o))
                    elif kind == "did":
                        ds.append((int(a_p) - int(b_p)) - (int(a_o) - int(b_o)))
                    else:
                        raise ValueError(kind)
                if ds:
                    vvals.append(sum(ds) / len(ds))
            if vvals:
                parent_vals[p] = sum(vvals) / len(vvals)
        if parent_vals:
            per_model.append(sum(parent_vals.values()) / len(parent_vals))
    if not per_model:
        raise IntegrityError("empty Q2 sensitivity support")
    return 100.0 * float(np.mean(per_model))


def compute_q2(c1rows, gate_rows, order=None):
    # gate counts
    gate_out = {}
    for clsname, f in (("all_classes", None), ("H1", 1), ("H2", 2), ("H5", 5)):
        sub = [g for g in gate_rows if f is None or g["c1_class"] == f]
        def cnt(fn):
            return sum(1 for g in sub if fn(g))
        gate_out[clsname] = {
            "n_docs": len(sub), "old_strict_n": cnt(lambda g: g["old_strict"] == 1),
            "alias_strict_n": cnt(lambda g: g["alias_strict"] == 1),
            "old_tp": cnt(lambda g: g["old_strict"] == 1 and g["gold_doc_bound"] == 1),
            "old_fp": cnt(lambda g: g["old_strict"] == 1 and g["gold_doc_bound"] == 0),
            "old_fn": cnt(lambda g: g["old_strict"] == 0 and g["gold_doc_bound"] == 1),
            "old_tn": cnt(lambda g: g["old_strict"] == 0 and g["gold_doc_bound"] == 0),
            "alias_tp": cnt(lambda g: g["alias_strict"] == 1 and g["gold_doc_bound"] == 1),
            "alias_fp": cnt(lambda g: g["alias_strict"] == 1 and g["gold_doc_bound"] == 0),
            "alias_fn": cnt(lambda g: g["alias_strict"] == 0 and g["gold_doc_bound"] == 1),
            "alias_tn": cnt(lambda g: g["alias_strict"] == 0 and g["gold_doc_bound"] == 0),
            "n_new_hits": cnt(lambda g: g["old_strict"] == 0 and g["alias_strict"] == 1),
            "n_lost_hits": cnt(lambda g: g["old_strict"] == 1 and g["alias_strict"] == 0),
        }
    gate_out["old_strict_n"] = gate_out["all_classes"]["old_strict_n"]
    gate_out["alias_strict_n"] = gate_out["all_classes"]["alias_strict_n"]
    gate_out["reason_counts"] = dict(collections.Counter(g["reason"] for g in gate_rows))
    new_hits = [g for g in gate_rows if g["old_strict"] == 0 and g["alias_strict"] == 1]
    if len(new_hits) != 77:
        raise IntegrityError("new hits !=77: %d" % len(new_hits))
    strict_total = sum(1 for g in gate_rows if g["alias_strict_same_gene"] == 1)
    new_kept = sum(1 for g in new_hits if g["alias_strict_same_gene"] == 1)
    new_revert = len(new_hits) - new_kept
    old_preserved = sum(1 for g in gate_rows if g["old_strict"] == 1 and g["alias_strict_same_gene"] == 1)
    strict_status = collections.Counter("same_gene_visible_unique_kept" if g["alias_strict_same_gene"] == 1
                                        else "global_unique_only_gene_not_visible_revert" for g in new_hits)
    path_counts = collections.Counter()
    multi = collections.Counter()
    for g in new_hits:
        if g["hit_before_substr"] == 1:
            path_counts["changed_term_before_short_alias_of_same_canonical_vid"] += 1
        elif g["hit_after_substr"] == 1:
            path_counts["changed_term_after_hgvs_or_canonical"] += 1
        else:
            path_counts["other_unchanged_term_or_reverse_index"] += 1
        if g["hit_after_substr"] == 1:
            multi["after_substring_of_norm"] += 1
        if g["hit_global_unique"] == 1:
            multi["global_unique"] += 1
        if g["hit_before_substr"] == 1:
            multi["before_substring_of_norm"] += 1
    sens = {}
    for sname, cls in CLASSES.items():
        for av in ("AliasLexStrict+Hybrid", "AliasStrict+Hybrid"):
            pval = _pair_estimates(c1rows, order, "Neural+Hybrid", av, cls, "pert", av)
            dval = _pair_estimates(c1rows, order, "Neural+Hybrid", av, cls, "did", av)
            sens["%s|%s|perturbed|Neural_minus_Alias" % (sname, av)] = pval
            sens["%s|%s|perturbed_minus_original|new_interaction_DiD" % (sname, av)] = dval
    alias_rows = [r for r in c1rows if r["method"] == "AliasLexStrict+Hybrid"]
    if len(alias_rows) != 1830:
        raise IntegrityError("alias rows !=1830")
    missing = sum(1 for r in alias_rows if r["strict_alias_new_correct"] is None)
    src_counts = collections.Counter(r["strict_alias_src"] for r in alias_rows)
    changed_route = sum(r["strict_alias_changed_route"] or 0 for r in alias_rows)
    if missing != 0:
        raise IntegrityError("strict sensitivity has missing rows")
    return {"gate": gate_out, "strict_same_gene": {
                "total_same_gene_kept": strict_total, "new_kept": new_kept, "new_revert": new_revert,
                "old_strict_preserved": old_preserved,
                "strict_status_counts": dict(strict_status)},
            "path": {"primary_path_counts": dict(path_counts), "multi_label_counts": dict(multi)},
            "sensitivity": sens,
            "route": {"changed_route_n": changed_route, "src_counts": dict(src_counts),
                      "missing_no_inference_n": missing, "n_rows": len(alias_rows)}}


# ---------------------------------------------------------------- Q3
def _d2_index(d2rows):
    idx = {(r["model"], r["endpoint_anon"]): r for r in d2rows}
    pairs = collections.defaultdict(dict)
    for r in d2rows:
        pairs[(r["model"], r["parent"])][r["endpoint"]] = r
    pair_stats = {}
    for k, d in pairs.items():
        if set(d.keys()) != {"positive", "negative"}:
            raise IntegrityError("d2 pair missing side")
        rr = list(d.values())
        po = int(all(x["pred_orig"] == x["gold"] for x in rr))
        pr = int(all(x["pred_replay"] == x["gold"] for x in rr))
        pd = int(all(x["pred_discrete_replay"] == x["gold"] for x in rr))
        for x in rr:
            pair_stats[(x["model"], x["endpoint_anon"])] = {"pair_orig": po, "pair_replay": pr, "pair_disc": pd}
    return idx, pair_stats, pairs


def compute_q3(c1rows, d2rows, order=None):
    idx, pair_stats, pairs = _d2_index(d2rows)
    def pair_of(r, key):
        ps = pair_stats.get((r["model"], r["endpoint_anon"]))
        if ps is None:
            raise IntegrityError("missing d2 pair stats")
        return ps[key]
    counts = collections.Counter()
    mismatch_by_model = collections.Counter()
    stage2_counts = collections.Counter()
    tau_by_model = {}
    pair_changed_ep_rows = 0; pair_changed_pairs = 0
    disc_pair_changed_ep_rows = 0; disc_pair_changed_pairs = 0
    for r in d2rows:
        co = int(r["pred_orig"] == r["gold"]); cr = int(r["pred_replay"] == r["gold"])
        cd = int(r["pred_discrete_replay"] == r["gold"])
        mismatch = int(r["pred_orig"] != r["pred_replay"])
        if mismatch:
            counts["mismatch"] += 1; mismatch_by_model[r["model"]] += 1
        counts["pred_changed"] += mismatch
        counts["correct_changed"] += int(co != cr)
        kc = json.loads(r["kept_reported"]) != json.loads(r["kept_continuous"])
        counts["kept_changed"] += int(kc)
        kd = json.loads(r["kept_discrete_yesno"]) != json.loads(r["kept_continuous"])
        counts["d2_discrete_kept_changed"] += int(kd)
        counts["d2_discrete_pred_changed"] += int(r["pred_discrete_replay"] != r["pred_orig"])
        counts["d2_discrete_correct_changed"] += int(cd != co)
        counts["mixed_gate"] += int(r["gate_type_orig"] != r["gate_type_perturbed"])
        counts["mixed_stage2_cache_version"] += mismatch
        stage2_counts[r["stage2_cache_orig"]] += 1
        tau_by_model.setdefault(r["model"], set()).add(r["tau"])
    for (m, p), d in pairs.items():
        rr = list(d.values())
        po = int(all(x["pred_orig"] == x["gold"] for x in rr))
        pr = int(all(x["pred_replay"] == x["gold"] for x in rr))
        pd = int(all(x["pred_discrete_replay"] == x["gold"] for x in rr))
        if po != pr:
            pair_changed_pairs += 1; pair_changed_ep_rows += 2
        if po != pd:
            disc_pair_changed_pairs += 1; disc_pair_changed_ep_rows += 2
    counts["pair_changed_unique_pairs"] = pair_changed_pairs
    counts["pair_changed_endpoint_rows"] = pair_changed_ep_rows
    counts["d2_discrete_pair_changed_unique_pairs"] = disc_pair_changed_pairs
    counts["d2_discrete_pair_changed_endpoint_rows"] = disc_pair_changed_ep_rows
    # C1 Neural discrete counts and cross-check with D2 pair stats
    neural = [r for r in c1rows if r["method"] == "Neural+Hybrid"]
    if len(neural) != 1830:
        raise IntegrityError("Neural rows !=1830")
    counts["c1_discrete_kept_changed"] = sum(r["p55_disc_kept_changed"] or 0 for r in neural)
    counts["c1_discrete_pred_changed"] = sum(r["p55_disc_pred_changed"] or 0 for r in neural)
    counts["c1_discrete_correct_changed"] = sum(r["p55_disc_correct_changed"] or 0 for r in neural)
    pert_pair_changed = 0
    for r in neural:
        if r["p55_disc_new_correct"] is None:
            raise IntegrityError("missing neural discrete replay bit")
        ru = idx.get((r["model"], r["unchanged_endpoint"]))
        if ru is None:
            raise IntegrityError("missing unchanged endpoint for C1 Neural")
        unch_ok = int(ru["pred_discrete_replay"] == ru["gold"])
        pair_disc = int(r["p55_disc_new_correct"] and unch_ok)
        pert_pair_changed += int(pair_disc != r["pert_pair_correct"])
        # cross-check historical orig pair vs D2 pair orig
        ps = pair_stats[(r["model"], r["orig_endpoint"])]
        if ps["pair_orig"] != r["orig_pair_correct"]:
            raise IntegrityError("C1 Neural orig_pair != D2 pair_orig")
    counts["c1_discrete_pert_pair_changed"] = pert_pair_changed
    counts["n_rows"] = len(d2rows)
    counts["n_endpoints_per_model"] = {m: sum(1 for r in d2rows if r["model"] == m) for m in MODELS}
    counts["n_parents"] = len(set(r["parent"] for r in d2rows))
    counts["n_pairs"] = len(pairs)
    counts["n_models"] = len(set(r["model"] for r in d2rows))
    counts["stage2_cache_counts"] = dict(stage2_counts)
    counts["mismatch_by_model"] = {m: mismatch_by_model.get(m, 0) for m in MODELS}
    counts["tau_by_model"] = {m: sorted(tau_by_model.get(m, set())) for m in MODELS}
    if any(len(v) != 1 for v in tau_by_model.values()):
        raise IntegrityError("tau not unique per model")
    counts["tau_by_model"] = {m: next(iter(tau_by_model[m])) for m in MODELS}
    alias_rows = [r for r in c1rows if r["method"] == "AliasLexStrict+Hybrid"]
    counts["support_size"] = len(c1rows) + len(alias_rows)
    counts["missing_no_inference"] = sum(1 for r in alias_rows if r["strict_alias_new_correct"] is None)

    def get_pair(row, method, variant, endpoint):
        # method is Neural+Hybrid or alias version (AliasLexStrict+Hybrid / AliasStrict+Hybrid)
        if method == "Neural+Hybrid":
            if variant == "hist":
                return row["pert_pair_correct"] if endpoint == "pert" else row["orig_pair_correct"]
            if variant == "base":
                if endpoint == "pert":
                    return row["pert_pair_correct"]
                return pair_stats[(row["model"], row["orig_endpoint"])]["pair_replay"]
            if variant == "disc":
                if endpoint == "orig":
                    return pair_stats[(row["model"], row["orig_endpoint"])]["pair_disc"]
                ru = idx[(row["model"], row["unchanged_endpoint"])]
                unch_ok = int(ru["pred_discrete_replay"] == ru["gold"])
                return int(bool(row["p55_disc_new_correct"]) and bool(unch_ok))
        if method == "AliasStrict+Hybrid":
            return row["strict_alias_pert_pair_correct"] if endpoint == "pert" else row["strict_alias_orig_pair_correct"]
        if method == "AliasLexStrict+Hybrid":
            return row["pert_pair_correct"] if endpoint == "pert" else row["orig_pair_correct"]
        raise ValueError(method)

    def est(alias_version, variant, subset_classes, kind):
        # build PV from Neural rows
        neural_rows = [r for r in c1rows if r["method"] == "Neural+Hybrid"]
        pv = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in neural_rows:
            pv[r["parent"]][r["variant"]][r["item"]] = r["c1_class"]
        idxn = {(r["model"], r["item"]): r for r in neural_rows}
        idxa = {(r["model"], r["item"]): r for r in alias_rows}
        per_model = []
        for m in MODELS:
            pvals = {}
            for p in sorted(pv.keys(), key=lambda z: okey(order, "parent", z)):
                vvals = []
                for vk in sorted(pv[p].keys(), key=lambda z: okey(order, "variant", z)):
                    items = [it for it, cl in pv[p][vk].items() if cl in subset_classes]
                    if not items:
                        continue
                    ds = []
                    for it in sorted(items):
                        rn = idxn[(m, it)]; ra = idxa[(m, it)]
                        if alias_version == "AliasStrict+Hybrid":
                            a_p = get_pair(rn, "Neural+Hybrid", variant, "pert")
                            a_o = get_pair(rn, "Neural+Hybrid", variant, "orig")
                            b_p = get_pair(ra, "AliasStrict+Hybrid", variant, "pert")
                            b_o = get_pair(ra, "AliasStrict+Hybrid", variant, "orig")
                        else:
                            a_p = get_pair(rn, "Neural+Hybrid", variant, "pert")
                            a_o = get_pair(rn, "Neural+Hybrid", variant, "orig")
                            b_p = get_pair(ra, "AliasLexStrict+Hybrid", variant, "pert")
                            b_o = get_pair(ra, "AliasLexStrict+Hybrid", variant, "orig")
                        if None in (a_p, a_o, b_p, b_o):
                            raise IntegrityError("missing Q3 sensitivity pair bit")
                        if kind == "pert":
                            ds.append(int(a_p) - int(b_p))
                        elif kind == "orig":
                            ds.append(int(a_o) - int(b_o))
                        elif kind == "did":
                            ds.append((int(a_p) - int(b_p)) - (int(a_o) - int(b_o)))
                        else:
                            raise ValueError(kind)
                    if ds:
                        vvals.append(sum(ds) / len(ds))
                if vvals:
                    pvals[p] = sum(vvals) / len(vvals)
            if pvals:
                per_model.append(sum(pvals.values()) / len(pvals))
        if not per_model:
            raise IntegrityError("empty Q3 sensitivity support")
        return 100.0 * float(np.mean(per_model))

    sens = {}
    for sname, cls in CLASSES.items():
        for av in ("AliasLexStrict+Hybrid", "AliasStrict+Hybrid"):
            rec = {"subset": sname, "alias_version": av, "contrast": "Neural_minus_Alias"}
            for variant, pref in (("hist", "historical_continuous"), ("base", "p54_base_rule_replay"),
                                  ("disc", "discrete_gate_replay")):
                rec[pref + "_pert_pp"] = est(av, variant, cls, "pert")
                rec[pref + "_orig_pp"] = est(av, variant, cls, "orig")
                rec[pref + "_did_pp"] = est(av, variant, cls, "did")
            sens["%s|%s" % (sname, av)] = rec
    return {"counts": dict(counts), "sensitivity": sens}


# ---------------------------------------------------------------- Q4
def b_primary_boot(rows, order=None, flip_main=False):
    rr = [dict(r) for r in rows]
    if flip_main:
        mains = [r for r in rr if r["dup_main_contrast"] == 1]
        if len(mains) != 1:
            raise IntegrityError("main duplicate row count %d != 1" % len(mains))
        t = mains[0]
        if t["correct"] != 1:
            raise IntegrityError("main duplicate row expected correct=1")
        t["correct"] = 0
        t["pred"] = "Supported" if t["gold"] == "Unsupported" else "Unsupported"
    pct = {}
    for cond in ("D8_fwd", "D8_rev"):
        by = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in rr:
            if r["condition"] != cond:
                continue
            by[(r["model"], r["method"], r["block_id"], r["evidence"])][r["cell"]] = r
        pc = {}
        for (m, meth, b, ev), d in by.items():
            need = ("PX", "QX") if ev == "X" else ("PY", "QY")
            if not all(c in d for c in need):
                continue
            r1, r2 = d[need[0]], d[need[1]]
            pc.setdefault((m, meth), {}).setdefault(b, []).append(int(r1["correct"] and r2["correct"]))
        pct[cond] = pc
    blocks = sorted(set(r["block_id"] for r in rr), key=lambda z: okey(order, "block", z))
    def bvals(method):
        out = {m: {} for m in MODELS}
        for m in MODELS:
            for b in blocks:
                vals = []
                for c in ("D8_fwd", "D8_rev"):
                    vals.extend(pct[c].get((m, method), {}).get(b, []))
                if vals:
                    out[m][b] = sum(vals) / len(vals)
        return out
    va, vb = bvals("Neural+Hybrid"), bvals("LexStrict+Hybrid")
    pm = {m: {b: va[m][b] - vb[m][b] for b in blocks if b in va[m] and b in vb[m]} for m in MODELS}
    common = set(pm[MODELS[0]])
    for m in MODELS[1:]:
        common &= set(pm[m])
    common = sorted(common, key=lambda b: okey(order, "block", b))
    if not common:
        raise IntegrityError("empty B primary support")
    contribs = [{b: pm[m][b] for b in common} for m in MODELS]
    cl = {b: b for b in blocks}
    present = sorted(set(cl[b] for b in common), key=lambda c: okey(order, "block", c))
    res = boot_ratio(contribs, cl, present, wmat=make_wmat(len(present), B_DEFAULT, SEED_DEFAULT), scale=100.0)
    out = resmap_full(res)
    out["n_blocks_common"] = len(common)
    out["zero_diff_units"] = int(sum(1 for m in MODELS for b in common if abs(pm[m][b]) < 1e-15))
    return out


def resmap_full(res):
    return {
        "estimate_pp": res["point"], "ci_low_pp": res["ci_low"], "ci_high_pp": res["ci_high"],
        "cluster_equal_pp": res["cluster_equal"], "loo_min_pp": res["loo_min"], "loo_max_pp": res["loo_max"],
        "sign_flip_p": res["p_signflip"], "n_perm": res["nperm"], "perm_mode": res["perm_mode"],
        "n_clusters": res["n_clusters"], "effective_clusters": res["effective_clusters"],
        "n_valid_boot": res["n_valid_boot"], "n_invalid_boot": res["n_invalid_boot"],
        "n_blocks_common": res.get("n_blocks_common"),
        "zero_diff_units": res.get("zero_diff_units"),
    }


def compute_q4(rows, order=None):
    aff = [r for r in rows if r["dup_incident_affected"] == 1]
    if len(aff) != 5:
        raise IntegrityError("duplicate affected rows %d != 5" % len(aff))
    keys = sorted(set(r["dup_key_anon"] for r in aff if r["dup_key_anon"]))
    if len(keys) != 4:
        raise IntegrityError("duplicate key count %d != 4" % len(keys))
    groups = collections.Counter(r["dup_key_anon"] for r in aff)
    mains = [r for r in aff if r["dup_main_contrast"] == 1]
    if len(mains) != 1:
        raise IntegrityError("duplicate main contrast rows %d != 1" % len(mains))
    # total pair units in main comparison (6 configs x 2 orders x 100 pairs)
    n_units = len(MODELS) * 2 * 100
    # verify completeness of D8 pair grid and at most one unit per affected row
    pair_units = set()
    for r in rows:
        if r["condition"] in ("D8_fwd", "D8_rev"):
            pair_units.add((r["model"], r["method"], r["condition"], r["block_id"], r["evidence"]))
    if len(pair_units) != 6000:
        raise IntegrityError("D8 pair units %d != 6000" % len(pair_units))
    aff_units = set((r["model"], r["method"], r["condition"], r["block_id"], r["evidence"]) for r in aff)
    main_units = set((r["model"], r["method"], r["condition"], r["block_id"], r["evidence"]) for r in mains)
    if len(main_units) != 1 or len(aff_units) < 5:
        raise IntegrityError("affected unit mapping invalid")
    bound_general = 100.0 * len(aff) / n_units
    bound_tight = 100.0 * len(mains) / n_units
    actual = b_primary_boot(rows, order, flip_main=False)
    worst = b_primary_boot(rows, order, flip_main=True)
    return {"counts": {"n_keys": len(keys), "n_affected_rows": len(aff),
                       "n_main_contrast_rows": len(mains), "n_units": n_units,
                       "group_sizes": dict(sorted(groups.items())),
                       "distinct_affected_units": len(aff_units),
                       "distinct_main_units": len(main_units),
                       "bound_general_pp": bound_general, "bound_tight_pp": bound_tight},
            "actual": actual, "worst": worst}


# ---------------------------------------------------------------- compare / CLI
def compare(expected, computed, path, diffs, stats, tol_hist, tol_new, mode):
    if isinstance(expected, dict):
        if not isinstance(computed, dict):
            diffs.append("%s: expected dict, got %s" % (path, type(computed).__name__))
            return
        ek = set(expected.keys()); ck = set(computed.keys())
        for k in sorted(ek - ck):
            diffs.append("%s.%s: missing in recomputation" % (path, k))
        for k in sorted(ck - ek):
            diffs.append("%s.%s: extra key in recomputation" % (path, k))
        for k in sorted(ek & ck):
            compare(expected[k], computed[k], ("%s.%s" % (path, k)) if path else k, diffs, stats, tol_hist, tol_new, mode)
        return
    if isinstance(expected, list):
        if not isinstance(computed, list) or len(expected) != len(computed):
            diffs.append("%s: list type/length mismatch" % path)
            return
        for i, (a, b) in enumerate(zip(expected, computed)):
            compare(a, b, "%s[%d]" % (path, i), diffs, stats, tol_hist, tol_new, mode)
        return
    stats["n"] += 1
    if isinstance(expected, str):
        if expected in ("NaN", "-NaN"):
            if isinstance(computed, float) and math.isnan(computed):
                stats["ok"] += 1
            else:
                diffs.append("%s: expected NaN got %r" % (path, computed))
            return
        if expected == "Infinity":
            if isinstance(computed, float) and math.isinf(computed) and computed > 0:
                stats["ok"] += 1
            else:
                diffs.append("%s: expected Infinity got %r" % (path, computed))
            return
        if expected == "-Infinity":
            if isinstance(computed, float) and math.isinf(computed) and computed < 0:
                stats["ok"] += 1
            else:
                diffs.append("%s: expected -Infinity got %r" % (path, computed))
            return
        if expected == computed:
            stats["ok"] += 1
        else:
            diffs.append("%s: expected %r got %r" % (path, expected, computed))
        return
    if isinstance(expected, bool):
        if computed is expected or (isinstance(computed, (bool, int)) and bool(computed) == expected):
            stats["ok"] += 1
        else:
            diffs.append("%s: expected %r got %r" % (path, expected, computed))
        return
    if isinstance(expected, int) and not isinstance(expected, bool):
        if isinstance(computed, (int, np.integer)) and not isinstance(computed, bool) and int(computed) == expected:
            stats["ok"] += 1
        elif isinstance(computed, float) and computed.is_integer() and int(computed) == expected:
            stats["ok"] += 1
        else:
            diffs.append("%s: integer expected %d got %r" % (path, expected, computed))
        return
    if isinstance(expected, (int, float)):
        if not isinstance(computed, (int, float, np.floating, np.integer)):
            diffs.append("%s: number expected %r got %r" % (path, expected, computed))
            return
        tol = tol_hist if mode == "historical" else tol_new
        diff = abs(float(expected) - float(computed))
        if diff <= tol + 1e-12 * max(1.0, abs(float(expected))):
            stats["ok"] += 1
        else:
            diffs.append("%s: expected %r got %r absdiff=%.3e tol=%.1e" % (path, expected, computed, diff, tol))
        return
    if expected != computed:
        diffs.append("%s: expected %r got %r" % (path, expected, computed))
    else:
        stats["ok"] += 1


def pick(d, fields):
    return {k: d[k] for k in fields if k in d}


def compare_fields(exp_dict, comp_dict, fields, path, diffs, stats, tol_hist, tol_new, mode):
    sub_e = {}
    sub_c = {}
    for k, v in exp_dict.items():
        if isinstance(v, dict):
            sub_e[k] = pick(v, fields)
        else:
            sub_e[k] = v
    for k, v in comp_dict.items():
        if isinstance(v, dict):
            sub_c[k] = pick(v, fields)
        else:
            sub_c[k] = v
    compare(sub_e, sub_c, path, diffs, stats, tol_hist, tol_new, mode)


def check_manifest(root):
    mp = Path(root) / "MANIFEST_SHA256.txt"
    errs = []
    if not mp.is_file():
        return ["MANIFEST_SHA256.txt missing"]
    listed = {}
    for line in mp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errs.append("bad manifest line: " + line); continue
        h, rel = parts[0].strip(), parts[1].strip().lstrip("*")
        if rel in listed:
            errs.append("duplicate manifest entry: " + rel)
        listed[rel] = h
    actual = {}
    import hashlib
    for p in sorted(Path(root).rglob("*")):
        if p.is_symlink():
            errs.append("symlink in package: " + str(p.relative_to(root))); continue
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if rel == "MANIFEST_SHA256.txt":
                continue
            if rel.startswith(".") or "/." in rel:
                errs.append("hidden file in package: " + rel)
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            actual[rel] = h
    for rel in sorted(set(actual) - set(listed)):
        errs.append("file not in manifest: " + rel)
    for rel in sorted(set(listed) - set(actual)):
        errs.append("manifest lists nonexistent file: " + rel)
    for rel in sorted(set(listed) & set(actual)):
        if listed[rel] != actual[rel]:
            errs.append("hash mismatch: " + rel)
    return errs


# ================================================================ verify CLI
def _vrun():
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args()
    only = set(x.strip() for x in args.only.split(",") if x.strip())
    all_sections = ["manifest", "integrity", "hist_c1", "c3_hist", "a", "b", "shortcut", "holm",
                    "q1", "q2", "q3", "q4"]
    if args.all or not only:
        only = set(all_sections)
    root = Path(__file__).resolve().parent
    expected = json.load(open(root / "expected_results.json", encoding="utf-8"))
    anon_ref = json.load(open(root / "expected_results_anonymous_resampled.json", encoding="utf-8"))
    tol_hist = float(expected["tolerances"]["historical"])
    tol_new = float(expected["tolerances"]["new_unrounded"])
    print("[verify] root=%s numpy=%s historical_tol=%g new_tol=%g" % (root.name, np.__version__, tol_hist, tol_new))
    total = {"n": 0, "ok": 0}
    all_diffs = []
    sections = {}

    def run_section(name, exp, comp, mode):
        st = {"n": 0, "ok": 0}; diffs = []
        compare(exp, comp, name, diffs, st, tol_hist, tol_new, mode)
        total["n"] += st["n"]; total["ok"] += st["ok"]
        ok = len(diffs) == 0
        sections[name] = {"checks": st["n"], "passed": st["ok"], "diffs": len(diffs), "status": "PASS" if ok else "FAIL"}
        print("[verify] %s: checks=%d passed=%d diffs=%d -> %s" % (name, st["n"], st["ok"], len(diffs), "PASS" if ok else "FAIL"))
        for d in diffs[:25]:
            print("   DIFF", d)
        if len(diffs) > 25:
            print("   ... %d more diffs" % (len(diffs) - 25))
        all_diffs.extend([name + ": " + d for d in diffs])
        return ok

    if "manifest" in only:
        if args.skip_manifest:
            print("[verify] manifest: SKIPPED (--skip-manifest)")
        else:
            merr = check_manifest(root)
            ok = not merr
            sections["manifest"] = {"checks": 1, "passed": 1 if ok else 0, "diffs": len(merr),
                                    "status": "PASS" if ok else "FAIL"}
            print("[verify] manifest: %s (%d issues)" % ("PASS" if ok else "FAIL", len(merr)))
            for e in merr[:20]:
                print("   DIFF", e)
            all_diffs.extend(["manifest: " + e for e in merr])
    if "integrity" in only:
        try:
            info = integrity_checks(root)
            sections["integrity"] = {"checks": len(info), "passed": len(info), "diffs": 0, "status": "PASS"}
            print("[verify] integrity: PASS", info)
        except Exception as e:
            print("[verify] integrity: FAIL", repr(e))
            print("VERIFY_RESULT: FAIL")
            sys.exit(1)

    cache = {}

    def get_c1():
        if "c1" not in cache:
            cache["c1"] = load_c1(root)
        return cache["c1"]
    def get_gate():
        if "gate" not in cache:
            cache["gate"] = load_gate(root)
        return cache["gate"]
    def get_d2():
        if "d2" not in cache:
            cache["d2"] = load_d2(root)
        return cache["d2"]
    def get_p53():
        if "p53" not in cache:
            cache["p53"] = load_p53(root)
        return cache["p53"]
    def get_b():
        if "b" not in cache:
            cache["b"] = load_b(root)
        return cache["b"]
    def get_synth():
        if "synth" not in cache:
            cache["synth"] = load_synth(root)
        return cache["synth"]
    def get_A():
        if "A" not in cache:
            cache["A"], cache["A_counts"] = compute_A(get_c1(), get_gate())
        return cache["A"], cache["A_counts"]
    def get_B():
        if "B" not in cache:
            items, keys, blocks = get_synth()
            cache["B"] = compute_B(get_b(), blocks, items, keys)
            cache["B_counts"] = compute_B_counts(get_b(), blocks)
        return cache["B"], cache["B_counts"]

    if "hist_c1" in only:
        comp_hist = compute_historical_c1(get_c1())
        h = expected["historical_p53"]["historical_c1"]
        # compare invariants subset to historical 4dp anchors, full CI/p to anonymous reference
        st = {"n": 0, "ok": 0}; diffs = []
        compare_fields(h, comp_hist, ["estimate_pp", "sign_flip_p", "n_perm", "n_parents_common"],
                       "hist_c1_historical_invariants", diffs, st, tol_hist, tol_new, "historical")
        compare(anon_ref["historical_c1"], comp_hist, "hist_c1_anonymous_resampled", diffs, st, tol_hist, tol_new, "new")
        total["n"] += st["n"]; total["ok"] += st["ok"]
        ok = len(diffs) == 0
        sections["hist_c1"] = {"checks": st["n"], "passed": st["ok"], "diffs": len(diffs), "status": "PASS" if ok else "FAIL"}
        print("[verify] hist_c1: checks=%d passed=%d diffs=%d -> %s" % (st["n"], st["ok"], len(diffs), "PASS" if ok else "FAIL"))
        for d in diffs[:25]:
            print("   DIFF", d)
        all_diffs.extend(["hist_c1: " + d for d in diffs])

    if "c3_hist" in only:
        comp = compute_historical_c3(get_p53())
        run_section("c3_hist", expected["historical_p53"]["historical_c3"], comp, "historical")

    if "a" in only:
        A, Ac = get_A()
        run_section("a.anonymous_resampled", {"absolute": anon_ref["A"]["absolute"],
                                              "contrasts": anon_ref["A"]["contrasts"],
                                              "interactions": anon_ref["A"]["interactions"]},
                    {"absolute": A["absolute"], "contrasts": A["contrasts"], "interactions": A["interactions"]}, "new")
        if "a" in only:
            expA = expected["historical_p54"]["A"]
            f_abs = ["accuracy_pct", "cluster_equal_pp", "loo_min_pp", "loo_max_pp", "sign_flip_p", "n_perm",
                     "perm_mode", "n_clusters", "effective_clusters", "zero_diff_units", "n_parents_common", "n_configs"]
            f_con = ["estimate_pp", "cluster_equal_pp", "loo_min_pp", "loo_max_pp", "sign_flip_p", "n_perm",
                     "perm_mode", "n_clusters", "effective_clusters", "zero_diff_units", "n_parents_common"]
            st = {"n": 0, "ok": 0}; diffs = []
            compare_fields(expA["absolute"], A["absolute"], f_abs, "a.historical_invariants.absolute", diffs, st, tol_hist, tol_new, "new")
            compare_fields(expA["contrasts"], A["contrasts"], f_con, "a.historical_invariants.contrasts", diffs, st, tol_hist, tol_new, "new")
            compare_fields(expA["interactions"], A["interactions"], f_con, "a.historical_invariants.interactions", diffs, st, tol_hist, tol_new, "new")
            compare(expA["gate"], A["gate"], "a.historical.gate", diffs, st, tol_hist, tol_new, "new")
            compare(expA["two_way_flips"], A["two_way_flips"], "a.historical.two_way_flips", diffs, st, tol_hist, tol_new, "new")
            compare(expected["historical_p54"]["A_counts"], Ac, "a.historical.counts", diffs, st, tol_hist, tol_new, "new")
            total["n"] += st["n"]; total["ok"] += st["ok"]
            ok = len(diffs) == 0
            sections["a.invariants"] = {"checks": st["n"], "passed": st["ok"], "diffs": len(diffs), "status": "PASS" if ok else "FAIL"}
            print("[verify] a.invariants: checks=%d passed=%d diffs=%d -> %s" % (st["n"], st["ok"], len(diffs), "PASS" if ok else "FAIL"))
            for d in diffs[:25]:
                print("   DIFF", d)
            all_diffs.extend(["a.invariants: " + d for d in diffs])

    if "b" in only:
        B, Bc = get_B()
        st = {"n": 0, "ok": 0}; diffs = []
        expB = expected["historical_p54"]["B"]
        compare(expB["metrics_by_arm"], B["metrics_by_arm"], "b.historical.metrics_by_arm", diffs, st, tol_hist, tol_new, "new")
        compare(expB["order_effects"], B["order_effects"], "b.historical.order_effects", diffs, st, tol_hist, tol_new, "new")
        compare(expB["completeness"], B["completeness"], "b.historical.completeness", diffs, st, tol_hist, tol_new, "new")
        compare(expected["historical_p54"]["B_counts"], Bc, "b.historical.counts", diffs, st, tol_hist, tol_new, "new")
        fb = ["estimate_pp", "cluster_equal_pp", "loo_min_pp", "loo_max_pp", "n_perm", "perm_mode", "n_clusters",
              "effective_clusters", "n_blocks_common", "zero_diff_units"]
        compare_fields(expB["bootstrap"], B["bootstrap"], fb, "b.historical_invariants.bootstrap", diffs, st, tol_hist, tol_new, "new")
        compare(anon_ref["B"]["bootstrap"], B["bootstrap"], "b.anonymous_resampled.bootstrap", diffs, st, tol_hist, tol_new, "new")
        total["n"] += st["n"]; total["ok"] += st["ok"]
        ok = len(diffs) == 0
        sections["b"] = {"checks": st["n"], "passed": st["ok"], "diffs": len(diffs), "status": "PASS" if ok else "FAIL"}
        print("[verify] b: checks=%d passed=%d diffs=%d -> %s" % (st["n"], st["ok"], len(diffs), "PASS" if ok else "FAIL"))
        for d in diffs[:25]:
            print("   DIFF", d)
        all_diffs.extend(["b: " + d for d in diffs])

    if "shortcut" in only:
        items, keys, blocks = get_synth()
        sc = compute_shortcut(items, keys)
        run_section("shortcut", expected["historical_p54"]["B_shortcut"], sc, "new")

    if "holm" in only:
        A, Ac = get_A(); B, Bc = get_B()
        hm = compute_holm(A, B)
        run_section("holm.anonymous_resampled", anon_ref["holm"], hm, "new")
        if "holm" in only:
            st = {"n": 0, "ok": 0}; diffs = []
            compare({"A_primary": expected["historical_p54"]["holm"]["raw_p"]["A_primary"]},
                    {"A_primary": hm["raw_p"]["A_primary"]}, "holm.invariant_A_primary", diffs, st, tol_hist, tol_new, "new")
            total["n"] += st["n"]; total["ok"] += st["ok"]
            ok = len(diffs) == 0
            sections["holm.invariants"] = {"checks": st["n"], "passed": st["ok"], "diffs": len(diffs), "status": "PASS" if ok else "FAIL"}
            print("[verify] holm.invariants: checks=%d passed=%d diffs=%d -> %s" % (st["n"], st["ok"], len(diffs), "PASS" if ok else "FAIL"))
            for d in diffs[:25]:
                print("   DIFF", d)
            all_diffs.extend(["holm.invariants: " + d for d in diffs])

    if "q1" in only:
        q1 = compute_q1(get_b())
        run_section("q1", expected["p55_deterministic"]["q1"], q1, "new")
        t = q1["cells"]
        # summarize public counts
        tot_J = sum(c["J"] for c in t.values()); tot_V = sum(c["J_viol_V"] for c in t.values())
        nz = sum(1 for c in t.values() if c["J_viol_V"] > 0)
        print("[verify] q1 summary: cells=%d G=%d J=%d V=%d nonzero_V_cells=%d cond_events=%s" % (
            len(t), sum(c["G"] for c in t.values()), tot_J, tot_V, nz,
            [sum(c["J_viol_V"] for k, c in t.items() if k.endswith("|" + cd)) for cd in CONDS]))

    if "q2" in only:
        q2 = compute_q2(get_c1(), get_gate())
        run_section("q2", expected["p55_deterministic"]["q2"], q2, "new")

    if "q3" in only:
        q3 = compute_q3(get_c1(), get_d2())
        run_section("q3", expected["p55_deterministic"]["q3"], q3, "new")

    if "q4" in only:
        q4 = compute_q4(get_b())
        exp4 = expected["p55_deterministic"]["q4"]
        st = {"n": 0, "ok": 0}; diffs = []
        got = {"n_keys": q4["counts"]["n_keys"], "n_affected_rows": q4["counts"]["n_affected_rows"],
               "n_main_contrast_rows": q4["counts"]["n_main_contrast_rows"], "n_units": q4["counts"]["n_units"],
               "bound_general_pp": q4["counts"]["bound_general_pp"], "bound_tight_pp": q4["counts"]["bound_tight_pp"],
               "actual_point_pp": q4["actual"]["estimate_pp"], "worst_point_pp": q4["worst"]["estimate_pp"]}
        compare(exp4, got, "q4.deterministic", diffs, st, tol_hist, tol_new, "new")
        compare({"actual": anon_ref["q4"]["actual"], "worst": anon_ref["q4"]["worst"]},
                {"actual": q4["actual"], "worst": q4["worst"]}, "q4.anonymous_resampled", diffs, st, tol_hist, tol_new, "new")
        total["n"] += st["n"]; total["ok"] += st["ok"]
        ok = len(diffs) == 0
        sections["q4"] = {"checks": st["n"], "passed": st["ok"], "diffs": len(diffs), "status": "PASS" if ok else "FAIL"}
        print("[verify] q4: checks=%d passed=%d diffs=%d -> %s" % (st["n"], st["ok"], len(diffs), "PASS" if ok else "FAIL"))
        for d in diffs[:25]:
            print("   DIFF", d)
        all_diffs.extend(["q4: " + d for d in diffs])

    nr = expected.get("not_recomputed", [])
    if nr:
        print("[verify] RESTRICTED / NOT_RECONSTRUCTED items (explicitly excluded from pass counts):")
        for x in nr:
            print("   -", x)
    print("[verify] TOTAL checks=%d passed=%d diffs=%d" % (total["n"], total["ok"], len(all_diffs)))
    if all_diffs:
        print("VERIFY_RESULT: FAIL")
        sys.exit(1)
    print("VERIFY_RESULT: PASS")
    sys.exit(0)


if __name__ == "__main__":
    _vrun()
