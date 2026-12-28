#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluation primitives: paired accuracy, cluster bootstrap, sign-flip test, Holm.

Statistical contract used in the paper:
  - NumPy default_rng(42)
  - paired cluster bootstrap with B = 20000 and 95% percentile interval
  - two-sided sign-flip test: exhaustive 2^C when clusters <= 16, otherwise
    100000 Monte Carlo draws with the +1 correction
  - Holm step-down adjustment for a fixed family size

The module accepts long-form rows with one unit per row, e.g. columns:
  model, method, item_anon, cluster_anon, correct
Use the CLI at the bottom for a paired method comparison on a de-identified table.
"""
import argparse
import csv
import json
import math
from collections import defaultdict

import numpy as np

B_DEFAULT = 20000
SEED_DEFAULT = 42
N_MC_DEFAULT = 100000


def make_wmat(n_clusters, B=B_DEFAULT, seed=SEED_DEFAULT):
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_clusters, size=(B, n_clusters))
    W = np.zeros((B, n_clusters), dtype=np.float64)
    rows = np.repeat(np.arange(B), n_clusters)
    np.add.at(W, (rows, pick.ravel()), 1.0)
    return W


def boot_ratio(contribs, cluster_of, clusters, B=B_DEFAULT, seed=SEED_DEFAULT,
               scale=100.0, wmat=None, n_mc=N_MC_DEFAULT):
    """Cluster bootstrap of a mean / ratio estimator and a two-sided sign-flip test.

    contribs: list (one per evaluation configuration) of dicts unit -> value.
               Each configuration contributes equal total weight.
    cluster_of: dict unit -> cluster id.
    clusters: sorted list of cluster ids.
    """
    C = len(clusters)
    if C == 0:
        raise ValueError("empty cluster list for bootstrap")
    cidx = {c: i for i, c in enumerate(clusters)}
    M = len(contribs)
    N = np.zeros((M, C))
    D = np.zeros((M, C))
    for mi, cm in enumerate(contribs):
        for unit, value in cm.items():
            c = cidx[cluster_of[unit]]
            N[mi, c] += 1
            D[mi, c] += float(value)
        if N[mi].sum() <= 0:
            raise ValueError("zero denominator in bootstrap configuration %d" % mi)
    ests = [D[mi].sum() / N[mi].sum() for mi in range(M) if N[mi].sum() > 0]
    point = scale * float(np.mean(ests))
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
    lo = float(np.percentile(vals, 2.5)) if len(vals) else float("nan")
    hi = float(np.percentile(vals, 97.5)) if len(vals) else float("nan")
    loo = []
    for c in range(C):
        keep = np.ones(C, bool)
        keep[c] = False
        per_cfg = []
        for mi in range(M):
            n = N[mi][keep].sum()
            d = D[mi][keep].sum()
            if n <= 0:
                raise ValueError("zero leave-one-cluster-out denominator")
            per_cfg.append(d / n)
        loo.append(scale * float(np.mean(per_cfg)))
    s = np.zeros(C)
    for mi in range(M):
        total = N[mi].sum()
        if total > 0:
            s += D[mi] / total
    s = s / M * scale
    obs = float(s.sum())
    if C <= 16:
        masks = ((np.arange(1 << C)[:, None] >> np.arange(C)) & 1) * 2 - 1
        null = masks @ s
        p_signflip = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
        n_perm, mode = 1 << C, "exhaustive"
    else:
        rng = np.random.default_rng(seed)
        signs = rng.integers(0, 2, size=(n_mc, C)) * 2 - 1
        null = signs @ s
        p_signflip = float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_mc + 1))
        n_perm, mode = n_mc, "monte_carlo_plus1"
    return {
        "point": point, "cluster_equal": ce_point, "ci_low": lo, "ci_high": hi,
        "loo_min": min(loo), "loo_max": max(loo),
        "p_signflip": p_signflip, "n_perm": n_perm, "perm_mode": mode,
        "n_clusters": C, "B": B, "seed": seed,
    }


def holm_adjust(pvals, m=None):
    """Holm step-down adjusted p-values preserving input key order."""
    keys = list(pvals.keys())
    family_size = len(keys) if m is None else int(m)
    running = 0.0
    out = {}
    ordered = sorted(pvals.items(), key=lambda kv: (kv[1], str(kv[0])))
    for rank, (key, pval) in enumerate(ordered):
        adj = min(1.0, float(pval) * max(1, family_size - rank))
        running = max(running, adj)
        out[key] = running
    return {k: out[k] for k in keys}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _load_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def evaluate_paired(rows, method_a, method_b, unit_col="item_anon",
                    cluster_col="cluster_anon", method_col="method",
                    correct_col="correct", model_col="model",
                    B=B_DEFAULT, seed=SEED_DEFAULT):
    """Compare method_a - method_b in percentage points with paired cluster inference."""
    by_method_model_unit = defaultdict(dict)
    cluster_of = {}
    models = []
    for row in rows:
        method = row[method_col]
        if method not in (method_a, method_b):
            continue
        model = row[model_col] if model_col and model_col in row else "__all__"
        if model not in models:
            models.append(model)
        unit = row[unit_col]
        val = int(float(row[correct_col]))
        key = (method, model)
        if unit in by_method_model_unit[key]:
            raise ValueError(f"duplicate key {key} {unit}")
        by_method_model_unit[key][unit] = val
        cluster = row[cluster_col]
        if unit in cluster_of and cluster_of[unit] != cluster:
            raise ValueError(f"inconsistent cluster for unit {unit}")
        cluster_of[unit] = cluster
    models = sorted(models)
    clusters = sorted(set(cluster_of.values()))
    units_all = sorted(cluster_of)
    diff_contribs, a_contribs, b_contribs = [], [], []
    per_model = {}
    for model in models:
        ma = by_method_model_unit[(method_a, model)]
        mb = by_method_model_unit[(method_b, model)]
        if set(ma) != set(mb) or set(ma) != set(units_all):
            raise ValueError(f"unpaired or missing units for model {model}")
        diff = {u: float(ma[u]) - float(mb[u]) for u in units_all}
        diff_contribs.append(diff)
        a_contribs.append({u: float(ma[u]) for u in units_all})
        b_contribs.append({u: float(mb[u]) for u in units_all})
        per_model[model] = {
            "n_units": len(units_all),
            "acc_a": 100.0 * sum(ma.values()) / len(units_all),
            "acc_b": 100.0 * sum(mb.values()) / len(units_all),
            "diff_pp": 100.0 * sum(diff.values()) / len(units_all),
        }
    wmat = make_wmat(len(clusters), B, seed)
    diff_res = boot_ratio(diff_contribs, cluster_of, clusters, B, seed, 100.0, wmat)
    a_res = boot_ratio(a_contribs, cluster_of, clusters, B, seed, 100.0, wmat)
    b_res = boot_ratio(b_contribs, cluster_of, clusters, B, seed, 100.0, wmat)
    discord_b = sum(1 for model in models
                    for u in units_all
                    if by_method_model_unit[(method_a, model)][u] == 1
                    and by_method_model_unit[(method_b, model)][u] == 0)
    discord_c = sum(1 for model in models
                    for u in units_all
                    if by_method_model_unit[(method_b, model)][u] == 1
                    and by_method_model_unit[(method_a, model)][u] == 0)
    return {
        "method_a": method_a, "method_b": method_b,
        "n_units": len(units_all), "n_clusters": len(clusters), "models": models,
        "per_model": per_model,
        "acc_a": a_res, "acc_b": b_res, "diff_a_minus_b": diff_res,
        "mcnemar_discordant_b": discord_b, "mcnemar_discordant_c": discord_c,
        "mcnemar_exact_p": mcnemar_exact(discord_b, discord_c),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired method comparison on long-form scored rows.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--method-a", required=True)
    ap.add_argument("--method-b", required=True)
    ap.add_argument("--unit-col", default="item_anon")
    ap.add_argument("--cluster-col", default="cluster_anon")
    ap.add_argument("--method-col", default="method")
    ap.add_argument("--correct-col", default="correct")
    ap.add_argument("--model-col", default="model")
    ap.add_argument("--bootstrap", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = _load_rows(args.input)
    result = evaluate_paired(rows, args.method_a, args.method_b,
                             args.unit_col, args.cluster_col, args.method_col,
                             args.correct_col, args.model_col,
                             args.bootstrap, args.seed)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
