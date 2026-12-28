#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evidence selectors used by the gated evaluation methods.

Selectors see only the visible patient profile and visible document text.
They never read gold labels, sample identifiers, or perturbation metadata.

Provided methods (result identifiers used in the paper and result tables):
  KeepAll+Hybrid          keep every document
  LexStrict+Hybrid        deterministic lexical binding gate
  AliasLexStrict+Hybrid   alias-aware extension of LexStrict
  Neural+Hybrid           neural binding gate over extraction scores

Hybrid means: keep the documents selected by the gate; if the gate selects
none, fall back to keeping all documents.
"""
import collections
import csv
import hashlib
import re

GENERIC = {"mutation", "mutations", "mut", "loss", "ampl", "amplification", "deletion",
           "fusion", "overexpression", "wildtype", "wild type", "any"}

_ALIAS_RULES = [
    (re.compile(r"exon\s*(\d{1,2})\s*(?:deletion|del)\b"), r"exon\1del"),
    (re.compile(r"\bex\s*(\d{1,2})\s*del\b"), r"exon\1del"),
    (re.compile(r"\bdel\s*(\d{1,2})\b"), r"exon\1del"),
    (re.compile(r"\bcopy[\s-]*number\s*(?:gain|amplification)\b"), "ampl"),
    (re.compile(r"\bamplif(?:ied|ication)\b"), "ampl"),
    (re.compile(r"\bamp\b"), "ampl"),
    (re.compile(r"\bins\b"), "ins"),
]


def norm(text):
    """Lower-case, fold a small set of clinical aliases, strip punctuation."""
    t = (text or "").lower()
    t = t.replace("::", "-").replace("\u2192", "-")
    for rgx, rep in _ALIAS_RULES:
        t = rgx.sub(rep, t)
    t = re.sub(r"[^a-z0-9\-+ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def patient_variants(profile):
    """Extract (gene, normalized alteration) pairs from the visible profile."""
    out = []
    lines = [ln for ln in (profile or "").split("\n")
             if "variant" in ln.lower() or "alteration" in ln.lower()]
    text = " ; ".join(lines) if lines else (profile or "")
    text = re.sub(r"^.*?detected\s*:\s*", "", text, flags=re.I | re.S)
    for item in re.split(r"[;,/]", text):
        item = item.strip(" .-")
        if not item:
            continue
        toks = item.split()
        if len(toks) >= 2 and re.fullmatch(r"[A-Z][A-Z0-9]{1,9}", toks[0]):
            gene, raw_var = toks[0], " ".join(toks[1:])
        elif len(toks) == 1 and re.fullmatch(r"[A-Z][A-Z0-9]{1,9}", toks[0]):
            gene, raw_var = toks[0], "mutation"
        elif re.match(r"^[A-Z][A-Z0-9]{1,9}\s*-", item):
            gene, raw_var = item.split("-")[0].strip(), "fusion"
        else:
            continue
        var = norm(raw_var) or "mutation"
        out.append((gene.upper(), var))
    seen, res = set(), []
    for pair in out:
        if pair not in seen:
            seen.add(pair)
            res.append(pair)
    return res


MISSENSE = r"[ACDEFGHIKLMNPQRSTVWY]\d{1,4}[ACDEFGHIKLMNPQRSTVWY]"
GENE = r"[A-Z][A-Z0-9]{1,8}"
_CANDIDATE_RULES = [
    re.compile(rf"\b({GENE})\s+({MISSENSE})\b"),
    re.compile(rf"\b({GENE})\s+(exon\s*\d{{1,2}}\s*(?:deletion|del))\b", re.I),
    re.compile(rf"\b({GENE})\s+(amplification|amplified|copy\s*number\s*gain)\b", re.I),
    re.compile(rf"\b({GENE})\s+(loss|deletion|fusion|overexpression)\b", re.I),
    re.compile(rf"\b({GENE})[\s\-]+({GENE})\s+(?:fusion|rearrangement)\b"),
    re.compile(rf"\b({MISSENSE})\b"),
    re.compile(rf"\b({GENE})\s*-\s*({MISSENSE})\b"),
]


def doc_candidates(doc):
    """Candidate (gene_or_None, normalized alteration) pairs in a document."""
    cands = []
    for rgx in _CANDIDATE_RULES:
        for m in rgx.finditer(doc or ""):
            groups = [g for g in m.groups() if g]
            if len(groups) == 1:
                gene, var = None, groups[0]
            elif len(groups) == 2 and re.fullmatch(GENE, groups[0]) and re.fullmatch(MISSENSE, groups[1]):
                gene, var = groups[0], groups[1]
            elif len(groups) == 2 and re.fullmatch(GENE, groups[0]) and re.fullmatch(GENE, groups[1]):
                gene, var = groups[0], "fusion"
            elif len(groups) == 2:
                gene, var = groups[0], groups[1]
            else:
                continue
            cands.append((gene.upper() if gene else None, norm(var)))
    seen, res = set(), []
    for pair in cands:
        if pair[1] and pair not in seen:
            seen.add(pair)
            res.append(pair)
    return res


def _has_token(text_norm, token):
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text_norm) is not None


def _match_any(patient_pairs, doc_norm):
    for gene, var in patient_pairs:
        g = gene.lower()
        if var in GENERIC:
            if _has_token(doc_norm, g):
                return True
        else:
            if _has_token(doc_norm, var):
                return True
            if _has_token(doc_norm, f"{g} {var}") or _has_token(doc_norm, f"{g}-{var}"):
                return True
    return False


def gate_lex_strict(profile, doc, foreign="any"):
    """Deterministic lexical binding gate.

    any:    a patient alteration appears in the document.
    strict: any is true and no non-patient alteration candidate is extracted.
    strict_same_gene: only a same-gene non-patient candidate counts as foreign
                      (sensitivity variant, selected with foreign="same_gene").
    """
    pattern = patient_variants(profile)
    doc_norm = norm(doc)
    any_hit = _match_any(pattern, doc_norm)
    pvars = {(g, v) for g, v in pattern}
    pgenes = {g for g, _ in pattern}
    pvar_only = {v for _, v in pvars if v not in GENERIC}
    foreign_any, foreign_gene = [], []
    for gene, var in doc_candidates(doc):
        if var in GENERIC:
            continue
        if var in pvar_only or (gene, var) in pvars:
            continue
        foreign_any.append([gene, var])
        if gene is not None and gene in pgenes:
            foreign_gene.append([gene, var])
    strict_any = any_hit and not foreign_any
    strict_gene = any_hit and not foreign_gene
    strict = strict_any if foreign == "any" else strict_gene
    return {"any": bool(any_hit), "strict": bool(strict),
            "strict_any_foreign": bool(strict_any),
            "strict_same_gene": bool(strict_gene),
            "foreign": foreign_any, "foreign_same_gene": foreign_gene}


def lex_strict_keep(profile, documents, foreign="any"):
    """Hybrid kept set for LexStrict."""
    gates = [gate_lex_strict(profile, d, foreign=foreign) for d in documents]
    kept = [j for j, g in enumerate(gates) if g["strict"]]
    return kept if kept else list(range(len(documents))), gates


def keep_all_keep(documents):
    """Hybrid kept set for Keep-all."""
    return list(range(len(documents))), []


def neural_keep(p_bind_scores, tau):
    """Neural selector: keep documents with score >= tau; fall back to all."""
    if not p_bind_scores:
        return []
    kept = [j for j, p in enumerate(p_bind_scores)
            if (1.0 if p is None else float(p)) >= float(tau)]
    return kept if kept else list(range(len(p_bind_scores)))


def neural_keep_from_record(record, tau):
    """Neural selector from a precomputed extraction-score record.

    `record` is a mapping with key 'docs', each item holding optional
    'p_bind_ext'. Missing scores are treated as 1.0 by convention.
    """
    docs = record.get("docs", [])
    scores = [d.get("p_bind_ext") if isinstance(d, dict) else None for d in docs]
    return neural_keep(scores, tau)


# ---------------------------------------------------------------------------
# Alias-aware extension of LexStrict
# ---------------------------------------------------------------------------

DICT_GENERIC_ROWS = {"MUTATION", "MUTATIONS", "MUT", "LOSS", "AMPL", "AMPLIFICATION", "DELETION",
                     "FUSION", "OVEREXPRESSION", "WILDTYPE", "WILD TYPE", "ANY", "EXPRESSION",
                     "AMP", "WILD-TYPE"}


def norm_label(text):
    return re.sub(r"[^A-Za-z0-9]", "", text or "").upper()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FrozenDictionary:
    """Read-only lookup built from a frozen variant-synonym TSV supplied by the caller.

    The dictionary file itself is not redistributed with this repository.
    Expected columns (tab-separated):
      variant_id, gene, variant, variant_aliases, hgvs_descriptions
    """
    def __init__(self, tsv_path):
        self.sha256 = _sha256_file(tsv_path)
        with open(tsv_path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        self.n_rows = len(rows)
        generic_ids = {r.get("variant_id") for r in rows
                       if norm_label(r.get("variant") or "") in DICT_GENERIC_ROWS}
        self.generic_ids = generic_ids
        self.gene_name_ids = collections.defaultdict(set)
        self.name_entries = collections.defaultdict(set)
        self.vid_info = {}
        n_names = 0
        for r in rows:
            vid = r.get("variant_id")
            gene = (r.get("gene") or "").upper()
            canonical = r.get("variant") or ""
            self.vid_info[vid] = {"gene": gene, "variant": canonical,
                                  "aliases": r.get("variant_aliases") or "",
                                  "hgvs": r.get("hgvs_descriptions") or ""}
            if vid in generic_ids:
                continue
            names = {norm_label(canonical)}
            for alias in (r.get("variant_aliases") or "").split(","):
                alias = alias.strip()
                if alias and not alias.lower().startswith("rs"):
                    names.add(norm_label(alias))
            for hgvs in (r.get("hgvs_descriptions") or "").split(","):
                hgvs = hgvs.strip()
                if ":p." in hgvs:
                    protein = hgvs.split(":p.")[-1]
                    names.add(norm_label(protein))
                    names.add(norm_label("p." + protein))
            names.discard("")
            n_names += len(names)
            for name in names:
                self.gene_name_ids[(gene, name)].add(vid)
                self.name_entries[name].add((gene, vid))
        self.n_ids = len({r.get("variant_id") for r in rows})
        self.n_gene_name_keys = len(self.gene_name_ids)
        self.n_names = len(self.name_entries)
        self.n_name_entries_total = n_names

    def summary(self):
        ambiguous = sum(1 for entries in self.name_entries.values() if len(entries) > 1)
        return {"sha256": self.sha256, "n_rows": self.n_rows, "n_variant_ids": self.n_ids,
                "n_gene_name_keys": self.n_gene_name_keys, "n_normalized_names": self.n_names,
                "ambiguous_global_names": ambiguous,
                "ambiguous_global_name_rate": round(ambiguous / max(1, self.n_names), 6),
                "generic_variant_ids": len(self.generic_ids)}


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._][A-Za-z0-9]+)*")
_GENE_RE = re.compile(r"^[A-Z][A-Z0-9]{1,9}$")


def doc_tokens(text):
    """Complete tokens plus contiguous whitespace-separated 2/3-token n-grams."""
    toks = [(m.start(), m.end(), m.group(0), norm_label(m.group(0)))
            for m in _TOKEN_RE.finditer(text or "")]
    out = [(a, b, raw, nm, 1) for a, b, raw, nm in toks]
    for i in range(len(toks)):
        for k in (2, 3):
            if i + k <= len(toks):
                seg = toks[i:i + k]
                gap_ok = all(text[seg[j][1]:seg[j + 1][0]].isspace() for j in range(k - 1))
                if gap_ok and all(len(s[2]) <= 35 for s in seg):
                    raw = text[seg[0][0]:seg[-1][1]]
                    out.append((seg[0][0], seg[-1][1], raw, norm_label(raw), k))
    return out


def patient_terms(profile, dictionary):
    """Resolve visible patient alterations through the frozen dictionary."""
    out = []
    for gene, raw_var in patient_variants(profile):
        nv = norm_label(raw_var)
        generic = (norm(raw_var) in GENERIC) or (not nv)
        ids_gene = set(dictionary.gene_name_ids.get((gene, nv), set()))
        glob_entries = dictionary.name_entries.get(nv, set())
        other_gene_entries = {e for e in glob_entries if e[0] != gene}
        if generic:
            status, vid = "generic", None
        elif len(ids_gene) == 1:
            status, vid = "unique", next(iter(ids_gene))
        elif len(ids_gene) > 1:
            status, vid = "ambiguous_same_gene", None
        else:
            status, vid = "unresolved_or_other_gene", None
        out.append({"gene": gene, "raw": raw_var, "norm": nv, "generic": generic,
                    "ids": ids_gene, "status": status, "vid": vid,
                    "global_other_gene_entries": len(other_gene_entries)})
    return out


def doc_alias_matches(patient, doc, dictionary):
    """Collect alias hits and cross-gene ambiguity flags from visible tokens."""
    pt_unique = {(t["gene"], t["vid"]) for t in patient if t["status"] == "unique"}
    pt_genes = {t["gene"] for t in patient}
    toks = doc_tokens(doc)
    token_norms = {t[3] for t in toks if t[4] == 1}
    hits, amb, seen = [], [], set()
    for start, end, raw, nm, k in toks:
        if not nm or len(nm) < 2:
            continue
        entries = dictionary.name_entries.get(nm)
        if not entries:
            continue
        if len(entries) > 1:
            cand = [(g, vid) for (g, vid) in entries if g in pt_genes and (g, vid) in pt_unique]
            if len(cand) == 1 and cand[0][0] in token_norms:
                g, vid = cand[0]
                key = (start, end, g, vid)
                if key not in seen:
                    seen.add(key)
                    hits.append({"span": raw, "norm": nm, "gene": g, "vid": vid,
                                 "start": start, "end": end, "ntok": k,
                                 "gene_visible": True, "disambig": "same_gene_visible"})
            elif any(g in pt_genes for g, _ in entries):
                amb.append({"span": raw, "norm": nm, "n_entries": len(entries),
                            "entries": sorted([list(x) for x in entries])[:8]})
            continue
        g, vid = next(iter(entries))
        if (g, vid) in pt_unique:
            key = (start, end, g, vid)
            if key not in seen:
                seen.add(key)
                hits.append({"span": raw, "norm": nm, "gene": g, "vid": vid,
                             "start": start, "end": end, "ntok": k,
                             "gene_visible": (g in token_norms), "disambig": "global_unique"})
    longest = []
    for h in hits:
        contained = any(o is not h and o["vid"] == h["vid"] and o["gene"] == h["gene"]
                        and o["start"] <= h["start"] and o["end"] >= h["end"]
                        and (o["end"] - o["start"]) > (h["end"] - h["start"]) for o in hits)
        if not contained:
            longest.append(h)
    return longest, amb, token_norms


def gate_alias_strict(profile, doc, dictionary, require_gene_visible=False):
    """Alias-aware extension of LexStrict.

    If LexStrict already keeps the document, that decision is preserved.
    Otherwise a hit is accepted only when the visible complete expression maps
    through the frozen dictionary to the same canonical alteration carried by
    the patient, no foreign candidate remains, and ambiguity/conflict is absent.
    require_gene_visible=True gives the strict same-gene sensitivity variant.
    """
    old = gate_lex_strict(profile, doc)
    base = {"any": bool(old["any"]), "strict": bool(old["strict"]),
            "old_strict": bool(old["strict"]), "old_any": bool(old["any"]),
            "strict_any_foreign": bool(old["strict_any_foreign"]),
            "strict_same_gene": bool(old["strict_same_gene"]),
            "foreign": old["foreign"], "foreign_same_gene": old["foreign_same_gene"],
            "alias_attempted": False,
            "via": "old_strict_frozen" if old["strict"] else "fallback_old",
            "reason": "old_strict_frozen" if old["strict"] else "not_evaluated",
            "n_hits": 0, "n_amb": 0, "hits": [], "ambiguous": [],
            "alias_foreign": [], "patient_status": []}
    if old["strict"]:
        base["strict_reason_detail"] = ""
        return base
    base["alias_attempted"] = True
    pts = patient_terms(profile, dictionary)
    base["patient_status"] = [{"gene": t["gene"], "raw": t["raw"], "status": t["status"]} for t in pts]
    if not any(t["status"] == "unique" for t in pts):
        base["reason"] = "no_unique_patient_term"
        return base
    hits, amb, token_norms = doc_alias_matches(pts, doc, dictionary)
    base["n_hits"], base["n_amb"] = len(hits), len(amb)
    base["hits"], base["ambiguous"] = hits, amb[:8]
    if amb:
        base["reason"] = "alias_ambiguous"
        return base
    if not hits:
        base["reason"] = "no_alias_match"
        return base
    if require_gene_visible:
        hits_gene = [h for h in hits if h["gene_visible"]]
        if not hits_gene:
            base["reason"] = "alias_gene_not_visible"
            base["n_hits"] = len(hits)
            return base
        hits = hits_gene
        base["hits"] = hits
    distinct = {(h["gene"], h["vid"]) for h in hits}
    if len(distinct) > 1:
        base["reason"] = "alias_conflict"
        return base
    pt_unique = {(t["gene"], t["vid"]) for t in pts if t["status"] == "unique"}
    pattern = patient_variants(profile)
    pvars = {(g, v) for g, v in pattern}
    pvar_only = {v for _, v in pvars if v not in GENERIC}
    foreign = []
    for gene, var in doc_candidates(doc):
        if var in GENERIC:
            continue
        if var in pvar_only or (gene, var) in pvars:
            continue
        candidate_ids = set()
        cand_genes = [gene] if gene else sorted({t["gene"] for t in pts})
        for gg in cand_genes:
            for vid in dictionary.gene_name_ids.get((gg, norm_label(var)), set()):
                candidate_ids.add((gg, vid))
        if not (candidate_ids & pt_unique):
            foreign.append([gene, var])
    base["alias_foreign"] = foreign
    if foreign:
        base["reason"] = "alias_foreign_remains"
        return base
    base["strict"] = True
    base["any"] = True
    base["via"] = "alias_hit"
    base["reason"] = "alias_unique_match"
    return base


def alias_lex_keep(profile, documents, dictionary, require_gene_visible=False):
    """Hybrid kept set for AliasLex."""
    gates = [gate_alias_strict(profile, d, dictionary, require_gene_visible=require_gene_visible)
             for d in documents]
    kept = [j for j, g in enumerate(gates) if g["strict"]]
    return kept if kept else list(range(len(documents))), gates
