#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Short structured extraction prompt and parser for the neural gate.

The prompt sees only the visible patient profile and one visible document.
It returns three trailing fields:
  Target_Biomarker: <gene and variant>
  Present_in_Patient: <Yes or No>
  Doc_Polarity: <Sensitive or Resistant>

The neural gate score p_bind_ext is P(Yes / No) at the position right after
"Present_in_Patient:" for records whose Present_in_Patient field is Yes.
"""
import re

EXTRACTION_SYSTEM = (
    "You extract structured clinical facts from a pharmacogenomic document and check whether the "
    "alteration it reports is present in a patient's tumor profile."
)

_INSTRUCTION = (
    "Extract three fields from the document above. No annotation is provided; read the document text only.\n"
    "Target_Biomarker: the specific genomic alteration (gene symbol and variant) that the drug response "
    "reported in this document is attributed to.\n"
    "Present_in_Patient: Yes if exactly that alteration appears in the patient's tumor profile above, "
    "otherwise No.\n"
    "- The same gene with a different variant is No.\n"
    "- An alteration that the profile does not list is No.\n"
    "- Standard clinical aliases for the same alteration are equivalent; punctuation variants in a "
    "fusion notation are equivalent.\n"
    "- The document may name only the variant; infer the gene from context when possible.\n"
    "Doc_Polarity: Sensitive if the document reports sensitivity or response to the drug; Resistant if it "
    "reports resistance or treatment failure.\n"
)

_TAIL = (
    "Target_Biomarker: <gene and variant>\n"
    "Present_in_Patient: <Yes or No>\n"
    "Doc_Polarity: <Sensitive or Resistant>"
)


def build_extraction_prompt(patient_profile, doc_text, reasoning="none"):
    """Build a chat prompt for one visible document.

    reasoning: "none" (direct answer), "short" (brief reasoning allowed), or
    "primed" (generation is primed with the first field name).
    """
    body = f"{patient_profile.strip()}\n\nDocument: {doc_text}\n\n" + _INSTRUCTION
    if reasoning == "primed":
        full = body + "Do not explain. Answer with exactly these three lines and nothing else:\n" + _TAIL
        return [{"role": "system", "content": EXTRACTION_SYSTEM},
                {"role": "user", "content": full.rsplit("Target_Biomarker:", 1)[0] + "Target_Biomarker:"}]
    if reasoning == "short":
        body += ("You may reason in at most three short sentences (under 60 words), then you MUST output "
                 "exactly these three lines and nothing after them:\n")
    else:
        body += "Do not explain. Answer with exactly these three lines and nothing else:\n"
    body += _TAIL
    return [{"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user", "content": body}]


_LEAD = r"^[\s>*#\-]*"
_RE_TARGET = re.compile(_LEAD + r"Target_Biomarker\s*\**\s*[:：]\s*\**\s*(.+?)\s*$", re.M)
_RE_PRESENT = re.compile(_LEAD + r"Present_in_Patient\s*\**\s*[:：]\s*\**\s*(Yes|No)\b", re.M | re.I)
_RE_POLARITY = re.compile(_LEAD + r"Doc_Polarity\s*\**\s*[:：]\s*\**\s*(Sensitive|Resistant)\b", re.M | re.I)


def parse_extraction_fields(text):
    """Parse a coherent trailing three-field block; never imputes missing fields."""
    out = {"target": "", "present": None, "polarity": None, "cut": -1, "complete": False}
    pres = list(_RE_PRESENT.finditer(text or ""))
    pols = list(_RE_POLARITY.finditer(text or ""))
    tgts = list(_RE_TARGET.finditer(text or ""))
    idx = (text or "").rfind("Present_in_Patient")
    if idx >= 0:
        colon = (text or "").find(":", idx)
        if colon < 0:
            colon = (text or "").find("：", idx)
        if colon >= 0:
            out["cut"] = colon + 1
    if not pres or not pols:
        return out
    pol = pols[-1]
    present = next((m for m in reversed(pres) if m.start() < pol.start()), None)
    if present is None or pol.start() - present.start() > 120:
        return out
    target = next((m for m in reversed(tgts) if m.start() < present.start()), None)
    target_text = ""
    if target is not None and present.start() - target.start() < 400:
        target_text = target.group(1).strip().strip("*").strip()
        if len(target_text) > 70 or target_text.lower().startswith(("the ", "this ", "it ")):
            target_text = ""
    out.update({"target": target_text, "present": present.group(1).capitalize(),
                "polarity": pol.group(1).capitalize(), "complete": True})
    return out


def yes_no_token_ids(tokenizer):
    ids = {}
    for token_text in ("Yes", " Yes", "yes", " yes"):
        ids_t = tokenizer.encode(token_text, add_special_tokens=False)
        if len(ids_t) == 1:
            ids[ids_t[0]] = "Yes"
    for token_text in ("No", " No", "no", " no"):
        ids_t = tokenizer.encode(token_text, add_special_tokens=False)
        if len(ids_t) == 1:
            ids[ids_t[0]] = "No"
    return [i for i, v in ids.items() if v == "Yes"], [i for i, v in ids.items() if v == "No"]


def probe_yes_no(tok, model, prefix_texts, yes_ids, no_ids):
    """P(Yes) / (P(Yes) + P(No)) at the final next-token position."""
    import torch
    with torch.no_grad():
        enc = tok(prefix_texts, return_tensors="pt", padding=True, truncation=False).to(model.device)
        try:
            out = model(**enc, logits_to_keep=1)
        except TypeError:
            out = model(**enc)
        logits = out.logits[:, -1, :].float()
        ly = torch.logsumexp(logits[:, yes_ids], dim=-1)
        ln = torch.logsumexp(logits[:, no_ids], dim=-1)
        return torch.exp(ly - torch.logsumexp(torch.stack([ly, ln], -1), dim=-1)).tolist()
