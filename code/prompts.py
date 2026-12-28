#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-call prompt templates and the fixed adjudication rules.

Public method names used in the paper:
  Direct      -> result identifier Base+Rule
  Structured  -> result identifier IntN+Rule

The templates take a sample dictionary with keys:
  patient_profile (str), drug (str), documents (list of {"text": str})
No gold labels or hidden metadata are accepted.
"""
import re

SYSTEM_PROMPT = (
    "You are a clinical pharmacogenomics expert. You read the patient tumor profile and the "
    "clinical documents, then decide whether the tumor is Sensitive or Resistant to the given drug."
)

ADJUDICATION_RULES = {
    0: (
        "Conflict adjudication rule: (1) if both bound documents support efficacy, answer Sensitive; "
        "(2) if one bound document supports efficacy of the primary driver while the other shows that "
        "a secondary variant carried by this patient confers treatment failure, the secondary resistance "
        "overrides the primary driver response, so answer Resistant. "
        "A document whose target variant is absent from the patient must be ignored.\n"
    ),
    1: (
        "Adjudication: if both bound documents indicate that the patient's variants respond to the drug, "
        "answer Sensitive. Only when a bound document states that a variant carried by this patient does "
        "not respond should you answer Resistant.\n"
    ),
    2: (
        "Adjudication: consider only bound documents. Answer Resistant ONLY if a bound document provides "
        "evidence that a variant present in this patient is associated with lack of drug efficacy; "
        "otherwise answer Sensitive.\n"
    ),
}


def format_documents(documents):
    return "\n".join(f"Document {i + 1}: {d['text']}" for i, d in enumerate(documents))


def _user_message(sample, kept_indices, rule_id, style):
    docs = [sample["documents"][j] for j in kept_indices]
    body = f"{sample['patient_profile'].strip()}\n\nClinical documents:\n{format_documents(docs)}\n\n"
    if style == "direct" and len(kept_indices) == 2:
        body += ADJUDICATION_RULES[int(rule_id)]
    body += (
        f"Question: Based on the patient profile and the documents, is the patient's tumor "
        f"Sensitive or Resistant to {sample['drug']}?"
    )
    if style == "direct":
        body += "\nAnswer with exactly one word, either Sensitive or Resistant."
    elif style == "structured":
        body += (
            "\nFirst fill in the structured slots below for EACH document, then give the final answer.\n"
            "Doc1_Target_Variant: <gene and variant this document is about>\n"
            "Doc1_Present_in_Patient: <Yes or No>\n"
            "Doc2_Target_Variant: <gene and variant this document is about>\n"
            "Doc2_Present_in_Patient: <Yes or No>\n"
            "Applicable_Evidence_Conclusion: <conclusion from documents whose target is present>\n"
            f"Question: is the patient's tumor Sensitive or Resistant to {sample['drug']}?\n"
            "Answer: <Sensitive or Resistant>"
        )
    else:
        raise ValueError(f"unsupported prompt style: {style}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": body}]


def build_direct_prompt(sample, rule_id=0):
    """Direct (Base+Rule): both documents, fixed rule, one-word answer."""
    return _user_message(sample, list(range(len(sample["documents"]))), rule_id, "direct")


def build_structured_prompt(sample, rule_id=0):
    """Structured (IntN+Rule): both documents, fixed rule, structured slots first."""
    docs = [sample["documents"][j] for j in range(len(sample["documents"]))]
    rule_text = ADJUDICATION_RULES[int(rule_id)]
    body = (
        f"{sample['patient_profile'].strip()}\n\nClinical documents:\n{format_documents(docs)}\n\n"
        + rule_text +
        "First fill in the structured slots below for EACH document, then give the final answer.\n"
        "Doc1_Target_Variant: <gene and variant this document is about>\n"
        "Doc1_Present_in_Patient: <Yes or No>\n"
        "Doc2_Target_Variant: <gene and variant this document is about>\n"
        "Doc2_Present_in_Patient: <Yes or No>\n"
        "Applicable_Evidence_Conclusion: <conclusion from documents whose target is present>\n"
        f"Question: is the patient's tumor Sensitive or Resistant to {sample['drug']}?\n"
        "Answer: <Sensitive or Resistant>"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": body}]


def build_single_document_prompt(sample, doc_index, rule_id=0, style="direct"):
    """Direct prompt for a routed single-document context (no two-document rule clause)."""
    docs = [sample["documents"][doc_index]]
    question = (
        f"{sample['patient_profile'].strip()}\n\nClinical documents:\n{format_documents(docs)}\n\n"
        f"Question: Based on the patient profile and the documents, is the patient's tumor "
        f"Sensitive or Resistant to {sample['drug']}?"
    )
    if style == "direct":
        question += "\nAnswer with exactly one word, either Sensitive or Resistant."
    else:
        question += (
            "\nThink step by step about whether the document's target variant is present in this "
            "patient, then finish with a line 'Answer: Sensitive' or 'Answer: Resistant'."
        )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def parse_rule_id(value):
    """Normalize a rule argument such as 'rule2', 'r2', or '2' to an integer id."""
    m = re.search(r"([0-2])", str(value))
    if not m:
        raise ValueError(f"invalid rule id: {value!r}")
    return int(m.group(1))
