# How Alias Resolution Changes the Evaluation of Neural Evidence Gates

Anonymous code and reproduction release for double-blind review.

## Repository layout

```
.
├── evidence      Frozen anonymous verification package (do not modify)
│   ├── MANIFEST_SHA256.txt
│   ├── README.md
│   ├── verify.py
│   ├── dependency_lock.json
│   ├── protocol_public.json
│   ├── expected_results.json
│   ├── expected_results_anonymous_resampled.json
│   ├── data      De-identified minimal scoring tables
│   ├── results   Public aggregate result tables
│   └── synthetic_data   Fixed balanced synthetic software benchmark
├── verify.py     Thin standard-library launcher for evidence/verify.py
├── code          Anonymized core method and evaluation code
│   ├── evidence_selectors.py  Keep-all, LexStrict, AliasLex, Neural selectors
│   ├── extraction.py       Short structured extraction prompt, parser and neural binding score
│   ├── stage2_decision.py  Stage-2 polarity extraction, routing and decision parsing
│   ├── prompts.py          Direct and Structured single-call prompt templates
│   ├── model_configs.py    Six open-weight model configurations
│   ├── inference.py        Local greedy inference framework (optional)
│   └── metrics.py          Pair accuracy, cluster bootstrap, sign-flip, Holm
├── requirements.txt
├── LICENSE
└── README.md
```

`evidence` is a frozen package. Its `MANIFEST_SHA256.txt` covers every file
inside the directory, including `evidence/README.md`; do not edit files there.

## Offline verification

From the repository root:

```bash
python verify.py --all
```

Requirements: Python 3 and the NumPy version recorded in
`evidence/dependency_lock.json` (see also `requirements.txt`). Verification is
CPU-only and offline: it makes no network, GPU or model calls. It independently
recomputes and checks file hashes, key coverage, denominators, primary and
secondary metrics, sensitivity tables, and the revised aggregate statistics
(13,203 checks in total). Any missing key, duplicate key, illegal denominator,
numeric mismatch or checksum mismatch exits non-zero. Selective sections can be
requested with `python verify.py --only ...`; see `evidence/README.md`.

The `code` directory is not imported by the offline verifier and is not needed
to run `verify.py --all`. It is provided for reading and for reuse with your
own authorized visible inputs; `code/inference.py` loads model weights only
from a local path supplied by the user.

## Paper method names and code/result identifiers

| Paper method name | Code / result identifier |
| --- | --- |
| Direct | `Base+Rule` |
| Structured | `IntN+Rule` |
| Keep-all | `KeepAll+Hybrid` |
| LexStrict | `LexStrict+Hybrid` |
| Neural | `Neural+Hybrid` |
| AliasLex | `AliasLexStrict+Hybrid` |

`Direct` and `Structured` are single-call prompt baselines (`Base+Rule` and
`IntN+Rule`). The four hybrid methods apply an evidence selector first and
fall back to keeping all documents when the selector keeps none. `AliasLex`
extends `LexStrict` with alias-aware resolution against a frozen synonym table;
the table itself is not redistributed.

## Data release and compliance

Released in this repository:

- De-identified minimal scoring tables under `evidence/data`: only anonymized
  identifiers, correctness/decision bits, aggregate flags and cost fields; no
  clinical text, drug names, specific variants, dates or free text.
- The fixed balanced synthetic software benchmark under
  `evidence/synthetic_data`: fictional software compatibility prompts and keys,
  free to use for research.
- Public aggregate tables and reference values under `evidence/results`,
  `evidence/expected_results.json` and
  `evidence/expected_results_anonymous_resampled.json`.

Not released, by data-compliance and anonymity requirements:

- Restricted raw clinical narratives and source medical text.
- Private audit mappings and re-identification keys.
- Deletion-control and human-review local records.
- The synthetic benchmark generator script, which would reproduce the held-out
  block/family relabeling and ordering.
- Model weights, API keys, credentials or personal configuration.

No real patient data, identifiable clinical narrative, real drug/variant list
or model output text is included. The code is released under the MIT License;
see `LICENSE` and `evidence/README.md` for data-use notes.
