# Citation mapping: each in-text citation and the claim it supports

Line numbers refer to `01_manuscript/cot_obfuscate_paper.md`.

Verification: the "basis" column states what record confirmed the claim. A ⚠ marks a claim that goes beyond the verified record; see `citation_audit.md`.

## §1 Introduction

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 36 | [1, 2, 3] | Leaks reveal which device is present and which event it performs | [1] event signatures (NDSS / arXiv abstract); [2] device-type identification (title / abstract); [3] device classification, > 99 % (abstract) |
| 36 | [5, 7] | Defences that look effective against one classifier can fail against a retrained or differently designed one | [5] nine countermeasures defeated by simple coarse-feature attacks (abstract); [7] deep-learning attacks undermine defences (title / abstract) |

## §2 Related work

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 67 | [2] | IoT Sentinel identifies device types from network traffic for security enforcement | title / abstract |
| 68 | [3] | 28 IoT devices; statistical attributes (activity cycles, ports, signalling, cipher suites); over 99 % accuracy | abstract (IEEE copy, UNSW PDF) |
| 69 | [1] | PingPong extracts packet-level signatures of device events (for example, bulb on / off) | NDSS / arXiv abstract |
| 72 | [4] | Apthorpe et al. study traffic shaping to keep smart-home activity private | title-level |
| 73 | [5] | Nine countermeasures defeated by coarse features (total time, bandwidth); bandwidth-efficient countermeasures unlikely to provide the intended security | abstract |
| 74 | [6] | WTF-PAD adapts adaptive padding to Tor; closed-world accuracy 91 % → 20 %; zero latency overhead | arXiv abstract |
| 75 | [7] | Deep-learning attacks undermine website-fingerprinting defences | title / abstract |
| 76 | [8] | Blind adversarial perturbations: change timing and sizes, insert dummy packets | USENIX abstract |

## §2 Learning methods and language models

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 81 | [9] | RF = tree predictors built on independent random vectors | abstract |
| 82 | [10] | PPO: clipped surrogate objective; several updates per batch | arXiv abstract |
| 83 | [11] | Invalid-action masking corresponds to a valid policy gradient, and scales better than penalising invalid actions | FLAIRS / arXiv abstract |
| 83 | [12] | MaskablePPO from the Stable-Baselines3 ecosystem | JMLR (SB3); ⚠ MaskablePPO itself is in sb3-contrib (note 2) |
| 86 | [13] | TinyLlama: 1.1B parameters, about 1T tokens, about 3 epochs | arXiv abstract |
| 87 | [14] | MiniLM distils self-attention to compress Transformers | NeurIPS abstract |
| 87 | [15] | SBERT embeddings comparable by cosine similarity | ACL Anthology abstract; ⚠ "all-MiniLM-L6-v2 belongs to this family" comes from the model card (note 3) |
| 88 | [16] | Hallucination surveyed by Ji et al. | survey record; ⚠ paraphrase (note 4) |
| 89 | [17] | RAG grounds generation in a non-parametric memory | NeurIPS abstract |
| 93 | [18] | Holm's sequentially rejective procedure | JSTOR record |

## §4 and §6 Methodology

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 111 | [1] | PingPong local-phone / standalone captures are the dataset | dataset origin (`dataset_report.md`) |
| 183 | [9] | RF attacker | method citation |
| 193 | [10, 12] | PPO via Stable-Baselines3 | method / software |
| 198 | [11, 12] | MaskablePPO | method / software |
| 211 | [18] | Holm correction | method |

## §7 Results

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 324 | [5, 7] | Frozen-vs-adaptive pattern "matches the website-fingerprinting literature" | interpretive comparison; our result comes from Table 2 |

**Experimental findings never cite literature.** All numbers in §§4–10 come from the archived results listed in `05_evidence/claim_to_evidence_mapping.md`.
