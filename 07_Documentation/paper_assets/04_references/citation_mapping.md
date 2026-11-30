# Citation mapping: each in-text citation and the claim it supports

Line numbers refer to `01_manuscript/cot_obfuscate_paper.md`.

Verification: the "basis" column states what record confirmed the claim. A ⚠ marks a claim that goes beyond the verified record; see `citation_audit.md`.

## §1 Introduction

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 34 | [1, 2, 3] | Leaks reveal which device is present and which event it performs | [1] event signatures (NDSS / arXiv abstract); [2] device-type identification (title / abstract); [3] device classification, > 99 % (abstract) |
| 34 | [5, 7] | Defences that look effective against one classifier can fail against a retrained or differently designed one | [5] nine countermeasures defeated by simple coarse-feature attacks (abstract); [7] deep-learning attacks undermine defences (title / abstract) |

## §2 Related work

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 65 | [2] | IoT Sentinel identifies device types from network traffic for security enforcement | title / abstract |
| 66 | [3] | 28 IoT devices; statistical attributes (activity cycles, ports, signalling, cipher suites); over 99 % accuracy | abstract (IEEE copy, UNSW PDF) |
| 67 | [1] | PingPong extracts packet-level signatures of device events (for example, bulb on / off) | NDSS / arXiv abstract |
| 70 | [4] | Apthorpe et al. study traffic shaping to keep smart-home activity private | title-level |
| 71 | [5] | Nine countermeasures defeated by coarse features (total time, bandwidth); bandwidth-efficient countermeasures unlikely to provide the intended security | abstract |
| 72 | [6] | WTF-PAD adapts adaptive padding to Tor; closed-world accuracy 91 % → 20 %; zero latency overhead | arXiv abstract |
| 73 | [7] | Deep-learning attacks undermine website-fingerprinting defences | title / abstract |
| 74 | [8] | Blind adversarial perturbations: change timing and sizes, insert dummy packets | USENIX abstract |
| 78 | [20, 21] | Only [20] and [21] of the learned defences use reinforcement learning | abstracts of [20]–[23] (only [20], [21] describe RL) |
| 79 | [20] | Amoeba: RL agent, using only a flow classifier's decisions, reshapes flows so ML-based censorship classifiers misclassify them | ACM PACMNET abstract (Crossref) |
| 79 | [21] | KimeraPAD: deep-RL agent generates perturbations confusing a WF classifier; real-time dummy injection with randomness to resist adversarial training | IEEE TNSM abstract (OpenAlex record) |
| 80 | [22] | Mockingbird: adversarial traces against DL website fingerprinting; evaluated against an adversarially trained attacker; not RL | arXiv / NSF PAR abstract; title |
| 81 | [23] | PrivacyGuard: GAN-assisted signature learning, LSTM-based signature injection, partial reshaping; smart-home IoT; utility vs privacy preference | ACM TOIT abstract (Crossref) |
| 83 | [20, 21] | CC-PPO, like [20] and [21], learns a shaping policy against a classifier; no experimental comparison | positioning statement only; no performance claim |

## §2 Learning methods and language models

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 86 | [9] | RF = tree predictors built on independent random vectors | abstract |
| 87 | [10] | PPO: clipped surrogate objective; several updates per batch | arXiv abstract |
| 88 | [11] | Invalid-action masking corresponds to a valid policy gradient, and scales better than penalising invalid actions | FLAIRS / arXiv abstract |
| 88 | [11, 12] | MaskablePPO implementation is in `sb3-contrib` 2.8.0; [11] supports the masking method; [12] is the SB3 paper the package maintainers ask users to cite | sb3-contrib `CITATION.bib` and README ("please cite SB3 directly"; MaskablePPO linked to arXiv 2006.14171 = [11]); resolved 2026-11-30 |
| 91 | [13] | TinyLlama: 1.1B parameters, about 1T tokens, about 3 epochs | arXiv abstract |
| 92 | [14] | MiniLM distils self-attention to compress Transformers | NeurIPS abstract |
| 92 | [15] | SBERT embeddings comparable by cosine similarity | ACL Anthology abstract |
| 92 | [19] | `all-MiniLM-L6-v2`: sentence-transformers model from `nreimers/MiniLM-L6-H384-uncased`, contrastive fine-tuning on > 1B sentence pairs, 384-d vectors | official Hugging Face model card (accessed 2026-11-30); resolved 2026-11-30 |
| 93 | [16] | Hallucination surveyed by Ji et al. | survey record; ⚠ paraphrase (note 4) |
| 94 | [17] | RAG grounds generation in a non-parametric memory | NeurIPS abstract |
| 98 | [18] | Holm's sequentially rejective procedure | JSTOR record |

## §4 and §6 Methodology

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 116 | [1] | PingPong local-phone / standalone captures are the dataset | dataset origin (`dataset_report.md`) |
| 188 | [9] | RF attacker | method citation |
| 198 | [10, 12] | PPO via Stable-Baselines3 | method / software |
| 203 | [11, 12] | MaskablePPO | method / software |
| 221 | [18] | Holm correction | method |

## §7 Results

| Line | Citation | Claim | Basis |
|---|---|---|---|
| 334 | [5, 7] | Frozen-vs-adaptive pattern "matches the website-fingerprinting literature" | interpretive comparison; our result comes from Table 2 |

**Experimental findings never cite literature.** All numbers in §§4–10 come from the archived results listed in `05_evidence/claim_to_evidence_mapping.md`.
