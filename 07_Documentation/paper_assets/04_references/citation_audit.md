# Citation audit

**Date:** 2026-11-29.

**Verification method.** Each reference in `references.md` was checked by web search against publisher, proceedings, DBLP or arXiv records. A DOI was accepted only if a source showed it, and no DOI was invented. Numbering [1]–[18] is unchanged, and the manuscript uses all 18 numbers.

**Status legend:**

| Status | Meaning |
|---|---|
| ✔ verified | Authors, title, venue, year, pages and DOI or link are confirmed by at least one primary record |
| ⚠ flag | Something needs the owner's decision or confirmation; nothing has been changed silently |

| # | Authors | Title | Venue / year | Vol / issue / pages | DOI or link | Status / notes |
|---|---|---|---|---|---|---|
| 1 | ✔ Trimananda, Varmarken, Markopoulou, Demsky | **⚠ see note 1** | ✔ NDSS 2020 | — | DOI 10.14722/ndss.2020.24097, printed on the PDF (NSF PAR copy); confirm at doi.org | **⚠ Title correction proposed** |
| 2 | ✔ | ✔ | ✔ IEEE ICDCS 2017 | ✔ pp. 2177–2184 | ✔ 10.1109/ICDCS.2017.283 | ✔ (do not confuse with the companion demo paper …284) |
| 3 | ✔ | ✔ | ✔ IEEE TMC 2019 | ✔ 18(8):1745–1759 (DBLP) | DBLP link only | ⚠ DOI not confirmed in the searches, so none is given. Add it from IEEE Xplore before submission |
| 4 | ✔ | ✔ | ✔ PoPETs 2019 | ✔ 2019(3):128–148 | ✔ 10.2478/popets-2019-0040 | ✔ |
| 5 | ✔ | ✔ | ✔ IEEE S&P 2012 | ✔ pp. 332–346 | ✔ 10.1109/SP.2012.28 | ✔ |
| 6 | ✔ | ✔ | ✔ ESORICS 2016, LNCS 9878 | ✔ pp. 27–46 | ✔ 10.1007/978-3-319-45744-4_2 | ✔ (arXiv now titles it "WTF-PAD: Toward an Efficient Website Fingerprinting Defense"; the published title is as cited) |
| 7 | ✔ | ✔ | ✔ ACM CCS 2018 | ✔ pp. 1928–1943 | ✔ 10.1145/3243734.3243768 | ✔ |
| 8 | ✔ | ✔ | ✔ USENIX Security 2021 | ✔ pp. 2705–2722 | USENIX page | ✔ |
| 9 | ✔ | ✔ | ✔ Machine Learning 2001 | ✔ 45(1):5–32 | ✔ 10.1023/A:1010933404324 | ✔ |
| 10 | ✔ | ✔ | ✔ arXiv 2017 | — | arXiv:1707.06347 | ✔ (preprint; no archival venue) |
| 11 | ✔ | ✔ | ✔ FLAIRS 35, 2022 | — | ✔ 10.32473/flairs.v35i.130584 | ✔ |
| 12 | ✔ | ✔ | ✔ JMLR 2021 | ✔ 22(268):1–8 | JMLR page | ✔ See note 2 on MaskablePPO |
| 13 | ✔ | ✔ | ✔ arXiv 2024 | — | arXiv:2401.02385 | ✔ (preprint) |
| 14 | ✔ | ✔ | ✔ NeurIPS 33, 2020 | — | NeurIPS proceedings page | ✔ |
| 15 | ✔ | ✔ | ✔ EMNLP-IJCNLP 2019 | ✔ pp. 3982–3992 (ACL Anthology) | ✔ 10.18653/v1/D19-1410 | ✔ (DBLP lists 3980–3990; the ACL Anthology is primary) |
| 16 | ✔ Ji, Lee, Frieske, et al. | ✔ | ✔ ACM CSUR 2023 | ✔ 55(12):1–38 | 10.1145/3571730 | ⚠ DOI taken from a Crossref-sourced CiNii record. Confirm on the ACM Digital Library |
| 17 | ✔ | ✔ | ✔ NeurIPS 33, 2020 | — | NeurIPS proceedings page | ✔ |
| 18 | ✔ | ✔ | ✔ Scand. J. Statistics 1979 | ✔ 6(2):65–70 | ✔ 10.2307/4615733 (JSTOR) | ✔ |

## Notes and proposed corrections (NOT applied; the owner decides)

**1. Reference [1] title.** The current entry reads "Packet-Level Signatures for Smart Home **Device Events**".
- The NDSS 2020 paper page is titled "Packet-Level Signatures for Smart Home **Devices**" (URL slug `packet-level-signatures-for-smart-home-devices`).
- The arXiv technical report (1907.11797) is titled "PingPong: Packet-Level Signatures for Smart Home Device Events", and its listing describes it as the technical report of the NDSS paper "Packet-Level Signatures for Smart Home Devices".
- `07_Documentation/dataset_report.md` also uses "Packet-Level Signatures for Smart Home Devices".

**Proposed correction:** change the title of [1] to "Packet-Level Signatures for Smart Home Devices" (NDSS 2020), keeping arXiv:1907.11797 as the technical report. This affects only the bibliography entry. The manuscript text ("PingPong extracts packet-level signatures of smart-home device events …") stays correct. It is left unchanged here so that `references.md` remains identical to the source-of-truth copy.

**2. Reference [12] and MaskablePPO.** MaskablePPO comes from the separate `sb3-contrib` package (v2.8.0), not from the Stable-Baselines3 JMLR paper itself. The manuscript wording ("from the Stable-Baselines3 ecosystem [12]") is accurate. Add a software citation for sb3-contrib if the venue requires one.

**3. The `all-MiniLM-L6-v2` encoder** (§2, sentence citing [15]). That the encoder "belongs to this family" comes from the sentence-transformers model card, not from [15]. Consider citing the model card as software.

**4. Reference [16] paraphrase.** "Generated content unsupported by the source" is a short paraphrase of the survey's subject. The searches confirmed the survey's existence and scope at abstract level; confirm the wording against the paper.

**5. Literature descriptions in §2** are limited to what the verified abstract-level records state (see `citation_mapping.md`). None of the cited works was used as a source of experimental numbers for this study.
