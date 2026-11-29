# Citation audit

**Date:** 2026-11-29. **Updated:** 2026-11-30 (Phase 3: [1], [3], [16] corrected; [19]–[23] added).

**Verification method.** Each reference in `references.md` was checked by web search against publisher, proceedings, DBLP or arXiv records. A DOI was accepted only if a source showed it, and no DOI was invented. **2026-11-30:** [1], [3], [16] and [20]–[23] were re-checked against the publisher-deposited **Crossref** records (DOI, title, every author, volume, issue, pages); these were **not** checked directly on IEEE Xplore or the ACM Digital Library. [19] was checked against the official Hugging Face model card, and the sb3-contrib citation guidance against its official repository (`CITATION.bib`, README). DBLP returned a bot-check page and was not used. Numbering is [1]–[23], and the manuscript uses all 23 numbers.

**Status legend:**

| Status | Meaning |
|---|---|
| ✔ verified | Authors, title, venue, year, pages and DOI or link are confirmed by at least one primary record |
| ⚠ flag | Something needs the owner's decision or confirmation; nothing has been changed silently |

| # | Authors | Title | Venue / year | Vol / issue / pages | DOI or link | Status / notes |
|---|---|---|---|---|---|---|
| 1 | ✔ Trimananda, Varmarken, Markopoulou, Demsky | ✔ "Packet-Level Signatures for Smart Home Devices" (corrected 2026-11-30) | ✔ NDSS 2020 | — | ✔ 10.14722/ndss.2020.24097 (Crossref, Internet Society) | ✔ Title corrected (note 1). arXiv:1907.11797 is listed as a separate technical report |
| 2 | ✔ | ✔ | ✔ IEEE ICDCS 2017 | ✔ pp. 2177–2184 | ✔ 10.1109/ICDCS.2017.283 | ✔ (do not confuse with the companion demo paper …284) |
| 3 | ✔ | ✔ | ✔ IEEE TMC 2019 | ✔ 18(8):1745–1759 (Crossref) | ✔ 10.1109/TMC.2018.2866249 (Crossref, IEEE) | ✔ DOI added 2026-11-30 from the IEEE-deposited Crossref record; not checked directly on IEEE Xplore |
| 4 | ✔ | ✔ | ✔ PoPETs 2019 | ✔ 2019(3):128–148 | ✔ 10.2478/popets-2019-0040 | ✔ |
| 5 | ✔ | ✔ | ✔ IEEE S&P 2012 | ✔ pp. 332–346 | ✔ 10.1109/SP.2012.28 | ✔ |
| 6 | ✔ | ✔ | ✔ ESORICS 2016, LNCS 9878 | ✔ pp. 27–46 | ✔ 10.1007/978-3-319-45744-4_2 | ✔ (arXiv now titles it "WTF-PAD: Toward an Efficient Website Fingerprinting Defense"; the published title is as cited) |
| 7 | ✔ | ✔ | ✔ ACM CCS 2018 | ✔ pp. 1928–1943 | ✔ 10.1145/3243734.3243768 | ✔ |
| 8 | ✔ | ✔ | ✔ USENIX Security 2021 | ✔ pp. 2705–2722 | USENIX page | ✔ |
| 9 | ✔ | ✔ | ✔ Machine Learning 2001 | ✔ 45(1):5–32 | ✔ 10.1023/A:1010933404324 | ✔ |
| 10 | ✔ | ✔ | ✔ arXiv 2017 | — | arXiv:1707.06347 | ✔ (preprint; no archival venue) |
| 11 | ✔ | ✔ | ✔ FLAIRS 35, 2022 | — | ✔ 10.32473/flairs.v35i.130584 | ✔ |
| 12 | ✔ | ✔ | ✔ JMLR 2021 | ✔ 22(268):1–8 | JMLR page | ✔ Also the citation requested by the sb3-contrib maintainers for MaskablePPO (note 2, resolved) |
| 13 | ✔ | ✔ | ✔ arXiv 2024 | — | arXiv:2401.02385 | ✔ (preprint) |
| 14 | ✔ | ✔ | ✔ NeurIPS 33, 2020 | — | NeurIPS proceedings page | ✔ |
| 15 | ✔ | ✔ | ✔ EMNLP-IJCNLP 2019 | ✔ pp. 3982–3992 (ACL Anthology) | ✔ 10.18653/v1/D19-1410 | ✔ (DBLP lists 3980–3990; the ACL Anthology is primary) |
| 16 | ✔ all 10 authors (Ji … Fung), listed in full 2026-11-30 | ✔ | ✔ ACM CSUR 2023 | ✔ 55(12):1–38 | ✔ 10.1145/3571730 (Crossref, ACM) | ✔ DOI confirmed from the ACM-deposited Crossref record; not checked directly on the ACM Digital Library |
| 17 | ✔ | ✔ | ✔ NeurIPS 33, 2020 | — | NeurIPS proceedings page | ✔ |
| 18 | ✔ | ✔ | ✔ Scand. J. Statistics 1979 | ✔ 6(2):65–70 | ✔ 10.2307/4615733 (JSTOR) | ✔ |
| 19 | sentence-transformers (model card) | ✔ all-MiniLM-L6-v2 | ✔ Hugging Face | revision `1110a243…` (= project configs) | ✔ official model card URL | ✔ software citation (note 3) |
| 20 | ✔ Liu, Diallo, Patras | ✔ | ✔ Proc. ACM Netw. (CoNEXT) 2023 | ✔ 1(CoNEXT3):1–25 | ✔ 10.1145/3629131 (Crossref, ACM) | ✔ RL-based |
| 21 | ✔ Jiang, Cui, Fu, Wang, Wang | ✔ | ✔ IEEE TNSM 2024 | ✔ 21(3):2944–2961 | ✔ 10.1109/TNSM.2024.3360082 (Crossref, IEEE) | ✔ RL-based; abstract from OpenAlex |
| 22 | ✔ Rahman, Imani, Mathews, Wright | ✔ | ✔ IEEE TIFS 2021 | ✔ 16:1594–1609 | ✔ 10.1109/TIFS.2020.3039691 (Crossref, IEEE) | ✔ adversarial traces, not RL |
| 23 | ✔ Yu, Li, Chen, Hu | ✔ | ✔ ACM TOIT 2024 | ✔ 24(4):1–33 | ✔ 10.1145/3701726 (Crossref, ACM) | ✔ journal description of PrivacyGuard (IPSN 2021 version: 10.1145/3412382.3458257) |

## Notes and corrections

**Status 2026-11-30:** notes 1–3 were approved by the owner and applied in Phase 3. Notes 4 and 5 are unchanged.

**Candidates considered for [20]–[23] but not added:** Surakav (IEEE S&P 2022, 10.1109/SP46214.2022.9833722; GAN-based, adds little beyond [22]); DeTorrent (PoPETs 2024(1), 10.56553/popets-2024-0007; adversarial padding, not RL); RUDOLF and FRUGAL (no verifiable publication record found).

**1. Reference [1] title.** The current entry reads "Packet-Level Signatures for Smart Home **Device Events**".
- The NDSS 2020 paper page is titled "Packet-Level Signatures for Smart Home **Devices**" (URL slug `packet-level-signatures-for-smart-home-devices`).
- The arXiv technical report (1907.11797) is titled "PingPong: Packet-Level Signatures for Smart Home Device Events", and its listing describes it as the technical report of the NDSS paper "Packet-Level Signatures for Smart Home Devices".
- `07_Documentation/dataset_report.md` also uses "Packet-Level Signatures for Smart Home Devices".

**Applied 2026-11-30:** the title of [1] is now "Packet-Level Signatures for Smart Home Devices" (NDSS 2020; confirmed by the Internet Society's Crossref record for 10.14722/ndss.2020.24097), with arXiv:1907.11797 listed as a separate technical report. Only the bibliography entry changed. The manuscript text ("PingPong extracts packet-level signatures of smart-home device events …") stays correct. Both copies of `references.md` are identical.

**2. Reference [12] and MaskablePPO.** MaskablePPO comes from the separate `sb3-contrib` package (v2.8.0), not from the Stable-Baselines3 JMLR paper itself. The manuscript wording ("from the Stable-Baselines3 ecosystem [12]") is accurate. Add a software citation for sb3-contrib if the venue requires one.

**Resolved 2026-11-30:** the sb3-contrib repository's `CITATION.bib` and README ask users to "cite SB3 directly" (= [12]), and its README links MaskablePPO to arXiv 2006.14171 (= [11]). §2 now cites [11, 12], names `sb3-contrib` 2.8.0 as the implementation, and explains both roles.

**3. The `all-MiniLM-L6-v2` encoder** (§2, sentence citing [15]). That the encoder "belongs to this family" comes from the sentence-transformers model card, not from [15]. Consider citing the model card as software.

**Resolved 2026-11-30:** the model card is cited as [19]; [15] now supports only the Sentence-BERT sentence.

**4. Reference [16] paraphrase.** "Generated content unsupported by the source" is a short paraphrase of the survey's subject. The searches confirmed the survey's existence and scope at abstract level; confirm the wording against the paper.

**5. Literature descriptions in §2** are limited to what the verified abstract-level records state (see `citation_mapping.md`). None of the cited works was used as a source of experimental numbers for this study.
