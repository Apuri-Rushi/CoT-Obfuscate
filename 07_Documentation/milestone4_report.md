# Milestone 4 Report — Adaptive Attackers and Activity-Aware Dummy Traffic

Project: CoT-Obfuscate (privacy-preserving IoT traffic fingerprint obfuscation) · Date: 2026-11-26 ·
Dataset: PingPong (UCI) · Status: simulation only; no RL or LLM components yet.

## 1. Summary

Milestone 3 showed that padding, timing jitter and dummy packets lower the accuracy of device
fingerprinting models that were trained on **unobfuscated** traffic. Milestone 4 asks the
stronger question: **does the protection survive an attacker who retrains on obfuscated traffic?**

Main findings:

1. **No, for the most part.** Retrained (adaptive) attackers recover most of the lost performance.
   Within-session, the adaptive Random Forest loses only 2.5–5.3 macro-F1 points under dummy and
   combined obfuscation, and the CNN returns from 22–47 % (frozen) to 82–92 % macro-F1.
   The large Milestone 3 drops mostly reflected a train/test mismatch, not robust protection.
2. **More dummy traffic buys almost nothing against an adaptive attacker.** Raising the dummy rate
   from 0.1 to 1.0 packets/s increases event-window byte overhead from 8 % to 78 % but lowers the
   adaptive RF's within-session event macro-F1 only from 94.2 % to 91.4 %.
3. **Padding and jitter (medium levels) have no material effect** on adaptive attackers.
4. **The one sizeable adaptive reduction is narrow.** In remote-phone background windows, macro-F1
   falls from 88 % (RF) / 94 % (CNN) to ≈ 71–73 %, but entirely because one device (tplink-plug) is
   no longer recognised; the other four are still identified at 88–100 % recall.
5. **The activity-aware dummy scheduler did not qualify.** Under the pre-registered rule
   (validation data only; overhead at most half of constant-rate dummies), none of the 8 settings
   was eligible, and all of them made validation identification slightly *easier* than
   constant-rate dummies. As agreed, the threshold was not relaxed and the scheduler was not
   tested on the test set.

These are negative results for the current hand-designed mechanisms. They motivate the planned
learned (RL) obfuscation, which must be evaluated against adaptive attackers from the start.

## 2. What was done

| Objective | Implementation |
|---|---|
| A. Adaptive attackers | RF (39 summary features, 500 trees) and 1D-CNN retrained on obfuscated training traffic with the unchanged Milestone 1/2 pipelines and hyperparameters. Train, validation and test traffic are obfuscated with **independent random streams**, so the attacker never sees the exact noise of the test traffic. CNN input normalisation is fitted on obfuscated training data only. |
| B. Multi-seed experiments | Design T: 5 transformation seeds × model seed 42. Design M: 5 model seeds (42–46) × one transformation seed. The two sources of variation are reported separately; mean, sample sd and 95 % t-intervals; no significance tests. |
| C. Activity-aware dummies | Dummy rate rises with recent real activity: λ(t) = λ_min + (λ_max − λ_min)·min(1, n/k), where n counts real packets in the previous W seconds (strictly causal). Setting chosen on validation data only, then frozen. |
| D. Trade-off analysis | Byte overhead (window and whole-trace), dummies per window, added latency, latency-bound violations, processing time; trade-off plots and confusion matrices. |

Evaluation protocols (unchanged from Milestone 2): **within-session** (11 devices, temporally
blocked train/val/test inside the same capture) and **remote-phone holdout** (5 devices, trained
on local-phone captures, tested on remote-phone captures). Event windows cover 1 s before to 30 s
after a scripted trigger; background windows contain no scripted event.

Conditions: original; uniform padding 0–128 B; block padding to multiples of 128 B; jitter 0–10 ms;
constant-rate dummies 0.1 / 0.5 / 1.0 per s; two combined conditions (medium padding + jitter +
0.5 dummies/s). All shaping is outbound only, at an assumed 10 Mbit/s link with a 50 ms
added-latency bound.

### Integrity checks (all passed)

* With no obfuscation, the adaptive pipeline reproduced the Milestone 2 test accuracy and
  macro-F1 **exactly** for all 5 CNN seeds and the RF, in both protocols and both window kinds.
* Test rows never overlap training or validation rows (asserted in code and tested); the activity
  scheduler selection never transformed or read test data.
* 270 automated tests pass (23 new, including a real-data reproduction test).
* No latency-bound violations; no window exceeded the 256-packet sequence length.

## 3. Results

Test macro-F1 (%), transformation seed 1101, mean ± sd over 5 model seeds (Design M). "Frozen" =
Milestone 2 models applied to obfuscated test traffic without retraining.

| Protocol / windows | Condition | Window byte overhead | Frozen CNN | Adaptive CNN | Adaptive RF |
|---|---|---:|---:|---:|---:|
| Within-session, event | original | 0 % | 94.4 ± 1.5 | 94.4 ± 1.5 | 96.7 |
| | 0.5 dummies/s | 39 % | 46.6 ± 10.1 | 92.3 ± 1.4 | 92.0 ± 0.6 |
| | combined (uniform padding) | 49 % | 40.4 ± 6.8 | 92.4 ± 0.7 | 92.7 ± 0.5 |
| Within-session, background | original | 0 % | 88.7 ± 0.6 | 88.7 ± 0.6 | 90.9 ± 0.2 |
| | 0.5 dummies/s | 106 % | 26.1 ± 1.7 | 84.8 ± 2.3 | 88.2 ± 0.3 |
| | combined (uniform padding) | 116 % | 24.0 ± 2.9 | 82.5 ± 3.8 | 87.6 ± 0.3 |
| Remote holdout, event | original | 0 % | 93.5 ± 7.0 | 93.5 ± 7.0 | 100.0 |
| | 0.5 dummies/s | 39 % | 79.8 ± 12.8 | 84.8 ± 10.4 | 100.0 |
| | combined (uniform padding) | 54 % | 76.8 ± 14.3 | 81.9 ± 10.8 | 98.0 ± 2.5 |
| Remote holdout, background | original | 0 % | 94.0 ± 5.3 | 94.0 ± 5.3 | 88.1 |
| | 0.5 dummies/s | 233 % | 41.4 ± 4.9 | 71.3 ± 4.7 | 73.3 ± 0.1 |
| | combined (uniform padding) | 255 % | 38.5 ± 4.1 | 70.8 ± 4.2 | 73.2 ± 0.1 |

Window byte overhead is relative to the real bytes in the evaluated window. Background windows
carry little real traffic, so the same dummy rate gives a much higher percentage there; at the
whole-trace level 0.5 dummies/s adds 93 % (within-session) and 106 % (remote) of the bytes.

Effect of the dummy rate on the adaptive RF (Design T, mean over 5 transformation seeds,
within-session event windows):

| Dummies per second | 0 | 0.1 | 0.5 | 1.0 |
|---|---:|---:|---:|---:|
| Window byte overhead | 0 % | 7.9 % | 39.1 % | 77.8 % |
| Adaptive RF macro-F1 | 96.7 % | 94.2 % | 92.6 % | 91.4 % |
| Frozen RF accuracy | 97.5 % | 89.9 % | 62.9 % | 39.9 % |

Activity-aware scheduler selection (validation only): reference constant-rate overhead 51.9 %,
budget 26.0 %; candidate overheads 31.0–97.4 %; candidate validation macro-F1 96.5–97.5 % vs
95.4 % for the reference. **No candidate selected.**

## 4. Interpretation and caveats

* Accuracy and macro-F1 measure how well these two attackers identify devices. They are not formal
  privacy guarantees, and lower values against a frozen model are not evidence of privacy.
  No differential privacy is implemented.
* Both attackers are lower bounds on a real adversary. Their hyperparameters were fixed, not
  re-tuned on obfuscated data, and no Transformer attacker was trained.
* Remote-holdout event results for the CNN vary strongly with the model seed (sd ≈ 10 points), and
  its validation score is saturated at 100 %, so epoch selection there is uninformative. The RF is
  the stronger and more stable attacker in that setting; conclusions should use the strongest
  attacker per setting.
* Test sets are small (e.g. 600 remote event windows over 5 devices); with 5 seeds, the intervals
  are descriptive only.
* Results come from a traffic replay simulator (outbound-only shaping, assumed link rate, no TCP
  dynamics); nothing was deployed on physical devices.
* The activity-aware scheduler was tested only over the approved 8-setting grid. Its failure
  applies to that grid and the pre-registered budget, not to activity-aware shaping in general.

## 5. Suggested next steps (for discussion)

1. Use adaptive attackers as the standard evaluation for every future defence, including the RL
   agent's reward.
2. Investigate why tplink-plug becomes indistinguishable under dummies while the other devices do
   not; that may indicate which traffic features a learned policy should target.
3. Decide whether to widen the activity-aware grid or the overhead budget. This is a new research
   decision; it was not done automatically.
4. Proceed to the RL (PPO) environment only after agreeing on the attacker set and the
   privacy–overhead objective.

## 6. Where to find everything

| Item | Location |
|---|---|
| Decisions D34–D40 | `00_Project_Management/research_decisions.md` |
| Full result tables (all conditions, overhead, timing, variance sources) | `05_Experiments/results/adaptive_obfuscation/20261126_m4_adaptive/summary.md` (git-ignored, local) |
| Per-class results and confusion matrices | `.../20261126_m4_adaptive/per_class.md`, `.../plots/confusion_*.png` |
| Trade-off and frozen-vs-adaptive plots | `.../20261126_m4_adaptive/plots/tradeoff_{event,background}.png`, `frozen_vs_adaptive.png` |
| Scheduler selection | `05_Experiments/results/adaptive_obfuscation/20261126_m4_actsel/selection.json`, `.../20261126_m4_adaptive/plots/activity_selection.png` |
| Experiment log entries | `07_Documentation/experiment_log.md` (EXP-2026-11-26-ACTSEL, EXP-2026-11-26-ADAPT) |
| How to reproduce | `07_Documentation/reproducibility.md`, section "Adaptive attacker evaluation (Milestone 4)" |
