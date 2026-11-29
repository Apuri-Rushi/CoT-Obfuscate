**Table 2.** M4 within-session test macro-F1 (%). Macro-F1 columns: Design M (transform seed 1101, model seeds 42–46). Window byte overhead: Design T (mean over 5 transformation seeds). For "original", the frozen and adaptive CNN values are identical by construction: no shaping is applied, so both are the M2 models evaluated on the same unshaped windows.

| Windows | Condition | Adaptive RF | Frozen CNN | Adaptive CNN | Window byte overhead |
|---|---|---:|---:|---:|---:|
| event | original | 96.7 | 94.4 ± 1.5 | 94.4 ± 1.5 | 0 % |
| event | dummy_medium | 92.0 ± 0.6 | 46.6 ± 10.1 | 92.3 ± 1.4 | 39.1 % |
| event | combined_medium_uniform | 92.7 ± 0.5 | 40.4 ± 6.8 | 92.4 ± 0.7 | 48.7 % |
| background | original | 90.9 ± 0.2 | 88.7 ± 0.6 | 88.7 ± 0.6 | 0 % |
| background | dummy_medium | 88.2 ± 0.3 | 26.1 ± 1.7 | 84.8 ± 2.3 | 106.1 % |
