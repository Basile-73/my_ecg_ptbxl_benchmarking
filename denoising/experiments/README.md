# Experiments behind the paper

26 experiments, 88 trainings. Where `pairs.csv` exists, only the listed model/data combinations belong to the experiment.

| experiment | trainings | paper use |
|---|---|---|
| `LS_mamba_ptb_xl_non_linear_8.1` | 6 | downstream: lead-specific UNet-Mamba, leads 0-5 |
| `LS_mamba_ptb_xl_non_linear_8.2` | 6 | downstream: lead-specific UNet-Mamba, leads 6-11 |
| `length_eu` | 4 | Fig. 5b: UNet |
| `length_eu_mamba_no_comp` | 4 | Fig. 5b: UNet-Mamba |
| `length_syn` | 4 | Fig. 5a: UNet |
| `length_syn_mamba_no_comp` | 4 | Fig. 5a: UNet-Mamba |
| `reproduce_eu` | 9 | Fig. 3c, Fig. 4, Table IX: baselines; Table X: 'No Comp' Mamba models |
| `reproduce_eu_non_linear_stability_test` | 2 | Fig. 3c: UNet-Mamba (_2); Fig. I: with compression (_3) |
| `reproduce_eu_non_linear_stage_2_best` | 1 | Fig. 3c, Table IX: DR-net-Mamba |
| `reproduce_eu_stability_test` | 1 | Fig. I: without compression |
| `reproduce_ptbxl` | 2 | stage-1 weights for DR-net baselines on PTB-XL |
| `reproduce_ptbxl_selected` | 7 | Fig. VII: baselines, 2 folds |
| `reproduce_ptbxl_selected_4` | 6 | Fig. VII: baselines, 4 folds |
| `reproduce_ptbxl_selected_6` | 6 | Fig. VII: baselines, 6 folds |
| `reproduce_ptbxl_selected_8` | 7 | Fig. 3b, Table VIII, Fig. VII, downstream: baselines, 8 folds |
| `reproduce_ptbxl_selected_mecge_4` | 1 | Fig. VII: MECGE, 4 folds |
| `reproduce_ptbxl_selected_mecge_6` | 1 | Fig. VII: MECGE, 6 folds |
| `reproduce_ptbxl_selected_non_linear_stability` | 1 | Fig. VII: UNet-Mamba, 2 folds |
| `reproduce_ptbxl_selected_non_linear_stability_4` | 1 | Fig. VII: UNet-Mamba, 4 folds |
| `reproduce_ptbxl_selected_non_linear_stability_6` | 1 | Fig. VII: UNet-Mamba, 6 folds |
| `reproduce_ptbxl_selected_non_linear_stability_8` | 1 | Fig. 3b, Fig. VII, downstream: UNet-Mamba, 8 folds |
| `reproduce_ptbxl_selected_non_linear_stage_2_best` | 1 | Fig. VII: DR-net-Mamba, 2 folds |
| `reproduce_ptbxl_selected_non_linear_stage_2_best_4` | 1 | Fig. VII: DR-net-Mamba, 4 folds |
| `reproduce_ptbxl_selected_non_linear_stage_2_best_6` | 1 | Fig. VII: DR-net-Mamba, 6 folds |
| `reproduce_ptbxl_selected_non_linear_stage_2_best_8` | 1 | Fig. 3b, Fig. VII, downstream: DR-net-Mamba, 8 folds |
| `reproduce_syn` | 9 | Fig. 3a, Table VII |
