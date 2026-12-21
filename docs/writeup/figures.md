# Figures

## What exists (`scripts/make_figures.py` → `results/figures/`)

| Figure | Data | Encodes a superseded claim? | Use in post |
|---|---|---|---|
| `fig_lora_decision_shift.png` | `stage4_lora_dilemmas/lora_dilemmas_20260705_225558.json` (same numbers as `..._20260717_152132.json`) | **Yes.** Title "LoRA reaches the decision layer — with structure" (`make_figures.py:115`). Subtitle "Seneca moves both stance buckets", "(passivity prior)" (`:116-117`). Both in the pixels. | Only if regenerated with v2 label and no stance claims. Probably cut, since Figure 1 below replaces it. |
| `fig_three_depths.png` | latest style / content / Stage 2 / Stage 4 JSONs **plus** `data/reference/judges/eval_*.json` | **Yes.** LoRA style and content panels come from the old pre-cleaning adapters (2026-05-27). Decision panel uses the clean adapters. One figure mixes two adapter sets. | Regenerate as CAA-only before/after matched decoding (Claim 1), or drop the LoRA style/content bars. |
| `fig_exp12c_node_shift.png` | `exp12_sweep_20260708_124712.json` | **Partly.** Title "robust at the median" and subtitle "Median lead 2.2×" with no significance test, 10 items (`:172-173`). | Limitations section only, retitled as pilot. |
| `fig_exp12c_delta_abs_c.png` | same | No. It shows the null (Δ\|c\| scatter around zero). | Optional, appendix. |
| `exp12_circuits/*.png` (per-item graphs) | Exp 12 / 12b / 12c | No claim text checked. n=1 each. | Raw material for a circuit panel. |

## What does not exist

- A v4 figure (idiom vs plain by arm, with both controls). Called for in `docs/claim-revision-v4.md` R6. **Not built.**
- Figure 1 as planned (CAA vs LoRA circuit side by side, `CLAUDE.md` step 5). **Not built.**
- Figures 2 and 3 from the plan (pair-quality flip, CAA coefficient sweep). **Not built.** The sweep data is not in the repo (legacy tracker only, Epictetus only), so the sweep figure cannot be made from repo files.

## What Figure 1 should show

**Proposal (departs from `CLAUDE.md` step 5, Sebastian's call):** Figure 1 is the v4 decision figure, not the circuit figure.

- Why: under Set A the load-bearing result is Claim 3, n=100, pre-registered. The circuit comparison is a pilot (2 and 10 items) and now sits in limitations. A lead figure built on a pilot puts the weakest evidence first.
- Panel: Δlog-odds vs base, idiom vs plain, one pair of bars per arm: Seneca, Marcus, Epictetus, `control_nonphil`, `control_neutral`. 95% CIs (t, df=49). Marker on the Holm-significant contrast.
- Optional inset or second panel: the off-topic / plain cell per arm with the +0.15 bound drawn as a line.
- Data: `results/v4_behavioral/v4_eval_20260731_161725.json` `per_arm.*.planned.descriptive` and `steered_p_target` for per-item CIs. $0, no model load.
- Caption must carry: n per bar, test, pre-registration link, "CAA not run on these items".

**If you keep the plan's Figure 1** (circuit side by side): use the ctrl_03 graphs (base, CAA Seneca, LoRA Seneca) from `exp12_20260706_231538.json`, title it as one item, and put the v4 figure second.
