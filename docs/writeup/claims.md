# The three claims

Wording is a one-sentence suggestion per claim. Sebastian owns the final wording.
Every number below was read from the named JSON on 2026-12-21.

---

## Claim 1: a silent decoding fallback manufactured the activation-steering effect

**Suggestion:** "A silent decoding fallback manufactured judge-scored activation-steering effects that disappear once steered and baseline text are decoded the same way."

| Part | Number | N, test | File |
|---|---|---|---|
| Mechanism | steered call omitted `do_sample` / `max_new_tokens`, fell back to `generation_config` (sampled, ~13 tokens). Baseline greedy, 100 tokens. | code path | `docs/measurement-artifact.md` |
| Earlier content effect | +0.408 / +0.583 / +0.767 (Marcus / Seneca / Epictetus) | 12 prompts × 5 seeds, mean ± 1σ | `docs/measurement-artifact.md` |
| Earlier style effect | +1.00 / +1.42 / +1.58 | same | `docs/measurement-artifact.md` |
| Matched greedy content | −0.175 ± 0.054 / −0.117 ± 0.054 / −0.117 ± 0.080 | same | `results/stage3_content_judge/content_20260704_192154.json` |
| Matched sampled content | +0.075 ± 0.165 / −0.042 ± 0.204 / −0.192 ± 0.329 | same | `results/stage3_content_judge/content_sampled_20260705_001353.json` |
| Matched style | greedy −0.150 / −0.100 / +0.050, sampled −0.033 / −0.017 / −0.017 | same, ≥2σ rule | `results/style_validation/style_20260705_212411.json` |
| Decision instrument immune | one forward pass over A/B logits, no generation | by construction | `stoic/dilemmas.py` |

- **Altitude:** "the positive effect does not survive", not "CAA output equals baseline". Greedy content means are negative with ±1σ excluding zero.
- **Retired, must not come back:** "byte-identical, so the residual is judge noise" (identical in 2/12, 5/12, 6/12). Receipt: `docs/measurement-artifact.md` 2026-11-28 note.
- Status: **supported** (M1, M2, M4).

---

## Claim 2: at one dose, activation addition moved nothing that weight adaptation moved

**Suggestion:** "At coefficient 0.11, activation addition did not move the forced-choice instrument, while weight adaptation did (v2 items, no control arm)."

| Part | Number | N, test | File |
|---|---|---|---|
| CAA decisions, v2 | ΔP t=−0.5427 (p=0.5904) / 0.1557 (p=0.8770) / −1.1442 (p=0.2595) | 40 items, paired t | `results/stage2_steering/steering_20260703_132438.json` |
| CAA vectors match frozen | cosine 1.0000 ×3 | threshold ≥0.99 | same |
| LoRA Seneca, v2 | ΔP +0.0606, t=2.5761, p=0.0139. Δlog-odds +0.3081, t=2.3931, p=0.0216 | 40, paired t | `results/stage4_lora_dilemmas/lora_dilemmas_20260717_152132.json` |
| LoRA Marcus, v2 | ΔP +0.0307, t=1.9953, p=0.0530. Δlog-odds +0.1606, t=2.1845, p=0.0350 | 40, paired t | same |
| LoRA Epictetus, v2 | ΔP +0.0003, t=0.0737, p=0.9416 | 40, paired t | same |
| Base integrity | 0.541602 → same, drift 0.0 | — | same |

- **Must carry everywhere:** "at coefficient 0.11". One coefficient, v2 items only. Not an equivalence test.
- **Must disclose:** layers and 0.11 were picked using runs that had the decoding asymmetry (`audit/2026-11-02_resolution.md` item 5).
- **Must disclose:** the v2 LoRA run had no control arm. Claim 3's controls show fine-tuning on unrelated text also moves the choice.
- **Must disclose:** locus is confounded with objective. CAA is built from contrastive pairs, LoRA is continued pretraining (`README.md` caveat).
- **Must disclose:** CAA was never run on the v4 items. The 100-item test has no activation-space arm.
- Status: **supported at its stated scope** (A1, L1, L2). Superseded as a general "LoRA reaches decisions" claim by claim 3. Receipt: `docs/claim-revision-v4.md`.

---

## Claim 3: the weight-space shift is wording echo, on top of a generic fine-tuning shift

**Suggestion:** "A pre-registered test at n=100 showed that Seneca's adapter-specific decision shift is echo of the options' wording, and that fine-tuning on unrelated text also moves the choice."

| Part | Number | N, test | File |
|---|---|---|---|
| Pre-registration | committed `861e9d5` 2026-07-30, before the run | — | `docs/pre-registration-v4.md` |
| Seneca phrasing contrast | idiom +0.0992 vs plain −0.0833 Δlog-odds, t=2.4778, p=0.0149 < Holm 0.0167, exceeds both controls | 50 / 50, two-sample t, Holm ×3 | `results/v4_behavioral/v4_eval_20260731_161725.json` |
| Seneca reasoning cell (off-topic, plain) | −0.0698, t=−1.1008, p=0.2819. 95% CI t(24) [−0.201, +0.061] excludes +0.15 | 25, one-sample t | same |
| Seneca overall | +0.0080, t=0.2111, p=0.8332 | 100, paired t | same |
| Marcus overall | −0.0410, t=−1.8546, p=0.0666 | 100, paired t | same |
| Epictetus overall | −0.0102, t=−1.4677, p=0.1454 (53/100 ties) | 100, paired t | same |
| `control_nonphil` | −0.0363, t=−1.4393, p=0.1532. Idiom > plain p=0.0554 | 100 | same |
| `control_neutral` | −0.2047, t=−2.4729, p=0.0151 | 100 | same |
| Base integrity | 0.5416093931 → same, drift 0.0 | — | same |

- **Two facts, both in the claim:** (1) for Seneca only, an adapter-specific effect exists and tracks wording, not reasoning. Marcus and Epictetus show no axis effect. (2) generic fine-tuning moves the choice, and `control_neutral` moves it more than any philosopher arm.
- **Do not word it as** "fine-tuning in general, not Stoic content". Seneca's contrast exceeds both controls.
- **Do not word it as** "weight adaptation moves the choice through register" without naming Seneca. It is one adapter of three.
- **One training run per adapter.** Each LoRA was trained once (seed 0), each control once (seed 42). No adapter-seed variance exists, so "Seneca's adapter" is one draw.
- **Caveats that travel with it:** 40 of 100 items generated the hypothesis (60-new-item contrast +0.148, p=0.117, exploratory). Leave-one-out fragile (exploratory). 17 of 50 twin ids share a situation. Controls match philosopher adapters on weight updates only (`docs/decisions.md` 2026-11-28).
- **Compare like with like:** v2 Δlog-odds t=2.3931 → v4 Δlog-odds t=0.2111. `CLAUDE.md` beat 3's "+0.1345, t=2.34" is the v3 number.
- Status: **supported as the pre-registered ECHO reading** (L3–L8).

---

## Moved to limitations (not a claim)

- Circuit analysis shows the same split as the behavioral instruments. **Pilot only:** CAA on 2 items, LoRA on 10 items, no significance test (C5). Approved wording: "the circuit analysis shows the same dissociation as the behavioral instruments".
- Epictetus is an underpowered arm, not a null finding (P1). 123 chunks / 24 weight updates vs Marcus 437 / 84 and Seneca 540 / 102.

## Retired wording (must not appear)

- "predicted behavioral outcomes from circuit analysis before benchmarking" / "predicted before measured"
- "Stoic vector reliably shifts register, not decisions"
- "byte-identical, so judge noise"
- "Marcus is a passivity prior", "Seneca moves both stance buckets" (not supported, receipt still owed, see `gaps.md` G4)
- "LoRA reaches decisions" without the v2 label
