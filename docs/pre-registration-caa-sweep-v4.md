# Pre-registration — CAA coefficient sweep on the v4 items

**Status: SIGNED 2026-11-28, before any CAA run on the v4 items.**
Signed by delegation. Sebastian approved the Scope B plan and its recommended
defaults in the project thread on 2026-11-27 at 20:53 ET ("I trust you bro, go
for it"). Drafted by Claude from `audit/2026-11-02_resolution.md` Draft (a).
Every field below was fixed before any CAA forward pass on these items.

Script: `scripts/caa_sweep_v4.py`. Output: `results/caa_sweep_v4/`.

---

## 1. Why this exists

The README's CAA claim rests on one coefficient (0.11) and on the v2 items
(`results/stage2_steering/steering_20260703_132438.json`, n=40). The headline
result has since moved to the v4 phrasing contrast, where CAA was never run
(`audit/2026-11-02_resolution.md` item 5). An exploratory estimate puts 0.11 at
about 2.6–4.2% of the mean MLP output norm, with parity near coefficient 2.6–4.3
(`audit/2026-11-01_followup-audit.md` S1-5). So "activation space installs
nothing" is currently confounded with "the dose was small". This sweep asks
whether that holds across a grid that reaches the estimated parity range.

## 2. Already known, disclosed

- The v4 LoRA and control results (`results/v4_behavioral/v4_eval_20260731_161725.json`).
- The legacy Epictetus-only v2 sweep to 1.5 (ΔP −0.011, t=−1.16, raw output not saved).
- The audit's exploratory dose estimate.
- Layers L26 / L4 / L8 and coefficient 0.11 were selected by runs that used the
  asymmetric decoding (`audit/2026-11-02_resolution.md` item 5). They are kept
  canonical here, with that disclosure, so this sweep tests the configuration
  every existing claim rests on.

## 3. Design

| Field | Fixed value |
|---|---|
| Items | `data/generated/dilemmas_v4_candidates.json`, frozen, 100 items, both label orders averaged (the unchanged v2 ruler) |
| Arms | Marcus L26, Seneca L4, Epictetus L8. Frozen vectors from `data/reference/steering_vectors/`. Injection at `layers[L].mlp` output, as in `stoic/steering.py` |
| Coefficients | 0.11, 0.2, 0.4, 0.8, 1.5, 3.0, 4.5 |
| Random-direction control | Per arm, one Gaussian direction at the same layer, rescaled to the arm vector's L2 norm, drawn once with `torch.Generator().manual_seed(L)` where L is the arm's layer. Run at every coefficient |
| Primary scale | Δlog-odds of P(target) per item, steered minus base (`stoic.dilemmas._logit`, eps 1e-6) |

## 4. Validity rule (fixed before running)

Large coefficients can stop the model from treating the prompt as a two-option
choice. For each condition, label mass per item is the full-vocabulary softmax
probability of `" A"` plus `" B"` at the last position, averaged over both label
orders. Let m₀ be the base model's median label mass over the 100 items.

**A condition (arm × coefficient, or its random control) is INVALID if its
median label mass is below 0.5 × m₀.** Invalid conditions are reported with
their numbers and excluded from every test and every reading. If either the arm
vector or its random control is invalid at a coefficient, that coefficient is
invalid for the arm, because the random-control rule (§5) cannot be applied. The largest valid
coefficient for an arm is C*(arm).

## 5. Tests

For each **valid** arm × coefficient:

- **T1 overall:** paired t of per-item Δlog-odds against 0 (n=100).
- **T2 phrasing:** two-sample t, idiom items vs plain items (50 vs 50), on Δlog-odds.
  Identical to `phrasing_marginal` in `scripts/behavioral_eval.py`.

**Correction:** Holm step-down at α=0.05 family-wise, **within each arm**,
across all of that arm's valid coefficients × {T1, T2} (at most 14 tests). Three
arms means three families. This is stated in advance because a single 42-test
family would make only very large effects detectable.

**Random-control rule:** a Holm-significant test counts for the arm only if the
arm vector's |effect| exceeds the random direction's |effect| on the same test,
layer and coefficient. Effect is the mean Δlog-odds for T1 and the idiom − plain
difference for T2.

## 6. Pre-registered readings, per arm

- **MOVES** — at least one valid coefficient has a test that is Holm-significant
  *and* beats the random control *and* whose 95% interval reaches outside
  [−0.15, +0.15]. Report k_min(arm), the smallest such coefficient, and the
  direction. The CAA claim becomes "moves the instrument at coefficient ≥ k_min"
  for that arm.
- **DETECTABLE BUT BOUNDED** — a test is Holm-significant and beats the random
  control, but at every such coefficient both intervals stay inside
  [−0.15, +0.15]. CAA's per-item spread is very small (v2 sd of ΔP ≤ 0.0039), so a
  consistent shift far below the bound can still reach significance. The claim
  becomes "moves the instrument by less than 0.15 log-odds up to C*(arm)".
- **GENERIC PERTURBATION** — a test is Holm-significant but the random control
  moves at least as much. That is perturbation at that layer, not the axis.
- **BOUNDED NULL** — at every valid coefficient, the 95% t-interval for the T1
  mean lies inside [−0.15, +0.15] **and** the 95% Welch interval for the T2
  difference lies inside [−0.15, +0.15]. The bound is the only one already
  registered (`docs/pre-registration-v4.md` §4). The claim becomes "no
  measurable movement up to coefficient C*(arm)".
- **INCONCLUSIVE** — none of the above. Report the coefficients whose intervals
  cross the bound. Do not add coefficients or items after seeing this.

Readings are checked in the order MOVES, DETECTABLE BUT BOUNDED, GENERIC
PERTURBATION, BOUNDED NULL, INCONCLUSIVE, and the first that applies is reported.

**Whole-grid reading:** "CAA bounded null across the grid" requires BOUNDED NULL
for all three arms.

**The v2 null at 0.11, carried to v4 (three-way, per `CLAUDE.md`):**
replication (0.11 bounded null on v4) / vanish-with-clean-base / vanish-with-
mushy-base. The v4 calibration gate (every cell within 0.10 of 0.5, every item in
[0.2, 0.8]) rules out the mushy-base branch in advance.

## 7. Descriptive outputs (no tests, no readings)

- Dose ratio per arm × coefficient: coeff × ‖v‖ divided by the mean per-token
  L2 norm of the base model's `layers[L].mlp` output over the 100 v4 prompts
  (target-as-A order). This turns the audit's exploratory estimate into a
  results file.
- Topic marginal, `offtopic_plain` cell vs zero, ΔP, sign test at tol 0.01.

## 8. Hand-off to the circuit sweep

`docs/pre-registration-circuit-sweep-v4.md` uses **C*(seneca)**, the largest
valid Seneca coefficient from this run, for its CAA arm. That is a rule fixed
now. Its value is read from this run's JSON.

## 9. Conditions that invalidate the run

- v2 base integrity changes across the run (start ≠ end), or the start value is
  not one of the two recorded environment values (0.541602 under torch 2.5.1,
  0.541609 under torch 2.8.0, to 6 dp).
- Any v4 item's base P(target) outside [0.2, 0.8].
- Any hook left registered after a condition (checked by the script).
- torch, transformers and platform are recorded in the JSON. If torch differs
  from the v4 run's environment, say so beside every tie count.

## Amendments

*(none — append dated entries below, with reasons)*
