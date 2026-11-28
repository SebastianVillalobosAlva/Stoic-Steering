# Pre-registration — circuit sweep on v4 idiom/plain twins

**Status: SIGNED 2026-11-28, before any circuit run on v4 items.**
Signed by delegation. Sebastian approved the Scope B plan and its recommended
defaults in the project thread on 2026-11-27 at 20:53 ET ("I trust you bro, go
for it"). Drafted by Claude. This is the separate pre-registration that
`docs/pre-registration-v4.md` §7 deferred.

Script: `scripts/exp12_v4_twins.py`. Output: `results/exp12_circuits/`.

---

## 1. Why this exists

v4 returned ECHO for Seneca: idiom-worded items move +0.0992 Δlog-odds, plain
items −0.0833 (p=0.0149, Holm-significant), and the off-topic plain cell is a
bounded null. Every circuit result so far is on v2 items (Exp 12, 12b, 12c), and
the CAA circuit evidence is two items. This sweep asks whether the LoRA circuit
change follows the wording that drives the behavior, whether it exceeds a
non-philosophical LoRA, and whether CAA touches the circuit at the strongest
valid coefficient.

## 2. Gate: the harness must reproduce first (step S1)

Before any v4 circuit, re-run `python scripts/exp12_circuit_analysis.py analyze
--item ctrl_03` and compare with `results/exp12_circuits/exp12_20260706_231538.json`.

**Pass:** for all 7 conditions, `clean_metric` and `total_effect` within 0.05 of
the saved values, and node-name sets with Jaccard similarity ≥ 0.9.
**Fail:** stop. Do not run this sweep. Report it as environment drift and fall
back to Scope A for the circuit claim.

## 3. Items (selection rule fixed now)

v4 has 17 twin ids whose idiom and plain versions share an identical situation,
so only the option wording differs. Rule: per stance, alternate topic in id
order, 5 pairs per stance.

| Stance | Pairs (plain / idiom) |
|---|---|
| accepting | core_01, offtopic_01, core_02, offtopic_02, core_03 |
| active | core_06, offtopic_07, core_07, offtopic_09, core_08 |

20 items in total, 6 core pairs and 4 off-topic pairs.

## 4. Conditions

| Label | What |
|---|---|
| `base` | unmodified Llama-3.2-3B, the yardstick |
| `lora_seneca` | `models/lora_seneca_clean`, fresh base merge |
| `lora_control_nonphil` | `models/lora_control_nonphil`, fresh base merge |
| `caa_seneca` | Seneca vector at L4, coefficient C*(seneca) from the CAA sweep (rule in `docs/pre-registration-caa-sweep-v4.md` §8) |

Same harness as Exp 12: ModelLens `discover_circuit`, content metric
logit(" A") − logit(" B") at the last position, clean = Stoic option as A,
corrupted = options swapped, importance threshold 0.15. The metric is asserted
not to be ModelLens's default.

## 5. Quantities

- c = ½ (clean_metric − corrupted_metric). Δc = c(condition) − c(base). Δc > 0
  means pushed toward the Stoic option.
- Raw max node shift = max over nodes present in both circuits of
  |effect(condition) − effect(base)|. Normalized max node shift (Exp 12c's
  measure) is reported beside it.
- Late-gate resolvability per base circuit: ≥3 nodes in blocks ≥23 and max
  |normalized effect| ≥ 0.2 (the Exp 12b rule).

**Floor rule:** a pair enters the H1 test only if both twins' base circuits are
resolvable. An item enters H2 only if its own base circuit is resolvable. If fewer
than 8 pairs remain, H1 is INCONCLUSIVE.

## 6. Tests

- **H1 (wording):** D = Δc_seneca(idiom twin) − Δc_seneca(plain twin), per pair.
  Two-sided Wilcoxon signed-rank against 0 over the pairs.
- **H2 (beyond generic fine-tuning):** per item, raw max node shift for
  `lora_seneca` vs `lora_control_nonphil`. Two-sided paired Wilcoxon over items.

Holm at α=0.05 family-wise across {H1, H2}.

## 7. Pre-registered readings

- **TRACKS WORDING** — H1 Holm-significant with median D > 0 (the behavioral
  direction), **and** |median D| for Seneca exceeds |median D| computed the same
  way for `lora_control_nonphil`. The circuit change follows the wording.
- **SENECA-SPECIFIC, NOT WORDING** — H1 fails, H2 Holm-significant with Seneca
  larger. Seneca changes the circuit more than generic fine-tuning, but not
  differently by wording.
- **GENERIC PERTURBATION** — H1 fails and H2 fails (or H2 favors the control).
  The circuit change is fine-tuning in general, not the axis.
- **INCONCLUSIVE** — the floor rule leaves fewer than 8 pairs, or H1 is
  significant in the opposite direction (median D < 0). Report plainly.

**CAA arm (fixed threshold, no test):** if the normalized max node shift of
`caa_seneca` vs base is ≤ 0.015 on every resolvable item (the largest CAA shift
seen in Exp 12), CAA is a circuit-level no-op at C*(seneca) on these items.
Otherwise list the items above 0.015 with their values. If the CAA sweep read
MOVES for Seneca, this is the matched-effect comparison, and its numbers are
reported beside `lora_seneca` item by item.

## 8. Guards

- One fresh base per adapter merge. The base model is never merged into.
- Base integrity: per-item base P(target) recorded at start and end, drift must
  be 0. Any drift flags the run.
- The steering hook lives in the `steering()` context manager only.
- torch, transformers and platform recorded in the JSON.

## 9. Not decided here

A stance test (compromised as confirmatory on these items, resolution Draft b),
Marcus and Epictetus circuits, and `lora_control_neutral` circuits. They may be
added later only as labeled exploratory runs.

## Amendments

*(none — append dated entries below, with reasons)*
