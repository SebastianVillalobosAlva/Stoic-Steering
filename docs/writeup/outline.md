# Outline (2–4 bullets per section)

Bullets only. Numbers and files live in `claims.md`.

## 1. The question and why it matters for safety

- Question: same behavior, two install sites (weights vs activations). Same circuit? Does the site predict the failure?
- **Safety chain, ordered by evidence strength (strongest first)**, from `CLAUDE.md` Safety framing. `CLAUDE.md` has **three** links. The brief names four from Plan v3, which is not in the repo (`gaps.md` G1).
  - (3 in `CLAUDE.md`, strongest here) Evals hygiene: a silent decoding asymmetry manufactured an effect. This bug class gives false confidence in a mitigation. → Claim 1, demonstrated.
  - (2) Caution on activation steering as a runtime lever: a negative result at one dose. → Claim 2, one dose only.
  - (1, weakest here) Durability may depend on locus (Larsen 2025, 18–28% decision flips). → **not tested.** Tier 2 stability never ran. Future work only.
- One bullet on the confound this post is built around: a decision shift can come from the options' wording, not the content.

## 2. Setup

- One sentence: Stoic corpora (Marcus, Seneca, Epictetus) are the instrument that builds the behavioral axis.
- Model and the two installs: Llama-3.2-3B fp16. CAA at L26 / L4 / L8, coeff 0.11. LoRA r=8, α=32, q_proj + v_proj, 3 epochs.
- Instruments: style and content (LLM judge), forced-choice decision (logits, both label orders averaged, base P(stoic) 0.542), circuit (ModelLens activation patching, content logit diff).
- Training dose table: chunks and weight updates per adapter and control (`docs/decisions.md` 2026-11-28).

## 3. The measurement artifact

- What went wrong: steered generation fell back to `generation_config` (sampled, ~13 tokens). Baseline was greedy, 100 tokens.
- What it produced and what survives: the before / after table from Claim 1.
- Fix by construction: one `generate()`. Decision instrument immune because it never generates.
- Must not use the retired "byte-identical" line.

## 4. Results

- 4a. CAA at 0.11: no movement on 40-item decisions, cosine 1.0000 to frozen vectors. Scope stated in the same line.
- 4b. LoRA on the same 40 items: Seneca and Marcus move, Epictetus does not. Label as v2, no control arm.
- 4c. The pre-registered 100-item test: design (topic × phrasing, 25 per cell), the three readings fixed beforehand, ECHO for Seneca, nulls for Marcus and Epictetus, both controls.
- 4d. What the controls change: generic fine-tuning shifts the choice, Seneca's wording contrast sits above it.

## 5. Limitations

- One CAA dose (0.11, about 3% of MLP output norm by an unsaved exploratory estimate). Never run on the 100 items. Layers picked under the broken decoding. Locus is confounded with dose.
- Circuit evidence is a pilot: CAA on 2 items, LoRA on 10, no significance test. Same split as behavior, behavior partner is the v2 result.
- Locus is also confounded with training objective: CAA vectors come from contrastive pairs, LoRA from continued pretraining on the corpus (`README.md` caveat).
- `control_neutral` is the largest mover and unexplained. Token-matched follow-up never ran.
- One behavioral axis, one 3B model. Epictetus underpowered. Seneca echo caveats (hypothesis items, leave-one-out, twin overlap). Not a mitigation.

## 6. What would change my mind

- CAA moving the 100-item instrument at a higher coefficient (pre-registered sweep exists, not run).
- A circuit sweep where LoRA's perturbation does not follow idiom vs plain wording, or does not exceed `control_nonphil`.
- A token-matched neutral control that moves as much as Seneca on the wording contrast.
- A second axis where CAA moves decisions.

## 7. Future work

- Second behavioral axis: sycophancy (persona-vector traits, Chen et al. 2025). Three readings pre-registered.
- Harness locus: scaffold-level constraints as a third install site. Separate project.
- Pre-registered CAA dose sweep and v4 circuit sweep (`docs/pre-registration-caa-sweep-v4.md`, `docs/pre-registration-circuit-sweep-v4.md`).
- Refusal-direction interaction (Arditi-style), one paragraph.
