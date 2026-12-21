# Integrity pass, 2026-12-21

Run with the `portfolio-integrity-audit` checks on branch `claude/project-thread-8dq5yg` (includes the unmerged PR #1 receipts). Flags only. No repo prose was edited. Sebastian adjudicates each flag.

## Severity 1: credibility-threatening

```
[S1] README.md:51
   Claim: "Marcus is a broad *passivity prior*: it moves only the 'accepting' dilemmas"
   Check: n=1 / multiple comparisons, retirement receipt
   Why: 22/18 bucket split, 6 unadjusted t-tests on v2. Marcus has no axis effect at n=100. No receipt or v4 pointer for Marcus.
   Defensible: v2 stance split, exploratory, did not carry into the v4 test.
```
```
[S1] scripts/make_figures.py:115-117 → results/figures/fig_lora_decision_shift.png (pixels), README.md:47, results/README.md:145 (alt text)
   Claim: "LoRA reaches the decision layer — with structure", "Seneca moves both stance buckets", "(passivity prior)"
   Check: overclaim library ("reaches the decision layer" over-extended), n.s. bucket stated as a move
   Why: Seneca active bucket t=1.16, n.s. The figure's own legend marks it faded. v4 narrowed "reaches".
```
```
[S1] main branch: docs/measurement-artifact.md:44-45, CLAUDE.md:291, results/README.md Exp 12 finding 3
   Claim: "byte-identical, so the residual is judge noise", "predicted the split before behavior showed it"
   Check: retirement receipts
   Why: receipts exist only on PR #1. Until it merges, the public branch states two retired claims without receipts.
```
```
[S1] README.md:51 (v4 note)
   Claim: "a pre-registered powered test **confirmed it as the dominant effect**"
   Check: pre-registered gate wording, superlative without its scope
   Why: the pre-registered reading is ECHO, for Seneca only. "Dominant" is not a pre-registered outcome and reads as all three adapters.
   Defensible: "returned the pre-registered ECHO reading for Seneca."
```

## Severity 2: accuracy

```
[S2] README.md:43
   Claim: "LoRA's circuit perturbation is ordered Seneca > Marcus > Epictetus ≈ 0 — the same ordering as the decision shift."
   Check: n=1 discipline, confound disclosure
   Why: Epictetus ordering rests on 1 item, no test. The order equals the corpus-size order (540 / 437 / 123 chunks). The decision ordering it matches is v2, which v4 narrowed.
```
```
[S2] results/README.md:293, make_figures.py:172-173 (fig_exp12c_node_shift title)
   Claim: "Seneca produces the largest circuit perturbations — robust at the median"
   Check: superlative without a test
   Why: 10 items, no significance test. Median lead is descriptive. Also confounded with corpus size.
```
```
[S2] CLAUDE.md beat 3 ("Seneca's v2 shift (+0.1345 log-odds, t=2.34 on 40 items)")
   Check: number provenance
   Why: +0.1345 / t=2.3379 is the v3 overall (`v3_eval_20260730_133310.json`). v2 is +0.3081 / t=2.3931 (`lora_dilemmas_20260717_152132.json`).
```
```
[S2] CLAUDE.md:314 ("Marcus's v2 passivity prior did not replicate (−0.007...)")
   Check: number provenance
   Why: −0.007 is Marcus's v3 overall ΔP, not a stance test.
```
```
[S2] README.md (whole file)
   Claim: absence of `control_neutral`
   Check: confound disclosure
   Why: the largest v4 mover (−0.2047, p=0.0151) is not mentioned. It bears on any LoRA decision claim.
```
```
[S2] Every LoRA number (README, results/README, docs/writeup/claims.md)
   Check: single-run
   Why: each adapter trained once (seed 0), each control once (seed 42). No adapter-seed variance. Not stated next to the numbers.
```
```
[S2] fig_three_depths.png (make_figures.py:238-306)
   Check: confound disclosure
   Why: LoRA style/content bars are the old pre-cleaning adapters, decision bars are the clean ones. One figure, two adapter sets.
```

## Severity 3: hygiene

```
[S3] CLAUDE.md:140, :198 — Exp 12c labelled "n=1-per-stance". It is 5 per stance. The label fits 12 / 12b.
[S3] CLAUDE.md step 9 — "CAA coefficient sweep flat to 1.5". Epictetus only, no file in repo.
[S3] CLAUDE.md Safety framing — "ordered by how well the evidence supports them", but the untested durability link is first.
[S3] Reasoning-cell CI in docs uses df≈99 ([−0.196, +0.056]). t(24) gives [−0.201, +0.061].
```

## docs/writeup/ scaffold (self-check)

- Every number in `claims.md` was re-read from its named JSON on 2026-12-21.
- Retired wording appears only in the "must not appear" lists.
- No single-run delta is presented as a finding. Single-training-draw caveat added (G16).
- Two fixes made to my own scaffold during this pass: claim 3 and abstract bullet 5 now name Seneca, since Marcus and Epictetus have no axis effect.
- Altitude: no mitigation language. Every CAA line carries "at coefficient 0.11".

## Scope

Read: `README.md`, `results/README.md`, `CLAUDE.md`, `docs/measurement-artifact.md`, `docs/claim-revision-v4.md`, `docs/decisions.md` (dose entry), `scripts/make_figures.py` (titles and captions), `docs/writeup/*`, the v2 / v3 / v4 / Exp 12 JSON keys quoted. Not read: ModelLens repo and README, the HF model card, the legacy tracker, Plan v3. No flags in those means nothing, since they were not checked.
