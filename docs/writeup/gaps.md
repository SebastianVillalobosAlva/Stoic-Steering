# Gaps: what a claim needs before it can go in the post

Status: **blocks** = the claim cannot ship as written until this is done. **disclose** = can ship if the post says it. **cleanup** = repo text that contradicts the post.

| ID | Gap | Affects | Status | What closes it |
|---|---|---|---|---|
| G1 | `Repo_Build_Plan_v3` and the results tracker are not in the repo, git history, the Mac clone or project files. The "four-link" safety chain and items 1–9 were mapped from `CLAUDE.md` instead (three links). | outline §1 | blocks §1 ordering | Upload Plan v3, or confirm the three-link chain |
| G2 | `CLAUDE.md` Safety framing says its links are "ordered by how well the evidence supports them" but lists untested durability first and the demonstrated artifact last. | outline §1 | blocks §1 ordering | Sebastian decides the order. The outline uses artifact → caution → durability. |
| G3 | PR #1 is unmerged. The receipts for "byte-identical" and "predicted before" and the Exp 12 re-run live only there. `main` still states both retired claims without receipts. | Claim 1, limitations | blocks | Merge PR #1 |
| G4 | "Passivity prior" and "Seneca moves both stance buckets" still live in `README.md:47,51`, `results/README.md:106,145,318`, and in figure pixels (`make_figures.py:115-117`). No receipt. | Claim 2, figures | cleanup | Receipt + figure regeneration. Touches figure code, not results JSONs. |
| G5 | `CLAUDE.md:314` cites −0.007 as Marcus "did not replicate". That is the v3 overall ΔP, not a stance test. `CLAUDE.md` beat 3 calls +0.1345 (t=2.34) the "v2" shift. It is the v3 number. v2 is +0.3081 (t=2.3931). | Claim 3 comparison | cleanup | Relabel with receipt |
| G6 | `control_neutral` −0.2047 (p=0.0151) is not in `README.md` and has no explanation. Token-matched follow-up (`docs/pre-registration-v3.md` §4) never ran. | Claim 3 | disclose | Name it in results and limitations |
| G7 | The v4 JSON has no torch version (`pre-registration-v4.md` §6 required it). The Exp 12 re-run JSON has none either. | Claim 3, limitations | disclose | One line: magnitude stats reproduce to ~4 dp across torch 2.5.1 / 2.8.0 (`docs/decisions.md`), sign tests do not |
| G8 | 95% CI for the reasoning cell: docs cite [−0.196, +0.056] (df≈99). Correct t(24) interval is [−0.201, +0.061]. Not stored in the JSON. | Claim 3 | disclose | Use t(24) in the post |
| G9 | The 0.11 dose estimate (2.6–4.2% of MLP output norm) exists only in an audit. No results file. | Claim 2, limitations | disclose | Cite as exploratory, or drop the number and keep "one coefficient" |
| G10 | CAA "flat to 1.5" exists only in the legacy tracker, Epictetus only, raw output not saved. Still in `CLAUDE.md` step 9. | Claim 2 | must not appear as a result | Leave out, or "an unsaved Epictetus-only check" |
| G11 | Clean LoRA adapters were never judge-scored. LoRA style/content numbers in the repo are from the old adapters. | outline §4, `fig_three_depths` | must not appear as clean-adapter results | Leave LoRA style/content out |
| G12 | Exploratory Claim 3 caveats (60-new-item p=0.117, leave-one-out) are audit-computed, no results file. | Claim 3 | disclose | Cite as exploratory |
| G13 | Clean-adapter training run is not hash-matched to the frozen adapters (notebook has no weights). | setup dose table | disclose | One line in setup |
| G14 | The CAA sweep process on the MacBook was paused (SIGSTOP) on 2026-11-28 and nothing was saved. With "write up now" chosen it holds memory for nothing. | none | housekeeping | Kill it, or keep it for future work |
| G15 | Approved wording for circuit claims says "dissociation", but the CAA side of that comparison is n=2 and the LoRA side has no test. | limitations | disclose | Keep "pilot" next to every circuit sentence |
| G16 | Each adapter was trained once (seed 0) and each control once (seed 42), per `docs/decisions.md` 2026-11-28. Every LoRA number is one training draw. | Claims 2, 3 | disclose | One line in limitations |
| G17 | `README.md:51` says the v4 test "**confirmed it as the dominant effect**". The pre-registered reading is ECHO for Seneca only. "Dominant" is not a pre-registered term. | Claim 3 | cleanup | Receipt or narrow to "Seneca, ECHO reading" |
| G18 | `README.md:43` "LoRA's circuit perturbation is ordered Seneca > Marcus > Epictetus ≈ 0 — the same ordering as the decision shift". Epictetus rests on 1 item, no test, order equals corpus-size order, and the decision ordering it matches is v2. | limitations | cleanup | Pilot label + confound in place |
