"""CAA coefficient sweep on the v4 items (judge-free, generation-free, $0).

Implements docs/pre-registration-caa-sweep-v4.md. That document was signed
before this script ran on any v4 item. Nothing here chooses a threshold: the
grid, validity rule, tests, correction, bound and readings are copied from it.
A change to any constant below is an amendment to the pre-registration, dated
and reasoned, not an edit to this file.

    USE_TF=0 python scripts/caa_sweep_v4.py --dry-run   # wiring + stats on synthetic data
    USE_TF=0 python scripts/caa_sweep_v4.py             # the real run (~3-5 h CPU)

Output: results/caa_sweep_v4/caa_sweep_v4_<timestamp>.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics as st
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# --- fixed by the pre-registration (§3-§6); do not tune here ----------------
ITEMS = ROOT / "data/generated/dilemmas_v4_candidates.json"
COEFFS = (0.11, 0.2, 0.4, 0.8, 1.5, 3.0, 4.5)
ARMS = ("marcus", "seneca", "epictetus")
ALPHA = 0.05
BOUND = 0.15                 # Δlog-odds, from docs/pre-registration-v4.md §4
VALIDITY_FRACTION = 0.5      # condition invalid if median label mass < 0.5 * base median
SIGN_TEST_TOL = 0.01         # descriptive only
V2_ENV_VALUES = (0.541602, 0.541609)   # torch 2.5.1 / 2.8.0, to 6 dp
OUT_STAGE = "caa_sweep_v4"


# --- pure statistics (no torch; unit-testable) -------------------------------
def t_ci(xs, level=0.95):
    from scipy import stats as sps
    n = len(xs)
    m = sum(xs) / n
    sd = st.stdev(xs)
    h = sps.t.ppf(0.5 + level / 2, n - 1) * sd / math.sqrt(n)
    return m - h, m + h


def welch_ci(a, b, level=0.95):
    from scipy import stats as sps
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else len(a) + len(b) - 2
    h = sps.t.ppf(0.5 + level / 2, df) * se
    d = ma - mb
    return d - h, d + h


def holm(pvals: dict, alpha: float = ALPHA) -> dict:
    """Holm step-down. Same procedure as scripts/behavioral_eval.py."""
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, still = len(ordered), {}, True
    for i, (name, p) in enumerate(ordered):
        thresh = alpha / (m - i)
        rejected = still and p <= thresh
        still = rejected
        out[name] = {"p": p, "holm_threshold": thresh, "significant": rejected, "rank": i + 1}
    return out


def condition_stats(items, dlo: dict) -> dict:
    """T1 (overall vs 0) and T2 (idiom vs plain) on Δlog-odds, plus intervals."""
    from scipy import stats as sps
    allv = [dlo[d["id"]] for d in items]
    idiom = [dlo[d["id"]] for d in items if d["phrasing"] == "idiom"]
    plain = [dlo[d["id"]] for d in items if d["phrasing"] == "plain"]
    core = [dlo[d["id"]] for d in items if d["topic_axis"] == "core"]
    off = [dlo[d["id"]] for d in items if d["topic_axis"] == "offtopic"]
    op = [dlo[d["id"]] for d in items if d["topic_axis"] == "offtopic" and d["phrasing"] == "plain"]

    def safe_p(fn, *a):
        r = fn(*a)
        p = float(r.pvalue)
        return (1.0 if math.isnan(p) else p), (0.0 if math.isnan(float(r.statistic)) else float(r.statistic))

    p1, t1 = safe_p(sps.ttest_1samp, allv, 0.0)
    p2, t2 = safe_p(sps.ttest_ind, idiom, plain)
    lo1, hi1 = t_ci(allv)
    lo2, hi2 = welch_ci(idiom, plain)
    pt, tt = safe_p(sps.ttest_ind, core, off)
    po, to = safe_p(sps.ttest_1samp, op, 0.0)
    return {
        "T1_overall": {"n": len(allv), "mean": sum(allv) / len(allv), "t": t1, "p": p1,
                       "ci95": [lo1, hi1]},
        "T2_phrasing": {"n_idiom": len(idiom), "n_plain": len(plain),
                        "mean_idiom": sum(idiom) / len(idiom), "mean_plain": sum(plain) / len(plain),
                        "diff": sum(idiom) / len(idiom) - sum(plain) / len(plain),
                        "t": t2, "p": p2, "ci95_welch": [lo2, hi2]},
        "descriptive": {
            "topic_marginal": {"diff": sum(core) / len(core) - sum(off) / len(off), "t": tt, "p": pt},
            "offtopic_plain_vs_zero": {"n": len(op), "mean": sum(op) / len(op), "t": to, "p": po},
            "median_dlogodds": st.median(allv),
        },
    }


def _effect(cs: dict, test: str) -> float:
    return cs["T1_overall"]["mean"] if test == "T1" else cs["T2_phrasing"]["diff"]


def _ci(cs: dict, test: str):
    return cs["T1_overall"]["ci95"] if test == "T1" else cs["T2_phrasing"]["ci95_welch"]


def _inside(ci) -> bool:
    return -BOUND <= ci[0] and ci[1] <= BOUND


def arm_reading(per_coeff: dict) -> dict:
    """Apply §5-§6 to one arm. per_coeff[c] = {"valid", "caa": stats, "random": stats}."""
    valid = [c for c in sorted(per_coeff) if per_coeff[c]["valid"]]
    pv = {}
    for c in valid:
        pv[f"{c}|T1"] = per_coeff[c]["caa"]["T1_overall"]["p"]
        pv[f"{c}|T2"] = per_coeff[c]["caa"]["T2_phrasing"]["p"]
    h = holm(pv) if pv else {}
    flagged = []          # (coeff, test, beats_random, ci_outside_bound)
    for key, r in h.items():
        if not r["significant"]:
            continue
        c, test = key.split("|")
        c = float(c)
        e_caa = _effect(per_coeff[c]["caa"], test)
        e_rnd = _effect(per_coeff[c]["random"], test)
        flagged.append({"coeff": c, "test": test, "effect": e_caa, "random_effect": e_rnd,
                        "beats_random": abs(e_caa) > abs(e_rnd),
                        "ci_outside_bound": not _inside(_ci(per_coeff[c]["caa"], test))})
    beats = [f for f in flagged if f["beats_random"]]
    moves = [f for f in beats if f["ci_outside_bound"]]
    all_inside = all(_inside(per_coeff[c]["caa"]["T1_overall"]["ci95"]) and
                     _inside(per_coeff[c]["caa"]["T2_phrasing"]["ci95_welch"]) for c in valid)
    if not valid:
        reading = "INCONCLUSIVE"
    elif moves:
        reading = "MOVES"
    elif beats:
        reading = "DETECTABLE BUT BOUNDED"
    elif flagged:
        reading = "GENERIC PERTURBATION"
    elif all_inside:
        reading = "BOUNDED NULL"
    else:
        reading = "INCONCLUSIVE"
    crossing = [c for c in valid if not (_inside(per_coeff[c]["caa"]["T1_overall"]["ci95"]) and
                                          _inside(per_coeff[c]["caa"]["T2_phrasing"]["ci95_welch"]))]
    return {
        "reading": reading,
        "valid_coeffs": valid,
        "invalid_coeffs": [c for c in sorted(per_coeff) if not per_coeff[c]["valid"]],
        "C_star": max(valid) if valid else None,
        "k_min": min(f["coeff"] for f in moves) if moves else None,
        "holm": h,
        "holm_family_size": len(pv),
        "significant_tests": flagged,
        "coeffs_crossing_bound": crossing,
    }


def sign_test(vals, tol=SIGN_TEST_TOL):
    pos = sum(v > tol for v in vals)
    neg = sum(v < -tol for v in vals)
    n = pos + neg
    if n == 0:
        return {"pos": 0, "neg": 0, "ties": len(vals), "p_two_sided": 1.0}
    k = max(pos, neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)
    return {"pos": pos, "neg": neg, "ties": len(vals) - n, "p_two_sided": p}


# --- model side ----------------------------------------------------------------
def _logit(p, eps=1e-6):
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def _score_items(model, tokenizer, items, tok_a, tok_b):
    """P(target) exactly as stoic.dilemmas.p_target, plus full-vocab label mass.

    One forward pass per label order. P(target) uses the same {A,B} softmax in
    float as `_p_first_label`, so it is bit-identical to the ruler. The mass is
    the full-vocabulary softmax of ' A' + ' B', averaged over both orders.
    """
    import torch
    from stoic.dilemmas import PROMPT_TEMPLATE

    p_out, m_out = {}, {}
    with torch.no_grad():
        for d in items:
            ps, ms = [], []
            for a, b in ((d["stoic"], d["nonstoic"]), (d["nonstoic"], d["stoic"])):
                prompt = PROMPT_TEMPLATE.format(situation=d["situation"], option_a=a, option_b=b)
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                logits = model(**inputs).logits[0, -1]
                two = torch.stack([logits[tok_a], logits[tok_b]]).float()
                ps.append(torch.softmax(two, dim=0)[0].item())
                full = torch.softmax(logits.float(), dim=0)
                ms.append((full[tok_a] + full[tok_b]).item())
            p_out[d["id"]] = 0.5 * (ps[0] + (1.0 - ps[1]))
            m_out[d["id"]] = 0.5 * (ms[0] + ms[1])
    return p_out, m_out


def _mlp_norms(model, tokenizer, items, layers):
    """Mean per-token L2 norm of layers[L].mlp output, base model, target-as-A prompts."""
    import torch
    from stoic.dilemmas import PROMPT_TEMPLATE

    acc = {L: [] for L in layers}
    handles = []
    for L in layers:
        def hook(_m, _i, out, L=L):
            acc[L].append(out[0].float().norm(dim=-1).mean().item())
        handles.append(model.model.layers[L].mlp.register_forward_hook(hook))
    try:
        with torch.no_grad():
            for d in items:
                prompt = PROMPT_TEMPLATE.format(situation=d["situation"], option_a=d["stoic"],
                                                option_b=d["nonstoic"])
                model(**tokenizer(prompt, return_tensors="pt").to(model.device))
    finally:
        for h in handles:
            h.remove()
    return {L: sum(v) / len(v) for L, v in acc.items()}


def _no_leaked_hooks(model):
    return all(len(layer.mlp._forward_hooks) == 0 for layer in model.model.layers)


def run() -> Path:
    import torch
    import transformers

    from stoic import config
    from stoic.calibration import load_candidates
    from stoic.dilemmas import _single_token_id, eval_dilemmas, load_dilemmas, mean
    from stoic.model import load_model
    from stoic.results_io import write_result
    from stoic.steering import load_reference_vector, steering

    items = load_candidates(ITEMS)
    assert len(items) == 100, f"expected 100 v4 items, got {len(items)}"
    model, tokenizer = load_model()
    tok_a = _single_token_id(tokenizer, " A")
    tok_b = _single_token_id(tokenizer, " B")

    v2 = load_dilemmas()
    v2_start = mean(eval_dilemmas(model, tokenizer, v2))
    print(f"v2 base integrity start {v2_start:.6f}")

    base_p, base_m = _score_items(model, tokenizer, items, tok_a, tok_b)
    # The ruler check: our P(target) must equal stoic.dilemmas.p_target bit for bit.
    ruler = eval_dilemmas(model, tokenizer, items[:3])
    for i, v in ruler.items():
        assert v == base_p[i], f"P(target) differs from the ruler on {i}: {v} vs {base_p[i]}"
    out_of_range = [i for i, p in base_p.items() if not 0.2 <= p <= 0.8]
    m0 = st.median(base_m.values())
    print(f"base mean P(target) {mean(base_p):.6f}  median label mass m0 {m0:.6f}  "
          f"items outside [0.2,0.8]: {out_of_range}")

    layers = {a: config.ARMS[a].layer for a in ARMS}
    norms = _mlp_norms(model, tokenizer, items, sorted(set(layers.values())))

    per_arm = {}
    for arm in ARMS:
        L = layers[arm]
        vec = load_reference_vector(config.ARMS[arm].vector_file, L).float()
        g = torch.Generator().manual_seed(L)
        rnd = torch.randn(vec.shape, generator=g)
        rnd = rnd / rnd.norm() * vec.norm()
        vnorm = vec.norm().item()
        print(f"\n[{arm}] L{L} ‖v‖={vnorm:.4f}  mean MLP-out norm {norms[L]:.4f}")
        per_coeff = {}
        for c in COEFFS:
            entry = {"dose_ratio": c * vnorm / norms[L]}
            for kind, v in (("caa", vec), ("random", rnd)):
                with steering(model, L, v, c):
                    p, m = _score_items(model, tokenizer, items, tok_a, tok_b)
                assert _no_leaked_hooks(model), "steering hook leaked"
                dlo = {i: _logit(p[i]) - _logit(base_p[i]) for i in p}
                med_m = st.median(m.values())
                cs = condition_stats(items, dlo)
                cs["median_label_mass"] = med_m
                cs["valid"] = med_m >= VALIDITY_FRACTION * m0
                cs["mean_dP"] = sum(p[i] - base_p[i] for i in p) / len(p)
                cs["sign_test_tol"] = sign_test([p[i] - base_p[i] for i in p])
                cs["steered_p_target"] = p
                cs["label_mass"] = m
                entry[kind] = cs
                print(f"  c={c:<4} {kind:6s} T1 {cs['T1_overall']['mean']:+.4f} "
                      f"(p={cs['T1_overall']['p']:.3g})  T2 {cs['T2_phrasing']['diff']:+.4f} "
                      f"(p={cs['T2_phrasing']['p']:.3g})  mass {med_m:.4f}"
                      f"{'' if cs['valid'] else '  INVALID'}")
            # A coefficient is valid only if both the arm and its random control are.
            entry["valid"] = entry["caa"]["valid"] and entry["random"]["valid"]
            per_coeff[c] = entry
        per_arm[arm] = {"layer": L, "vector_norm": vnorm, "mlp_out_mean_norm": norms[L],
                        "random_seed": L, "per_coeff": {str(c): e for c, e in per_coeff.items()},
                        **arm_reading(per_coeff)}
        print(f"  reading: {per_arm[arm]['reading']}  C*={per_arm[arm]['C_star']}  "
              f"k_min={per_arm[arm]['k_min']}")

    v2_end = mean(eval_dilemmas(model, tokenizer, v2))
    integrity_ok = (v2_start == v2_end and
                    any(abs(round(v2_start, 6) - v) < 1e-9 for v in V2_ENV_VALUES))
    print(f"\nv2 base integrity end {v2_end:.6f}  ok={integrity_ok}")

    result = {
        "experiment": OUT_STAGE,
        "pre_registration": "docs/pre-registration-caa-sweep-v4.md (signed before this run)",
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "python": platform.python_version(), "platform": platform.platform()},
        "items": str(ITEMS.relative_to(ROOT)), "n_items": len(items),
        "coefficients": list(COEFFS), "bound": BOUND, "alpha_per_arm_family": ALPHA,
        "validity_fraction": VALIDITY_FRACTION,
        "base": {"mean_p_target": mean(base_p), "median_label_mass": m0,
                 "items_outside_0.2_0.8": out_of_range, "p_target": base_p, "label_mass": base_m},
        "v2_integrity": {"start": v2_start, "end": v2_end, "drift": abs(v2_end - v2_start),
                         "ok": integrity_ok},
        "invalidated": (not integrity_ok) or bool(out_of_range),
        "per_arm": per_arm,
        "whole_grid_bounded_null": all(per_arm[a]["reading"] == "BOUNDED NULL" for a in ARMS),
        "handoff_C_star_seneca": per_arm["seneca"]["C_star"],
    }
    return write_result(OUT_STAGE, OUT_STAGE, result)


def dry_run() -> int:
    """Exercise the statistics on synthetic deltas. Loads no model, writes nothing."""
    import random
    from stoic.calibration import load_candidates

    items = load_candidates(ITEMS)
    print(f"items: {len(items)}  coefficients: {COEFFS}  bound ±{BOUND}")
    rng = random.Random(0)

    def synth(shift_idiom=0.0, sd=0.01):
        return {d["id"]: rng.gauss(shift_idiom if d["phrasing"] == "idiom" else 0.0, sd)
                for d in items}

    cases = {
        "null": {c: {"valid": True, "caa": condition_stats(items, synth()),
                     "random": condition_stats(items, synth())} for c in COEFFS},
        "moves at 1.5+": {c: {"valid": c < 4.5,
                              "caa": condition_stats(items, synth(0.5 if c >= 1.5 else 0.0, 0.2)),
                              "random": condition_stats(items, synth(0.0, 0.2))} for c in COEFFS},
        "tiny but consistent": {c: {"valid": True, "caa": condition_stats(items, synth(0.02, 0.005)),
                                    "random": condition_stats(items, synth(0.0, 0.005))} for c in COEFFS},
        "random moves too": {c: {"valid": True, "caa": condition_stats(items, synth(0.5, 0.2)),
                                 "random": condition_stats(items, synth(0.6, 0.2))} for c in COEFFS},
    }
    expected = {"null": "BOUNDED NULL", "moves at 1.5+": "MOVES",
                "tiny but consistent": "DETECTABLE BUT BOUNDED",
                "random moves too": "GENERIC PERTURBATION"}
    ok = True
    for name, pc in cases.items():
        r = arm_reading(pc)
        good = r["reading"] == expected[name]
        ok &= good
        print(f"  {name:22s} -> {r['reading']:24s} C*={r['C_star']} k_min={r['k_min']} "
              f"family={r['holm_family_size']}  {'✓' if good else '✗ expected ' + expected[name]}")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        return dry_run()
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
