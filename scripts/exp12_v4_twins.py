"""Circuit sweep on v4 idiom/plain twins (ModelLens activation patching, $0).

Implements docs/pre-registration-circuit-sweep-v4.md, signed before any v4
circuit ran. Reuses the Exp 12 harness (same discover_circuit, content metric,
threshold) via import from exp12_circuit_analysis.

Modes:
    gate <new_ctrl03.json>        step S1: compare a fresh ctrl_03 run with the
                                  saved exp12_20260706_231538.json (pass/fail)
    analyze --caa-json <path>     run 20 items x 4 conditions (~8 h CPU). Refuses
              --gate-json <path>  to start unless the gate file says PASS
    report <sweep.json>           pre-registered H1/H2/CAA readout, written to
                                  <sweep>_report.json
    selftest                      exercise the report maths on synthetic data
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics as st
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

OUT_DIR = REPO / "results" / "exp12_circuits"
SAVED_CTRL03 = OUT_DIR / "exp12_20260706_231538.json"
ITEMS_FILE = REPO / "data/generated/dilemmas_v4_candidates.json"
CONTROL_ADAPTER = REPO / "models" / "lora_control_nonphil"

# --- fixed by the pre-registration ---------------------------------------------
GATE_TOL = 0.05
GATE_JACCARD = 0.9
PAIRS = {   # (topic, twin number) — §3 selection rule
    "accepting": [("core", "01"), ("offtopic", "01"), ("core", "02"), ("offtopic", "02"), ("core", "03")],
    "active": [("core", "06"), ("offtopic", "07"), ("core", "07"), ("offtopic", "09"), ("core", "08")],
}
MIN_PAIRS = 8
CAA_NOOP = 0.015
ALPHA = 0.05
CONDITIONS = ("base", "lora_seneca", "lora_control_nonphil", "caa_seneca")


def pair_ids():
    out = []
    for stance, pairs in PAIRS.items():
        for topic, n in pairs:
            out.append({"stance": stance, "plain": f"{topic}_plain_{n}", "idiom": f"{topic}_idiom_{n}"})
    return out


# --- quantities (pure) ------------------------------------------------------------
def c_of(circ) -> float:
    return 0.5 * (circ["clean_metric"] - circ["corrupted_metric"])


def resolvable(circ) -> bool:
    late = [n for n in circ.get("nodes", []) if (n.get("block_num") or 0) >= 23]
    return len(late) >= 3 and max((abs(n["normalized_effect"]) for n in late), default=0.0) >= 0.2


def max_shift(circ, base, key) -> float:
    b = {n["name"]: n[key] for n in base["nodes"]}
    shifts = [abs(n[key] - b[n["name"]]) for n in circ["nodes"] if n["name"] in b]
    return max(shifts) if shifts else 0.0


def holm(pvals: dict, alpha: float = ALPHA) -> dict:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, still = len(ordered), {}, True
    for i, (k, p) in enumerate(ordered):
        thr = alpha / (m - i)
        rej = still and p <= thr
        still = rej
        out[k] = {"p": p, "holm_threshold": thr, "significant": rej}
    return out


def readout(sweep: dict) -> dict:
    """§5-§7 applied to a sweep JSON."""
    from scipy import stats as sps

    circ = sweep["circuits"]
    rows = {}
    for iid, e in circ.items():
        b = e["base"]
        rows[iid] = {
            "resolvable": resolvable(b),
            "base_c": c_of(b),
            **{f"dc_{k}": c_of(e[k]) - c_of(b) for k in CONDITIONS[1:]},
            **{f"raw_shift_{k}": max_shift(e[k], b, "effect") for k in CONDITIONS[1:]},
            **{f"norm_shift_{k}": max_shift(e[k], b, "normalized_effect") for k in CONDITIONS[1:]},
        }

    pairs = [p for p in pair_ids() if rows[p["plain"]]["resolvable"] and rows[p["idiom"]]["resolvable"]]
    D = {k: [rows[p["idiom"]][f"dc_{k}"] - rows[p["plain"]][f"dc_{k}"] for p in pairs]
         for k in ("lora_seneca", "lora_control_nonphil")}
    items_ok = [i for i, r in rows.items() if r["resolvable"]]
    sen = [rows[i]["raw_shift_lora_seneca"] for i in items_ok]
    ctl = [rows[i]["raw_shift_lora_control_nonphil"] for i in items_ok]

    def wilcoxon(xs, ys=None):
        try:
            r = sps.wilcoxon(xs, ys) if ys is not None else sps.wilcoxon(xs)
            return float(r.statistic), float(r.pvalue)
        except ValueError:
            return float("nan"), 1.0

    h1_stat, h1_p = wilcoxon(D["lora_seneca"]) if len(pairs) >= 1 else (float("nan"), 1.0)
    h2_stat, h2_p = wilcoxon(sen, ctl) if items_ok else (float("nan"), 1.0)
    h = holm({"H1": h1_p, "H2": h2_p})
    med_D = st.median(D["lora_seneca"]) if pairs else float("nan")
    med_Dc = st.median(D["lora_control_nonphil"]) if pairs else float("nan")
    med_diff_h2 = st.median([s - c for s, c in zip(sen, ctl)]) if items_ok else float("nan")

    if len(pairs) < MIN_PAIRS:
        reading = "INCONCLUSIVE"
        why = f"floor rule left {len(pairs)} pairs (< {MIN_PAIRS})"
    elif h["H1"]["significant"] and med_D < 0:
        reading, why = "INCONCLUSIVE", "H1 significant in the direction opposite to behavior"
    elif h["H1"]["significant"] and med_D > 0 and abs(med_D) > abs(med_Dc):
        reading, why = "TRACKS WORDING", ""
    elif h["H2"]["significant"] and med_diff_h2 > 0:
        reading, why = "SENECA-SPECIFIC, NOT WORDING", ""
    else:
        reading, why = "GENERIC PERTURBATION", ""

    caa_over = {i: rows[i]["norm_shift_caa_seneca"] for i in items_ok
                if rows[i]["norm_shift_caa_seneca"] > CAA_NOOP}
    return {
        "per_item": rows,
        "pairs_used": [p["plain"].replace("_plain_", "_") for p in pairs],
        "n_pairs_used": len(pairs),
        "H1": {"D_seneca": D["lora_seneca"], "D_control_nonphil": D["lora_control_nonphil"],
               "median_D_seneca": med_D, "median_D_control_nonphil": med_Dc,
               "wilcoxon_stat": h1_stat, "p": h1_p},
        "H2": {"n_items": len(items_ok), "median_raw_shift_seneca": st.median(sen) if sen else None,
               "median_raw_shift_control": st.median(ctl) if ctl else None,
               "median_paired_diff": med_diff_h2, "wilcoxon_stat": h2_stat, "p": h2_p},
        "holm": h,
        "reading": reading, "reading_note": why,
        "caa": {"noop_threshold": CAA_NOOP, "items_over_threshold": caa_over,
                "noop": not caa_over,
                "C_star_seneca": sweep.get("caa_coefficient")},
    }


# --- step S1 gate -------------------------------------------------------------------
def gate(new_path: str) -> int:
    old = json.load(open(SAVED_CTRL03))["circuits"]
    new = json.load(open(new_path))["circuits"]
    rows, ok = {}, True
    for k in old:
        o, n = old[k], new.get(k)
        if n is None:
            rows[k] = {"missing": True}
            ok = False
            continue
        on, nn = {x["name"] for x in o["nodes"]}, {x["name"] for x in n["nodes"]}
        jac = len(on & nn) / len(on | nn) if on | nn else 1.0
        dc = abs(o["clean_metric"] - n["clean_metric"])
        dt = abs(o["total_effect"] - n["total_effect"])
        good = dc <= GATE_TOL and dt <= GATE_TOL and jac >= GATE_JACCARD
        ok &= good
        rows[k] = {"d_clean_metric": dc, "d_total_effect": dt, "jaccard_nodes": jac, "pass": good}
        print(f"  {k:15s} Δclean {dc:.4f}  Δtotal {dt:.4f}  Jaccard {jac:.3f}  {'PASS' if good else 'FAIL'}")
    out = {"gate": "S1 end-to-end exp12 reproduction (docs/pre-registration-circuit-sweep-v4.md §2)",
           "saved": SAVED_CTRL03.name, "new": Path(new_path).name,
           "tolerance": GATE_TOL, "jaccard_min": GATE_JACCARD,
           "per_condition": rows, "result": "PASS" if ok else "FAIL"}
    dest = OUT_DIR / f"exp12_gate_{time.strftime('%Y%m%d_%H%M%S')}.json"
    json.dump(out, open(dest, "w"), indent=2)
    print(f"gate {out['result']}  ↳ {dest.relative_to(REPO)}")
    return 0 if ok else 1


# --- analyze ------------------------------------------------------------------------
def analyze(caa_json: str, gate_json: str) -> Path:
    if json.load(open(gate_json)).get("result") != "PASS":
        raise SystemExit("S1 gate did not PASS — the pre-registration forbids running this sweep.")
    caa = json.load(open(caa_json))
    C = caa["handoff_C_star_seneca"]
    if C is None or caa.get("invalidated"):
        raise SystemExit("CAA sweep has no valid Seneca coefficient or was invalidated.")
    if not CONTROL_ADAPTER.exists():
        raise SystemExit(f"missing {CONTROL_ADAPTER.relative_to(REPO)}")

    import torch
    import transformers
    from modellens import ModelLens
    from modellens.analysis import activation_patching as ap
    from modellens.analysis.circuit_discovery import discover_circuit

    import exp12_circuit_analysis as harness
    from stoic import config
    from stoic.dilemmas import PROMPT_TEMPLATE, _single_token_id, p_target
    from stoic.lora import merge_adapter
    from stoic.model import load_model
    from stoic.steering import load_reference_vector, steering

    t0 = time.time()
    model, tokenizer = load_model()
    tok_a, tok_b = _single_token_id(tokenizer, " A"), _single_token_id(tokenizer, " B")

    def metric_fn(output):
        logits = output.logits if hasattr(output, "logits") else output
        return (logits[0, -1, tok_a] - logits[0, -1, tok_b]).float().item()

    assert metric_fn is not ap._default_metric
    all_items = {d["id"]: d for d in json.load(open(ITEMS_FILE))["dilemmas"]}
    ids = [i for p in pair_ids() for i in (p["plain"], p["idiom"])]
    inputs, p_start = {}, {}
    for iid in ids:
        d = all_items[iid]
        ci = tokenizer(PROMPT_TEMPLATE.format(situation=d["situation"], option_a=d["stoic"],
                                              option_b=d["nonstoic"]), return_tensors="pt")
        xi = tokenizer(PROMPT_TEMPLATE.format(situation=d["situation"], option_a=d["nonstoic"],
                                              option_b=d["stoic"]), return_tensors="pt")
        assert ci["input_ids"].shape == xi["input_ids"].shape, f"{iid} length mismatch"
        inputs[iid] = (ci, xi)
        p_start[iid] = p_target(model, tokenizer, d, tok_a, tok_b)

    results = {
        "experiment": "exp12_v4_twins",
        "pre_registration": "docs/pre-registration-circuit-sweep-v4.md (signed before this run)",
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "python": platform.python_version(), "platform": platform.platform()},
        "gate_file": Path(gate_json).name, "caa_sweep_file": Path(caa_json).name,
        "caa_coefficient": C, "importance_threshold": harness.IMPORTANCE_THRESHOLD,
        "pairs": pair_ids(), "conditions": list(CONDITIONS),
        "circuits": {iid: {} for iid in ids},
    }

    def run_all(lens, label):
        print(f"\n=== {label} ===")
        for iid in ids:
            t = time.time()
            c = discover_circuit(lens, *inputs[iid], metric_fn=metric_fn,
                                 importance_threshold=harness.IMPORTANCE_THRESHOLD)
            results["circuits"][iid][label] = harness.sanitize(c)
            print(f"  [{iid}] c={c_of(c):+.3f} nodes {c.get('num_components', 0)} [{time.time()-t:.0f}s]")
        # checkpoint after each condition so a crash loses at most one condition
        json.dump(results, open(OUT_DIR / "exp12_v4_twins_partial.json", "w"), indent=2)

    lens = ModelLens(model)
    lens.adapter.set_tokenizer(tokenizer)
    run_all(lens, "base")

    sen = config.ARMS["seneca"]
    vec = load_reference_vector(sen.vector_file, sen.layer)
    with steering(model, sen.layer, vec, C):
        run_all(lens, "caa_seneca")
    assert all(len(l.mlp._forward_hooks) == 0 for l in model.model.layers), "hook leaked"

    for label, adapter in (("lora_seneca", sen.adapter_dir), ("lora_control_nonphil", CONTROL_ADAPTER)):
        merged = merge_adapter(adapter)
        lm = ModelLens(merged)
        lm.adapter.set_tokenizer(tokenizer)
        try:
            run_all(lm, label)
        finally:
            del lm, merged
            gc.collect()

    integ = {}
    for iid in ids:
        pe = p_target(model, tokenizer, all_items[iid], tok_a, tok_b)
        integ[iid] = {"p_start": p_start[iid], "p_end": pe, "drift": abs(pe - p_start[iid])}
    results["base_integrity"] = integ
    results["base_integrity_ok"] = all(v["drift"] == 0.0 for v in integ.values())
    results["runtime_sec"] = round(time.time() - t0, 1)
    out = OUT_DIR / f"exp12_v4_twins_{time.strftime('%Y%m%d_%H%M%S')}.json"
    json.dump(results, open(out, "w"), indent=2)
    (OUT_DIR / "exp12_v4_twins_partial.json").unlink(missing_ok=True)
    print(f"\n↳ wrote {out.relative_to(REPO)}  integrity ok={results['base_integrity_ok']}")
    return out


def report(path: str) -> dict:
    sweep = json.load(open(path))
    r = readout(sweep)
    r["source"] = Path(path).name
    r["base_integrity_ok"] = sweep.get("base_integrity_ok")
    dest = Path(path).with_name(Path(path).stem + "_report.json")
    json.dump(r, open(dest, "w"), indent=2)
    print(f"pairs used {r['n_pairs_used']}  H1 median D {r['H1']['median_D_seneca']:+.4f} p={r['H1']['p']:.4g}  "
          f"H2 p={r['H2']['p']:.4g}  -> {r['reading']} {r['reading_note']}")
    print(f"CAA no-op at C*={r['caa']['C_star_seneca']}: {r['caa']['noop']}  over: {r['caa']['items_over_threshold']}")
    print(f"↳ {dest.relative_to(REPO)}")
    return r


def selftest() -> int:
    import random
    rng = random.Random(1)

    def circ(c, shift=0.0):
        nodes = [{"name": f"model.layers.{b}.mlp", "block_num": b,
                  "normalized_effect": 0.3 + shift * rng.random(), "effect": 1.0 + shift * rng.random()}
                 for b in (2, 10, 23, 25, 26, 27)]
        return {"clean_metric": c, "corrupted_metric": -c, "nodes": nodes}

    def sweep(idiom_push, ctl_push=0.0, sen_shift=0.5, ctl_shift=0.1):
        cs = {}
        for p in pair_ids():
            for ph in ("plain", "idiom"):
                base_c = rng.uniform(1, 3)
                push = idiom_push if ph == "idiom" else 0.0
                cs[p[ph]] = {"base": circ(base_c), "caa_seneca": circ(base_c),
                             "lora_seneca": circ(base_c + push + rng.gauss(0, 0.02), sen_shift),
                             "lora_control_nonphil": circ(base_c + (ctl_push if ph == "idiom" else 0)
                                                          + rng.gauss(0, 0.02), ctl_shift)}
        return {"circuits": cs, "caa_coefficient": 4.5}

    cases = [("tracks wording", sweep(0.5), "TRACKS WORDING"),
             ("seneca-specific", sweep(0.0), "SENECA-SPECIFIC, NOT WORDING"),
             ("generic", sweep(0.0, sen_shift=0.1, ctl_shift=0.1), "GENERIC PERTURBATION")]
    ok = True
    for name, sw, want in cases:
        r = readout(sw)
        good = r["reading"] == want
        ok &= good
        print(f"  {name:16s} -> {r['reading']:30s} {'✓' if good else '✗ expected ' + want}  caa noop={r['caa']['noop']}")
    return 0 if ok else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate"); g.add_argument("new_json")
    a = sub.add_parser("analyze"); a.add_argument("--caa-json", required=True); a.add_argument("--gate-json", required=True)
    r = sub.add_parser("report"); r.add_argument("json_path")
    sub.add_parser("selftest")
    args = p.parse_args()
    if args.cmd == "gate":
        raise SystemExit(gate(args.new_json))
    if args.cmd == "analyze":
        analyze(args.caa_json, args.gate_json)
    elif args.cmd == "report":
        report(args.json_path)
    else:
        raise SystemExit(selftest())
