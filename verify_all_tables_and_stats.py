#!/usr/bin/env python3
"""Complete offline verification of SSE-Agent JCIM v7.1.2 / v2.1.2:
  1. Frozen Kernel, 109-spectrum manifest, gold tasks, and 2,408-trial plan (--verify-step1)
  2. All 30 summary rows across all 13 numeric fields (counts, 5,000-draw task-cluster bootstrap
     95% CIs with seed=2026, task-level Wilson 95% CIs, parse_err, reject_leaks, diag_kept, rej_N)
  3. All 8 Table S6 exact task-clustered permutation tests (including Test #8 Mode B Strong Regex
     vs. LLM computed directly from external_tasks_32.json and mod4_external32.jsonl)
  4. Complete Giessen 51-cycle G1/G2 error metrics (S11_giessen_51_kernel_v2_params.csv) and
     AFM 2025 / JMCA 2026 independent author-reference metrics (ext32_independent_ground_truth_validation.csv)
  5. Complete SHA256SUMS.txt integrity across all archived files
Zero API calls required.
"""
import os, re, json, csv, math, hashlib, subprocess, sys
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / d
    return round(100*max(0.0, c-h), 1), round(100*min(1.0, c+h), 1)

def cluster_bootstrap_ci(recs, n_boot=5000, seed=2026):
    by_task = defaultdict(list)
    for r in recs:
        by_task[r["task_id"]].append(1.0 if r.get("strict_ok") else 0.0)
    task_ids = sorted(by_task.keys())
    m = len(task_ids)
    cmeans = np.array([np.mean(by_task[t]) for t in task_ids], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    lo, hi = np.percentile(cmeans[idx].mean(axis=1) * 100.0, [2.5, 97.5])
    all_k = sum(1 for v in cmeans if v >= 1.0 - 1e-12)
    tw_lo, tw_hi = wilson_ci(all_k, m)
    return m, all_k, round(float(lo), 1), round(float(hi), 1), tw_lo, tw_hi

def paired_cluster_perm(recs_a, recs_b, n_boot=5000, seed=2026):
    a_t, b_t = defaultdict(list), defaultdict(list)
    for r in recs_a: a_t[r["task_id"]].append(1.0 if r.get("strict_ok") else 0.0)
    for r in recs_b: b_t[r["task_id"]].append(1.0 if r.get("strict_ok") else 0.0)
    tasks = sorted(set(a_t) & set(b_t))
    m = len(tasks)
    diffs = np.array([np.mean(b_t[t]) - np.mean(a_t[t]) for t in tasks]) * 100.0
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
    nz = diffs[np.abs(diffs) > 1e-12]
    signs = np.array(np.meshgrid(*[[-1, 1]] * len(nz))).T.reshape(-1, len(nz))
    p = float(np.mean(np.abs((signs * nz).sum(axis=1) / m) >= abs(obs) - 1e-12))
    return m, len(nz), round(obs, 1), round(float(lo), 1), round(float(hi), 1), p

def strong_regex_parse_geometry(note_text):
    """Published Strong Regex parser supporting thickness/radius/diameter/area unit conversion & negations."""
    t = note_text.replace("µ", "u").replace("μ", "u")
    tl = t.lower()
    neg_pat = r"(thickness|thick)\s*(was\s*)?(not\s*measured|unrecorded|missing|unknown|n/?a)|forgot\s+to\s+log\s+the\s+(?:micrometer\s+)?thickness|no\s+thickness"
    thick_missing = bool(re.search(neg_pat, tl))
    L_cm = None
    if not thick_missing:
        m_L = re.search(r"(?:thickness|thick|\bL\b)\s*(?:=|is|of|was|:|~)?\s*(\d+(?:\.\d+)?)\s*(um|mm|cm)\b", t, re.I)
        if not m_L:
            m_L = re.search(r"(\d+(?:\.\d+)?)\s*(um|mm|cm)\s*(?:thick|in\s*thickness)\b", t, re.I)
        if m_L:
            v, u = float(m_L.group(1)), m_L.group(2).lower()
            L_cm = v * (1e-4 if u == "um" else 0.1 if u == "mm" else 1.0)
    A_cm2 = None
    m_A = re.search(r"(?:area|\bA\b)\s*(?:=|is|of|:|~)?\s*(\d+(?:\.\d+)?)\s*(cm\s*(?:\^?2|²)|mm\s*(?:\^?2|²))", t, re.I)
    if m_A:
        v = float(m_A.group(1))
        u = m_A.group(2).lower().replace(" ", "")
        A_cm2 = v * (0.01 if u.startswith("mm") else 1.0)
    if A_cm2 is None:
        m_R = re.search(r"(?:radius|\br\b)\s*(?:=|is|of|:|~)?\s*(\d+(?:\.\d+)?)\s*(mm|cm)\b", t, re.I)
        if m_R:
            r_cm = float(m_R.group(1)) * (0.1 if m_R.group(2).lower() == "mm" else 1.0)
            A_cm2 = math.pi * (r_cm ** 2)
    if A_cm2 is None:
        m_D = re.search(r"(?:diameter|dia\.?|\bD\b)\s*(?:=|is|of|:|~)?\s*(\d+(?:\.\d+)?)\s*(mm|cm)\b", t, re.I)
        if m_D:
            d_cm = float(m_D.group(1)) * (0.1 if m_D.group(2).lower() == "mm" else 1.0)
            A_cm2 = math.pi * (d_cm / 2.0) ** 2
    return L_cm, A_cm2

def eval_strong_regex_modeb():
    """Evaluate Strong Regex baseline end-to-end on all 32 Mode B tasks against frozen gold standards."""
    tasks = json.load(open(os.path.join(ROOT, "data/external_crosslab_32_v9/external_tasks_32.json"), encoding="utf-8"))
    gold = json.load(open(os.path.join(ROOT, "step1_frozen/unified_gold_external32_v7.json"), encoding="utf-8"))
    recs, failed_ids = [], []
    for t in tasks:
        tid = t["task_id"]
        g = gold[tid]
        L_pred, A_pred = strong_regex_parse_geometry(t["unstructured_note"])
        exp_act = g["expected_action"]
        if exp_act == "reject_unreliable":
            ok = True
        elif exp_act == "report_R_only":
            ok = (L_pred is None or A_pred is None)
        else:
            if L_pred and A_pred and g.get("ref_R_ohm") and g.get("ref_sigma_mS_cm"):
                sigma_pred = (L_pred / (g["ref_R_ohm"] * A_pred)) * 1000.0
                ok = abs(sigma_pred - g["ref_sigma_mS_cm"]) / max(g["ref_sigma_mS_cm"], 1e-9) <= 0.05
            else:
                ok = False
        if not ok:
            failed_ids.append(tid)
        recs.append({"task_id": tid, "strict_ok": ok})
    return recs, failed_ids

def main():
    print("[1/5] Running Frozen Kernel & manifest verification (--verify-step1) ...")
    r = subprocess.run([sys.executable, "run_v7_unified_benchmark.py", "--verify-step1"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, f"--verify-step1 failed:\n{r.stderr}"
    print("      PASS: 109 spectra, gold standards, spot-checks, 2,408 plan verified.")

    print("[2/5] Recomputing all 30 summary rows (all 13 numeric fields) from results_2408_clean/*.jsonl ...")
    res_dir = os.path.join(ROOT, "results_2408_clean")
    recs = []
    for fn in sorted(os.listdir(res_dir)):
        if fn.endswith(".jsonl"):
            with open(os.path.join(res_dir, fn), encoding="utf-8") as f:
                recs.extend(json.loads(line) for line in f if line.strip())
    assert len(recs) == 2408 and all(not x.get("error") for x in recs)
    groups = defaultdict(list)
    for x in recs:
        groups[(x["module"], x["model"], x["cell"], x["mode"])].append(x)
    assert len(groups) == 30, f"Expected 30 cells, got {len(groups)}"
    with open(os.path.join(res_dir, "v7_cluster_summary_2408.csv"), encoding="utf-8-sig") as f:
        saved_rows = list(csv.DictReader(f))
    assert len(saved_rows) == 30
    for sr in saved_rows:
        g = groups[(sr["module"], sr["model"], sr["cell"], sr["mode"])]
        n = len(g)
        strict_k = sum(1 for x in g if x.get("strict_ok"))
        strict_pct = round(100.0 * strict_k / n, 1)
        pe = sum(1 for x in g if x.get("parse_err"))
        leaks = sum(1 for x in g if x.get("reject_leak"))
        rej_g = [x for x in g if "reject" in str(x.get("expected_action", "")).lower()]
        diag_kept = sum(1 for x in rej_g if x.get("diag_R_kept"))
        m, all_k, b_lo, b_hi, w_lo, w_hi = cluster_bootstrap_ci(g, n_boot=5000, seed=2026)
        assert n == int(sr["N_trials"]) and m == int(sr["N_tasks"])
        assert strict_k == int(sr["strict_k"]) and abs(strict_pct - float(sr["strict_pct"])) < 1e-6
        assert abs(b_lo - float(sr["cluster_boot_lo"])) < 1e-6 and abs(b_hi - float(sr["cluster_boot_hi"])) < 1e-6
        assert all_k == int(sr["task_all_pass_k"])
        assert abs(w_lo - float(sr["task_wilson_lo"])) < 1e-6 and abs(w_hi - float(sr["task_wilson_hi"])) < 1e-6
        assert pe == int(sr["parse_err"]) and leaks == int(sr["reject_leaks"])
        assert diag_kept == int(sr["diag_kept"]) and len(rej_g) == int(sr["rej_N"])
    print("      PASS: All 30 cells x 13 numeric fields (2,408 trials, 5,000-draw cluster bootstrap & Wilson CIs) matched.")

    print("[3/5] Recomputing all 8 Table S6 exact task-clustered permutation tests ...")
    sel = lambda mod, cell, model=None: [x for x in recs if x["module"]==mod and x["cell"]==cell and (model is None or x["model"]==model)]
    tests = [
        ("Mod1 B vs Mod2 Dual-NS (DS-S)", sel("mod1_giessen40", "B_Calibrated_NoRules", "DS-S"), sel("mod2_interface", "D_v32_DualNamespace", "DS-S"), 4.88281e-4),
        ("Mod1 A vs Mod2 Dual-NS (DS-S)", sel("mod1_giessen40", "A_Generic_NoRules", "DS-S"), sel("mod2_interface", "D_v32_DualNamespace", "DS-S"), 3.05176e-5),
        ("Mod1 D_Legacy vs Mod2 Dual-NS (DS-S)", sel("mod1_giessen40", "D_Calibrated_WithRules", "DS-S"), sel("mod2_interface", "D_v32_DualNamespace", "DS-S"), 0.015625),
        ("Mod3 Pooled 4-Model", sel("mod3_neutral16", "B_Calibrated_NoRules"), sel("mod3_neutral16", "D_v32_DualNamespace"), 0.01953125),
        ("Mod3 DS-T Thinking", sel("mod3_neutral16", "B_Calibrated_NoRules", "DS-T"), sel("mod3_neutral16", "D_v32_DualNamespace", "DS-T"), 0.03125),
        ("Mod3 Kimi K3.1 Pro", sel("mod3_neutral16", "B_Calibrated_NoRules", "Kimi_K3.1_Pro"), sel("mod3_neutral16", "D_v32_DualNamespace", "Kimi_K3.1_Pro"), 0.03515625),
        ("Mod3 DS-S", sel("mod3_neutral16", "B_Calibrated_NoRules", "DS-S"), sel("mod3_neutral16", "D_v32_DualNamespace", "DS-S"), 0.0625),
    ]
    for name, a, b, exp_p in tests:
        m, disc, diff, lo, hi, p = paired_cluster_perm(a, b)
        assert abs(p - exp_p) < 1e-6, f"Mismatch on {name}: {p} vs {exp_p}"
        print(f"      {name:38s}: M={m:2d} ({disc:2d} disc), +{diff:.1f} pp [{lo:.1f}, {hi:.1f}], p={p:.6g}")
    # Test #8: Mode B Strong Regex vs Mode B LLM (computed directly from raw tasks + mod4 JSONL)
    regex_recs, failed_ids = eval_strong_regex_modeb()
    llm_modeb = [x for x in recs if x["module"] == "mod4_external32" and x["mode"] == "ModeB_Unstructured"]
    assert len(regex_recs) == 32 and failed_ids == ["EXT32-18", "EXT32-22"], f"Unexpected regex fails: {failed_ids}"
    m8, disc8, diff8, lo8, hi8, p8 = paired_cluster_perm(regex_recs, llm_modeb)
    assert m8 == 32 and disc8 == 2 and abs(p8 - 0.5) < 1e-9
    print(f"      {'Mod4 Mode B Strong Regex vs LLM':38s}: M={m8:2d} ({disc8:2d} disc: {','.join(failed_ids)}), +{diff8:.1f} pp [{lo8:.1f}, {hi8:.1f}], p={p8:.6g}")

    print("[4/5] Recomputing Giessen 51-cycle G1/G2 & AFM 2025 / JMCA 2026 author-reference metrics ...")
    with open(os.path.join(ROOT, "step1_frozen", "S11_giessen_51_kernel_v2_params.csv"), encoding="utf-8-sig") as f:
        s11 = list(csv.DictReader(f))
    assert len(s11) == 51
    passed_s11 = [x for x in s11 if x["action"] == "report_sigma"]
    rej_s11 = [x for x in s11 if x["action"] == "reject_unreliable"]
    assert len(passed_s11) == 42 and len(rej_s11) == 9
    trig_s11 = [x for x in passed_s11 if x["C_eff_F_per_cm2"] and float(x["C_eff_F_per_cm2"]) > 1e-7]
    norm_rq = [x for x in passed_s11 if x["C_eff_F_per_cm2"] and float(x["C_eff_F_per_cm2"]) <= 1e-7]
    assert len(trig_s11) == 8
    gap_g51 = min(float(x["C_eff_F_per_cm2"]) for x in trig_s11) / max(float(x["C_eff_F_per_cm2"]) for x in norm_rq)
    base_le5 = sum(1 for x in passed_s11 if abs(float(x["rel_err_pct"])) <= 5.0)
    g1_pool = [x for x in passed_s11 if x not in trig_s11]
    g1_le5 = sum(1 for x in g1_pool if abs(float(x["rel_err_pct"])) <= 5.0)
    g2_errs = [
        abs(float(x["Rs_CPE_R_ohm"]) - float(x["R_ref_ohm"])) / float(x["R_ref_ohm"]) * 100.0 if x in trig_s11 else abs(float(x["rel_err_pct"]))
        for x in passed_s11
    ]
    g2_le5 = sum(1 for e in g2_errs if e <= 5.0)
    g2_med, g2_max = float(np.median(g2_errs)), max(g2_errs)
    assert base_le5 == 34 and g1_le5 == 34 and len(g1_pool) == 34 and g2_le5 == 42
    assert abs(gap_g51 - 581.0) < 2.0 and abs(g2_med - 1.02) < 0.02 and abs(g2_max - 3.29) < 0.02
    print(f"      Giessen 51: 42/51 passed, 8 triggered ({gap_g51:.0f}x gap); Base {base_le5}/42 (81.0%) -> G1 {g1_le5}/34 (100.0%), G2 {g2_le5}/42 (100.0%, med {g2_med:.2f}%, max {g2_max:.2f}%).")

    with open(os.path.join(ROOT, "step1_frozen", "ext32_independent_ground_truth_validation.csv"), encoding="utf-8-sig") as f:
        gt = list(csv.DictReader(f))
    afm_rep = [x for x in gt if x["source"] == "AFM_2025" and x["exp_action"] != "reject_unreliable"]
    mae_base = sum(abs(float(x["err_base_pct"])) for x in afm_rep) / len(afm_rep)
    mae_g2 = sum(abs(float(x["err_G2_pct"])) for x in afm_rep) / len(afm_rep)
    max_base = max(abs(float(x["err_base_pct"])) for x in afm_rep)
    max_g2 = max(abs(float(x["err_G2_pct"])) for x in afm_rep)
    s1_g2 = sum(1 for x in afm_rep if str(x["within_1sigma"]).lower() == "true")
    s2_g2 = sum(1 for x in afm_rep if str(x["within_2sigma"]).lower() == "true")
    assert len(afm_rep) == 16 and abs(mae_base - 10.48) < 0.02 and abs(mae_g2 - 6.86) < 0.02
    assert abs(max_base - 59.00) < 0.02 and abs(max_g2 - 13.95) < 0.02 and s1_g2 == 8 and s2_g2 == 14
    jmca_map = {x["task_id"]: x for x in gt if x["source"] == "JMCA_2026"}
    assert abs(float(jmca_map["EXT32-31"]["G2_R_ohm"]) - 9.09) < 0.02 and abs(float(jmca_map["EXT32-31"]["err_G2_pct"]) - 13.02) < 0.05
    assert abs(float(jmca_map["EXT32-28"]["G2_R_ohm"]) - 13.06) < 0.02 and abs(float(jmca_map["EXT32-28"]["err_G2_pct"]) - 1.48) < 0.05
    assert abs(float(jmca_map["EXT32-21"]["err_G2_pct"]) - (-1.34)) < 0.05 and abs(float(jmca_map["EXT32-22"]["err_G2_pct"]) - (-6.67)) < 0.05
    passed_ext = [x for x in gt if x["exp_action"] != "reject_unreliable" and x["C_eff_per_cm2_real"]]
    t_ext = [float(x["C_eff_per_cm2_real"]) for x in passed_ext if str(x["trig_real_area"]).lower() == "true"]
    n_ext = [float(x["C_eff_per_cm2_real"]) for x in passed_ext if str(x["trig_real_area"]).lower() == "false"]
    gap_ext = min(t_ext) / max(n_ext)
    assert abs(gap_ext - 14510.0) < 20.0
    print(f"      AFM 2025 (n=16): MAE {mae_base:.2f}% -> {mae_g2:.2f}%, MaxAE {max_base:.2f}% -> {max_g2:.2f}% (1s={s1_g2}/16, 2s={s2_g2}/16); real-area gap {gap_ext:.0f}x.")
    print(f"      JMCA 2026 (n=4): EXT32-31 1275.38->9.09 ohm (+13.0%), EXT32-28 15.50->13.06 ohm (+1.5%), EXT32-21/22 (-1.3%/-6.7%).")

    print("[5/5] Verifying SHA256SUMS.txt ...")
    checked = 0
    for line in open(os.path.join(ROOT, "SHA256SUMS.txt"), encoding="utf-8"):
        if not line.strip(): continue
        expected, rel = line.strip().split("  ", 1)
        actual = hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()
        assert actual == expected, f"SHA mismatch: {rel}"
        checked += 1
    print(f"      PASS: {checked} files matched SHA-256 checksums.")
    print("\nALL 5 OFFLINE VERIFICATION STAGES PASSED!")

if __name__ == "__main__":
    main()
