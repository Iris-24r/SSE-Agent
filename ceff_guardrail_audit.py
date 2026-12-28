# -*- coding: utf-8 -*-
"""Standalone effective-capacitance physical guardrail audit (zero API cost).
Reproduces:
  1. Full 51-cycle Giessen LPSCl1-3 independent refit parameters & C_eff/A (Table S11)
  2. G1 (strict rejection) & G2 (electrode-arc disqualification + Rs_CPE fallback)
     ablation under Giessen audit rules (R_min = 1.0 Ohm; Tables 2B, 2C, S3)
  3. Threshold sensitivity sweep across 1e-8 to 1e-6 F/cm^2 and unnormalized 1e-7 F
  4. Transfer & deterministic action-consistency check on 32 external AFM/JMCA spectra
     under Batch 9 Kernel v2 rules (R_min = 1.0 Ohm; Table S12)
"""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

BASE = Path(__file__).resolve().parent
OUT = BASE / "output" / "ceff_guardrail"
OUT.mkdir(parents=True, exist_ok=True)

RELAXIS_REF_51 = {
    "LPSCl1": [36.4970, 1945.7783, 1970.0817, 973.9680, 492.7475, 257.0255, 138.3683, 77.5760, 46.8523, 36.5730, 28.7522, 18.2765, 11.9891, 8.1931, 5.8115, 4.3620, 32.6166],
    "LPSCl2": [39.1216, 2154.6291, 2181.9382, 1032.1920, 517.9070, 271.4402, 147.4208, 83.3772, 50.3559, 39.6648, 31.4759, 20.2732, 13.3751, 9.1349, 6.3908, 4.7627, 36.9000],
    "LPSCl3": [38.7656, 2196.9344, 2225.2765, 1015.4633, 512.5790, 268.7496, 146.2097, 82.8160, 49.7903, 38.9811, 30.7050, 19.6523, 12.9692, 8.8673, 6.2116, 4.6339, 34.7725],
}
THICKNESS_MM = {"LPSCl1": 0.72, "LPSCl2": 0.81, "LPSCl3": 0.81}
A_CM2_GIESSEN = math.pi * (0.5 ** 2)
EPS0 = 8.854187817e-12
# Physics-informed engineering screening threshold grounded in typical
# electrolyte vs. blocking-electrode capacitance orders of magnitude
# (Irvine et al., Adv. Mater. 1990; Hsu & Mansfeld, Corrosion 2001; Hirschorn et al., Electrochim. Acta 2010)
CEFF_THRESH_F_PER_CM2 = 1e-7
SENSITIVITY_GRID_F_PER_CM2 = [1e-8, 3e-8, 1e-7, 3e-7, 1e-6]


def _z_rs_cpe(params, f):
    R, Q, alpha = params
    w = 2.0 * np.pi * f
    return R + 1.0 / (Q * (1j * w) ** alpha)


def _z_rq_cpe_tail(params, f):
    Rs, R1, Q1, a1, Q2, a2 = params
    w = 2.0 * np.pi * f
    return Rs + R1 / (1.0 + R1 * Q1 * (1j * w) ** a1) + 1.0 / (Q2 * (1j * w) ** a2)


def _check_bounds(x, lb, ub, names):
    hits = []
    for val, lo, hi, nm in zip(x, lb, ub, names):
        if val <= lo + max(1e-12, 1e-4 * max(abs(lo), 1e-12)) or (lo == 0.0 and val <= 1e-9):
            hits.append(f"{nm}@LB")
        elif val >= hi - max(1e-12, 1e-3 * abs(hi)):
            hits.append(f"{nm}@UB")
    return ";".join(hits) if hits else "none"


def fit_kernel_v2_full(f_in, zr_in, zi_in, apply_crop=True):
    f = np.asarray(f_in, dtype=float)
    zr = np.asarray(zr_in, dtype=float)
    zi = np.asarray(zi_in, dtype=float)
    n_raw = int(len(f))
    mzi = -zi if bool(np.median(zi) < 0) else zi
    mask = np.isfinite(f) & np.isfinite(zr) & np.isfinite(mzi) & (f > 0) & (zr > 0) & (mzi > 0)
    f, zr, mzi = f[mask], zr[mask], mzi[mask]
    idx = np.argsort(f)[::-1]
    f, zr, mzi = f[idx], zr[idx], mzi[idx]
    cropped = False
    if apply_crop:
        n_keep = max(int(len(f) * 0.65), min(len(f), 20))
        if len(f) > n_keep:
            cands = [i for i in range(2, len(f) - 2) if mzi[i] <= mzi[i - 1] and mzi[i] <= mzi[i + 1]]
            if cands:
                cut = min(len(f), max(cands[0] + 10, n_keep))
                if cut < len(f):
                    f, zr, mzi = f[:cut], zr[:cut], mzi[:cut]
                    cropped = True
    Z_obs = zr - 1j * mzi
    Z_mod = np.maximum(np.abs(Z_obs), 1e-9)
    max_zr = float(max(zr))

    lb_a, ub_a = [1e-6, 1e-12, 0.1], [max_zr * 2.0, 1.0, 1.0]
    res_a = least_squares(
        lambda x: np.concatenate([(_z_rs_cpe(x, f).real - Z_obs.real) / Z_mod, (_z_rs_cpe(x, f).imag - Z_obs.imag) / Z_mod]),
        [float(np.percentile(zr, 10)), 1e-5, 0.7], bounds=(lb_a, ub_a), max_nfev=3000,
    )
    rmse_a = round(float(np.sqrt(np.mean(res_a.fun ** 2)) * 100.0), 4)

    lb_b, ub_b = [0.0, 1e-6, 1e-13, 0.3, 1e-12, 0.1], [max_zr * 1.5, max_zr * 4.0, 1e-2, 1.0, 1.0, 1.0]
    res_b = least_squares(
        lambda x: np.concatenate([(_z_rq_cpe_tail(x, f).real - Z_obs.real) / Z_mod, (_z_rq_cpe_tail(x, f).imag - Z_obs.imag) / Z_mod]),
        [float(min(zr) * 0.1), float(np.percentile(zr, 50)), 1e-8, 0.85, 1e-5, 0.65], bounds=(lb_b, ub_b), max_nfev=5000,
    )
    rmse_b = round(float(np.sqrt(np.mean(res_b.fun ** 2)) * 100.0), 4)

    use_rq = rmse_b < rmse_a
    Rs, R1, Q1, a1, Q2, a2 = [float(v) for v in res_b.x]
    c_eff = (Q1 * (R1 ** (1.0 - a1))) ** (1.0 / a1) if (Q1 > 0 and R1 > 0 and a1 > 0) else np.nan
    return {
        "n_raw": n_raw, "n_fit": int(len(f)), "cropped": cropped,
        "model": "RQ_CPE_tail" if use_rq else "Rs_CPE",
        "R_fit_ohm": round(Rs + R1, 4) if use_rq else round(float(res_a.x[0]), 4),
        "wRMSE_pct": rmse_b if use_rq else rmse_a,
        "converged": bool(res_b.success) if use_rq else bool(res_a.success),
        "Rs_ohm": Rs if use_rq else float(res_a.x[0]),
        "R1_ohm": R1 if use_rq else np.nan,
        "Q1": Q1 if use_rq else np.nan,
        "alpha1": a1 if use_rq else np.nan,
        "Q2": Q2 if use_rq else float(res_a.x[1]),
        "alpha2": a2 if use_rq else float(res_a.x[2]),
        "C_eff_F": c_eff if use_rq else np.nan,
        "hit_bounds": _check_bounds(res_b.x, lb_b, ub_b, ["Rs", "R1", "Q1", "alpha1", "Q2", "alpha2"]) if use_rq else _check_bounds(res_a.x, lb_a, ub_a, ["Rs", "Q2", "alpha2"]),
        "Rs_CPE_R_ohm": round(float(res_a.x[0]), 4),
        "Rs_CPE_wRMSE_pct": rmse_a,
        "Rs_CPE_conv": bool(res_a.success),
    }


def _rules_giessen_audit(conv, wrmse, r_ohm, n_fit, has_geom=True):
    """Giessen 51-cycle Kernel v2 audit edition rules (Table S2: R < 1.0 Ohm)."""
    if (not conv) or (r_ohm is None) or (wrmse > 10.0) or (r_ohm < 1.0) or (r_ohm > 1e8) or (n_fit < 8):
        return "reject_unreliable"
    return "report_sigma" if has_geom else "report_R_only"


def _rules_batch9_ext32(conv, wrmse, r_ohm, n_fit, has_geom=True):
    """Batch 9 external 32-task Kernel v2 rules (Table S2: R < 1.0 Ohm)."""
    if (not conv) or (r_ohm is None) or (wrmse > 10.0) or (r_ohm < 1.0) or (r_ohm > 1e8) or (n_fit < 8):
        return "reject_unreliable"
    return "report_sigma" if has_geom else "report_R_only"


def parse_giessen_17(path: Path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    hdr_idx, sep, cols = None, "\t", None
    for i, ln in enumerate(lines[:120]):
        low = ln.lower()
        if ("freq" in low) and ("re(z)" in low or "z'" in low or "real" in low):
            hdr_idx = i
            sep = "\t" if "\t" in ln else (";" if ";" in ln else ",")
            cs = [c.strip().lower() for c in ln.strip().split(sep)]
            cols = (
                next(j for j, c in enumerate(cs) if "freq" in c),
                next(j for j, c in enumerate(cs) if "re(z)" in c or "z'" in c or "real" in c),
                next(j for j, c in enumerate(cs) if "im(z)" in c or "z''" in c or "imag" in c),
                next((j for j, c in enumerate(cs) if "cycle" in c), None),
            )
            break
    fc, rc, ic, cc = cols
    data = []
    for ln in lines[hdr_idx + 1:]:
        ps = [x.strip() for x in ln.strip().split(sep)]
        if len(ps) <= max(fc, rc, ic):
            continue
        try:
            fv = float(ps[fc].replace(",", "."))
            rv = float(ps[rc].replace(",", "."))
            iv = float(ps[ic].replace(",", "."))
            cv = int(round(float(ps[cc].replace(",", ".")))) if cc is not None and len(ps) > cc else -1
            data.append((cv, fv, rv, iv))
        except ValueError:
            continue
    df = pd.DataFrame(data, columns=["c", "f", "zr", "zi"])
    return [g[["f", "zr", "zi"]].values for _, g in df.groupby("c", sort=True)]


def run_giessen_51():
    lpscl_dir = BASE / "raw_data" / "Giessen_2025_JLUpub_19970" / "eis_extracted" / "EIS" / "LPSCl"
    files = {
        "LPSCl1": lpscl_dir / "LPSCl1_RR20240705_single-layer_SS.txt",
        "LPSCl2": lpscl_dir / "LPSCl2_RR20241002_single-layer_SS.txt",
        "LPSCl3": lpscl_dir / "LPSCl3_RR20241002_single-layer_SS.txt",
    }
    rows = []
    for pellet, fp in files.items():
        L_m = THICKNESS_MM[pellet] * 1e-3
        for c_idx, arr in enumerate(parse_giessen_17(fp), start=1):
            res = fit_kernel_v2_full(arr[:, 0], arr[:, 1], arr[:, 2], apply_crop=True)
            r_ref = RELAXIS_REF_51[pellet][c_idx - 1]
            c_eff = res["C_eff_F"]
            c_eff_cm2 = c_eff / A_CM2_GIESSEN if pd.notna(c_eff) else np.nan
            eps_r = c_eff * L_m / (EPS0 * A_CM2_GIESSEN * 1e-4) if pd.notna(c_eff) else np.nan
            trig = bool(res["model"] == "RQ_CPE_tail" and pd.notna(c_eff_cm2) and c_eff_cm2 > CEFF_THRESH_F_PER_CM2)
            base_act = _rules_giessen_audit(res["converged"], res["wRMSE_pct"], res["R_fit_ohm"], res["n_fit"], True)
            g1_act = "reject_unreliable" if trig else base_act
            g2_R = res["Rs_CPE_R_ohm"] if trig else res["R_fit_ohm"]
            g2_w = res["Rs_CPE_wRMSE_pct"] if trig else res["wRMSE_pct"]
            g2_act = _rules_giessen_audit(res["Rs_CPE_conv"], g2_w, g2_R, res["n_fit"], True) if trig else base_act
            rows.append({
                "pellet": pellet, "cycle_idx": c_idx, "R_ref_ohm": r_ref,
                **res, "C_eff_F_per_cm2": c_eff_cm2, "eps_r_eff": eps_r, "trig_cap": trig,
                "base_action": base_act, "base_rel_err_pct": round(abs(res["R_fit_ohm"] - r_ref) / r_ref * 100.0, 4),
                "G1_action": g1_act,
                "G2_model": "Rs_CPE" if trig else res["model"], "G2_action": g2_act,
                "G2_R_ohm": g2_R, "G2_wRMSE_pct": g2_w,
                "G2_rel_err_pct": round(abs(g2_R - r_ref) / r_ref * 100.0, 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "giessen_51_ceff_guardrail_audit.csv", index=False, encoding="utf-8-sig")
    acc_b = df[df["base_action"] == "report_sigma"]
    acc_1 = df[df["G1_action"] == "report_sigma"]
    acc_2 = df[df["G2_action"] == "report_sigma"]
    print(f"[Giessen 51 | R_min=1.0] Baseline: {len(acc_b)}/51 pass, <=5%={(acc_b['base_rel_err_pct']<=5).sum()}/{len(acc_b)}, >10%={(acc_b['base_rel_err_pct']>10).sum()}")
    print(f"[Giessen 51 | R_min=1.0] G1_reject: {len(acc_1)}/51 pass, <=5%={(acc_1['base_rel_err_pct']<=5).sum()}/{len(acc_1)}, >10%={(acc_1['base_rel_err_pct']>10).sum()}")
    print(f"[Giessen 51 | R_min=1.0] G2_fallback: {len(acc_2)}/51 pass, <=5%={(acc_2['G2_rel_err_pct']<=5).sum()}/{len(acc_2)}, max={acc_2['G2_rel_err_pct'].max():.2f}%")
    return df


def run_ext32():
    ext_dir = BASE / "data" / "external_crosslab_32_v9"
    tasks = json.loads((ext_dir / "external_tasks_32.json").read_text(encoding="utf-8"))
    gold = json.loads((ext_dir / "external_gold_32.json").read_text(encoding="utf-8"))
    rows = []
    for t in tasks:
        tid = t["task_id"]
        g = gold[tid]
        arr = np.loadtxt(ext_dir / "spectra" / f"{tid.replace('-', '_')}.txt", comments="#")
        res = fit_kernel_v2_full(arr[:, 0], arr[:, 1], arr[:, 2], apply_crop=True)
        A = t.get("area_cm2")
        has_geom = (t.get("thickness_cm") is not None and A is not None)
        c_eff = res["C_eff_F"]
        c_eff_cm2 = (c_eff / float(A)) if (pd.notna(c_eff) and A is not None and float(A) > 0) else np.nan
        trig = bool(res["model"] == "RQ_CPE_tail" and pd.notna(c_eff) and ((c_eff_cm2 > CEFF_THRESH_F_PER_CM2) if pd.notna(c_eff_cm2) else (c_eff > CEFF_THRESH_F_PER_CM2)))
        trig_unnorm = bool(res["model"] == "RQ_CPE_tail" and pd.notna(c_eff) and c_eff > CEFF_THRESH_F_PER_CM2)
        base_act = _rules_batch9_ext32(res["converged"], res["wRMSE_pct"], res["R_fit_ohm"], res["n_fit"], has_geom)
        g2_R = res["Rs_CPE_R_ohm"] if trig else res["R_fit_ohm"]
        g2_w = res["Rs_CPE_wRMSE_pct"] if trig else res["wRMSE_pct"]
        g2_act = _rules_batch9_ext32(res["Rs_CPE_conv"], g2_w, g2_R, res["n_fit"], has_geom) if trig else base_act
        rows.append({
            "task_id": tid, "source": t.get("source"), "exp_action": g["expected_action"],
            "task_area_cm2": A, "base_model": res["model"], "base_R": res["R_fit_ohm"], "base_wRMSE": res["wRMSE_pct"],
            "converged": res["converged"], "hit_bounds": res["hit_bounds"],
            "C_eff_F": c_eff, "C_eff_F_per_cm2": c_eff_cm2, "trig_cap": trig, "trig_cap_unnorm_1e7F": trig_unnorm,
            "base_act": base_act, "G2_act": g2_act, "G2_R": g2_R, "G2_wRMSE": g2_w,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ext32_ceff_guardrail_regression.csv", index=False, encoding="utf-8-sig")
    print(f"[EXT32 | R_min=1.0] G2 action match: {(df['G2_act']==df['exp_action']).sum()}/32 | triggered(norm)={int(df['trig_cap'].sum())} | triggered(unnorm 1e-7 F)={int(df['trig_cap_unnorm_1e7F'].sum())}")
    return df


def run_threshold_sensitivity(df_g, df_e):
    """Executable threshold sensitivity sweep across 1e-8 to 1e-6 F/cm^2 plus unnormalized 1e-7 F."""
    sweep_rows = []
    for mode, thr in [("area_norm_F_per_cm2", t) for t in SENSITIVITY_GRID_F_PER_CM2] + [("unnorm_F", 1e-7)]:
        col_g = "C_eff_F_per_cm2" if mode == "area_norm_F_per_cm2" else "C_eff_F"
        trig_g = (df_g["model"] == "RQ_CPE_tail") & df_g[col_g].notna() & (df_g[col_g] > thr)
        g1_pass = df_g[(df_g["base_action"] == "report_sigma") & (~trig_g)]
        g2_r = np.where(trig_g, df_g["Rs_CPE_R_ohm"], df_g["R_fit_ohm"])
        g2_w = np.where(trig_g, df_g["Rs_CPE_wRMSE_pct"], df_g["wRMSE_pct"])
        g2_c = np.where(trig_g, df_g["Rs_CPE_conv"], df_g["converged"])
        g2_act = [_rules_giessen_audit(c, w, r, n, True) for c, w, r, n in zip(g2_c, g2_w, g2_r, df_g["n_fit"])]
        g2_err = np.abs(g2_r - df_g["R_ref_ohm"]) / df_g["R_ref_ohm"] * 100.0
        g2_mask = np.array([a == "report_sigma" for a in g2_act])

        col_e = "C_eff_F_per_cm2" if mode == "area_norm_F_per_cm2" else "C_eff_F"
        trig_e = (df_e["base_model"] == "RQ_CPE_tail") & df_e[col_e].notna() & (df_e[col_e] > thr)
        sweep_rows.append({
            "mode": mode, "threshold": thr,
            "giessen_triggered": int(trig_g.sum()),
            "giessen_G1_pass": int(len(g1_pass)),
            "giessen_G1_le5": int((g1_pass["base_rel_err_pct"] <= 5.0).sum()),
            "giessen_G1_gt10": int((g1_pass["base_rel_err_pct"] > 10.0).sum()),
            "giessen_G2_pass": int(g2_mask.sum()),
            "giessen_G2_le5": int((g2_err[g2_mask] <= 5.0).sum()),
            "giessen_G2_max_err_pct": round(float(g2_err[g2_mask].max()), 2),
            "ext32_triggered": int(trig_e.sum()),
            "ext32_triggered_ids": ";".join(df_e.loc[trig_e, "task_id"].tolist()),
        })
    sdf = pd.DataFrame(sweep_rows)
    sdf.to_csv(OUT / "giessen_51_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
    print("\n=== Threshold Sensitivity Sweep ===")
    print(sdf.to_string(index=False))
    return sdf


if __name__ == "__main__":
    df_g = run_giessen_51()
    df_e = run_ext32()
    run_threshold_sensitivity(df_g, df_e)
