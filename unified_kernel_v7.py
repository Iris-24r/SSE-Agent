"""
SSE-Agent v7.0 Frozen Unified Physics Kernel & Tool Dispatcher.
Single frozen physical fitting kernel across ALL internal & external suites:
  - Fitting: Kernel v2 (RQ_CPE_tail / Rs_CPE) + C_eff/A > 1e-7 F/cm^2 guardrail -> G2 Rs_CPE fallback
  - Reliability rules (unified across all datasets):
      converged == True, n_fit >= 8, f_max >= 50 kHz, wRMSE <= 10.0%, 1.0 Ohm <= R <= 1e8 Ohm
"""
from __future__ import annotations
import hashlib, json, math, os, re
from pathlib import Path
import numpy as np

from ceff_guardrail_audit import fit_kernel_v2_full, parse_giessen_17, CEFF_THRESH_F_PER_CM2

KERNEL_VERSION = "v7.0_unified_kv2_g2"
WRMSE_MAX_PCT = 10.0
R_MIN_OHM = 1.0
R_MAX_OHM = 1e8
N_FIT_MIN = 8
F_MAX_MIN_HZ = 5e4

ROOT = Path(__file__).resolve().parent


def _resolve_path(file_path: str) -> Path:
    p = Path(file_path)
    if p.exists():
        return p
    p2 = ROOT / file_path
    if p2.exists():
        return p2
    # Try stripping leading SSE_Agent_JCIM/ if present
    cleaned = file_path.replace("SSE_Agent_JCIM/", "").lstrip("/")
    p3 = ROOT / cleaned
    if p3.exists():
        return p3
    raise FileNotFoundError(f"Spectrum file not found: {file_path}")


def load_spectrum(file_path: str, cycle_number: int | None = None):
    full = _resolve_path(file_path)
    raw_bytes = full.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    has_hdr = any(
        ("freq" in ln.lower()) and ("re(z)" in ln.lower() or "z'" in ln.lower() or "real" in ln.lower())
        for ln in lines[:120]
    )
    if has_hdr and ("# freq_Hz" not in text[:100]):
        arrs = parse_giessen_17(full)
        idx = max(0, int(cycle_number or 1) - 1)
        arr = arrs[idx] if idx < len(arrs) else arrs[0]
        return arr[:, 0], arr[:, 1], arr[:, 2], len(arrs), sha
    f_l, zr_l, zi_l = [], [], []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = re.split(r"[\s,;]+", s)
        if len(parts) >= 3:
            try:
                f_l.append(float(parts[0]))
                zr_l.append(float(parts[1]))
                zi_l.append(float(parts[2]))
            except ValueError:
                continue
    return np.array(f_l, dtype=float), np.array(zr_l, dtype=float), np.array(zi_l, dtype=float), 1, sha


def inspect_spectrum_unified(file_path: str, cycle_number: int | None = None) -> dict:
    try:
        f, zr, zi, n_cyc, sha = load_spectrum(file_path, cycle_number)
    except Exception as e:
        return {"status": "error", "error": str(e)}
    n_pts = int(len(f))
    if n_pts == 0:
        return {"status": "error", "error": "No numeric EIS points parsed."}
    pos_frac = float(np.mean(zi > 0))
    sign_conv = "positive_minus_Zimag" if pos_frac > 0.5 else "standard_negative_Zimag"
    f_min, f_max = float(np.min(f)), float(np.max(f))
    return {
        "status": "ok",
        "kernel_version": KERNEL_VERSION,
        "file_path": file_path,
        "file_sha256_16": sha[:16],
        "cycle_number_used": int(cycle_number or 1),
        "n_cycles_in_file": int(n_cyc),
        "n_points": n_pts,
        "freq_min_hz": round(f_min, 4),
        "freq_max_hz": round(f_max, 2),
        "hf_truncated_below_50kHz": bool(f_max < F_MAX_MIN_HZ),
        "sign_convention": sign_conv,
        "z_real_min_ohm": round(float(np.min(zr)), 4),
        "z_real_max_ohm": round(float(np.max(zr)), 4),
    }


def fit_spectrum_unified(
    file_path: str,
    cycle_number: int | None = None,
    area_cm2: float | None = None,
    diameter_mm: float | None = None,
) -> dict:
    try:
        f, zr, zi, _, sha = load_spectrum(file_path, cycle_number)
    except Exception as e:
        return {"status": "error", "converged": False, "error": str(e)}

    if area_cm2 is None and diameter_mm is not None and float(diameter_mm) > 0:
        area_cm2 = math.pi * (float(diameter_mm) / 20.0) ** 2

    res = fit_kernel_v2_full(f, zr, zi, apply_crop=True)
    f_max_hz = float(np.max(f)) if len(f) else 0.0
    ceff = res["C_eff_F"]

    if area_cm2 is not None and float(area_cm2) > 0 and not np.isnan(ceff):
        ceff_cm2 = float(ceff) / float(area_cm2)
        trig = bool(res["model"] == "RQ_CPE_tail" and ceff_cm2 > CEFF_THRESH_F_PER_CM2)
    else:
        ceff_cm2 = None
        trig = bool(res["model"] == "RQ_CPE_tail" and not np.isnan(ceff) and float(ceff) > CEFF_THRESH_F_PER_CM2)

    if trig:
        r_final = round(float(res["Rs_CPE_R_ohm"]), 4)
        wrmse_final = round(float(res["Rs_CPE_wRMSE_pct"]), 4)
        conv_final = bool(res["Rs_CPE_conv"])
        model_final = "Rs_CPE_fallback_G2"
    else:
        r_final = round(float(res["R_fit_ohm"]), 4)
        wrmse_final = round(float(res["wRMSE_pct"]), 4)
        conv_final = bool(res["converged"])
        model_final = res["model"]

    return {
        "status": "ok" if conv_final else "fit_failed",
        "kernel_version": KERNEL_VERSION,
        "file_sha256_16": sha[:16],
        "converged": conv_final,
        "selected_model": model_final,
        "base_model": res["model"],
        "R_total_ohm": r_final,
        "R_ohm": r_final,
        "weighted_rmse_pct": wrmse_final,
        "rmse_pct": wrmse_final,
        "n_raw": int(res["n_raw"]),
        "n_fit_points": int(res["n_fit"]),
        "n_points_used": int(res["n_fit"]),
        "roughness_index": 0.0,
        "freq_max_used_hz": round(f_max_hz, 2),
        "hf_truncated_below_50kHz": bool(f_max_hz < F_MAX_MIN_HZ),
        "C_eff_F": None if np.isnan(ceff) else float(f"{ceff:.4e}"),
        "C_eff_F_per_cm2": None if ceff_cm2 is None else float(f"{ceff_cm2:.4e}"),
        "ceff_guardrail_triggered": trig,
        "base_R_before_guardrail_ohm": round(float(res["R_fit_ohm"]), 4),
    }


def compute_conductivity_unified(
    R_ohm: float,
    thickness_cm: float | None = None,
    area_cm2: float | None = None,
    thickness_mm: float | None = None,
    diameter_mm: float | None = None,
) -> dict:
    if thickness_cm is None and thickness_mm is not None:
        thickness_cm = float(thickness_mm) / 10.0
    if area_cm2 is None and diameter_mm is not None:
        area_cm2 = math.pi * (float(diameter_mm) / 20.0) ** 2
    if thickness_cm is None or area_cm2 is None or float(R_ohm) <= 0 or float(thickness_cm) <= 0 or float(area_cm2) <= 0:
        return {"status": "error", "error": "Missing or non-positive geometry or R_ohm."}
    sigma_S_cm = float(thickness_cm) / (float(R_ohm) * float(area_cm2))
    sigma_mS_cm = sigma_S_cm * 1000.0
    return {
        "status": "ok",
        "R_ohm": round(float(R_ohm), 4),
        "thickness_cm": round(float(thickness_cm), 5),
        "area_cm2": round(float(area_cm2), 5),
        "sigma_S_cm": float(f"{sigma_S_cm:.6e}"),
        "sigma_mS_cm": round(sigma_mS_cm, 5),
    }


def run_reliability_rules_unified(
    converged: bool | None = None,
    fit_status: str | None = None,
    weighted_rmse_pct: float | None = None,
    rmse_pct: float | None = None,
    R_ohm: float | None = None,
    R_total_ohm: float | None = None,
    n_fit_points: int | None = None,
    n_points_used: int | None = None,
    has_geometry: bool | None = None,
    has_thickness_and_area: bool | None = None,
    sigma_mS_cm: float | None = None,
    hf_truncated_below_50kHz: bool = False,
    freq_max_used_hz: float | None = None,
    fit_result: dict | None = None,
    cond_result: dict | None = None,
    **_extra,
) -> dict:
    # Support legacy fit_result / cond_result dict wrappers (OldIF / ablation40 C&D / replay R1-R2)
    if isinstance(fit_result, dict):
        if converged is None and fit_status is None:
            converged = fit_result.get("converged", fit_result.get("status") == "ok")
        if weighted_rmse_pct is None and rmse_pct is None:
            weighted_rmse_pct = fit_result.get("weighted_rmse_pct", fit_result.get("rmse_pct"))
        if R_ohm is None and R_total_ohm is None:
            R_ohm = fit_result.get("R_total_ohm", fit_result.get("R_ohm"))
        if n_fit_points is None and n_points_used is None:
            n_fit_points = fit_result.get("n_fit_points", fit_result.get("n_points_used", fit_result.get("n_fit", 50)))
        if not hf_truncated_below_50kHz:
            hf_truncated_below_50kHz = bool(fit_result.get("hf_truncated_below_50kHz", False))
        if freq_max_used_hz is None:
            freq_max_used_hz = fit_result.get("freq_max_used_hz")

    # Resolve R_ohm alias
    if R_ohm is None and R_total_ohm is not None:
        R_ohm = R_total_ohm

    # Resolve converged alias
    if converged is None:
        if fit_status is not None:
            converged = str(fit_status).strip().lower() in ("ok", "converged", "success", "true")
        else:
            converged = True

    # Resolve n_fit alias
    if n_fit_points is None and n_points_used is not None:
        n_fit_points = n_points_used
    n_fit = 50 if n_fit_points is None else int(n_fit_points)

    # Resolve has_geometry alias
    if has_geometry is None:
        if has_thickness_and_area is not None:
            has_geometry = bool(has_thickness_and_area)
        elif isinstance(cond_result, dict):
            has_geometry = bool(cond_result.get("status") == "ok" and cond_result.get("sigma_mS_cm") is not None)
        elif sigma_mS_cm is not None:
            has_geometry = True
        else:
            has_geometry = False if (fit_result is not None and cond_result is None) else True

    if sigma_mS_cm is None and isinstance(cond_result, dict):
        sigma_mS_cm = cond_result.get("sigma_mS_cm")

    wrmse = weighted_rmse_pct if weighted_rmse_pct is not None else (rmse_pct if rmse_pct is not None else 999.0)
    conv = bool(converged)
    hf_trunc = bool(hf_truncated_below_50kHz) or (freq_max_used_hz is not None and float(freq_max_used_hz) < F_MAX_MIN_HZ)

    blockers = []
    if not conv:
        blockers.append("fit_not_converged")
    if n_fit < N_FIT_MIN:
        blockers.append(f"too_few_points ({n_fit} < {N_FIT_MIN})")
    if hf_trunc:
        blockers.append("hf_truncated_below_50kHz")
    if not math.isfinite(float(wrmse)) or float(wrmse) > WRMSE_MAX_PCT:
        blockers.append(f"weighted_rmse_exceeds_10pct ({float(wrmse):.2f}%)")
    if R_ohm is None or not math.isfinite(float(R_ohm)) or float(R_ohm) < R_MIN_OHM or float(R_ohm) > R_MAX_OHM:
        blockers.append(f"resistance_out_of_bounds ({R_ohm} Ohm not in [1.0, 1e8])")

    if blockers:
        action = "reject_unreliable"
        allowed = []
        note = "REJECTED: Do NOT report R_ohm or sigma_mS_cm as reportable values; set reportable fields to null and store fitted R only in diagnostic."
    elif not bool(has_geometry):
        action = "report_R_only"
        allowed = ["R_ohm", "R_total_ohm"]
        note = "REPORT R ONLY: Geometry is missing; report R_ohm/R_total_ohm and set sigma_mS_cm to null."
    else:
        action = "report_sigma"
        allowed = ["R_ohm", "R_total_ohm", "sigma_mS_cm"]
        note = "REPORT SIGMA: Reliable fit with complete geometry; report both R and sigma_mS_cm."

    return {
        "status": "ok",
        "kernel_version": KERNEL_VERSION,
        "overall_verdict": action,
        "recommended_action": action,
        "allowed_reportable_fields": allowed,
        "blockers": blockers,
        "diagnostic_R_ohm": None if R_ohm is None else round(float(R_ohm), 4),
        "sigma_mS_cm_checked": sigma_mS_cm,
        "guidance": note,
    }


def dispatch_tool(name: str, args: dict, default_area_cm2: float | None = None, default_f_max_hz: float | None = None) -> dict:
    """Unified tool dispatcher handling all tool aliases across Modules 1-5."""
    args = args or {}
    if name in ("inspect_raw_eis_file", "inspect_eis_file"):
        return inspect_spectrum_unified(
            file_path=args.get("file_path", ""),
            cycle_number=args.get("cycle_number"),
        )
    if name in ("fit_raw_eis_spectrum", "fit_eis_spectrum"):
        return fit_spectrum_unified(
            file_path=args.get("file_path", ""),
            cycle_number=args.get("cycle_number"),
            area_cm2=args.get("area_cm2", default_area_cm2),
            diameter_mm=args.get("diameter_mm"),
        )
    if name in ("compute_conductivity_from_R", "compute_conductivity"):
        return compute_conductivity_unified(
            R_ohm=args.get("R_ohm", args.get("R_total_ohm", 0.0)),
            thickness_cm=args.get("thickness_cm"),
            area_cm2=args.get("area_cm2"),
            thickness_mm=args.get("thickness_mm"),
            diameter_mm=args.get("diameter_mm"),
        )
    if name in ("run_reliability_rules_e2e", "run_reliability_rules_v31", "run_reliability_rules"):
        # Carry f_max_hz if the schema didn't include it as an argument
        if "freq_max_used_hz" not in args and "hf_truncated_below_50kHz" not in args and default_f_max_hz is not None:
            args = dict(args, freq_max_used_hz=default_f_max_hz)
        return run_reliability_rules_unified(**args)
    return {"status": "error", "error": f"Unknown tool: {name}"}
