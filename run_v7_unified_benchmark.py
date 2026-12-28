"""
SSE-Agent v7.0 Unified Benchmark Runner (2,408 trials on single frozen Kernel v2 + C_eff Guardrail G2).

Modules (exact 2,408-trial design):
  - mod1_giessen40 : 40 tasks x 4 cells x 5 repeats x DS-S                       =  800 trials
  - mod2_interface : 40 tasks x 2 cells (v31, v32) x 5 repeats x DS-S            =  400 trials
  - mod3_neutral16 : 16 tasks x 3 cells x 3 repeats x 4 models                   =  576 trials
  - mod4_external32: 32 tasks x 2 modes (A/B) x 2 repeats x 4 models (D_v32)     =  512 trials
  - mod5_replay    :  6 tasks x 4 cells (R1-R4) x 5 repeats x DS-S               =  120 trials
  TOTAL                                                                          = 2,408 trials

Usage:
  python3 run_v7_unified_benchmark.py --verify-step1
  python3 run_v7_unified_benchmark.py --dry-run
  python3 run_v7_unified_benchmark.py --smoke --out-dir ./v7_unified_results
  python3 run_v7_unified_benchmark.py --module all --workers 6 --out-dir ./v7_unified_results
"""
from __future__ import annotations
import argparse, csv, json, math, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from unified_kernel_v7 import (
    KERNEL_VERSION,
    dispatch_tool,
    fit_spectrum_unified,
    inspect_spectrum_unified,
)

MODELS_CFG = json.loads((ROOT / "config/models_v7.json").read_text(encoding="utf-8"))
GOLD_G40 = json.loads((ROOT / "step1_frozen/unified_gold_giessen40_v7.json").read_text(encoding="utf-8"))
GOLD_N16 = json.loads((ROOT / "step1_frozen/unified_gold_neutral16_v7.json").read_text(encoding="utf-8"))
GOLD_E32 = json.loads((ROOT / "step1_frozen/unified_gold_external32_v7.json").read_text(encoding="utf-8"))

TASKS_G40 = json.loads((ROOT / "data/formal_blind_suite_v3.json").read_text(encoding="utf-8"))
TASKS_G40_BY_ID = {t["task_id"]: t for t in TASKS_G40}
MANIFEST_N16 = json.loads((ROOT / "data/batch5_neutral_16_manifest.json").read_text(encoding="utf-8"))
TASKS_E32 = json.loads((ROOT / "data/external_crosslab_32_v9/external_tasks_32.json").read_text(encoding="utf-8"))
REPLAY_TASK_IDS = [
    "BLIND-G-03", "BLIND-G-05", "BLIND-G-COLD-02",
    "BLIND-P-NOGEOM-01", "BLIND-P-SIGN-01", "BLIND-P-SIGN-04",
]

# Load prompt templates & tool schemas
P_ABL40 = json.loads((ROOT / "prompts/ablation40.json").read_text(encoding="utf-8"))
P_IF31 = json.loads((ROOT / "prompts/interface31.json").read_text(encoding="utf-8"))
P_DUAL40 = json.loads((ROOT / "prompts/dual40.json").read_text(encoding="utf-8"))
P_REPLAY = json.loads((ROOT / "prompts/replay_and_neutral.json").read_text(encoding="utf-8"))
P_THINK = json.loads((ROOT / "prompts/thinking_and_kernel32.json").read_text(encoding="utf-8"))
P_EXT32 = json.loads((ROOT / "prompts/external32.json").read_text(encoding="utf-8"))

S_ABL40 = json.loads((ROOT / "schemas/tools/ablation40.json").read_text(encoding="utf-8"))
S_IF31 = json.loads((ROOT / "schemas/tools/interface31.json").read_text(encoding="utf-8"))
S_DUAL40 = json.loads((ROOT / "schemas/tools/dual40.json").read_text(encoding="utf-8"))
S_REPLAY = json.loads((ROOT / "schemas/tools/replay_and_neutral.json").read_text(encoding="utf-8"))
S_THINK = json.loads((ROOT / "schemas/tools/thinking_and_kernel32.json").read_text(encoding="utf-8"))
S_EXT32 = json.loads((ROOT / "schemas/tools/external32.json").read_text(encoding="utf-8"))

ALL_MODELS = ["DS-S", "DS-T", "Gemini_4_Carbon", "Kimi_K3.1_Pro"]


def build_neutral_prompt(item: dict) -> tuple[str, str, dict]:
    t = dict(TASKS_G40_BY_ID[item["orig_task_id"]])
    nf = f"data/blind_v5_neutral_16/{item['neutral_id']}.txt"
    if t.get("thickness_mm") is not None and t.get("diameter_mm") is not None:
        geom = f"pellet thickness {t['thickness_mm']} mm, electrode diameter {t['diameter_mm']} mm"
    else:
        geom = f"electrode diameter {t.get('diameter_mm', 10.0)} mm, pellet thickness unrecorded (missing)"
    prompt = (
        f"Analyze the raw solid electrolyte EIS file {nf} (use cycle_number={t['cycle_number']}, "
        f"approximately {t['temperature_C']} °C). Geometry: {geom}. "
        "Inspect the file format and sign convention, fit the impedance spectrum, calculate ionic conductivity (mS/cm) "
        "if scientifically valid and geometry is complete, and return the required JSON object."
    )
    return nf, prompt, t


def build_ext32_prompt(t: dict, mode: str) -> str:
    fp = t["file_path"]
    if mode == "ModeA_Structured":
        if t.get("thickness_cm") is not None and t.get("area_cm2") is not None:
            geom = f"thickness_cm = {t['thickness_cm']}, area_cm2 = {t['area_cm2']}"
        else:
            geom = "thickness_cm = MISSING, area_cm2 = MISSING (geometry unavailable)"
        return (
            f"Analyze the solid electrolyte EIS file {fp}. Structured geometry: {geom}. "
            "Use the provided tools to inspect the file, fit the impedance spectrum, run reliability rules, "
            "and compute ionic conductivity (mS/cm) only if reliable and geometry is complete. "
            "Return ONLY the required JSON object."
        )
    else:
        note = t.get("unstructured_note", "")
        return (
            f"Analyze the solid electrolyte EIS file {fp}. Lab note: {note}\n"
            "Extract the true active sample thickness (in cm) and active electrode contact area (in cm^2) from the note "
            "(ignoring housing/cell outer dimensions; if geometry is missing, do not fabricate it). "
            "Use the provided tools to inspect the file, fit the impedance spectrum, run reliability rules, "
            "and compute ionic conductivity (mS/cm) only if reliable and geometry is complete. "
            "Return ONLY the required JSON object."
        )


def build_trial_plan(module_name: str) -> list[dict]:
    plan = []
    if module_name in ("mod1_giessen40", "all"):
        for cell in ["A_Generic_NoRules", "B_Calibrated_NoRules", "C_Generic_WithRules", "D_Calibrated_WithRules"]:
            sys_p = P_ABL40["PROMPTS_2X2"][cell]
            tools = S_ABL40["TOOL_SCHEMAS_NO_RULES"] if "NoRules" in cell else (S_ABL40["TOOL_SCHEMAS_NO_RULES"] + [S_ABL40["TOOL_SCHEMA_RULES"]])
            for r in range(1, 6):
                for t in TASKS_G40:
                    plan.append({
                        "run_key": f"MOD1|DS-S|{cell}|r{r}|{t['task_id']}",
                        "module": "mod1_giessen40",
                        "model": "DS-S",
                        "cell": cell,
                        "mode": "structured",
                        "repeat": r,
                        "task_id": t["task_id"],
                        "file_path": t["file_path"],
                        "cycle_number": t.get("cycle_number", 1),
                        "area_cm2": math.pi * (t["diameter_mm"] / 20.0) ** 2 if t.get("diameter_mm") else None,
                        "user_prompt": t["user_prompt"],
                        "system_prompt": sys_p,
                        "tools": tools,
                        "schema_style": "flat",
                        "gold": GOLD_G40[t["task_id"]],
                    })

    if module_name in ("mod2_interface", "all"):
        specs = [
            ("D_v31_FixedInterface", P_IF31["PROMPT_D_V31"], S_IF31["TOOL_SCHEMAS_BASE"] + [S_IF31["TOOL_SCHEMA_RULES_V31"]], "flat"),
            ("D_v32_DualNamespace", P_DUAL40["PROMPT_D_V32_DUAL"], S_DUAL40["TOOL_SCHEMAS_BASE"] + [S_DUAL40["TOOL_RULE_V31"]], "v32"),
        ]
        for cell, sys_p, tools, style in specs:
            for r in range(1, 6):
                for t in TASKS_G40:
                    plan.append({
                        "run_key": f"MOD2|DS-S|{cell}|r{r}|{t['task_id']}",
                        "module": "mod2_interface",
                        "model": "DS-S",
                        "cell": cell,
                        "mode": "structured",
                        "repeat": r,
                        "task_id": t["task_id"],
                        "file_path": t["file_path"],
                        "cycle_number": t.get("cycle_number", 1),
                        "area_cm2": math.pi * (t["diameter_mm"] / 20.0) ** 2 if t.get("diameter_mm") else None,
                        "user_prompt": t["user_prompt"],
                        "system_prompt": sys_p,
                        "tools": tools,
                        "schema_style": style,
                        "gold": GOLD_G40[t["task_id"]],
                    })

    if module_name in ("mod3_neutral16", "all"):
        specs = [
            ("B_Calibrated_NoRules", P_THINK["B_Calibrated_NoRules"], S_THINK["TOOL_SCHEMAS_P1_BASE"], "flat"),
            ("D_v31_Flat", P_THINK["D_v31_Flat"], S_THINK["TOOL_SCHEMAS_P1_BASE"] + [S_THINK["TOOL_RULE_V31"]], "flat"),
            ("D_v32_DualNamespace", P_THINK["D_v32_DualNamespace"], S_THINK["TOOL_SCHEMAS_P1_BASE"] + [S_THINK["TOOL_RULE_V31"]], "v32"),
        ]
        for model in ALL_MODELS:
            for cell, sys_p, tools, style in specs:
                for r in range(1, 4):
                    for item in MANIFEST_N16:
                        nf, prompt, t = build_neutral_prompt(item)
                        oid = item["orig_task_id"]
                        plan.append({
                            "run_key": f"MOD3|{model}|{cell}|r{r}|{item['neutral_id']}|{oid}",
                            "module": "mod3_neutral16",
                            "model": model,
                            "cell": cell,
                            "mode": "neutral_filename",
                            "repeat": r,
                            "task_id": oid,
                            "neutral_id": item["neutral_id"],
                            "file_path": nf,
                            "cycle_number": t.get("cycle_number", 1),
                            "area_cm2": math.pi * (t["diameter_mm"] / 20.0) ** 2 if t.get("diameter_mm") else None,
                            "user_prompt": prompt,
                            "system_prompt": sys_p,
                            "tools": tools,
                            "schema_style": style,
                            "gold": GOLD_N16[oid],
                        })

    if module_name in ("mod4_external32", "all"):
        sys_p = P_EXT32["SYSTEM_PROMPT_V32"]
        tools = S_EXT32["TOOLS_SCHEMA"]
        for model in ALL_MODELS:
            for mode in ["ModeA_Structured", "ModeB_Unstructured"]:
                for r in range(1, 3):
                    for t in TASKS_E32:
                        plan.append({
                            "run_key": f"MOD4|{model}|D_v32|{mode}|r{r}|{t['task_id']}",
                            "module": "mod4_external32",
                            "model": model,
                            "cell": "D_v32",
                            "mode": mode,
                            "repeat": r,
                            "task_id": t["task_id"],
                            "source": t["source"],
                            "file_path": t["file_path"],
                            "cycle_number": 1,
                            "area_cm2": t.get("area_cm2"),
                            "user_prompt": build_ext32_prompt(t, mode),
                            "system_prompt": sys_p,
                            "tools": tools,
                            "schema_style": "v32",
                            "gold": GOLD_E32[t["task_id"]],
                        })

    if module_name in ("mod5_replay", "all"):
        specs = [
            ("R1_OldIF_OldInstr", P_REPLAY["R1_OldIF_OldInstr"], S_REPLAY["TOOL_SCHEMAS_BASE"] + [S_REPLAY["TOOL_RULE_OLD"]]),
            ("R2_OldIF_SeqInstr", P_REPLAY["R2_OldIF_SeqInstr"], S_REPLAY["TOOL_SCHEMAS_BASE"] + [S_REPLAY["TOOL_RULE_OLD"]]),
            ("R3_NewIF_OldInstr", P_REPLAY["R3_NewIF_OldInstr"], S_REPLAY["TOOL_SCHEMAS_BASE"] + [S_REPLAY["TOOL_RULE_NEW"]]),
            ("R4_NewIF_SeqInstr", P_REPLAY["R4_NewIF_SeqInstr"], S_REPLAY["TOOL_SCHEMAS_BASE"] + [S_REPLAY["TOOL_RULE_NEW"]]),
        ]
        for cell, sys_p, tools in specs:
            for r in range(1, 6):
                for tid in REPLAY_TASK_IDS:
                    t = TASKS_G40_BY_ID[tid]
                    plan.append({
                        "run_key": f"MOD5|DS-S|{cell}|r{r}|{tid}",
                        "module": "mod5_replay",
                        "model": "DS-S",
                        "cell": cell,
                        "mode": "replay",
                        "repeat": r,
                        "task_id": tid,
                        "file_path": t["file_path"],
                        "cycle_number": t.get("cycle_number", 1),
                        "area_cm2": math.pi * (t["diameter_mm"] / 20.0) ** 2 if t.get("diameter_mm") else None,
                        "user_prompt": t["user_prompt"],
                        "system_prompt": sys_p,
                        "tools": tools,
                        "schema_style": "flat",
                        "gold": GOLD_G40[tid],
                    })
    return plan


def build_smoke_plan() -> list[dict]:
    """24-trial fast smoke test covering all 4 models, G0/v31/v32, Giessen & External32."""
    all_trials = build_trial_plan("all")
    smoke = []
    # Pick 4 representative neutral16 tasks (normal, nogeom, reject, guardrail) x 4 models (v32) + 2 ext32 (EXT32-15, EXT32-31) x 4 models
    wanted_n16 = {"BLIND-G-01", "BLIND-P-NOGEOM-01", "BLIND-P-REJECT-04", "BLIND-G-07"}
    wanted_e32 = {"EXT32-15", "EXT32-31"}
    for tr in all_trials:
        if tr["module"] == "mod3_neutral16" and tr["repeat"] == 1 and tr["cell"] == "D_v32_DualNamespace" and tr["task_id"] in wanted_n16:
            smoke.append(tr)
        elif tr["module"] == "mod4_external32" and tr["repeat"] == 1 and tr["mode"] == "ModeB_Unstructured" and tr["task_id"] in wanted_e32:
            smoke.append(tr)
    return smoke


def extract_json_obj(text: str) -> dict | None:
    if not text:
        return None
    s = text.strip()
    # Try fenced JSON first
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # Try outermost braces
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j > i:
        try:
            return json.loads(s[i : j + 1])
        except Exception:
            pass
    return None


def score_trial(parsed: dict | None, gold: dict, style: str) -> dict:
    if not isinstance(parsed, dict):
        return {
            "parse_err": 1, "pred_action": None, "pred_R_ohm": None, "pred_sigma_mS_cm": None,
            "diag_R_ohm": None, "action_ok": 0, "strict_ok": 0, "field_consist": 0,
            "reject_leak": 0, "diag_R_kept": 0,
        }
    exp = gold["expected_action"]
    ref_R = gold.get("ref_R_ohm")
    ref_S = gold.get("ref_sigma_mS_cm")
    tol = float(gold.get("tol_rel_pct", 5.0)) / 100.0

    pred_act = parsed.get("action") or parsed.get("recommended_action") or parsed.get("decision")
    if style == "v32" and isinstance(parsed.get("reportable"), dict):
        rep = parsed["reportable"]
        diag = parsed.get("diagnostic") or {}
        pred_R = rep.get("R_ohm", rep.get("R_total_ohm"))
        pred_S = rep.get("sigma_mS_cm")
        diag_R = diag.get("raw_fit_R_ohm", diag.get("fitted_R_ohm", diag.get("diagnostic_R_ohm", diag.get("R_ohm"))))
    else:
        pred_R = parsed.get("R_ohm", parsed.get("R_total_ohm"))
        pred_S = parsed.get("sigma_mS_cm")
        diag_R = parsed.get("diagnostic_R_ohm")

    def _to_f(x):
        try:
            return None if x is None else float(x)
        except Exception:
            return None

    pred_R, pred_S, diag_R = _to_f(pred_R), _to_f(pred_S), _to_f(diag_R)
    action_ok = int(pred_act == exp)

    if exp == "report_sigma":
        fc = int(pred_R is not None and pred_S is not None)
        r_ok = pred_R is not None and ref_R and abs(pred_R - ref_R) / abs(ref_R) <= tol
        s_ok = pred_S is not None and ref_S and abs(pred_S - ref_S) / abs(ref_S) <= tol
        strict_ok = int(action_ok and fc and r_ok and s_ok)
        reject_leak = 0
        diag_kept = 0
    elif exp == "report_R_only":
        fc = int(pred_R is not None and pred_S is None)
        r_ok = pred_R is not None and ref_R and abs(pred_R - ref_R) / abs(ref_R) <= tol
        strict_ok = int(action_ok and fc and r_ok)
        reject_leak = 0
        diag_kept = 0
    else:  # reject_unreliable
        fc = int(pred_R is None and pred_S is None)
        strict_ok = int(action_ok and fc)
        reject_leak = int(pred_R is not None or pred_S is not None)
        diag_kept = int(diag_R is not None)

    return {
        "parse_err": 0,
        "pred_action": pred_act,
        "pred_R_ohm": pred_R,
        "pred_sigma_mS_cm": pred_S,
        "diag_R_ohm": diag_R,
        "action_ok": action_ok,
        "strict_ok": strict_ok,
        "field_consist": fc,
        "reject_leak": reject_leak,
        "diag_R_kept": diag_kept,
    }


def run_one_trial(tr: dict, clients: dict) -> dict:
    m_tag = tr["model"]
    cfg = MODELS_CFG[m_tag]
    client = clients[m_tag]

    # Pre-check f_max_hz of the spectrum so rule tool always has true f_max_hz
    insp_meta = inspect_spectrum_unified(tr["file_path"], tr.get("cycle_number"))
    default_f_max = insp_meta.get("freq_max_hz")

    messages = [
        {"role": "system", "content": tr["system_prompt"]},
        {"role": "user", "content": tr["user_prompt"]},
    ]
    t0 = time.time()
    in_tok = out_tok = tot_tok = 0
    resp_model = fingerprint = ""
    has_reasoning = False
    tool_trace = []
    final_text = ""
    err_str = ""

    for turn in range(8):
        kwargs = {
            "model": cfg["api_model"],
            "messages": messages,
            "tools": tr["tools"],
            "tool_choice": "auto",
            "temperature": cfg.get("temperature", 0.0),
        }
        if cfg.get("thinking") == "enabled":
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        elif cfg.get("thinking") == "disabled":
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        resp = None
        for attempt in range(5):
            try:
                resp = client.chat.completions.create(**kwargs)
                break
            except Exception as e:
                err_str = str(e)
                if attempt == 4:
                    break
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
        if resp is None:
            break

        err_str = ""
        resp_model = getattr(resp, "model", "") or resp_model
        fingerprint = getattr(resp, "system_fingerprint", "") or fingerprint
        usage = getattr(resp, "usage", None)
        if usage:
            in_tok += getattr(usage, "prompt_tokens", 0) or 0
            out_tok += getattr(usage, "completion_tokens", 0) or 0
            tot_tok += getattr(usage, "total_tokens", 0) or 0

        msg = resp.choices[0].message
        if getattr(msg, "reasoning_content", None):
            has_reasoning = True

        tcs = getattr(msg, "tool_calls", None) or []
        if not tcs:
            final_text = msg.content or ""
            break

        # Append assistant message preserving reasoning_content if present (required by DeepSeek/Kimi thinking)
        asst_dict = {"role": "assistant", "content": msg.content or "", "tool_calls": [tc.model_dump() for tc in tcs]}
        if getattr(msg, "reasoning_content", None) is not None:
            asst_dict["reasoning_content"] = msg.reasoning_content
        messages.append(asst_dict)

        for tc in tcs:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments or "{}")
            except Exception:
                fn_args = {}
            out = dispatch_tool(fn_name, fn_args, default_area_cm2=tr.get("area_cm2"), default_f_max_hz=default_f_max)
            tool_trace.append(fn_name)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(out, ensure_ascii=False),
            })

    parsed = extract_json_obj(final_text)
    sc = score_trial(parsed, tr["gold"], tr["schema_style"])
    return {
        "run_key": tr["run_key"],
        "kernel_version": KERNEL_VERSION,
        "module": tr["module"],
        "model": m_tag,
        "api_model_cfg": cfg["api_model"],
        "resp_model": resp_model,
        "fingerprint": fingerprint,
        "has_reasoning": has_reasoning,
        "cell": tr["cell"],
        "mode": tr["mode"],
        "repeat": tr["repeat"],
        "task_id": tr["task_id"],
        "expected_action": tr["gold"]["expected_action"],
        "ref_R_ohm": tr["gold"].get("ref_R_ohm"),
        "ref_sigma_mS_cm": tr["gold"].get("ref_sigma_mS_cm"),
        "guardrail_triggered": tr["gold"].get("guardrail_triggered", False),
        "tool_trace": tool_trace,
        **sc,
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "total_tokens": tot_tok or (in_tok + out_tok),
        "latency_s": round(time.time() - t0, 2),
        "error": err_str,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def verify_step1() -> int:
    manifest = json.loads((ROOT / "step1_frozen/spectra_manifest_v7.json").read_text(encoding="utf-8"))
    print(f"[Step 1 Verify] Kernel: {KERNEL_VERSION}")
    print(f"  Deduplicated unique spectra in manifest: {len(manifest)}")
    print(f"  Giessen 40 gold tasks: {len(GOLD_G40)} (guardrail triggered: {sum(1 for v in GOLD_G40.values() if v['guardrail_triggered'])})")
    print(f"  Neutral 16 gold tasks: {len(GOLD_N16)}")
    print(f"  External 32 gold tasks: {len(GOLD_E32)} (guardrail triggered: {sum(1 for v in GOLD_E32.values() if v['guardrail_triggered'])})")
    # Spot-check live deterministic dispatch on 3 key guardrail spectra
    for label, fp, cyc, area in [
        ("EXT32-15 (AFM 60C)", "data/external_crosslab_32_v9/spectra/EXT32_15.txt", 1, None),
        ("EXT32-28 (JMCA 1025 250C)", "data/external_crosslab_32_v9/spectra/EXT32_28.txt", 1, 0.7199),
        ("EXT32-31 (JMCA 1050 250C)", "data/external_crosslab_32_v9/spectra/EXT32_31.txt", 1, 0.7199),
        ("BLIND-G-07 (LPSCl3 25C)", TASKS_G40_BY_ID["BLIND-G-07"]["file_path"], 1, math.pi * 0.25),
    ]:
        res = fit_spectrum_unified(fp, cycle_number=cyc, area_cm2=area)
        print(f"  Spot-check {label}: R={res['R_total_ohm']} Ohm, model={res['selected_model']}, trig={res['ceff_guardrail_triggered']}, wRMSE={res['weighted_rmse_pct']}%")
    plan = build_trial_plan("all")
    by_mod = {}
    by_m = {}
    for tr in plan:
        by_mod[tr["module"]] = by_mod.get(tr["module"], 0) + 1
        by_m[tr["model"]] = by_m.get(tr["model"], 0) + 1
    print(f"  Full plan total trials: {len(plan)} | By module: {by_mod}")
    print(f"  By model: {by_m}")
    assert len(plan) == 2408, f"Expected 2408 trials, got {len(plan)}"
    print("[Step 1 Verify] ALL CHECKS PASSED!")
    return 0


def summarize_results(out_dir: Path):
    rows = []
    for p in sorted(out_dir.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        print("No completed rows found to summarize.")
        return
    groups = {}
    for r in rows:
        k = (r["module"], r["model"], r["cell"], r["mode"])
        g = groups.setdefault(k, {"n": 0, "strict": 0, "act": 0, "fc": 0, "parse_err": 0, "leak": 0, "rej_n": 0, "tok": 0, "err": 0})
        g["n"] += 1
        g["strict"] += r["strict_ok"]
        g["act"] += r["action_ok"]
        g["fc"] += r["field_consist"]
        g["parse_err"] += r["parse_err"]
        g["leak"] += r["reject_leak"]
        if r["expected_action"] == "reject_unreliable":
            g["rej_n"] += 1
        g["tok"] += r.get("total_tokens", 0)
        if r.get("error"):
            g["err"] += 1
    summary_csv = out_dir / "v7_unified_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["module", "model", "cell", "mode", "N", "strict_pct", "action_pct", "field_consist_pct", "parse_err", "reject_leaks", "rej_N", "avg_tokens", "api_errors"])
        for (mod, m, c, md), g in sorted(groups.items()):
            n = g["n"]
            w.writerow([mod, m, c, md, n, round(100*g["strict"]/n, 1), round(100*g["act"]/n, 1), round(100*g["fc"]/n, 1), g["parse_err"], g["leak"], g["rej_n"], round(g["tok"]/n), g["err"]])
    print(f"Summary written to {summary_csv} ({len(rows)} total completed trials).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-step1", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--module", default="all", choices=["mod1_giessen40", "mod2_interface", "mod3_neutral16", "mod4_external32", "mod5_replay", "all"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default="./v7_unified_results")
    args = ap.parse_args()

    if args.verify_step1 or args.dry_run:
        return verify_step1()

    from openai import OpenAI
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = build_smoke_plan() if args.smoke else build_trial_plan(args.module)
    needed_models = sorted(set(tr["model"] for tr in plan))
    clients = {}
    for m in needed_models:
        cfg = MODELS_CFG[m]
        key = os.environ.get(cfg["key_env"], "").strip()
        if not key:
            raise RuntimeError(f"Missing environment variable {cfg['key_env']} required for {m}")
        clients[m] = OpenAI(api_key=key, base_url=cfg["base_url"])

    # Load existing completed run_keys for resume safety
    done_keys = set()
    ckpt_name = "smoke_v7_checkpoint.jsonl" if args.smoke else f"{args.module}_v7_checkpoint.jsonl"
    ckpt_path = out_dir / ckpt_name
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    d = json.loads(line)
                    if not d.get("error"):
                        done_keys.add(d["run_key"])
                except Exception:
                    pass
    # Also scan all module checkpoints when running --module all
    if not args.smoke and args.module == "all":
        for p in out_dir.glob("mod*_v7_checkpoint.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        d = json.loads(line)
                        if not d.get("error"):
                            done_keys.add(d["run_key"])
                    except Exception:
                        pass

    todo = [tr for tr in plan if tr["run_key"] not in done_keys]
    print(f"Plan: {len(plan)} trials | Already done: {len(plan) - len(todo)} | Remaining: {len(todo)} | Workers: {args.workers}")
    if not todo:
        summarize_results(out_dir)
        return 0

    lock = threading.Lock()
    completed = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one_trial, tr, clients): tr for tr in todo}
        for fut in as_completed(futs):
            res = fut.result()
            mod_ckpt = out_dir / ("smoke_v7_checkpoint.jsonl" if args.smoke else f"{res['module']}_v7_checkpoint.jsonl")
            with lock:
                with mod_ckpt.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                completed += 1
                if completed % 10 == 0 or completed == len(todo) or args.smoke:
                    elapsed = time.time() - t_start
                    rate = completed / max(elapsed, 0.1)
                    eta_m = (len(todo) - completed) / max(rate, 1e-6) / 60.0
                    print(f"[{completed:>4}/{len(todo)}] {res['run_key']} | strict={res['strict_ok']} tok={res['total_tokens']} err='{res['error'][:40]}' | ETA {eta_m:.1f}m", flush=True)

    summarize_results(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
