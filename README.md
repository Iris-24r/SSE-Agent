# SSE-Agent

SSE-Agent evaluates two questions in automated electrochemical impedance spectroscopy (EIS) of solid-state electrolytes. When does a good circuit fit give an unreliable resistance? When a fit fails a reliability check, does the reporting workflow keep the diagnostic result out of the formal output?

This repository includes the physical fitting code, the task definitions, 2,408 structured trial records, and the data behind Figures 1–5 and Table 1.

[Experimental data and attribution](DATA_SOURCES.md) · [Model configurations](MODEL_PROVENANCE.md) · [Trial summaries](results_2408_clean/v7_cluster_summary_2408.csv) · [Figure data](figures/source_data/)

## Verify the results offline

Use Python 3.12 in a fresh virtual environment. From the repository root, install the packages listed in [requirements.txt](requirements.txt). The versions match the environment used to check this distribution.

```bash
python -m pip install -r requirements.txt
python run_v7_unified_benchmark.py --verify-step1
python verify_all_tables_and_stats.py
```

The two verification commands run offline after installation. They need no API credentials. Keep Python assertions enabled. On systems that use `python3` or `py`, substitute that command for `python`.

- **Step 1** loads the spectrum manifest and reference tasks, fits four representative spectra and checks the size of the 2,408-trial plan.
- **Full check** repeats Step 1, compares 30 summary rows across 13 numerical fields with the logs, recalculates the eight paired tests in Table S6, checks the Giessen and external validation results, and verifies the files listed in [SHA256SUMS.txt](SHA256SUMS.txt). The final message is `ALL 5 OFFLINE VERIFICATION STAGES PASSED!`
- **Optional physical audit** runs with `python ceff_guardrail_audit.py`. It refits the 51 Giessen cycles and 32 external tasks and writes the sensitivity analysis to `output/ceff_guardrail/`. The external task geometries in this audit can differ from the published experimental geometries used in [Figure 2](figures/source_data/F2_ext32_independent_ground_truth.csv).

The archived logs allow readers to recompute statistics without repeating the model calls. Running the benchmark driver without `--verify-step1` or `--dry-run` can send requests to external providers and incur charges. Live runs require the OpenAI Python client and the provider credentials named in [models_v7.json](config/models_v7.json). Keep credentials outside the repository.

## Benchmark design

| Module | Tasks | Trials | Records |
| --- | ---: | ---: | --- |
| Giessen ablation | 40 | 800 | [Module 1](results_2408_clean/mod1_giessen40_v7_checkpoint.jsonl) |
| Interface comparison | 40 | 400 | [Module 2](results_2408_clean/mod2_interface_v7_checkpoint.jsonl) |
| Neutral filenames | 16 | 576 | [Module 3](results_2408_clean/mod3_neutral16_v7_checkpoint.jsonl) |
| External validation | 32 | 512 | [Module 4](results_2408_clean/mod4_external32_v7_checkpoint.jsonl) |
| Concurrency replay | 6 | 120 | [Module 5](results_2408_clean/mod5_replay_v7_checkpoint.jsonl) |

The modules reuse tasks. The [spectrum manifest](step1_frozen/spectra_manifest_v7.json) identifies 109 entries using the source file digest and cycle number together. A single measurement file can contain several cycles. The records include 77 Giessen, 20 Jülich and 12 St Andrews entries.

## Figures and source tables

| Item | Plot | Data |
| --- | --- | --- |
| Figure 1 · Capacitance guardrail | [PDF](figures/Figure_1.pdf) · [PNG](figures/Figure_1.png) | [References](figures/source_data/F1_giessen51_author_refs.csv) · [Cycle audit](figures/source_data/F1_giessen51_unified_audit.csv) · [Thresholds](figures/source_data/F1_giessen51_threshold_sensitivity.csv) |
| Figure 2 · External references | [PDF](figures/Figure_2.pdf) · [PNG](figures/Figure_2.png) | [Experimental geometry and errors](figures/source_data/F2_ext32_independent_ground_truth.csv) |
| Figure 3 · Single- and two-arc fits | [PDF](figures/Figure_3.pdf) · [PNG](figures/Figure_3.png) | [Points](figures/source_data/F3_jmca_double_arc_points.csv) · [Parameters](figures/source_data/F3_jmca_double_arc_parameters.csv) · [References](figures/source_data/F3_jmca_double_arc_references.csv) |
| Figure 4 · Reporting contracts | [PDF](figures/Figure_4.pdf) · [PNG](figures/Figure_4.png) | [Modules 1–3](figures/source_data/F4_F5_unified_benchmark_2408_summary.csv) |
| Figure 5 · Structured and free-text inputs | [PDF](figures/Figure_5.pdf) · [PNG](figures/Figure_5.png) | [Module 4](figures/source_data/F4_F5_unified_benchmark_2408_summary.csv) |
| Table 1 · Preprocessing | | [Five tiers](figures/source_data/T1_impedance_py_5tiers.csv) |

**Reading Figure 5.** The 512 model trials combine 256 structured and 256 free-text trials. The deterministic script and regex comparisons have separate denominators. The 30-row CSV summarizes model trials only.

![Figure 3. Nyquist plots and frequency-dependent residuals for two garnet spectra](figures/Figure_3.png)

## Files and provenance

- [unified_kernel_v7.py](unified_kernel_v7.py) calls the fit routines in [ceff_guardrail_audit.py](ceff_guardrail_audit.py). The benchmark uses a fixed kernel across the five modules.
- [raw_data/](raw_data/) contains Giessen measurement files and RelaxIS reference fits. [data/](data/) contains benchmark inputs, including controlled perturbations, neutral filenames and the external task spectra.
- [step1_frozen/](step1_frozen/) contains the reference outputs, spectrum manifest and physical validation tables. Earlier version labels in filenames are retained for compatibility.
- [prompts/](prompts/), [schemas/](schemas/) and [config/](config/) describe the prompts, tool interfaces, output contracts and provider settings.
- [results_2408_clean/](results_2408_clean/) contains one JSON Lines file per module and aggregate tables. Each line records one trial. The logs omit full conversation histories.

Consult [DATA_SOURCES.md](DATA_SOURCES.md) for the original deposits, citations and reuse terms for each dataset.
