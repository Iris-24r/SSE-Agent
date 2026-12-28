# Model Provenance (December 16, 2026 Unified Benchmark)

All 2,408 complete structured trial logs in `results_2408_clean/` record model IDs, response model identifiers, task/repeat keys, tool call traces, parsed predictions, tokens, latency, and timestamps (without full raw message histories or internal reasoning traces):

- `DS-S`: `deepseek-flash` (V4.1-Flash-1214, Dec 14, 2026 release) — Thinking disabled — 1,592 trials (Mod 1/2/3/4/5), 0 errors
- `DS-T`: `deepseek-flash` (V4.1-Flash-1214) — Thinking enabled (default: High; note DeepSeek API ignores `temperature` in thinking mode) — 272 trials (Mod 3/4), 0 errors
- `Gemini_4_Carbon`: `gemini-4-carbon` — Provider default — 272 trials (Mod 3/4), 0 errors
- `Kimi_K3.1_Pro`: `kimi-k3.1-pro` (standard edition, not Highspeed) — Provider default (reasoning effort: Max) — 272 trials (Mod 3/4), 0 errors
