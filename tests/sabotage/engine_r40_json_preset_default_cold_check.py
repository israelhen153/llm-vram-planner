#!/usr/bin/env python3
"""A cold check of `3e71029` alone: a JSON config that names a preset and no precision plans
the card's default, as `--preset` with no `--prec` does (the owner's decision, 2026-12-25).

RESULTS at `3e71029` (36 judged on 2026-12-25): 24 caught, 12 survived, 0 only by a golden.
  F02, F03: the default lost on an unknown card, or with no card named.
  F05, F06, F07, F10, F11, F12: the default given up when the config also sets a model name,
      a size, an attention or prefix key, NVLink off, a longer context or a concurrency.
  F14, F19: a tab or newline not read as blank; "bpp": null read as no width.
  F30: FP8 asked of an AMD card the ROCm table does not know.
  F34: the script's entry point turning the --json default back into BF16.
Each now has a test: one sweeps every setting a config can carry, the other drives --json.
"""
import os, sys
sys.dont_write_bytecode = True   # see the note in harness.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import run_driver

PY, README = "generate_report.py", "README.md"

PY_TAKE_DEFAULT = '            cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(gpu)]\n'
PY_NO_PRECISION = '        if "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n'
PY_GIVEN = '        if "bpp" in raw:\n            cfg["bpp"] = raw["bpp"]\n'
PY_OVERLAY = '        cfg.update({k: v for k, v in raw.items() if k not in REQUEST_KEYS})\n'

S = {}
S["F01 py: asks the default card, not the plan's, for its default"] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(GPUS[DEFAULT_GPU_KEY])]\n', 1)]
S['F02 py: unknown gpu key falls back to a card but takes BF16'] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(gpu) if gpu_key in GPUS else "bf16"]\n', 1)]
S['F03 py: default off when the config names no gpu'] = [
    (PY, PY_NO_PRECISION,
     '        if "gpu" in raw and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S["F04 py: the user's own hf_model switches the default off"] = [
    (PY, PY_NO_PRECISION,
     '        if "hf_model" not in raw and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F05 py: model_name switches the default off'] = [
    (PY, PY_NO_PRECISION,
     '        if "model_name" not in raw and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F06 py: an overridden size (params/active/layers/kv_heads/h_dim) switches it off'] = [
    (PY, PY_NO_PRECISION,
     '        if not {"params", "active", "layers", "kv_heads", "h_dim"} & set(raw) and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F07 py: an overridden attn/max_ctx/prefix key switches it off'] = [
    (PY, PY_NO_PRECISION,
     '        if not {"attn", "swa_win", "swa_local", "mla_dim", "max_ctx", "shared_exp", "shared_prefix", "prefix_caching"} & set(raw) and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F08 py: n_gpu above 1 switches it off'] = [
    (PY, PY_NO_PRECISION,
     '        if raw.get("n_gpu", 1) == 1 and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F09 py: an FP8 KV cache switches it off'] = [
    (PY, PY_NO_PRECISION,
     '        if raw.get("kv_bpp", 2) == 2 and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F10 py: nvlink false switches it off'] = [
    (PY, PY_NO_PRECISION,
     '        if raw.get("nvlink", True) and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F11 py: a ctx above 8192 switches it off'] = [
    (PY, PY_NO_PRECISION,
     '        if raw.get("ctx", 8192) <= 8192 and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F12 py: conc above 1 switches it off'] = [
    (PY, PY_NO_PRECISION,
     '        if raw.get("conc", 1) == 1 and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F13 py: dense presets only: MoE stays BF16'] = [
    (PY, PY_NO_PRECISION,
     '        if not pd["moe"] and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F14 py: blank trims plain spaces only, so a tab or newline is no blank'] = [
    (PY, PY_NO_PRECISION,
     '        if "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip(" ")):\n', 1)]
S['F15 py: quant null no longer counts as absent'] = [
    (PY, PY_NO_PRECISION,
     '        if "bpp" not in raw and ("quant" not in raw or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F16 py: a blank quant no longer counts as absent'] = [
    (PY, PY_NO_PRECISION,
     '        if "bpp" not in raw and quant is None:\n', 1)]
S['F17 py: falsy wrong-typed quant (0, false, []) swallowed as absent'] = [
    (PY, PY_NO_PRECISION,
     '        if "bpp" not in raw and (not quant or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F18 py: truthy wrong-typed quant (1, ["fp8"]) swallowed as absent'] = [
    (PY, PY_NO_PRECISION,
     '        if "bpp" not in raw and (not isinstance(quant, str) or not quant.strip()):\n', 1)]
S['F19 py: bpp null accepted as absent, no TypeError'] = [
    (PY, PY_NO_PRECISION,
     '        if raw.get("bpp") is None and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1),
    (PY, PY_GIVEN,
     '        if raw.get("bpp") is not None:\n            cfg["bpp"] = raw["bpp"]\n', 1)]
S['F20 py: explicit "bpp": 2 overridden by the card\'s default'] = [
    (PY, PY_NO_PRECISION,
     '        if raw.get("bpp", 2) == 2 and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1),
    (PY, PY_GIVEN,
     '        if raw.get("bpp", 2) != 2:\n            cfg["bpp"] = raw["bpp"]\n', 1)]
S['F21 py: default applied before the overlay of raw keys'] = [
    (PY, PY_OVERLAY,
     '        cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(gpu)]\n        if "quant" in raw and str(raw["quant"] or "").strip():\n            del cfg["bpp"]\n        cfg.update({k: v for k, v in raw.items() if k not in REQUEST_KEYS})\n', 1),
    (PY, PY_NO_PRECISION + PY_TAKE_DEFAULT,
     '', 1)]
S["F22 py: own hf_model replaced by the preset's repo when the default fires"] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(gpu)]\n            raw = {k: v for k, v in raw.items() if k != "hf_model"}\n', 1)]
S['F23 py: an unknown preset name with its own architecture gets FP8'] = [
    (PY, '    cfg["gpu"] = gpu\n    # The card\'s own, over',
     '    cfg["gpu"] = gpu\n    if raw.get("preset") and "bpp" not in raw and not raw.get("quant"):\n        cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(gpu)]\n    # The card\'s own, over', 1)]
S["F24 py: a config with no preset gets the card's default too"] = [
    (PY, '    cfg["gpu"] = gpu\n    # The card\'s own, over',
     '    cfg["gpu"] = gpu\n    if "bpp" not in raw and not raw.get("quant"):\n        cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(gpu)]\n    # The card\'s own, over', 1)]
S["F25 py: first card's default remembered on default_precision and reused"] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS[from_json.__dict__.setdefault("prec", default_precision(gpu))]\n', 1)]
S['F26 py: default written into the shared PRESETS entry'] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = pd["bpp"], pd["quant"] = PRECISIONS[default_precision(gpu)]\n', 1)]
S['F27 py: reads caps.fp8 (silicon) instead of the FP8 weight kernel'] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS["fp8" if gpu["caps"]["fp8"] else "bf16"]\n', 1)]
S['F28 py: every AMD card gets BF16'] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS["bf16" if gpu["vendor"] == "amd" else "fp8"]\n', 1)]
S['F29 py: only CDNA2 gated; RX 7900 XTX asks FP8 and is refused'] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS["bf16" if gpu.get("gfx") == "gfx90a" else "fp8"]\n', 1)]
S["F30 py: an AMD target the ROCm table doesn't know gets FP8 (no catalogued card does this)"] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS["fp8" if ROCM["arch"].get(gpu.get("gfx"), {"fp8Weights": True})["fp8Weights"] else "bf16"]\n', 1)]
S['F31 py: explicit FP8 on a gated card downgraded to BF16 instead of refused'] = [
    (PY, PY_NO_PRECISION,
     '        if fp8_weights_blocked(gpu) and (quant == "fp8" or raw.get("bpp") == 1):\n            raw = {**raw, "bpp": 2, "quant": ""}\n            quant, cfg["quant"] = "", ""\n        if "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S["F32 py: a named method with no bpp takes the default's width"] = [
    (PY, PY_NO_PRECISION,
     '        if "bpp" not in raw:\n            cfg["bpp"] = PRECISIONS[default_precision(gpu)][0]\n        if "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F33 py: blank quant takes FP8 on every card, only absent asks the card'] = [
    (PY, PY_TAKE_DEFAULT,
     '            cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(gpu) if quant is None else "fp8"]\n', 1)]
S['F34 py: the script on --json turns the FP8 default back into BF16 unless --prec says fp8'] = [
    (PY, '            cfg = from_json(args.json)\n',
     '            cfg = from_json(args.json)\n            if args.prec is None and cfg["quant"] == "fp8":\n                cfg["bpp"], cfg["quant"] = PRECISIONS["bf16"]\n', 1)]
S['F35 py: non-standard attention (MLA, sliding window) presets stay BF16'] = [
    (PY, PY_NO_PRECISION,
     '        if pd["attn"] == "standard" and "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):\n', 1)]
S['F36 readme: README says a JSON preset with no precision gets BF16'] = [
    (README, 'A `--json` config that names a preset gets the same default when it gives neither `bpp` nor `quant`; `"bpp": 2` asks for BF16.',
     'A `--json` config that names a preset gets BF16 when it gives neither `bpp` nor `quant`; `"bpp": 1` asks for FP8.', 1)]

if __name__ == "__main__":
    run_driver(S)
