#!/usr/bin/env python3
"""The third cold check of `fix/fp8-default`, at `769119c`, against the requirement alone (the
default plan's command loads: FP8 by default where vLLM v0.30.0 loads it and BF16 on the three
cards it cannot, an explicit choice always winning; a stand-in path and its line for AWQ, GPTQ
and GGUF on a preset's own repo, a user's path never replaced; every PDF command pasting as
itself, a path with a control character or odd whitespace refused on every route).

RESULTS at `769119c` (the check stopped after two on 2026-10-04; all 44 judged on 2026-12-24):
42 caught, 2 survived, 0 only by a golden.
  A6: the default decided by a list of today's blocked LLVM targets. Its test now loads the
      page, and asks the CLI's default, on an AMD card the ROCm table does not know.
  E5: the page's character rule skipped for an absolute path. Its test now tries both shapes.
A probe beside it found what no sabotage here expresses: U+0080 to U+009F, but for U+0085, were
accepted in a path. Fixed since, so E1 and E2 quote the wider range; round 27's C5 holds it.
"""
import os, sys
sys.dont_write_bytecode = True   # see the note in harness.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import run_driver

JS, PY = "index.html", "generate_report.py"

# ---- the page: markup, control, link ------------------------------------------------------
JS_OPTS = ('        <option value="2" data-q="">BF16 / FP16 (2.0 B/param)</option>\n'
           '        <option value="1" selected data-q="fp8">FP8 (1.0 B/param)</option>\n'
           '        <option value="0.5" data-q="awq">AWQ 4-bit (0.50 B/param)</option>\n')
JS_DISABLE = "  fp8.disabled = blocked;\n"
JS_BLOCKED = "  const blocked = !!fp8WeightsBlocked(gpu);\n"
JS_FLAG_SET = "  if (blocked && fp8.selected) {\n    precisionForcedFromFp8 = true;\n    bf16.selected = true;\n"
JS_GIVE_BACK = "    if (bf16.selected) fp8.selected = true;\n"
JS_LINK_CARD = ("      const refused = match && match.dataset.q === 'fp8' && "
                "fp8WeightsBlocked(GPU_TABLE[document.getElementById('gpu-model').value]);\n")

# ---- the CLI and the menu -----------------------------------------------------------------
PY_DEFAULT = '    return "bf16" if fp8_weights_blocked(gpu) else "fp8"\n'
PY_RESOLVE = "    prec = default_precision(gpu) if args.prec is None else args.prec\n"
PY_MENU_LABEL = '    default_label = "BF16" if default_precision(gpu) == "bf16" else "FP8"\n'
PY_MENU_FILTER = '        prec_opts = [o for o in prec_opts if o[1] != "FP8"]\n'

# ---- the stand-in, both engines -------------------------------------------------------------
JS_FROM_PRESET = "  const standIn = fromPreset ? prequantizedStandIn(state.quantMethod, baseRepo) : null;\n"
PY_FROM_PRESET = '    stand_in = prequantized_stand_in(cfg.get("quant"), base_repo) if cfg.get("model_from_preset") else None\n'
JS_PATH = "  const path = quantMethod === 'gguf' ? `/opt/models/${name}.gguf` : `/opt/models/${name}-${method}`;\n"
PY_PATH = '    path = f"/opt/models/{name}.gguf" if quant == "gguf" else f"/opt/models/{name}-{method}"\n'
JS_TOKENIZER = "  if (standIn && state.quantMethod === 'gguf') cmd += `    --tokenizer ${baseRepo} \\\\\\n`;\n"
PY_TOKENIZER = ('    if stand_in and cfg.get("quant") == "gguf":\n'
                '        parts.append(f"    --tokenizer {shlex.quote(base_repo)} \\\\")\n')
JS_NOTE_FIRST = "  if (standIn) cmd = `${standIn.note}\\n` + cmd;\n"
PY_NOTE_FIRST = "    if stand_in:\n        parts.insert(0, stand_in[1])\n"
PY_LAST_LINE = "    parts.append(f\"    --max-model-len {min(comp['max_ctx_1'], cfg['ctx'])}\")\n"
JS_NOTE = "needs a pre-quantized checkpoint, which ${baseRepo} is not"
PY_NOTE = "needs a pre-quantized checkpoint, which {base_repo} is not"
PY_MOUNT = '        if str(model or "").startswith("/"):\n            parts.append(f"    -v {hf}:{hf} \\\\")\n'
PY_JSON_FLAG = '            "model_from_preset": "hf_model" not in raw,\n'
PY_RAW_FLAG = '    cfg["model_from_preset"] = False\n'
PY_MENU_FLAG = '        "model_from_preset": choice.lower() != "custom",\n'
JS_RENDER = "  const cmd = buildVllmCommand(state, computed, modelPath, !!preset);\n"

# ---- the refused characters, both engines ---------------------------------------------------
JS_CHARS = "const MODEL_PATH_REFUSED_CHARS = '\\\\u0000-\\\\u001f\\\\u007f-\\\\u009f\\\\u00a0\\\\u1680\\\\u2000-\\\\u200a\\\\u2028\\\\u2029\\\\u202f\\\\u205f\\\\u3000\\\\ufeff';\n"
PY_CHARS = 'MODEL_PATH_REFUSED_CHARS = "\\\\u0000-\\\\u001f\\\\u007f-\\\\u009f\\\\u00a0\\\\u1680\\\\u2000-\\\\u200a\\\\u2028\\\\u2029\\\\u202f\\\\u205f\\\\u3000\\\\ufeff"\n'
JS_CHAR_TEST = "  return new RegExp(`[${MODEL_PATH_REFUSED_CHARS}]`).test(path) ? MODEL_PATH_CHAR_REASON : '';\n"
PY_CHAR_TEST = '    if re.search(f"[{MODEL_PATH_REFUSED_CHARS}]", model):\n'
PY_MENU_PATH = '        refuse_model_path_the_server_cannot_resolve({"hf_model": hf_model})\n'

# ---- the PDF --------------------------------------------------------------------------------
PY_PARAS = "        return [Paragraph(escape(line), style) for line in pdf_command_lines(cmd, fits)]\n"
PY_KEEP = "        story.append(KeepTogether(self.command_paragraphs(cmd)))\n"
PY_FLOOR = "COMMAND_FONT_FLOOR = 6.5\n"
PY_SIZE = "            size = max(COMMAND_FONT_FLOOR, math.floor(width / need * 4) / 4)\n"
PY_FITS = '        fits = lambda text: stringWidth(" ".join(text.split()), style.fontName, size) <= width\n'
PY_WIDTH = "        return Frame(0, 0, A4[0] - 2 * self.margin, A4[1])._aW\n"
PY_COMMENT_LINES = ('        if line.lstrip().startswith("#"):\n'
                    "            out += [line] if fits(line) else _wrap_comment(line, fits)\n")
PY_IN_WORD = ('''            out.append(cur + "".join(t for t, _ in rest[:k + 1]) + ("'\\\\" if inside == "'" else "\\\\"))\n'''
              '''            cur, rest = ("'" if inside == "'" else ""), rest[k + 1:]\n''')
PY_BETWEEN = ('        if cur.strip() and fits(f"{word} \\\\"):\n'
              '            out.append(f"{cur} \\\\")\n'
              "            cur = word\n")
PY_TAIL = '    return out + [f"{cur} \\\\" if tail else cur]\n'
PY_COMMENT_TAIL = '        else:\n            out.append(cur)\n            cur = f"# {word}"\n'

S = {}
# ---- (1) the page ----
S["A1 page: the markup starts on AWQ"] = [
    (JS, JS_OPTS, JS_OPTS.replace(' selected data-q="fp8"', ' data-q="fp8"').replace('"0.5" data-q="awq"', '"0.5" selected data-q="awq"'), 1)]
S["A2 page: FP8 stays offered (enabled) on a blocked card, though a pick of it falls back"] = [
    (JS, JS_DISABLE, "  fp8.disabled = false;\n", 1)]
S["A3 page: the fallback never records itself, so FP8 is never given back"] = [
    (JS, JS_FLAG_SET, JS_FLAG_SET.replace("    precisionForcedFromFp8 = true;\n", ""), 1)]
S["A4 page: a card that runs FP8 turns whatever the reader picked after a fallback back into FP8"] = [
    (JS, JS_GIVE_BACK, "    fp8.selected = true;\n", 1)]
S["A5 page: a link's FP8 is judged against the default card, not the link's"] = [
    (JS, JS_LINK_CARD, JS_LINK_CARD.replace("GPU_TABLE[document.getElementById('gpu-model').value]",
                                            "GPU_TABLE[Object.keys(GPU_TABLE).find(k => GPU_TABLE[k].default)]"), 1)]
S["A6 both: the default decided by a list of LLVM targets, not the predicate (latent until the catalog grows)"] = [
    (JS, JS_BLOCKED, "  const blocked = gpu.vendor === 'amd' && ['gfx90a', 'gfx1100'].includes(gpu.gfx);\n", 1),
    (PY, PY_DEFAULT, '    return "bf16" if (gpu or {}).get("vendor") == "amd" and (gpu or {}).get("gfx") in ("gfx90a", "gfx1100") else "fp8"\n', 1)]
# ---- (1) the CLI ----
S["B1 cli: an explicit --prec bf16 is overridden by the card's default"] = [
    (PY, PY_RESOLVE, '    prec = default_precision(gpu) if args.prec in (None, "bf16") else args.prec\n', 1)]
S["B2 cli: the default is read off the catalog's default card, not --gpu"] = [
    (PY, PY_RESOLVE, "    prec = default_precision(GPUS[DEFAULT_GPU_KEY]) if args.prec is None else args.prec\n", 1)]
S["B3 cli: the default is FP8 on every card"] = [(PY, PY_DEFAULT, '    return "fp8"\n', 1)]
# ---- (1) the menu ----
S["C1 menu: the default label comes from the catalog's default card"] = [
    (PY, PY_MENU_LABEL, '    default_label = "BF16" if default_precision(GPUS[DEFAULT_GPU_KEY]) == "bf16" else "FP8"\n', 1)]
S["C2 menu: FP8 offered on a blocked card (the filter dropped, the default kept)"] = [(PY, PY_MENU_FILTER, "", 1)]
S["C3 menu: the default lands on INT4/AWQ where FP8 is not offered"] = [
    (PY, PY_MENU_LABEL, '    default_label = "INT4/AWQ" if default_precision(gpu) == "bf16" else "FP8"\n', 1)]
# ---- (2) the stand-in, in both engines at once so parity sees nothing ----
S["D1 both: a path the reader gave is replaced too"] = [
    (JS, JS_FROM_PRESET, "  const standIn = prequantizedStandIn(state.quantMethod, baseRepo);\n", 1),
    (PY, PY_FROM_PRESET, '    stand_in = prequantized_stand_in(cfg.get("quant"), base_repo)\n', 1)]
S["D2 both: the stand-in path is relative"] = [
    (JS, JS_PATH, JS_PATH.replace("/opt/models/", "models/"), 1),
    (PY, PY_PATH, PY_PATH.replace("/opt/models/", "models/"), 1)]
S["D3 both: --tokenizer on every stand-in, AWQ and GPTQ included"] = [
    (JS, JS_TOKENIZER, JS_TOKENIZER.replace("standIn && state.quantMethod === 'gguf'", "standIn"), 1),
    (PY, PY_TOKENIZER, PY_TOKENIZER.replace('stand_in and cfg.get("quant") == "gguf"', "stand_in"), 1)]
S["D4 both: --tokenizer names the stand-in, not the base repo"] = [
    (JS, JS_TOKENIZER, JS_TOKENIZER.replace("--tokenizer ${baseRepo}", "--tokenizer ${modelPath}"), 1),
    (PY, PY_TOKENIZER, PY_TOKENIZER.replace("{shlex.quote(base_repo)}", "{hf}"), 1)]
S["D5 both: the stand-in's line after the command, not before it"] = [
    (JS, JS_NOTE_FIRST, "", 1),
    (JS, "  cmd += `    --max-model-len ${Math.min(computed.maxContextSingleUser, state.contextLength)}`;\n",
     "  cmd += `    --max-model-len ${Math.min(computed.maxContextSingleUser, state.contextLength)}`;\n  if (standIn) cmd += `\\n${standIn.note}`;\n", 1),
    (PY, PY_NOTE_FIRST, "", 1),
    (PY, PY_LAST_LINE, PY_LAST_LINE + "    if stand_in:\n        parts.append(stand_in[1])\n", 1)]
S["D6 both: the line respelled the same way in both engines"] = [
    (JS, JS_NOTE, JS_NOTE.replace("needs", "requires"), 1),
    (PY, PY_NOTE, PY_NOTE.replace("needs", "requires"), 1)]
S["D7 both: the GGUF stand-in without its .gguf"] = [
    (JS, JS_PATH, JS_PATH.replace("${name}.gguf", "${name}-GGUF"), 1),
    (PY, PY_PATH, PY_PATH.replace("{name}.gguf", "{name}-GGUF"), 1)]
S["D8 py: the stand-in is not mounted into the ROCm container"] = [
    (PY, PY_MOUNT, PY_MOUNT.replace('if str(model or "").startswith("/"):', 'if str(model or "").startswith("/") and not stand_in:'), 1)]
S["D9 py: a JSON config naming the preset's own repo as hf_model counts as the preset's"] = [
    (PY, PY_JSON_FLAG, '            "model_from_preset": raw.get("hf_model", pd["hf"]) == pd["hf"],\n', 1)]
S["D10 py: a JSON config with no preset may claim model_from_preset"] = [
    (PY, PY_RAW_FLAG, '    cfg.setdefault("model_from_preset", False)\n', 1)]
S["D11 py: the menu's custom model id counts as a preset's repo"] = [
    (PY, PY_MENU_FLAG, '        "model_from_preset": True,\n', 1)]
S["D12 page: renderCommand() calls every model path a preset's"] = [
    (JS, JS_RENDER, "  const cmd = buildVllmCommand(state, computed, modelPath, true);\n", 1)]
# ---- (3) the refused characters ----
S["E1 both: the no-break space accepted again"] = [
    (JS, JS_CHARS, JS_CHARS.replace("\\\\u009f\\\\u00a0\\\\u1680", "\\\\u009f\\\\u1680"), 1),
    (PY, PY_CHARS, PY_CHARS.replace("\\\\u009f\\\\u00a0\\\\u1680", "\\\\u009f\\\\u1680"), 1)]
S["E2 both: the next-line character U+0085 accepted again"] = [
    (JS, JS_CHARS, JS_CHARS.replace("\\\\u007f-\\\\u009f\\\\u00a0", "\\\\u007f-\\\\u0084\\\\u0086-\\\\u009f\\\\u00a0"), 1),
    (PY, PY_CHARS, PY_CHARS.replace("\\\\u007f-\\\\u009f\\\\u00a0", "\\\\u007f-\\\\u0084\\\\u0086-\\\\u009f\\\\u00a0"), 1)]
S["E3 both: the line separator U+2028 accepted again"] = [
    (JS, JS_CHARS, JS_CHARS.replace("\\\\u2028\\\\u2029", "\\\\u2029"), 1),
    (PY, PY_CHARS, PY_CHARS.replace("\\\\u2028\\\\u2029", "\\\\u2029"), 1)]
S["E4 py: the character rule skipped for a hub id (absolute paths only)"] = [
    (PY, PY_CHAR_TEST, '    if model.startswith("/") and re.search(f"[{MODEL_PATH_REFUSED_CHARS}]", model):\n', 1)]
S["E5 page: the character rule skipped for an absolute path (hub ids only)"] = [
    (JS, JS_CHAR_TEST, "  return !path.startsWith('/') && new RegExp(`[${MODEL_PATH_REFUSED_CHARS}]`).test(path) ? MODEL_PATH_CHAR_REASON : '';\n", 1)]
S["E6 both: E4 and E5 together, each engine skipping the shape the other's test supplies"] = [
    (PY, PY_CHAR_TEST, '    if model.startswith("/") and re.search(f"[{MODEL_PATH_REFUSED_CHARS}]", model):\n', 1),
    (JS, JS_CHAR_TEST, "  return !path.startsWith('/') && new RegExp(`[${MODEL_PATH_REFUSED_CHARS}]`).test(path) ? MODEL_PATH_CHAR_REASON : '';\n", 1)]
S["E7 py: the menu's model id is not checked as it is typed"] = [(PY, PY_MENU_PATH, "", 1)]
# ---- (3) the PDF ----
S["F1 pdf: the escape dropped, so a Paragraph reads the command as markup"] = [
    (PY, PY_PARAS, PY_PARAS.replace("escape(line)", "line"), 1)]
S["F2 pdf: the block is not kept together across a page"] = [
    (PY, PY_KEEP, "        story.extend(self.command_paragraphs(cmd))\n", 1)]
S["F3 pdf: the font never shrinks (floor 8), so a long word is broken inside"] = [(PY, PY_FLOOR, "COMMAND_FONT_FLOOR = 8\n", 1)]
S["F4 pdf: the font shrinks without limit (floor 4)"] = [(PY, PY_FLOOR, "COMMAND_FONT_FLOOR = 4\n", 1)]
S["F5 pdf: the shrunk size rounded up, so the longest word no longer fits its line"] = [
    (PY, PY_SIZE, PY_SIZE.replace("math.floor(width / need * 4) / 4", "math.ceil(width / need * 4) / 4"), 1)]
S["F6 pdf: lines measured at a smaller size than they are printed"] = [
    (PY, PY_FITS, PY_FITS.replace("style.fontName, size)", "style.fontName, size * 0.92)"), 1)]
S["F7 pdf: the column measured without the frame's padding"] = [
    (PY, PY_WIDTH, "        return A4[0] - 2 * self.margin\n", 1)]
S["F8 pdf: a comment too wide is wrapped like a shell line, with a continuation"] = [
    (PY, PY_COMMENT_LINES, '        if False:\n            pass\n', 1)]
S["F9 pdf: an in-word break without its backslash"] = [
    (PY, PY_IN_WORD, PY_IN_WORD.replace('''("'\\\\" if inside == "'" else "\\\\")''', '''("'" if inside == "'" else "")'''), 1)]
S["F10 pdf: a single-quoted part is not reopened after the break"] = [
    (PY, PY_IN_WORD, PY_IN_WORD.replace('''cur, rest = ("'" if inside == "'" else ""), rest[k + 1:]''', "cur, rest = \"\", rest[k + 1:]"), 1)]
S["F11 pdf: a between-words break glued to the word before it"] = [
    (PY, PY_BETWEEN, PY_BETWEEN.replace('out.append(f"{cur} \\\\")', 'out.append(f"{cur}\\\\")'), 1)]
S["F12 pdf: a broken line loses the continuation to the next command line"] = [
    (PY, PY_TAIL, '    return out + [f"{cur} \\\\" if tail and not out else cur]\n', 1)]
S["F13 pdf: a wrapped comment's tail without its #"] = [
    (PY, PY_COMMENT_TAIL, '        else:\n            out.append(cur)\n            cur = word\n', 1)]

if __name__ == "__main__":
    run_driver(S)
