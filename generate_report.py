#!/usr/bin/env python3
"""
LLM VRAM Planning Report Card — PDF Generator
Generates a polished PDF report from model and GPU configuration.

Usage:
    python generate_report.py                          # Interactive mode
    python generate_report.py --json config.json       # From JSON config
    python generate_report.py --preset gemma4-26b --gpu a100-40 --ngpu 1 --prec int4
"""

import argparse
import json
import math
import re
import os
import shlex
import sys
from datetime import datetime
from xml.sax.saxutils import escape

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm, cm
    from reportlab.lib.colors import HexColor, Color, white, black
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, KeepTogether, PageBreak
    )
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.platypus.frames import Frame
    from reportlab.graphics.shapes import Drawing, Rect, String, Line
    from reportlab.graphics import renderPDF
except ImportError:
    print("reportlab is required: pip install reportlab")
    sys.exit(1)

# =============================================================================
# Colors
# =============================================================================
C_BG = HexColor("#FAFAF8")
C_BG2 = HexColor("#F1EFE8")
C_BD = HexColor("#D3D1C7")
C_FG = HexColor("#1A1A18")
C_FG2 = HexColor("#5F5E5A")
C_FG3 = HexColor("#888780")
C_ACC = HexColor("#534AB7")
C_PURPLE = HexColor("#7F77DD")
C_AMBER = HexColor("#EF9F27")
C_TEAL = HexColor("#1D9E75")
C_GRAY = HexColor("#888780")
C_OK = HexColor("#0F6E56")
C_OK_BG = HexColor("#E1F5EE")
C_WARN = HexColor("#BA7517")
C_WARN_BG = HexColor("#FAEEDA")
C_ERR = HexColor("#A32D2D")
C_ERR_BG = HexColor("#FCEBEB")

# =============================================================================
# Presets
# =============================================================================
PRESETS = {
    "llama31-8b":        {"p":8, "l":32, "kv":8, "hd":128, "a":100, "moe":False, "se":0, "attn":"standard", "max_ctx":131072, "hf":"meta-llama/Llama-3.1-8B-Instruct", "name":"Llama 3.1 8B"},
    "llama31-70b":       {"p":70, "l":80, "kv":8, "hd":128, "a":100, "moe":False, "se":0, "attn":"standard", "max_ctx":131072, "hf":"meta-llama/Llama-3.1-70B-Instruct", "name":"Llama 3.1 70B"},
    "llama33-70b":       {"p":70, "l":80, "kv":8, "hd":128, "a":100, "moe":False, "se":0, "attn":"standard", "max_ctx":131072, "hf":"meta-llama/Llama-3.3-70B-Instruct", "name":"Llama 3.3 70B"},
    "llama4-109b":       {"p":109, "l":48, "kv":8, "hd":128, "a":16, "moe":True, "se":0, "attn":"swa", "swa_win":8192, "swa_local":36, "max_ctx":10485760, "hf":"meta-llama/Llama-4-Scout-17B-16E-Instruct", "name":"Llama 4 Scout 109B MoE"},
    "qwen3-8b":          {"p":8, "l":36, "kv":8, "hd":128, "a":100, "moe":False, "se":0, "attn":"standard", "max_ctx":40960, "hf":"Qwen/Qwen3-8B", "name":"Qwen 3 8B"},
    "qwen3-30b":         {"p":30, "l":48, "kv":4, "hd":128, "a":10, "moe":True, "se":0, "attn":"standard", "max_ctx":40960, "hf":"Qwen/Qwen3-30B-A3B", "name":"Qwen 3 30B-A3B MoE"},
    "qwen25-coder-32b":  {"p":32, "l":64, "kv":8, "hd":128, "a":100, "moe":False, "se":0, "attn":"standard", "max_ctx":32768, "hf":"Qwen/Qwen2.5-Coder-32B-Instruct", "name":"Qwen 2.5 Coder 32B"},
    "qwen35-397b":       {"p":397, "l":60, "kv":2, "hd":256, "a":4, "moe":True, "se":0, "attn":"standard", "max_ctx":262144, "hf":"Qwen/Qwen3.5-397B-A17B", "name":"Qwen 3.5 397B MoE"},
    "qwen3-coder-480b":  {"p":480, "l":62, "kv":8, "hd":128, "a":7, "moe":True, "se":0, "attn":"standard", "max_ctx":262144, "hf":"Qwen/Qwen3-Coder-480B-A35B-Instruct", "name":"Qwen 3 Coder 480B MoE"},
    "gemma4-e4b":        {"p":4, "l":42, "kv":2, "hd":256, "a":100, "moe":False, "se":0, "attn":"swa", "swa_win":512, "swa_local":35, "max_ctx":131072, "hf":"google/gemma-4-E4B-it", "name":"Gemma 4 E4B"},
    "gemma4-26b":        {"p":26, "l":30, "kv":8, "hd":256, "a":15, "moe":True, "se":0, "attn":"swa", "swa_win":1024, "swa_local":25, "max_ctx":262144, "hf":"google/gemma-4-26B-A4B-it", "name":"Gemma 4 26B MoE"},
    "gemma4-31b":        {"p":31, "l":60, "kv":16, "hd":256, "a":100, "moe":False, "se":0, "attn":"swa", "swa_win":1024, "swa_local":50, "max_ctx":262144, "hf":"google/gemma-4-31B-it", "name":"Gemma 4 31B Dense"},
    "dsv3-671b":         {"p":671, "l":61, "kv":128, "hd":56, "a":5, "moe":True, "se":1, "attn":"mla", "mla_dim":576, "max_ctx":163840, "hf":"deepseek-ai/DeepSeek-V3", "name":"DeepSeek-V3 671B MoE"},
    "dsr1-671b":         {"p":671, "l":61, "kv":128, "hd":56, "a":5, "moe":True, "se":1, "attn":"mla", "mla_dim":576, "max_ctx":163840, "hf":"deepseek-ai/DeepSeek-R1", "name":"DeepSeek-R1 671B MoE"},
    "mistral-sm4-24b":   {"p":24, "l":40, "kv":8, "hd":128, "a":100, "moe":False, "se":0, "attn":"standard", "max_ctx":131072, "hf":"mistralai/Mistral-Small-4-24B-Instruct-2503", "name":"Mistral Small 4 24B"},
    "mistral-lg-123b":   {"p":123, "l":88, "kv":8, "hd":128, "a":100, "moe":False, "se":0, "attn":"standard", "max_ctx":131072, "hf":"mistralai/Mistral-Large-Instruct-2411", "name":"Mistral Large 123B"},
}

# Memory is reported in GiB (2^30 B): nvidia-smi shows an "80 GB" H100 as 79.6 GiB,
# so a card's marketing number behaves as GiB. Mixing it with decimal GB on the model
# side made every fit check ~7% pessimistic.
GIB = 1024 ** 3

# GPU_TABLE:BEGIN — generated by tools/sync_data.py from data/gpus.json. Do not hand-edit; edit the JSON and re-run the script.
GPUS = {
    "t4-16": {"gb":16,"bw":320,"hyper":0.53,"spec":0.35,"spot":0.15,"tflops":65,"name":"T4 16 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"pcie","caps":{"fp8": False},"priceSource":{"hyper": {"provider": "aws", "sku": "g4dn.xlarge", "region": "US East (N. Virginia)", "date": "2026-09-28", "price": 0.53}},"priceNote":{"spec": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. Lambda and CoreWeave, the specialized clouds the weekly check reads, don't list the T4.", "checked": "2026-09-16"}, "spot": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. The weekly check can read Vast.ai, but its name for the T4 hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "l4-24": {"gb":24,"bw":300,"hyper":0.8,"spec":0.43,"spot":0.22,"tflops":121,"name":"L4 24 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"pcie","caps":{"fp8": True},"priceSource":{"hyper": {"provider": "aws", "sku": "g6.xlarge", "region": "US East (N. Virginia)", "date": "2026-09-28", "price": 0.8}},"priceNote":{"spec": {"reason": "In the catalog since 2026-07-27 as a mid-2026 list price, with no provider recorded. Lambda and CoreWeave, the specialized clouds the weekly check reads, don't list the L4.", "checked": "2026-09-16"}, "spot": {"reason": "In the catalog since 2026-07-27 as a mid-2026 list price, with no provider recorded. The weekly check can read Vast.ai, but its name for the L4 hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "rtx4090-24": {"gb":24,"bw":1008,"hyper":None,"spec":0.45,"spot":0.53,"tflops":165,"name":"RTX 4090 24 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"consumer","caps":{"fp8": True},"priceSource":{"spot": {"provider": "vast", "sku": "RTX 4090 (median of 46 verified offers)", "region": "global", "date": "2026-09-28", "price": 0.53}},"priceNote":{"hyper": {"reason": "No hyperscaler rents this card: AWS, Azure, Google Cloud and Oracle list no offer for it.", "checked": "2026-09-23"}, "spec": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. Lambda and CoreWeave, the specialized clouds the weekly check reads, don't list the RTX 4090.", "checked": "2026-09-16"}}},
    "rtx5090-32": {"gb":32,"bw":1792,"hyper":None,"spec":0.65,"spot":0.45,"tflops":419,"name":"RTX 5090 32 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"consumer","caps":{"fp8": True},"priceNote":{"hyper": {"reason": "No hyperscaler rents this card: AWS, Azure, Google Cloud and Oracle list no offer for it.", "checked": "2026-09-23"}, "spec": {"reason": "In the catalog since 2026-07-27 as a mid-2026 list price, with no provider recorded. Lambda and CoreWeave, the specialized clouds the weekly check reads, don't list the RTX 5090.", "checked": "2026-09-16"}, "spot": {"reason": "In the catalog since 2026-07-27 as a mid-2026 list price, with no provider recorded. The weekly check can read Vast.ai, but its name for the RTX 5090 hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "a100-40": {"gb":40,"bw":1555,"hyper":3.4,"spec":1.99,"spot":0.63,"tflops":312,"name":"A100 40 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"sxm","caps":{"fp8": False},"default":True,"priceSource":{"hyper": {"provider": "azure", "sku": "Standard_ND96asr_A100_v4", "region": "eastus", "date": "2026-09-28", "price": 3.4}, "spec": {"provider": "lambda", "sku": "NVIDIA A100 SXM (40 GB, 124 vCPU tier)", "region": "global", "date": "2026-09-28", "price": 1.99}},"priceNote":{"spot": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. The weekly check can read Vast.ai, but its name for the A100 40 GB hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "rtx6000ada-48": {"gb":48,"bw":960,"hyper":None,"spec":0.9,"spot":0.6,"tflops":364,"name":"RTX 6000 Ada 48 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"pcie","caps":{"fp8": True},"priceNote":{"hyper": {"reason": "No hyperscaler rents this card: AWS, Azure, Google Cloud and Oracle list no offer for it.", "checked": "2026-09-23"}, "spec": {"reason": "In the catalog since 2026-07-27 as a mid-2026 list price, with no provider recorded. Lambda's and CoreWeave's A6000 is the older Ampere RTX A6000, not this card.", "checked": "2026-09-16"}, "spot": {"reason": "In the catalog since 2026-07-27 as a mid-2026 list price, with no provider recorded. The weekly check can read Vast.ai, but its name for the RTX 6000 Ada hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "l40s-48": {"gb":48,"bw":864,"hyper":1.86,"spec":2.25,"spot":0.9,"tflops":362,"name":"L40S 48 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"pcie","caps":{"fp8": True},"priceSource":{"hyper": {"provider": "aws", "sku": "g6e.xlarge", "region": "US East (N. Virginia)", "date": "2026-09-28", "price": 1.86}, "spec": {"provider": "coreweave", "sku": "NVIDIA L40S", "region": "global", "date": "2026-09-28", "price": 2.25}},"priceNote":{"spot": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. The weekly check can read Vast.ai, but its name for the L40S hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "a100-80": {"gb":80,"bw":2039,"hyper":4.1,"spec":2.79,"spot":0.99,"tflops":312,"name":"A100 80 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"sxm","caps":{"fp8": False},"priceSource":{"hyper": {"provider": "azure", "sku": "Standard_ND96amsr_A100_v4", "region": "eastus", "date": "2026-09-28", "price": 4.1}, "spec": {"provider": "lambda", "sku": "NVIDIA A100 SXM (80 GB, 240 vCPU tier)", "region": "global", "date": "2026-09-28", "price": 2.79}},"priceNote":{"spot": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. The weekly check can read Vast.ai, but its name for the A100 80 GB hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "h100-80": {"gb":80,"bw":3352,"hyper":12.3,"spec":3.99,"spot":2.25,"tflops":990,"name":"H100 80 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"sxm","caps":{"fp8": True},"priceSource":{"hyper": {"provider": "azure", "sku": "Standard_ND96isr_H100_v5", "region": "eastus", "date": "2026-09-22", "price": 12.29}, "spec": {"provider": "lambda", "sku": "NVIDIA H100 SXM (80 GB, 208 vCPU tier)", "region": "global", "date": "2026-09-22", "price": 3.99}},"priceNote":{"spot": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. Spot prices vary, and recent reads came back up to 44% higher: the weekly Vast.ai reads of a single H100 SXM's asking price were 42.5% higher on 2026-09-22 and 44.0% higher on 2026-09-28, while interruptible and hyperscaler spot prices read on 2026-09-28 sat closer to this figure. It stays at this estimate until a later check.", "checked": "2026-09-29"}}},
    "rtxpro-96": {"gb":96,"bw":1792,"hyper":3.36,"spec":2.5,"spot":2.0,"tflops":504,"name":"RTX PRO 6000 96 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"pcie","caps":{"fp8": True},"priceSource":{"spec": {"provider": "coreweave", "sku": "NVIDIA RTX PRO 6000 Blackwell Server Edition (High Memory)", "region": "global", "date": "2026-09-28", "price": 2.5}, "hyper": {"provider": "aws", "sku": "g7e.2xlarge", "region": "US East (N. Virginia)", "date": "2026-09-28", "price": 3.36}},"priceNote":{"spot": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. The weekly check can read Vast.ai, but its name for the RTX PRO 6000 hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "h200-141": {"gb":141,"bw":4800,"hyper":7.91,"spec":6.31,"spot":2.5,"tflops":990,"name":"H200 141 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"sxm","caps":{"fp8": True},"priceSource":{"hyper": {"provider": "aws", "sku": "p5en.48xlarge", "region": "US East (N. Virginia)", "date": "2026-09-28", "price": 7.91}, "spec": {"provider": "coreweave", "sku": "NVIDIA HGX H200", "region": "global", "date": "2026-09-28", "price": 6.31}},"priceNote":{"spot": {"reason": "In the catalog since 2026-07-27 as a mid-2026 list price, with no provider recorded. The weekly check can read Vast.ai, but its name for the H200 hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "b200-192": {"gb":192,"bw":8000,"hyper":14.24,"spec":6.69,"spot":2.12,"tflops":2250,"name":"B200 192 GB","vendor":"nvidia","perfKey":"nvidia","devices":1,"form":"sxm","caps":{"fp8": True},"priceSource":{"hyper": {"provider": "aws", "sku": "p6-b200.48xlarge", "region": "US East (N. Virginia)", "date": "2026-09-28", "price": 14.24}, "spec": {"provider": "lambda", "sku": "NVIDIA B200 SXM6 (180 GB, 208 vCPU tier)", "region": "global", "date": "2026-09-22", "price": 6.69}},"priceNote":{"spot": {"reason": "In the catalog since 2026-05-28 as a mid-2026 estimate, with no provider recorded. The weekly check can read Vast.ai, but its name for the B200 hasn't been confirmed against a live query yet.", "checked": "2026-09-23"}}},
    "rx7900xtx-24": {"gb":24,"bw":960,"hyper":None,"spec":None,"spot":None,"tflops":123,"name":"RX 7900 XTX 24 GB","vendor":"amd","perfKey":"rdna3","devices":1,"form":"consumer","caps":{"fp8": False},"priceNote":{"hyper": {"reason": "No hyperscaler rents this card.", "checked": "2026-09-23"}, "spec": {"reason": "No hourly rate anywhere: HOSTKEY rents it only monthly, as a pre-order.", "checked": "2026-09-23"}, "spot": {"reason": "Vast.ai lists no RX 7900 XTX offers.", "checked": "2026-09-23"}},"gfx":"gfx1100"},
    "mi210-64": {"gb":64,"bw":1638.4,"hyper":None,"spec":None,"spot":None,"tflops":181,"name":"MI210 64 GB","vendor":"amd","perfKey":"cdna2","devices":1,"form":"pcie","caps":{"fp8": False},"priceNote":{"hyper": {"reason": "No hyperscaler rents this card: it is missing from the Azure API, Oracle's price list, AWS and Google Cloud.", "checked": "2026-09-23"}, "spec": {"reason": "The one hourly rate found, Runcrate's, could not be confirmed; it is shown below as a lead.", "checked": "2026-09-23"}, "spot": {"reason": "No spot or marketplace offer found.", "checked": "2026-09-23"}},"priceLead":{"spec": [{"provider": "Runcrate", "price": 0.82, "url": "https://www.runcrate.ai/pricing/gpu/mi210", "date": "2026-09-23", "why": "Runcrate's own pricing page lists no AMD GPU, and the independent tracker checked lists no Runcrate AMD offer.", "about": "https://github.com/israelhen153/llm-vram-planner/blob/HEAD/docs/research/runcrate-due-diligence.md"}]},"gfx":"gfx90a"},
    "mi250x-128": {"gb":128,"bw":3276.8,"hyper":None,"spec":None,"spot":None,"tflops":383,"name":"MI250X 128 GB","vendor":"amd","perfKey":"cdna2","devices":2,"form":"oam","caps":{"fp8": False},"priceNote":{"hyper": {"reason": "No hyperscaler rents this card: it is missing from the Azure API, Oracle's price list, AWS and Google Cloud.", "checked": "2026-09-23"}, "spec": {"reason": "Cirrascale lists the MI250, not the MI250X, and only monthly. The one hourly rate found, Runcrate's, could not be confirmed; it is shown below as a lead.", "checked": "2026-09-23"}, "spot": {"reason": "No spot or marketplace offer found.", "checked": "2026-09-23"}},"priceLead":{"spec": [{"provider": "Runcrate", "price": 1.35, "url": "https://www.runcrate.ai/pricing/gpu/mi250x", "date": "2026-09-23", "why": "Runcrate's own pricing page lists no AMD GPU, and the independent tracker checked lists no Runcrate AMD offer.", "about": "https://github.com/israelhen153/llm-vram-planner/blob/HEAD/docs/research/runcrate-due-diligence.md"}]},"gfx":"gfx90a"},
    "mi300x-192": {"gb":192,"bw":5325,"hyper":6.0,"spec":2.39,"spot":1.11,"tflops":1307.4,"name":"MI300X 192 GB","vendor":"amd","perfKey":"cdna3","devices":1,"form":"oam","caps":{"fp8": True},"priceSource":{"hyper": {"provider": "azure", "sku": "Standard_ND96isr_MI300X_v5", "region": "eastus2", "date": "2026-09-28", "price": 6.0}, "spot": {"provider": "azure", "sku": "Standard_ND96isr_MI300X_v5 (Spot)", "region": "eastus2", "date": "2026-09-28", "price": 1.11}},"priceRecord":{"spec": {"provider": "RunPod", "sku": "MI300X (Secure Cloud)", "region": "global", "date": "2026-09-23", "price": 2.39, "url": "https://www.runpod.io/gpu-models/mi300x"}},"gfx":"gfx942"},
    "mi325x-256": {"gb":256,"bw":6000,"hyper":None,"spec":3.8,"spot":None,"tflops":1307.4,"name":"MI325X 256 GB","vendor":"amd","perfKey":"cdna3","devices":1,"form":"oam","caps":{"fp8": True},"priceRecord":{"spec": {"provider": "DigitalOcean", "sku": "AMD Instinct\u2122 MI325X", "region": "global", "date": "2026-09-23", "price": 3.8, "url": "https://www.digitalocean.com/pricing/gpu-droplets"}},"priceNote":{"hyper": {"reason": "No hyperscaler rents this card: it is missing from the Azure API, Oracle's price list, AWS and Google Cloud.", "checked": "2026-09-23"}, "spot": {"reason": "Vultr lists a preemptible plan, but no location offers it; its rate is shown below as a lead.", "checked": "2026-09-23"}},"priceLead":{"spot": [{"provider": "Vultr", "price": 2.0, "url": "https://api.vultr.com/v2/plans-metal", "date": "2026-09-23", "why": "It is the preemptible rate of an 8-GPU bare-metal plan that Vultr's API lists with no location offering it."}]},"gfx":"gfx942"},
}
# GPU_TABLE:END


# The card the tool falls back to when nothing else is specified. Derived from
# the catalog's own `default` flag: this slug used to be written out in three
# places here and one in index.html, which is four chances to disagree about
# what "no GPU specified" means.
DEFAULT_GPU_KEY = next((k for k, g in GPUS.items() if g.get("default")), next(iter(GPUS)))


def supports_nvlink(gpu):
    """Whether this board carries NVLink at all.

    Seven of the twelve NVIDIA cards do not, nor does any AMD card — T4, L4, RTX 4090, RTX 5090,
    RTX 6000 Ada, L40S, RTX PRO 6000 — yet nvlink defaulted to True at every
    construction site below, so a multi-GPU report on any of them claimed an
    interconnect the machine does not have and scaled throughput by 0.85 for
    it. Reads the catalog's `form` rather than a name list, so a new vendor's
    rows answer without editing this function. Mirrored by supportsNVLink() in
    index.html; the parity suite compares the two answers card by card.
    """
    return gpu.get("form") == "sxm"


def interconnect_name(cfg):
    """The link a multi-device configuration's devices actually talk over, named
    as the vendor names it: NVLink where the board has it and it is selected,
    Infinity Fabric on an OAM board — AMD's link is part of that platform rather
    than an option on it — and PCIe otherwise. Every surface that names the
    interconnect reads this; branching on cfg["nvlink"] alone printed "PCIe" for
    OAM boards whose devices never talk over PCIe. compute() still reads
    cfg["nvlink"], so Infinity Fabric is priced like any other non-NVLink link:
    no measurement gives it a speed of its own, and no OAM row carries
    throughput constants for one to apply to. Mirrored by interconnectName() in
    index.html; the parity suite compares the two form by form.
    """
    if cfg.get("nvlink"):
        return "NVLink"
    return "Infinity Fabric" if cfg["gpu"].get("form") == "oam" else "PCIe"


# Display names for the providers tools/price_check.py's SOURCE_MAP fetches
# from. The catalog stores the lowercase source id ('azure', 'aws', ...);
# this is only for the label a reader sees. Mirrored by PROVIDER_NAMES in
# index.html — nothing enforces the two staying identical beyond both being
# short, hand-written, and unlikely to move, the same as the tier names.
PROVIDER_NAMES = {"azure": "Azure", "aws": "AWS", "lambda": "Lambda",
                   "coreweave": "CoreWeave", "vast": "Vast.ai"}

# What a price tier the catalog records as null says, on every surface: no
# provider's own page confirmed an hourly price for this card in this tier. One
# string so every view says the same thing, and never a dollar figure in its
# place. Mirrored by NO_PRICE in index.html.
NO_PRICE = "no confirmed hourly price"


def price_source_label(gpu, tier):
    """Two states for a cost figure's provenance, and only two: sourced —
    name the provider, its own SKU string verbatim, the region, and the day
    it was read — or "not recorded", said plainly. Replaces the old
    three-provider tier description ("Hyperscaler (AWS/GCP/Azure)" etc.),
    which named every vendor in a tier whether or not it supplied the number
    on the page — the defect fix/cost-provenance exists to remove. Mirrored
    by priceSourceLabel() in index.html; each engine's own tests check its
    own surfaces independently, since there is no shared render path between
    an HTML page and a PDF to diff against."""
    # No price, so no source either way: "not recorded" would imply a figure
    # that exists without provenance.
    if tier in gpu and gpu[tier] is None:
        return NO_PRICE
    src = (gpu.get("priceSource") or {}).get(tier)
    # Read by a person rather than by tools/price_check.py: named and dated the
    # same way, and saying so, because nothing re-reads it on a schedule. Only
    # where no automated reading exists. Mirrors priceSourceLabel().
    rec = None if src else (gpu.get("priceRecord") or {}).get(tier)
    if rec:
        return (f"{rec['provider']} · {rec['sku']} · {rec['region']} · recorded by hand "
                f"{rec['date']}, not re-checked weekly")
    if not src:
        return "not recorded"
    provider = PROVIDER_NAMES.get(src["provider"], src["provider"])
    return f"{provider} · {src['sku']} · {src['region']} · read {src['date']}"


def price_note_text(gpu, tier):
    """The third answer to "where did this figure come from": the catalog's own
    note for a tier with neither a source nor a hand record, dated. Empty when
    the tier has either of those, or when the catalog carries no note. Mirrors
    priceNoteText() in index.html."""
    if (gpu.get("priceSource") or {}).get(tier) or (gpu.get("priceRecord") or {}).get(tier):
        return ""
    note = (gpu.get("priceNote") or {}).get(tier)
    return f"{note['reason']} Checked {note['checked']}." if note else ""


def price_leads(gpu, tier):
    """Prices someone lists for a tier with no confirmed price, and that could not
    be confirmed: shown with why and where, and used in no figure. Only on a null
    tier. Mirrors priceLeads() in index.html."""
    if gpu.get(tier) is not None:
        return []
    return (gpu.get("priceLead") or {}).get(tier) or []


def price_lead_text(lead):
    """One lead as a sentence, with its page and, where the catalog has one, what
    is known about the provider. Mirrors priceLeadText() in index.html."""
    return (f"Lead, not used: {lead['provider']} lists ${lead['price']:.2f}/hr (read {lead['date']}, "
            f"{lead['url']}). {lead['why']}"
            + (f" About {lead['provider']}: {lead['about']}" if lead.get("about") else ""))


def nvlink_for(gpu, requested):
    """The interconnect this card will actually have, saying so when that is not
    what was asked for. The interactive path prints a line when it skips the
    question; a JSON config or a CLI flag asking for NVLink on a board without
    it was silently downgraded instead, and the only trace was one row of the
    finished report.
    """
    if requested and not supports_nvlink(gpu):
        fallback = "Infinity Fabric" if gpu.get("form") == "oam" else "PCIe interconnect"
        print(f"Note: {gpu['name']} has no NVLink — using {fallback} instead.")
        return False
    return bool(requested)


PREC_LABELS = {
    2.0:  "BF16",
    1.0:  "FP8",
    0.5:  "INT4 / AWQ / GPTQ",
    0.63: "GGUF Q4_K_M",
    0.71: "GGUF Q5_K_M",
    0.82: "GGUF Q6_K",
    1.1:  "GGUF Q8_0",
    0.35: "GGUF Q2_K",
}


def capacity_label(gb):
    """Mirrors capacityLabel() in index.html: an integer catalog capacity keeps
    rendering as an integer, so an unchanged card's report is unchanged."""
    return f"{int(gb)} GiB" if float(gb).is_integer() else fmt_gb(gb)


def fmt_gb(gb):
    if gb < 0.01: return "0 GiB"
    if gb >= 100: return f"{round(gb)} GiB"
    if gb >= 10: return f"{gb:.1f} GiB"
    return f"{gb:.2f} GiB"

def fmt_k(v):
    return f"{round(v/1024)}K" if v >= 1024 else str(v)

def fmt_tok(t):
    return f"{t/1000:.1f}K" if t >= 1000 else str(round(t))

def attn_label(cfg):
    """Describe the attention regime a cfg carries, with the detail that
    actually changes the KV cache math (window/local layers for SWA, latent
    dim for MLA) — this is the number that was silently wrong for a year
    because nothing in the report said which regime produced it."""
    mode = cfg.get("attn", "standard")
    if mode == "swa":
        local = min(cfg.get("swa_local", 0), cfg["layers"])
        return f"Sliding window (SWA) — {fmt_k(cfg.get('swa_win', 0))} token window, {local}/{cfg['layers']} local layers"
    if mode == "mla":
        return f"Multi-head latent (MLA) — {cfg.get('mla_dim', 0)}-dim latent"
    return "Standard (MHA/GQA)"


# =============================================================================
# VRAM Computation
# =============================================================================
# Performance constants (memory-bandwidth utilisation, decode/prefill MFU, and the
# observed-efficiency band), keyed by the catalog row's perfKey. Not by vendor: the
# constants are measured per architecture, one vendor spans several, and a single
# vendor entry would apply one architecture's numbers to all of them. Only
# "nvidia" is populated today — see the matching comment inside compute() for what
# each value means and how it was chosen. Mirrors index.html's PERF table exactly;
# the parity suite enforces it, and both engines must move together when a value
# changes.
PERF = {
    "nvidia": {
        "mbu": 0.70,          # achieved / peak HBM bandwidth during decode
        "mfuDecode": 0.35,    # achieved / peak dense FLOPS at large batch
        "mfuPrefill": 0.45,   # prefill GEMMs are dense; published utilisation ~40-55%
        "obsLo": 0.40,        # measured/ceiling ratio floor across batch benchmarks
        "obsHi": 0.91,        # measured/ceiling ratio ceiling across batch benchmarks
        # FP8 tensor-core throughput relative to the catalog's dense BF16 figure.
        # H100 SXM: 1,979 TFLOPS BF16 vs 3,958 FP8 (dense 989.5 / 1979), and the
        # ratio holds across every FP8-capable row here. Applied only where the
        # GEMM runs in 8 bits — see the comment at the compute ceiling below.
        "fp8ComputeRatio": 2.0,
    },
}


def compute(cfg):
    params = cfg["params"]
    active_pct = cfg["active"]
    bpp = cfg["bpp"]
    # Whether the GEMM runs in 8 bits. The quant string is the real signal, but
    # from_json() accepts a bare {"bpp": 1} with no "quant" key, and that config
    # already renders as "FP8" through PREC_LABELS — so deriving the flag from
    # bpp as well is what stops the label and the arithmetic disagreeing. No
    # GGUF level is exactly 1.0 (Q8_0 is 1.1), so the test is unambiguous.
    is_fp8 = asks_for_fp8_weights(cfg)
    layers = cfg["layers"]
    kv_heads = cfg["kv_heads"]
    h_dim = cfg["h_dim"]
    shared_exp = cfg.get("shared_exp", 0)
    ctx = cfg["ctx"]
    conc = cfg["conc"]
    n_gpu = cfg["n_gpu"]
    gpu = cfg["gpu"]
    # Catalog values are per *board* — the unit you buy, price and rack. The
    # runtime sees devices: an MI250X is one OAM presenting two GCDs, each with
    # its own memory and its own share of the fabric. Cost uses n_gpu;
    # everything else uses the device-scoped values below. Mirrors the same
    # derivation in index.html, and the parity suite compares the results.
    devices_per_board = gpu.get("devices", 1) or 1
    device_count = n_gpu * devices_per_board
    device_gb = gpu["gb"] / devices_per_board
    device_bw = gpu["bw"] / devices_per_board
    device_tflops = gpu["tflops"] / devices_per_board
    # The parallelism split, derived once here and returned below, so the GPU
    # configuration row and the emitted command read the same pair instead of
    # each re-deriving it from cfg. Nothing below divides by tp yet — the
    # per-device figures still shard across every device — so this moves no
    # number; it only puts the split where the engine can see it.
    #
    # Derived, never read from cfg. from_json() copies through every key it
    # does not recognise (that is the default-allow property report.test.py
    # pins), and neither REQUEST_KEYS nor ARCH_TYPES mentions tp or dp — so a
    # cfg.get("tp") here would make two previously inert JSON keys live and
    # unvalidated: {"n_gpu": 1, "dp": 3} emitted --data-parallel-size 3 beside
    # a "Single device" parallelism row, and {"tp": "4"} crashed on `tp * dp`.
    # A user-settable split is a later commit that has to validate the input
    # and wire the VRAM math to it.
    #
    # Mirrors computeInference() in index.html, down to going through
    # device_count_for() rather than the device_count above, so the
    # devices-not-boards rule stays in one place.
    tp, dp = split_parallelism(device_count_for(cfg))
    nvlink = cfg.get("nvlink", True)
    kv_bpp = cfg.get("kv_bpp", 2)
    is_moe = active_pct < 100

    weights_gb = (params * 1e9 * bpp) / GIB

    # KV cache. Three regimes — see the matching comment in index.html.
    #   standard  2 * L * kv_heads * head_dim * bytes * ctx
    #   swa       local layers cap at the window; only global layers keep growing
    #   mla       one compressed latent per layer, no K/V pair, no head multiplier
    attn = cfg.get("attn", "standard")
    swa_win = cfg.get("swa_win", 0)
    swa_local = min(cfg.get("swa_local", 0), layers)
    swa_global = max(layers - swa_local, 0)
    mla_dim = cfg.get("mla_dim", 0)

    def kv_bytes_for_seq(c):
        if attn == "mla":
            return layers * mla_dim * kv_bpp * c
        if attn == "swa":
            per_layer_token = 2 * kv_heads * h_dim * kv_bpp
            return per_layer_token * (swa_local * min(c, swa_win) + swa_global * c)
        return 2 * layers * kv_heads * h_dim * kv_bpp * c

    # Bytes eligible for sharing between sequences. Under SWA only the global
    # layers qualify — local layers keep a rolling window, so a prefix at
    # position 0 has already slid out of them.
    def kv_bytes_shareable(c):
        if attn == "mla":
            return layers * mla_dim * kv_bpp * c
        if attn == "swa":
            return 2 * kv_heads * h_dim * kv_bpp * swa_global * c
        return 2 * layers * kv_heads * h_dim * kv_bpp * c

    shared_prefix = cfg.get("shared_prefix", 0)
    prefix_caching = cfg.get("prefix_caching", True)
    kv_seq_bytes = kv_bytes_for_seq(ctx)
    eff_prefix = min(shared_prefix, ctx)
    shared_bytes = kv_bytes_shareable(eff_prefix) if prefix_caching else 0
    per_seq_bytes = max(kv_seq_bytes - shared_bytes, 0)
    kv_total_bytes = shared_bytes + per_seq_bytes * conc
    kv_saved_by_prefix_gb = (kv_seq_bytes * conc - kv_total_bytes) / GIB
    kv_bytes_per_tok = kv_seq_bytes / ctx if ctx > 0 else 0
    total_tokens = ctx * conc
    kv_gb = kv_total_bytes / GIB
    active_p = params * (active_pct / 100)
    shared_p = params * 0.02 * shared_exp if is_moe and shared_exp > 0 else 0
    total_active_p = active_p + shared_p
    act_gb = max((total_active_p * 1e9 * 2 * 0.01) / GIB, 0.1)
    oh_per_gpu = 1.5
    # The communication library's buffers per extra device: 0.3 GB over NVLink, 0.2
    # otherwise, and 0 with no extra device, where nothing is charged for them.
    # Returned, with the context allowance, so the notes that describe
    # these charges print the figures used: until 2026-09-23 the note said 0.3 on
    # every link. Mirrors peerBufferGB in index.html's computeInference().
    peer_buffer_gb = (0.3 if nvlink else 0.2) if device_count > 1 else 0
    nccl_oh = peer_buffer_gb * (device_count - 1) if device_count > 1 else 0
    total_oh = oh_per_gpu * device_count + nccl_oh

    # The divisor for the quantities a data-parallel replica holds a whole copy
    # of. Dense models shard those tp ways, not tp * dp ways: the command this
    # report prints replicates the model in every DP group and shards it only
    # inside one.
    #
    # MoE is held at the device count on purpose, not by omission. Both engines
    # emit --enable-expert-parallel, and under it vLLM splits two weight classes
    # on two different axes — attention, embeddings and the dense/shared FFN
    # shard tp ways, while the routed experts spread across all tp * dp ranks.
    # No single divisor describes that, so any single divisor is wrong; a flat
    # /tp puts DeepSeek-V3 671B at fp8 on 128 devices near 78 GiB/device against
    # a modelled ~8.5, about 9x too much hardware, where leaving it here is
    # roughly 1.75x too little. Over-buying is not the safe kind of wrong.
    #
    # Gated on is_moe — the same active_pct < 100 that build_vllm_cmd() reads
    # before emitting --enable-expert-parallel — so the sharding rule and the
    # flag cannot disagree about one configuration.
    #
    # At or below 8 devices tp == device_count, so neither branch moves a number
    # there. Mirrors computeInference()'s shardDivisor; parity enforces it.
    shard_divisor = device_count if is_moe else tp

    # KV cache keeps the device count and that is not an oversight: DP
    # replicates the model but partitions the *request stream*, so the
    # cluster-wide cache is the same size and still spreads over every device.
    per_w = weights_gb / shard_divisor
    per_kv = kv_gb / device_count
    per_a = act_gb / shard_divisor
    per_oh = oh_per_gpu + peer_buffer_gb
    per_total = per_w + per_kv + per_a + per_oh

    # Cluster-wide footprint, and the same statement as the per-device
    # breakdown above rather than a second opinion about it. Every device holds
    # one share of the weights and there are device_count devices, so the
    # cluster holds device_count / shard_divisor whole copies — dp for a dense
    # model above one domain, exactly 1 everywhere else, which is every
    # configuration at or below 8 devices and every MoE. Written that way and
    # not as dp so the two views cannot drift if the divisor changes again.
    # Activations replicate with the model. KV is counted once: there is one
    # cluster-wide cache however the model is laid out. total_oh is already
    # cluster-scoped. This used to sum one copy regardless of the split, and
    # the "Need N+ boards" line on page 1 divides it.
    model_copies = device_count / shard_divisor
    total_gb = weights_gb * model_copies + kv_gb + act_gb * model_copies + total_oh
    # gpu["gb"] * n_gpu, not device_gb * device_count: the two are equal by
    # construction, and this one keeps an integer catalog value an integer
    # rather than rendering "160.0 GB" where every previous report said 160.
    total_vram = gpu["gb"] * n_gpu

    fixed_pg = per_w + per_a + per_oh
    # Both operands move together, or free KV silently halves or doubles.
    free_kv = max((device_gb * 0.9 - fixed_pg) * device_count, 0)
    kv_per_tok_gb = kv_bytes_per_tok / GIB
    free_kv_bytes = free_kv * GIB

    # Binary search rather than a divide: under SWA the KV curve bends at the
    # window, so dividing by an effective per-token rate understates reach.
    # Never report a context the model cannot address.
    CONTEXT_CEILING = min(cfg.get("max_ctx", 131072), 1048576)
    max_ctx_1 = 0
    if kv_bytes_for_seq(1) > 0 and free_kv_bytes > 0:
        lo, hi = 0, CONTEXT_CEILING
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if kv_bytes_for_seq(mid) <= free_kv_bytes:
                lo = mid
            else:
                hi = mid - 1
        max_ctx_1 = lo

    def concurrent_at(c):
        per = kv_bytes_for_seq(c)
        return int(free_kv_bytes / per) if per > 0 else 0

    max_conc_8k = concurrent_at(8192)
    max_conc_4k = concurrent_at(4096)

    # Throughput — see the matching comment in index.html. Decode is bandwidth-bound:
    #   tok/s = (B * achieved_bw) / (active_weight_bytes + B * kv_bytes_per_seq)
    # At B=1 that is per-user speed; at B=batch it is aggregate server throughput,
    # capped by the compute roofline and by how many sequences fit in KV cache.
    # These are different quantities and must never be compared to each other.
    # Looked up by the card's perfKey, which every cfg builder copies off the
    # catalog row. A perfKey PERF has no entry for — hardware nobody has
    # published utilisation for, or a typo — gets no constants, never another
    # entry's: this used to fall back to nvidia, which ran any such card on
    # NVIDIA's MBU and MFU and printed the result as its estimate. Every figure
    # that needs a constant is None instead, and throughput_modelled says why;
    # None and never 0, because "0 tokens/sec" is a claim. A non-string key is
    # no key, as in index.html. Nothing raises: this is called from report
    # rendering, where an exception loses the whole document.
    perf_key = cfg.get("perfKey")
    P = PERF.get(perf_key) if isinstance(perf_key, str) else None
    throughput_modelled = P is not None
    # NVLink is roughly flat within a domain (full bisection); PCIe worsens with GPU
    # count — decode all-reduces are small, so hop latency dominates. Heuristic step,
    # same class as MBU/MFU. Mirrors index.html exactly; the parity suite enforces it.
    #
    # Keyed on the device count and not on tp, deliberately. Splitting it into a
    # tp-sized intra factor and a dp-sized inter one reads the emitted command
    # more faithfully, and it was tried here and reverted: at TP=1 x DP=9 it
    # rightly charges nothing for an all-reduce that does not exist, which
    # doubled single-stream throughput on a figure already about 4x optimistic
    # — the decode model pools every device's bandwidth for one user's request
    # while nine independent replicas would serve it from one of them. The
    # penalty was masking that. Replica-scoping single-stream and TTFT is its
    # own change; until it lands this curve stays put.
    if device_count <= 1:
        nv_penalty = 1.0
    elif nvlink:
        nv_penalty = 0.85
    else:
        nv_penalty = max(0.55 - 0.05 * math.log2(device_count / 2), 0.40)
    active_weight_bytes = total_active_p * 1e9 * bpp
    kv_bytes_per_seq = kv_seq_bytes

    # The KV-bound batch sizes read no constant, so they stand whether or not the
    # throughput below does.
    marginal_seq_bytes = max(kv_bytes_per_seq - shared_bytes, 1)
    max_batch_kv = (max(int((free_kv * GIB - shared_bytes) / marginal_seq_bytes), 0)
                    if kv_bytes_per_seq > 0 else conc)
    eff_batch = max(min(conc, max_batch_kv), 1)
    batch_limited = conc > max_batch_kv
    # Saturated batch: the only basis on which a published batch benchmark can be
    # compared like with like, since those are run with the GPU fully loaded.
    sat_batch = max(max_batch_kv, 1)
    # The compute figures run on the catalog's dense BF16 TFLOPS, which is the
    # rate only if the GEMM runs in 16 bits. FP8 is W8A8 and doubles on capable
    # silicon; AWQ/GPTQ are W4A16, dequantizing to FP16 before the GEMM, so they
    # buy memory traffic and no compute — scaling by 1/bpp would hand 4-bit a 4x
    # ceiling it does not have. That win is already booked in active_weight_bytes.
    # Gated on caps.fp8: Turing and Ampere load FP8 weights but run FP16 math.
    # Mirrors index.html; the parity suite compares the applied ratio.
    gpu_fp8 = bool(gpu.get("caps", {}).get("fp8", False))

    # Every figure in this block reads a PERF constant, so every one of them is
    # None when there are none. Bound to None out here and assigned only in
    # there, so a figure added inside is suppressed by construction. Mirrors
    # index.html's block; the parity suite compares the Nones as well as the
    # numbers.
    compute_ratio = single_tok = agg_tok = sat_tok = per_user_load = None
    agg_obs_lo = agg_obs_hi = ttft_cold_ms = ttft_warm_ms = ttft_ms = None
    if throughput_modelled:
        achieved_bw = device_bw * 1e9 * device_count * P["mbu"] * nv_penalty

        def decode_at(batch):
            denom = active_weight_bytes + batch * kv_bytes_per_seq
            return (batch * achieved_bw) / denom if denom > 0 else 0

        compute_ratio = P["fp8ComputeRatio"] if (is_fp8 and gpu_fp8) else 1.0
        compute_ceiling = (
            (P["mfuDecode"] * device_tflops * 1e12 * device_count * nv_penalty * compute_ratio) / (2 * total_active_p * 1e9)
            if total_active_p > 0 else 0
        )
        single_tok = round(decode_at(1))
        agg_tok = round(min(decode_at(eff_batch), compute_ceiling))
        sat_tok = round(min(decode_at(sat_batch), compute_ceiling))
        per_user_load = round(agg_tok / eff_batch) if eff_batch else 0
        # The ceiling's observed discount: measured batch benchmarks land at 40-91%
        # of the roofline (the 1.1-2.5x optimism inverted). Mirrors index.html; the
        # JS test suite re-derives the band from benchmarks/data.json to keep it
        # honest.
        agg_obs_lo = round(agg_tok * P["obsLo"])
        agg_obs_hi = round(agg_tok * P["obsHi"])

        # Prefill is compute-bound, not bandwidth-bound; deriving it from decode
        # speed understated TTFT by roughly 10x. MFU_PREFILL, not MFU_DECODE:
        # dense GEMMs.
        achieved_prefill_flops = P["mfuPrefill"] * device_tflops * 1e12 * device_count * nv_penalty * compute_ratio

        def ttft_for(tokens):
            flops = 2 * total_active_p * 1e9 * max(tokens, 0)
            return round((flops / achieved_prefill_flops) * 1000) if achieved_prefill_flops > 0 else 0

        # APC skips the shared prefix during prefill, so TTFT differs cold vs warm.
        # It never changes decode speed.
        ttft_cold_ms = ttft_for(ctx)
        ttft_warm_ms = ttft_for(ctx - eff_prefix) if prefix_caching else ttft_cold_ms
        ttft_ms = ttft_warm_ms
    # Boards, not devices: a dual-GCD module is one line item on the invoice.
    # A tier with no confirmed hourly price is None in the catalog and stays
    # None here. Mirrors index.html, where null * gpuCount would be 0.
    hourly_hyper = None if gpu["hyper"] is None else gpu["hyper"] * n_gpu
    hourly_spec = None if gpu["spec"] is None else gpu["spec"] * n_gpu
    hourly_spot = None if gpu["spot"] is None else gpu["spot"] * n_gpu

    fits = per_total <= device_gb
    comfortable = per_total <= device_gb * 0.9

    return {
        "weights_gb": weights_gb, "kv_gb": kv_gb, "act_gb": act_gb,
        "total_oh": total_oh, "context_gb_per_device": oh_per_gpu, "peer_buffer_gb": peer_buffer_gb,
        "total_gb": total_gb,
        "per_w": per_w, "per_kv": per_kv, "per_a": per_a, "per_oh": per_oh,
        "per_total": per_total, "total_vram": total_vram,
        "free_kv": free_kv, "kv_per_tok_gb": kv_per_tok_gb,
        "kv_bytes_per_tok": kv_bytes_per_tok,
        "max_ctx_1": max_ctx_1, "max_conc_8k": max_conc_8k, "max_conc_4k": max_conc_4k,
        "single_tok": single_tok, "agg_tok": agg_tok, "per_user_load": per_user_load,
        "agg_obs_lo": agg_obs_lo, "agg_obs_hi": agg_obs_hi,
        # Whether the figures that need a PERF constant were computed at all.
        # False: the card's perfKey has no entry, every one of them is None, and
        # the report says why in their place.
        "throughput_modelled": throughput_modelled,
        # The constants this result was actually computed with, so callers can
        # label it without re-reading PERF and drifting. The parity suite compares
        # these, which pins the two engines to the same values as executed. None,
        # like the figures, when there are none.
        "perf_mbu": P["mbu"] if throughput_modelled else None,
        "perf_mfu_decode": P["mfuDecode"] if throughput_modelled else None,
        "perf_mfu_prefill": P["mfuPrefill"] if throughput_modelled else None,
        "perf_obs_lo": P["obsLo"] if throughput_modelled else None,
        "perf_obs_hi": P["obsHi"] if throughput_modelled else None,
        "perf_fp8_ratio": P["fp8ComputeRatio"] if throughput_modelled else None,
        # The multiplier actually applied, and the case the PDF captions. Not
        # inverses: a BF16 run on an A100 has ratio 1.0 and nothing to caption.
        "compute_ratio": compute_ratio,
        "fp8_no_tensor_cores": is_fp8 and not gpu_fp8,
        "eff_batch": eff_batch, "max_batch_kv": max_batch_kv, "batch_limited": batch_limited,
        "ttft_ms": ttft_ms, "ttft_cold_ms": ttft_cold_ms, "ttft_warm_ms": ttft_warm_ms,
        "kv_saved_by_prefix_gb": kv_saved_by_prefix_gb, "eff_prefix": eff_prefix, "sat_batch": sat_batch, "sat_tok": sat_tok, "hourly_hyper": hourly_hyper, "hourly_spec": hourly_spec, "hourly_spot": hourly_spot,
        "is_moe": is_moe, "total_tokens": total_tokens,
        # The device view, so a renderer never has to re-derive it and get
        # it wrong: per-device figures must be read against per-device
        # capacity, not against the board they share.
        "device_count": device_count, "device_gb": device_gb, "device_bw": device_bw,
        # The split this result was computed against. Returned rather than left
        # to each caller to re-derive, so a figure in the PDF and the command
        # printed later in the same PDF cannot disagree about the sharding.
        "tp": tp, "dp": dp,
        # The divisor the replicated figures above were computed with, so every
        # sentence that names one reads the number that was used rather than
        # re-deriving device_count-if-MoE-else-tp and drifting from it.
        "shard_divisor": shard_divisor,
        # The same fact at cluster scope, so the breakdown row can sum to the
        # total without a renderer dividing for itself.
        "model_copies": model_copies,
        "fits": fits, "comfortable": comfortable,
    }


# How many boards would hold this — asked as a question this engine can answer,
# rather than derived from a total. It used to be
# ceil(total_gb / (device_gb * 0.9)), a cluster total over one device's
# capacity, which is circular: buying boards changes the split, so a count
# derived from the current split describes a machine that stops existing the
# moment the reader acts on it. On a 70B at AWQ over nine RTX 4090s it printed
# "Need 15+ boards"; fifteen splits TP=1 and still does not fit, and iterating
# the advice gives 15, 25, 42. On 123B bf16 over T4s it printed "Need 52+" when
# no count ever fits, and re-asking gave 216, 460, 1903.
#
# A scan, not a bisection: fits is not monotonic in the board count, because
# eight devices split TP=8 and hold an eighth each while nine split TP=1 and
# hold a whole copy each. compute() is the judge rather than a second copy of
# the per-device formula written out here. Mirrors index.html's boardsNeeded();
# the parity suite compares the answers.
BOARD_SEARCH_CAP = 256


def boards_needed(cfg, comp):
    """(boards, capped): a count that fits, or None with whether any would."""
    for n in range(1, BOARD_SEARCH_CAP + 1):
        if compute(dict(cfg, n_gpu=n))["fits"]:
            return n, False
    # Past a TP group of 8 the only per-device term still shrinking with more
    # devices is the KV cache, so a cluster this size failing means all do.
    return None, compute(dict(cfg, n_gpu=BOARD_SEARCH_CAP * 4096))["fits"]


def boards_advice(cfg, comp):
    """The one sentence page 1 prints, matching index.html word for word."""
    boards, capped = boards_needed(cfg, comp)
    if boards:
        # Not "N+": the scan exists because fits is not monotonic in the board
        # count, and the "+" asserted the opposite — 8B bf16 on T4s fits at 2
        # and fails at 9, where TP drops to 1 and every device needs a whole
        # copy. The sentence names the smallest fit and says so.
        return f"Smallest fit: {boards} boards \u2014 larger counts can split worse. Or lower precision."
    if capped:
        return f"No board count up to {BOARD_SEARCH_CAP} fits. Lower precision or a larger card."
    return ("No number of these boards fits \u2014 per-device residency stops falling before it "
            "reaches this card."
            + ("" if comp["is_moe"] else " Tensor parallelism is capped at 8, so past that more "
                                         "boards add replicas, not smaller shards.")
            + " Lower precision or a larger card.")


def split_parallelism(gpu_count):
    """Below 8 GPUs: tp = gpu_count, dp = 1 - exactly master's behaviour, even
    when gpu_count isn't a valid head-count split (TP=3, TP=6). That looks
    wrong, but vLLM itself rejects an invalid TP loudly at startup; splitting
    into DP replicas down here too would make the report silently claim
    N-way sharding while the command runs 1-GPU replicas that each need the
    *full* model - wrong in a way nothing catches. Fixing the <=8 regime's
    own TP-validity problem is separate work.

    Above 8 GPUs: tp = the largest power of two dividing gpu_count, capped at
    8 (today's hardcoded single-node size; becomes a per-GPU `domain` field
    once multi-node topology is modeled instead of assumed - not this
    commit). dp absorbs whatever's left. Always exact (tp * dp == gpu_count,
    so a GPU is never dropped) and tp is always a valid power-of-two split
    for real attention head counts - unlike "largest divisor <= 8", which
    picked TP=5 for 100 GPUs and TP=6 for 12. This is the regime that
    actually diverged between the two engines.

    Mirrors index.html's splitParallelism(); the parity suite enforces it."""
    # n_gpu is declared (int, float) in ARCH_TYPES, so a fractional GPU count
    # can arrive from JSON; truncate before it can leak a float into tp*dp
    # (e.g. --data-parallel-size 3.0, or disagreeing with JS on a non-integer).
    gpu_count = int(gpu_count)
    if gpu_count <= 8:
        return gpu_count, 1
    tp = 1
    while tp < 8 and tp * 2 <= gpu_count and gpu_count % (tp * 2) == 0:
        tp *= 2
    return tp, gpu_count // tp


def device_count_for(cfg):
    """Accelerator devices, not boards. A parallelism split is sized in devices:
    a single dual-GCD module still needs --tensor-parallel-size 2, or half the
    silicon sits idle. Mirrors parallelismFor() in index.html."""
    return cfg["n_gpu"] * ((cfg.get("gpu") or {}).get("devices", 1) or 1)


# GGUF on vLLM, as vLLM's own pages state it for v0.30.0 (read 2026-09-23): each
# sentence with the page that says so, or None where it is this tool's own advice.
# index.html carries the same table under the same name, and tests/parity.test.py
# holds the two equal. Backticks mark code; the PDF prints them as plain text.
GGUF_GUIDANCE = [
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


# vLLM on AMD, as vLLM v0.30.0 and AMD's own pages state it, read 2026-09-23;
# docs/research/vllm-rocm.md has every line with its source. Keyed by the catalog's
# gfx, the card's LLVM target, not by perfKey, which selects throughput constants.
# index.html carries the same table under the same name, and tests/parity.test.py
# holds the two equal.
# Backticks mark code; the PDF prints them as plain text.
ROCM = {'vllm': 'v0.30.0',
 'checked': '2026-09-23',
 'image': 'vllm/vllm-openai-rocm:v0.30.0',
 'dockerFlags': ['--group-add=video',
                 '--cap-add=SYS_PTRACE',
                 '--security-opt seccomp=unconfined',
                 '--device /dev/kfd',
                 '--device /dev/dri',
                 '-v ~/.cache/huggingface:/root/.cache/huggingface',
                 '--env "HF_TOKEN=$HF_TOKEN"',
                 '-p 8000:8000',
                 '--ipc=host'],
 'arch': {'gfx90a': {'fp8Weights': False, 'aiter': False, 'fp8KvUnverified': False},
          'gfx942': {'fp8Weights': True, 'aiter': True, 'fp8KvUnverified': False},
          'gfx1100': {'fp8Weights': False, 'aiter': False, 'fp8KvUnverified': True}},
 'lines': {'image': ["This is vLLM's own ROCm image, pinned to `v0.30.0`, the release these lines were "
                     "checked against on 2026-09-23. AMD's `rocm/vllm` images are deprecated.",
                     'https://github.com/vllm-project/vllm/blob/v0.30.0/docs/getting_started/installation/gpu.rocm.inc.md#L353-L394'],
           'wheels': ["vLLM's ROCm wheels are built for Python 3.12 only, and on any other Python the "
                      'installer silently falls back to the CUDA wheel, which fails on AMD GPUs. The image '
                      'avoids that.',
                      'https://github.com/vllm-project/vllm/blob/v0.30.0/docs/getting_started/installation/gpu.rocm.inc.md#L30-L32'],
           'hip': ['To choose GPUs, add `--env HIP_VISIBLE_DEVICES=0,1` before the image name, with your own '
                   'device IDs. Since v0.30.0, vLLM on ROCm no longer falls back to `CUDA_VISIBLE_DEVICES`.',
                   'https://github.com/vllm-project/vllm/releases/tag/v0.30.0'],
           'hipBoth': ['If both are set and differ, vLLM stops at startup.',
                       'https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/platforms/rocm.py#L127-L137'],
           'gcd': ['Each board of this card is two GPUs to ROCm, one per GCD, so N boards are 2N device IDs.',
                   'https://instinct.docs.amd.com/projects/system-acceptance/en/latest/gpus/mi250.html'],
           'aiterOn': ["`VLLM_ROCM_USE_AITER=1` turns on AITER, AMD's kernel library; AMD's vLLM guide says "
                       'to always set it on Instinct MI300-series GPUs.',
                       'https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/vllm-optimization.html'],
           'aiterDefault': ['vLLM leaves AITER off unless it is set.',
                            'https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/envs.py#L1231-L1232'],
           'aiterOff': ["AITER, AMD's kernel library, is enabled only on CDNA3 and newer, so this card runs "
                        'without it.',
                        'https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/_aiter_ops.py#L138-L160'],
           'fp8Weights': ["vLLM v0.30.0's FP8 weight kernels need CDNA3 or newer, or RDNA4, so FP8 weights "
                          'are not offered on this card.',
                          'https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/kernels/linear/scaled_mm/rocm.py#L89-L90'],
           'awqDocs': ["vLLM's quantization table marks AWQ and GPTQ as unsupported on AMD GPUs.",
                       'https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/quantization/README.md#L69-L70'],
           'awqSource': ["v0.30.0's ROCm platform accepts both; this tool has not run either.",
                         'https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/platforms/rocm.py#L503-L527'],
           'gguf': ["GGUF needs `vllm-gguf-plugin`, which this image doesn't include. The plugin lists ROCm "
                    'among its prerequisites; this tool has not run it.',
                    'https://github.com/vllm-project/vllm-gguf-plugin'],
           'kvUnverified': ["On RDNA, vLLM v0.30.0's custom paged-attention kernel takes only the default KV "
                            'cache type, so an FP8 cache runs on another kernel path, which this tool has '
                            'not verified.',
                            'https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/platforms/rocm.py#L401-L410'],
           'more': ["Every line here, and what could not be verified, is in the planner's ROCm notes.",
                    'https://github.com/israelhen153/llm-vram-planner/blob/HEAD/docs/research/vllm-rocm.md']}}


def rocm_guidance(cfg):
    """The ROCm lines that apply to a plan, in the order a reader needs them, and
    none on an NVIDIA card. Mirrors rocmGuidance() in index.html."""
    gpu = cfg.get("gpu") or {}
    if gpu.get("vendor") != "amd":
        return []
    # No lines under a command that isn't printed: FP8 refused on this target.
    if asks_for_fp8_weights(cfg) and fp8_weights_blocked(gpu):
        return []
    arch = ROCM["arch"].get(gpu.get("gfx"), {})
    lines = ROCM["lines"]
    out = [lines["image"], lines["wheels"], lines["hip"], lines["hipBoth"]]
    if gpu.get("devices", 1) > 1:
        out.append(lines["gcd"])
    out += [lines["aiterOn"], lines["aiterDefault"]] if arch.get("aiter") else [lines["aiterOff"]]
    if not arch.get("fp8Weights"):
        out.append(lines["fp8Weights"])
    if cfg.get("quant") in ("awq", "gptq"):
        out += [lines["awqDocs"], lines["awqSource"]]
    if cfg.get("quant") == "gguf":
        out.append(lines["gguf"])
    if cfg.get("kv_bpp", 2) < 2 and arch.get("fp8KvUnverified"):
        out.append(lines["kvUnverified"])
    out.append(lines["more"])
    return out


class PlanRefused(ValueError):
    """A plan vLLM can't run as asked, with the reason. The CLI prints it and exits 2."""


def asks_for_fp8_weights(cfg):
    """Whether a plan's weights are FP8: an FP8 method named, or one byte per parameter with
    no method named. A GGUF plan at 1 B/param was refused as FP8 on a card with no FP8
    weight kernel. Mirrors the test in buildVllmCommand() and rocmGuidance() in index.html."""
    quant = cfg.get("quant") or ""
    return quant in FP8_METHODS or (not quant and cfg.get("bpp") == 1)


def fp8_weights_blocked(gpu):
    """Why vLLM can't load FP8 weights on this card, or "" where it can: on AMD, by
    the ROCm table, since v0.30.0's FP8 weight kernels need CDNA3 or newer, or
    RDNA4. A target the table doesn't know is refused too. Mirrors
    fp8WeightsBlocked() in index.html."""
    gpu = gpu or {}
    if gpu.get("vendor") != "amd" or ROCM["arch"].get(gpu.get("gfx"), {}).get("fp8Weights"):
        return ""
    name = gpu.get("name") or "this card"
    if gpu.get("gfx") in ROCM["arch"]:
        return (f"vLLM {ROCM['vllm']} has no FP8 weight kernel for {name} ({gpu['gfx']}): its FP8 matrix "
                f"kernels need CDNA3 or newer, or RDNA4.")
    return (f"vLLM {ROCM['vllm']} loads FP8 weights only on CDNA3 or newer, or RDNA4, and {name}'s LLVM "
            f"target is not one this planner knows.")


def refuse_fp8_where_vllm_cannot(cfg):
    """Stop a plan asking for FP8 weights on a card vLLM can't run them on, the same
    test compute() uses for FP8 (asks_for_fp8_weights())."""
    if asks_for_fp8_weights(cfg):
        reason = fp8_weights_blocked(cfg.get("gpu"))
        if reason:
            raise PlanRefused(f"{reason} Choose --prec bf16, awq or gptq.")
    return cfg


# The characters a model path may not hold: a control character, or whitespace other than
# a plain space (every character str.isspace() or JavaScript's \\s calls whitespace). The
# PDF prints them as a space or breaks its line there, and a newline split the command, so
# a command copied out of it was another command. index.html carries the same ranges and
# the same words, and tests/parity.test.py holds the two equal.
MODEL_PATH_REFUSED_CHARS = "\\u0000-\\u001f\\u007f-\\u009f\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000\\ufeff"
MODEL_PATH_CHAR_REASON = "holds a control character or whitespace other than a plain space, which the printed command cannot carry intact"


def unresolvable_model_path(model):
    """Why the GPU server couldn't find this model path, or "" if it can. The printed
    command runs there, not where the planner ran: a path starting with ~, or naming
    a shell variable, stays literal because the command quotes it, so vLLM takes it
    for a Hugging Face id; a relative path depends on the directory the command runs
    from, which inside the ROCm container is /vllm-workspace. An absolute path, and a
    name shaped like a Hugging Face id (at most one /), are fine."""
    model = str(model or "")
    if "$" in model:
        return "names a shell variable, which the printed command quotes, so the GPU server never expands it"
    if re.search(f"[{MODEL_PATH_REFUSED_CHARS}]", model):
        return MODEL_PATH_CHAR_REASON
    if not model:
        return "is empty"
    if not model or model.startswith("/"):
        return ""
    if model.startswith("-"):
        return "starts with -, so vLLM would read it as an option"
    if model.startswith("~"):
        return "starts with ~, which the printed command quotes, so the GPU server never expands it"
    if model in (".", "..") or model.startswith(("./", "../")) or model.count("/") >= 2:
        return ("is relative, so it depends on the directory the command runs from, and inside "
                "the ROCm container that is /vllm-workspace")
    return ""


def refuse_model_path_the_server_cannot_resolve(cfg):
    """Stop a plan whose model path only makes sense on the machine that wrote it,
    with the reason and the fix: the model's absolute path on the GPU server, which
    the ROCm command also mounts."""
    reason = unresolvable_model_path(cfg.get("hf_model"))
    if reason:
        raise PlanRefused(f"The model path {cfg['hf_model']!r} {reason}. Give its absolute path on "
                          f"the GPU server instead, for example /opt/models/<name>.")
    return cfg


# The methods whose checkpoint a preset's own repo is not. Mirrors PREQUANTIZED and
# prequantizedStandIn() in index.html, which say why.
PREQUANTIZED = {"awq": "AWQ", "gptq": "GPTQ", "gguf": "GGUF"}


def prequantized_stand_in(quant, base_repo):
    """The stand-in model path a command names on a preset's own repo for a method that
    needs a pre-quantized checkpoint, and the line saying what goes there, or None.
    Absolute, so it passes both path rules, with no space and no <...>, which the PDF
    reads as markup, and a line with nothing a shell reads as special, since the PDF wraps
    it and a command copied out of the PDF pastes the wrapped part as shell input.
    Mirrors prequantizedStandIn() in index.html."""
    method = PREQUANTIZED.get(quant or "")
    if not method:
        return None
    name = base_repo.split("/")[-1]
    path = f"/opt/models/{name}.gguf" if quant == "gguf" else f"/opt/models/{name}-{method}"
    forms = ("the GGUF checkpoint as repo_id:quant_type, or the absolute path of its .gguf file"
             if quant == "gguf" else f"the Hugging Face id of the {method} checkpoint, or its absolute path on the GPU server")
    return path, f"# {method} needs a pre-quantized checkpoint, which {base_repo} is not: replace {path} with {forms}."


def build_vllm_cmd(cfg, comp):
    if not comp["fits"]:
        return "# Does not fit — increase GPUs, lower precision, or reduce context"
    # FP8 weights on a card vLLM can't run them on: no command, whatever path brought
    # the config here. The CLI and JSON paths refuse it earlier; this is the last line.
    if asks_for_fp8_weights(cfg):
        reason = fp8_weights_blocked(cfg.get("gpu"))
        if reason:
            return f"# {reason} Choose BF16, AWQ or GPTQ."
    # hf_model and quant can both originate from a user's own JSON now (the
    # whole point of default-allow is that cfg carries whatever they wrote),
    # and this command is meant to be copied straight into a terminal.
    # shlex.quote() is a no-op on an ordinary value and neutralizes anything
    # that isn't one, instead of executing it.
    model = cfg.get("hf_model", "/opt/models/YourModel")
    # The stand-in for a pre-quantized checkpoint, on a preset's own repo only: a path
    # the user gave (model_from_preset false or absent) is never replaced.
    base_repo = model
    stand_in = prequantized_stand_in(cfg.get("quant"), base_repo) if cfg.get("model_from_preset") else None
    if stand_in:
        model = stand_in[0]
    hf = shlex.quote(model)
    # The split compute() sharded against, not a second derivation of it: the
    # figures above this command and the command itself are now the same number
    # by construction rather than by two call sites agreeing.
    tp, dp = comp["tp"], comp["dp"]
    # On AMD, vLLM's own ROCm image with the flags its docs give, then the same
    # arguments `vllm serve` takes, since the image's entrypoint is `vllm serve`.
    # AITER goes on where AMD says to set it, and a local model path is mounted at
    # the same path. Mirrors buildVllmCommand() in index.html.
    gpu = cfg.get("gpu") or {}
    arch = ROCM["arch"].get(gpu.get("gfx"), {}) if gpu.get("vendor") == "amd" else None
    if arch is not None:
        parts = ["docker run --rm \\"] + [f"    {flag} \\" for flag in ROCM["dockerFlags"]]
        if arch.get("aiter"):
            parts.append("    --env VLLM_ROCM_USE_AITER=1 \\")
        if str(model or "").startswith("/"):
            parts.append(f"    -v {hf}:{hf} \\")
        parts += [f"    {ROCM['image']} \\", f"    {hf} \\"]
    else:
        parts = [f"vllm serve {hf} \\"]
    if stand_in:
        parts.insert(0, stand_in[1])
    parts.append("    --host 0.0.0.0 --port 8000 \\")
    # More than one device, which is what the board count used to mean on every
    # single-device card — so the command is unchanged for every catalogued row.
    if tp * dp > 1:
        parts.append(f"    --tensor-parallel-size {tp} \\")
    if dp > 1:
        parts.append(f"    --data-parallel-size {dp} \\")
    # --dtype auto reads torch_dtype from config.json. Forcing float16 breaks the
    # bf16-trained families (Llama 3, Gemma, Qwen), whose weights can overflow fp16.
    parts.append("    --dtype auto \\")
    if cfg.get("quant"):
        parts.append(f"    --quantization {shlex.quote(cfg['quant'])} \\")
    if stand_in and cfg.get("quant") == "gguf":
        parts.append(f"    --tokenizer {shlex.quote(base_repo)} \\")
    if cfg.get("kv_bpp", 2) < 2:
        parts.append("    --kv-cache-dtype fp8 \\")
    # APC is on by default in vLLM V1, so only the opt-out is worth emitting —
    # index.html's buildVllmCommand() has always done this. cfg already
    # carries prefix_caching (validated in ARCH_TYPES, threaded through
    # from_json/from_cli_args/interactive_mode); this function just never
    # read it, so the flag silently never appeared here regardless of the
    # setting, independent of anything to do with TP/DP.
    if not cfg.get("prefix_caching", True):
        parts.append("    --no-enable-prefix-caching \\")
    # tp * dp is the device count by construction — same expression as
    # index.html, so the two cannot drift on this flag.
    if comp["is_moe"] and tp * dp > 1:
        parts.append("    --enable-expert-parallel \\")
    parts.append("    --gpu-memory-utilization 0.90 \\")
    parts.append(f"    --max-model-len {min(comp['max_ctx_1'], cfg['ctx'])}")
    return "\n".join(parts)


def _shell_words(line):
    """A command line's words as a shell reads them, each a list of (quote, text) parts,
    quote being "", "'" or '"'. A quote in a printed command is always closed."""
    words, parts, bare, i = [], [], "", 0
    while i < len(line):
        ch = line[i]
        if ch == " ":
            if bare:
                parts, bare = parts + [("", bare)], ""
            if parts:
                words, parts = words + [parts], []
            i += 1
        elif ch in "'\"":
            if bare:
                parts, bare = parts + [("", bare)], ""
            j = i + 1
            while j < len(line) and line[j] != ch:
                j += 2 if ch == '"' and line[j] == "\\" else 1
            if j >= len(line):
                # No closing quote, which no printed command has: read it as a character.
                bare += ch
                i += 1
                continue
            parts.append((ch, line[i + 1:j]))
            i = j + 1
        else:
            step = 2 if ch == "\\" and i + 1 < len(line) else 1
            bare += line[i:i + step]
            i += step
    if bare:
        parts.append(("", bare))
    if parts:
        words.append(parts)
    return words


def _word_atoms(parts):
    """A word as (text, inside) atoms, inside being the quote a break after the atom falls
    in. A run of spaces in a quoted part becomes adjacent quoted strings, which a shell
    joins back, because the PDF prints any run of spaces as one."""
    atoms = []
    for quote, text in parts:
        if not quote:
            k = 0
            while k < len(text):
                step = 2 if text[k] == "\\" else 1
                atoms.append((text[k:k + step], ""))
                k += step
            continue
        atoms.append((quote, quote))
        prev = ""
        for ch in text:
            if ch == " " and prev == " ":
                atoms.append((quote + quote, quote))
            atoms.append((ch, quote))
            prev = ch
        atoms.append((quote, ""))
    return atoms


def _wrap_comment(line, fits):
    """A comment too wide for the column as more comments: a shell ends a comment at its
    newline whatever precedes it, so a wrapped tail would run as a command."""
    out, cur = [], "#"
    for word in line.strip()[1:].split():
        while len(word) > 1 and not fits(f"# {word}"):
            k = max(k for k in range(1, len(word)) if k == 1 or fits(f"# {word[:k]}"))
            if cur != "#":
                out.append(cur)
            out.append(f"# {word[:k]}")
            cur, word = "#", word[k:]
        if fits(f"{cur} {word}"):
            cur = f"{cur} {word}"
        else:
            out.append(cur)
            cur = f"# {word}"
    return out + [cur]


def _wrap_shell_line(line, fits):
    """A command line as lines that each fit the column and paste as the same command:
    broken between words with " \\", which a shell joins back, and inside a word too long
    for a line with "\\", which bash removes even there, outside quotes and inside double
    ones; a single-quoted part is closed before the break and reopened after it."""
    indent = line[:len(line) - len(line.lstrip(" "))]
    words = _shell_words(line)
    tail = words and words[-1] == [("", "\\")]
    if tail:
        words = words[:-1]
    out, cur = [], indent
    for parts in words:
        atoms = _word_atoms(parts)
        word = "".join(text for text, _ in atoms)
        sep = " " if cur.strip() else ""
        if fits(f"{cur}{sep}{word} \\"):
            cur = f"{cur}{sep}{word}"
            continue
        if cur.strip() and fits(f"{word} \\"):
            out.append(f"{cur} \\")
            cur = word
            continue
        # Too long for any line: break inside it, as many atoms per line as fit.
        if cur.strip():
            out.append(f"{cur} \\")
        cur, rest = "", atoms
        while rest:
            if fits("".join(text for text, _ in rest) + " \\"):
                cur += "".join(text for text, _ in rest)
                break
            # The longest prefix that fits with its break, leaving at least one atom for
            # the next line, and after a / or : where one fits in the line's second half.
            ok = [k for k in range(len(rest) - 1)
                  if fits(cur + "".join(t for t, _ in rest[:k + 1]) + ("'\\" if rest[k][1] == "'" else "\\"))]
            k = max(ok or [0])
            k = max([j for j in ok if rest[j][0] == ":" and j >= k // 2]
                    or [j for j in ok if rest[j][0] == "/" and j >= k // 2] or [k])
            inside = rest[k][1]
            out.append(cur + "".join(t for t, _ in rest[:k + 1]) + ("'\\" if inside == "'" else "\\"))
            cur, rest = ("'" if inside == "'" else ""), rest[k + 1:]
    return out + [f"{cur} \\" if tail else cur]


def pdf_command_lines(cmd, fits):
    """The command as the PDF prints it, line by line, each line short enough that the PDF
    never wraps it, and the whole pasting as the same shell command. The PDF wraps any line
    wider than its column, and a command copied out of a PDF keeps those breaks: a \\
    wrapped onto a line of its own ended a docker command before its image, and a wrapped
    comment ran its tail as a command. So the breaks are made here, where the shell can be
    told about them. fits(text) says whether a line fits the column; the page and the
    copied report print the command unbroken, since neither wraps it."""
    out = []
    for line in cmd.split("\n"):
        if line.lstrip().startswith("#"):
            out += [line] if fits(line) else _wrap_comment(line, fits)
        else:
            out += _wrap_shell_line(line, fits)
    return out


# The smallest the PDF prints a command, in points: see ReportCard.command_paragraphs().
COMMAND_FONT_FLOOR = 6.5


# =============================================================================
# PDF Generation
# =============================================================================
class ReportCard:
    def __init__(self, cfg, output_path="llm-vram-report.pdf"):
        self.cfg = cfg
        self.comp = compute(cfg)
        self.output_path = output_path
        self.width, self.height = A4
        self.margin = 18 * mm
        self.styles = getSampleStyleSheet()
        self._setup_styles()

    def command_width(self):
        """The width a command line has in the PDF: the page's frame, inside reportlab's
        own frame padding, as SimpleDocTemplate lays the story out."""
        return Frame(0, 0, A4[0] - 2 * self.margin, A4[1])._aW

    def command_paragraphs(self, cmd):
        """The command as the PDF's flowables, one per line, none of which the PDF wraps:
        see pdf_command_lines(). Escaped, since a Paragraph reads & and < as markup.

        The font is sized so the block's longest word fits a line with its " \\", from the
        style's 8 pt down to a floor of COMMAND_FONT_FLOOR, so a line breaks between words
        and never inside one: pdftotext -layout indents every line, and a shell reads an
        indented continuation as a new word, so an in-word break survives only an unindented
        copy. Every preset's command fits this way. Past the floor a word is broken inside:
        at 6.5 pt the column holds 123 characters, so that is a word over 121 characters, a
        model path that long on NVIDIA, or one over 60 on AMD, where the -v mount names it
        twice in one word."""
        base, width = self.styles["CmdCode"], self.command_width()
        words = ["".join(text for text, _ in _word_atoms(parts)) for line in cmd.split("\n")
                 if not line.lstrip().startswith("#") for parts in _shell_words(line)]
        need = max((stringWidth(f"{word} \\", base.fontName, 1) for word in words), default=0)
        size = base.fontSize
        if need * size > width:
            size = max(COMMAND_FONT_FLOOR, math.floor(width / need * 4) / 4)
        style = ParagraphStyle(f"CmdCode-{size:g}", parent=base, fontSize=size,
                               leading=base.leading * size / base.fontSize)
        fits = lambda text: stringWidth(" ".join(text.split()), style.fontName, size) <= width
        return [Paragraph(escape(line), style) for line in pdf_command_lines(cmd, fits)]

    def _setup_styles(self):
        self.styles.add(ParagraphStyle(
            "ReportTitle", fontName="Helvetica-Bold", fontSize=18,
            textColor=C_FG, spaceAfter=2*mm, leading=22
        ))
        self.styles.add(ParagraphStyle(
            "ReportSub", fontName="Helvetica", fontSize=10,
            textColor=C_FG2, spaceAfter=6*mm
        ))
        self.styles.add(ParagraphStyle(
            "SectionHead", fontName="Helvetica-Bold", fontSize=12,
            textColor=C_ACC, spaceBefore=5*mm, spaceAfter=3*mm,
            borderWidth=0, leading=15
        ))
        self.styles.add(ParagraphStyle(
            "Body", fontName="Helvetica", fontSize=9.5,
            textColor=C_FG, leading=13
        ))
        self.styles.add(ParagraphStyle(
            "Small", fontName="Helvetica", fontSize=8,
            textColor=C_FG3, leading=11
        ))
        self.styles.add(ParagraphStyle(
            "CmdCode", fontName="Courier", fontSize=8,
            textColor=C_FG, leading=11, backColor=C_BG2,
            borderPadding=(4, 6, 4, 6)
        ))
        self.styles.add(ParagraphStyle(
            "VerdictOK", fontName="Helvetica-Bold", fontSize=11,
            textColor=C_OK, backColor=C_OK_BG, borderPadding=(6, 8, 6, 8),
            leading=14
        ))
        self.styles.add(ParagraphStyle(
            "VerdictWarn", fontName="Helvetica-Bold", fontSize=11,
            textColor=C_WARN, backColor=C_WARN_BG, borderPadding=(6, 8, 6, 8),
            leading=14
        ))
        self.styles.add(ParagraphStyle(
            "VerdictErr", fontName="Helvetica-Bold", fontSize=11,
            textColor=C_ERR, backColor=C_ERR_BG, borderPadding=(6, 8, 6, 8),
            leading=14
        ))

    def _header_footer(self, canvas_obj, doc):
        canvas_obj.saveState()
        # Header line
        canvas_obj.setStrokeColor(C_ACC)
        canvas_obj.setLineWidth(2)
        canvas_obj.line(self.margin, self.height - 14*mm, self.width - self.margin, self.height - 14*mm)
        canvas_obj.setFont("Helvetica-Bold", 8)
        canvas_obj.setFillColor(C_ACC)
        canvas_obj.drawString(self.margin, self.height - 12*mm, "LLM VRAM PLANNING REPORT")
        canvas_obj.setFont("Helvetica", 8)
        canvas_obj.setFillColor(C_FG3)
        canvas_obj.drawRightString(self.width - self.margin, self.height - 12*mm, datetime.now().strftime("%Y-%m-%d"))
        # Footer
        canvas_obj.setFont("Helvetica", 7)
        canvas_obj.setFillColor(C_FG3)
        canvas_obj.drawString(self.margin, 10*mm, "Generated by LLM VRAM Planner")
        canvas_obj.drawRightString(self.width - self.margin, 10*mm, f"Page {doc.page}")
        canvas_obj.setStrokeColor(C_BD)
        canvas_obj.setLineWidth(0.5)
        canvas_obj.line(self.margin, 13*mm, self.width - self.margin, 13*mm)
        canvas_obj.restoreState()

    def _make_kv_table(self, data, col_widths=None):
        """Create a styled key-value table."""
        style = TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica"),
            ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("TEXTCOLOR", (0, 0), (0, -1), C_FG2),
            ("TEXTCOLOR", (1, 0), (1, -1), C_FG),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("LINEBELOW", (0, 0), (-1, -2), 0.3, C_BD),
        ])
        if col_widths is None:
            col_widths = [50*mm, 80*mm]
        t = Table(data, colWidths=col_widths)
        t.setStyle(style)
        return t

    def _make_metric_row(self, metrics):
        """Create a row of metric boxes."""
        data = [
            [Paragraph(f'<font size="8" color="#{C_FG2.hexval()[2:]}">{m[0]}</font><br/>'
                        f'<font size="14"><b>{m[1]}</b></font>', self.styles["Body"])
             for m in metrics]
        ]
        col_w = (self.width - 2 * self.margin) / len(metrics)
        t = Table(data, colWidths=[col_w] * len(metrics))
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), C_BG2),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("ROUNDEDCORNERS", [4, 4, 4, 4]),
            ("BOX", (0, 0), (-1, -1), 0.3, C_BD),
            ("LINEBEFORE", (1, 0), (-1, -1), 0.3, C_BD),
        ]))
        return t

    def _vram_bar(self):
        """Create a VRAM usage bar as a Drawing."""
        bar_w = self.width - 2 * self.margin
        bar_h = 20
        d = Drawing(bar_w, bar_h + 18)
        c = self.comp
        # The bar draws per-device components, so its scale and its free
        # space are the device's. Drawn against the board it printed
        # "59.1 GiB free" directly beneath a verdict saying the same
        # configuration was over by 4.89 GiB.
        gpu_gb = c["device_gb"]
        total_max = max(c["per_total"], gpu_gb) * 1.05

        segments = [
            (c["per_w"], C_PURPLE, "Weights"),
            (c["per_kv"], C_AMBER, "KV cache"),
            (c["per_a"], C_TEAL, "Activations"),
            (c["per_oh"], C_GRAY, "Overhead"),
        ]
        x = 0
        for gb, color, label in segments:
            w = max((gb / total_max) * bar_w, 1)
            d.add(Rect(x, 0, w, bar_h, fillColor=color, strokeColor=None))
            if w > 40:
                d.add(String(x + w/2, 5, fmt_gb(gb), fontSize=7, fontName="Helvetica-Bold",
                             fillColor=white, textAnchor="middle"))
            x += w
        free = gpu_gb - c["per_total"]
        if free > 0:
            w = (free / total_max) * bar_w
            d.add(Rect(x, 0, w, bar_h, fillColor=C_BG2, strokeColor=C_BD, strokeWidth=0.3))
            if w > 35:
                d.add(String(x + w/2, 5, fmt_gb(free) + " free", fontSize=7,
                             fontName="Helvetica", fillColor=C_FG3, textAnchor="middle"))
        d.add(Rect(0, 0, bar_w, bar_h, fillColor=None, strokeColor=C_BD, strokeWidth=0.5))

        # Legend below bar
        lx = 0
        for _, color, label in segments:
            d.add(Rect(lx, bar_h + 6, 8, 8, fillColor=color, strokeColor=None))
            d.add(String(lx + 11, bar_h + 7, label, fontSize=7, fontName="Helvetica", fillColor=C_FG3))
            lx += 70

        return d

    def generate(self):
        cfg = self.cfg
        c = self.comp
        gpu = cfg["gpu"]
        story = []

        # ---- Title ----
        model_name = cfg.get("model_name", f"{cfg['params']}B model")
        story.append(Paragraph(f"GPU Deployment Plan: {model_name}", self.styles["ReportTitle"]))
        story.append(Paragraph(
            f"Generated {datetime.now().strftime('%B %d, %Y at %H:%M')} — "
            f"{cfg['n_gpu']}x {gpu['name']}"
            f"{' (' + interconnect_name(cfg) + ')' if device_count_for(cfg) > 1 else ''}",
            self.styles["ReportSub"]
        ))

        # ---- Verdict ----
        if c["comfortable"]:
            style_name = "VerdictOK"
            icon = "FITS"
            msg = (f"{fmt_gb(c['per_total'])} per device of {capacity_label(c['device_gb'])} "
                   f"({round(c['per_total'] / c['device_gb'] * 100)}%). Headroom available.")
        elif c["fits"]:
            style_name = "VerdictWarn"
            icon = "TIGHT"
            msg = (f"{fmt_gb(c['per_total'])} per device of {capacity_label(c['device_gb'])} "
                   f"({round(c['per_total'] / c['device_gb'] * 100)}%). Risk of OOM under load.")
        else:
            style_name = "VerdictErr"
            icon = "DOES NOT FIT"
            # Against device capacity, and against a board count the reader
            # can act on. Measured per board while dividing per device, this
            # printed "Over by 0 GiB" on a configuration that does not fit.
            msg = (f"Over by {fmt_gb(c['per_total'] - c['device_gb'])} per device. "
                   f"{boards_advice(cfg, c)}")
        story.append(Paragraph(f"[{icon}] {msg}", self.styles[style_name]))
        story.append(Spacer(1, 4*mm))

        # ---- Model Specification ----
        story.append(Paragraph("Model specification", self.styles["SectionHead"]))
        prec_label = PREC_LABELS.get(cfg["bpp"], f"{cfg['bpp']} B/param")
        kv_label = "FP8 (1 byte)" if cfg.get("kv_bpp", 2) < 2 else "BF16 (2 bytes)"
        arch_type = "MoE" if c["is_moe"] else "Dense"
        model_data = [
            ["Model", model_name],
            ["HuggingFace ID", cfg.get("hf_model", "N/A")],
            ["Parameters", f"{cfg['params']}B total" + (f" ({cfg['active']}% active per token)" if c["is_moe"] else "")],
            ["Architecture", arch_type + (f" — {cfg.get('shared_exp', 0)} shared expert(s)" if cfg.get("shared_exp", 0) else "")],
            ["Attention", attn_label(cfg)],
            ["Weight precision", prec_label],
            ["KV cache precision", kv_label],
            ["Layers", str(cfg["layers"])],
            ["KV heads / head dim", f"{cfg['kv_heads']} / {cfg['h_dim']}"],
        ]
        story.append(self._make_kv_table(model_data))
        story.append(Spacer(1, 3*mm))

        # ---- GPU Configuration ----
        story.append(Paragraph("GPU configuration", self.styles["SectionHead"]))
        # tp/dp, not cfg['n_gpu'] directly: above 8 GPUs this row used to say
        # "TP=12" while build_vllm_cmd(), printed a few sections later in the
        # same PDF, emitted --tensor-parallel-size 4 --data-parallel-size 3 —
        # one document contradicting itself.
        tp, dp = c["tp"], c["dp"]
        parallelism_label = "Single device"
        if device_count_for(cfg) > 1:
            parallelism_label = f"Tensor parallel (TP={tp})" + (f" + data parallel (DP={dp})" if dp > 1 else "")
        gpu_data = [
            ["GPU model", gpu["name"]],
            ["GPU count", str(cfg["n_gpu"])
             + (f" ({device_count_for(cfg)} devices)"
                if device_count_for(cfg) != cfg["n_gpu"] else "")],
            ["Total VRAM", f"{c['total_vram']} GB"],
            ["Interconnect", interconnect_name(cfg)],
            ["Memory bandwidth", f"{c['device_bw']:g} GB/s per device"],
            ["Parallelism", parallelism_label],
        ]
        story.append(self._make_kv_table(gpu_data))
        story.append(Spacer(1, 3*mm))

        # ---- VRAM Breakdown ----
        story.append(Paragraph("VRAM breakdown", self.styles["SectionHead"]))
        story.append(self._vram_bar())
        story.append(Spacer(1, 2*mm))
        # Cluster-scoped, and the first three sum to the fourth. They did before
        # the weights divisor was corrected, because nothing replicated; a
        # "Weights" cell showing one copy beside a Total counting sixteen is a
        # contradiction inside one table. The label says how many copies, so the
        # number is explained and not merely consistent. At one copy — every
        # configuration at or below 8 devices, and every MoE — this is unchanged.
        copies = c["model_copies"]
        story.append(self._make_metric_row([
            ("Weights" if copies <= 1 else f"Weights ({copies:g} copies)",
             fmt_gb(c["weights_gb"] * copies)),
            ("KV cache", fmt_gb(c["kv_gb"])),
            ("Act + OH", fmt_gb(c["act_gb"] * copies + c["total_oh"])),
            ("Total" if copies <= 1 else "Total (cluster)", fmt_gb(c["total_gb"])),
            ("Per device", fmt_gb(c["per_total"])),
        ]))
        story.append(Spacer(1, 3*mm))

        # ---- Capacity Limits ----
        story.append(Paragraph("Capacity limits", self.styles["SectionHead"]))
        cap_data = [
            ["Max context (1 user, 90% util)", fmt_k(c["max_ctx_1"]) + " tokens"],
            ["Max concurrent users @ 8K ctx", str(max(c["max_conc_8k"], 0))],
            ["Max concurrent users @ 4K ctx", str(max(c["max_conc_4k"], 0))],
            ["Free VRAM for KV cache", fmt_gb(c["free_kv"])],
            ["KV cache per token", f"{round(c['kv_bytes_per_tok'])} bytes"],
        ]
        story.append(self._make_kv_table(cap_data))
        story.append(Spacer(1, 3*mm))

        # ---- Throughput ----
        # KV arithmetic, not a PERF constant: this row stands either way.
        max_batch_row = ["Max batch at this context",
                         f"{c['max_batch_kv']} sequences"
                         + (" (below requested concurrency)" if c["batch_limited"] else "")]
        if c["throughput_modelled"]:
            story.append(Paragraph("Throughput estimate", self.styles["SectionHead"]))
            tp_data = [
                ["Single-stream decode (1 user)", f"~{fmt_tok(c['single_tok'])} tokens/sec"],
                [f"Aggregate ceiling @ {c['eff_batch']} concurrent", f"~{fmt_tok(c['agg_tok'])} tokens/sec (upper bound)"],
                ["Observed range in practice", f"~{fmt_tok(c['agg_obs_lo'])}–{fmt_tok(c['agg_obs_hi'])} tokens/sec ({round(c['perf_obs_lo'] * 100)}–{round(c['perf_obs_hi'] * 100)}% of ceiling across measured benchmarks)"],
                ["Per user under that load", f"~{fmt_tok(c['per_user_load'])} tokens/sec"],
                max_batch_row,
                ["Est. time to first token", f"~{c['ttft_ms']} ms (at {fmt_k(cfg['ctx'])} context)"],
                ["Basis", f"Memory-bandwidth bound — {c['device_bw']:g} GB/s x {c['device_count']} device(s)"],
            ]
            story.append(self._make_kv_table(tp_data))
            story.append(Paragraph(
                "Throughput is a theoretical memory-bandwidth-bound estimate. Real numbers depend on "
                "batching strategy, attention implementation, quantization kernels, and workload mix.",
                self.styles["Small"]
            ))
        else:
            # The card's perfKey has no PERF entry. The five rows that need a
            # constant go, and so does "Basis", which describes how they would
            # have been computed; the reason stands in their place. This is the
            # document that gets forwarded, so it says why in full.
            story.append(Paragraph("Throughput", self.styles["SectionHead"]))
            story.append(self._make_kv_table([
                ["Throughput and TTFT", "Not modelled"],
                max_batch_row,
            ]))
            story.append(Paragraph(
                f"No measured utilisation is published for {gpu['name']}: there are no memory-bandwidth "
                "or compute utilisation figures for this hardware. Estimating its throughput or time to "
                "first token would mean borrowing another architecture's constants, which do not "
                "transfer, so this report gives neither. The VRAM, fit, cost and command figures do not "
                "depend on them.",
                self.styles["Small"]
            ))
        story.append(Spacer(1, 3*mm))

        # ---- Cost ----
        story.append(Paragraph("Cost estimate", self.styles["SectionHead"]))
        # Tier names only, matching index.html's renderCost() exactly — the old
        # parenthetical ("Hyperscaler (AWS/GCP/Azure)") named every provider a
        # tier could come from whether or not it supplied *this* number, the
        # same defect the composite sub-labels on the web tool had. Which
        # provider actually did is now price_source_label(), printed below
        # the table rather than crammed into a column this table already has.
        def usd(v, digits=2):
            """A dollar figure, or the dash that holds a null tier's place."""
            if v is None:
                return "—"
            return f"${round(v):,}" if digits == 0 else f"${v:.{digits}f}"

        def monthly(hourly):
            return None if hourly is None else hourly * 730

        cost_data = [
            ["Provider tier", "Per board/hr", f"Total/hr ({cfg['n_gpu']}×)", "Monthly (730h)"],
            ["Hyperscaler",
             usd(gpu['hyper']),
             usd(c['hourly_hyper']),
             usd(monthly(c['hourly_hyper']), 0)],
            ["Specialized",
             usd(gpu['spec']),
             usd(c['hourly_spec']),
             usd(monthly(c['hourly_spec']), 0)],
            ["Spot / marketplace",
             usd(gpu['spot']),
             usd(c['hourly_spot']),
             usd(monthly(c['hourly_spot']), 0)],
        ]
        cost_table = Table(cost_data, colWidths=[55*mm, 30*mm, 30*mm, 35*mm])
        cost_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (1, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("TEXTCOLOR", (0, 0), (-1, 0), C_FG2),
            ("TEXTCOLOR", (0, 1), (0, -1), C_FG),
            ("TEXTCOLOR", (1, 1), (-1, -1), C_FG),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, 0), (-1, -2), 0.3, C_BD),
            # The spot row's monthly figure is the one highlighted — but only
            # a figure: a null spot tier's dash is not the cheapest anything.
            *([("BACKGROUND", (3, 3), (3, 3), C_OK_BG)] if c["hourly_spot"] is not None else []),
        ]))
        story.append(cost_table)
        story.append(Paragraph(
            "Prices per board/hr as of mid-2026. Vary by region, commitment, and availability. "
            "Reserved instances typically 30-60% off hyperscaler on-demand. Spot can be interrupted.",
            self.styles["Small"]
        ))
        # One line per tier, always — never omitted for a tier with no source,
        # never a provider name the catalog cannot back with a reading. This is
        # the artifact README.md calls procurement-ready, so what forwarded a
        # number to a buyer also forwards where it came from, or says plainly
        # that nothing automated has confirmed it.
        story.append(Paragraph(
            f"Source — Hyperscaler: {price_source_label(gpu, 'hyper')}. "
            f"Specialized: {price_source_label(gpu, 'spec')}. "
            f"Spot: {price_source_label(gpu, 'spot')}.",
            self.styles["Small"]
        ))
        # Why a tier has no source, or no price, for the tiers the catalog notes:
        # the forwarded PDF has to carry the reason as well as the label.
        why = [f"{name}: {price_note_text(gpu, tier)}"
               for name, tier in (("Hyperscaler", "hyper"), ("Specialized", "spec"), ("Spot", "spot"))
               if price_note_text(gpu, tier)]
        if why:
            story.append(Paragraph("Why — " + " ".join(why), self.styles["Small"]))
        # And any price found for a tier with none, shown as what it is, with its page.
        for name, tier in (("Hyperscaler", "hyper"), ("Specialized", "spec"), ("Spot", "spot")):
            for lead in price_leads(gpu, tier):
                story.append(Paragraph(f"{name} — {price_lead_text(lead)}", self.styles["Small"]))
        story.append(Spacer(1, 3*mm))

        # ---- vLLM Command ----
        story.append(Paragraph("vLLM deployment command", self.styles["SectionHead"]))
        cmd = build_vllm_cmd(cfg, c)
        # Kept on one page whenever it fits on one: a block that crossed a page pasted out of
        # the PDF with the footer and the next header inside the command.
        story.append(KeepTogether(self.command_paragraphs(cmd)))
        # What the page shows beside a GGUF command, with each source as an address:
        # a PDF is forwarded without the page, so the links have to be readable.
        if c["fits"] and cfg.get("quant") == "gguf":
            story.append(Spacer(1, 1.5*mm))
            for text, source in GGUF_GUIDANCE:
                story.append(Paragraph(text.replace("`", "")
                                       + (f" (source: {source})" if source else ""),
                                       self.styles["Small"]))
        # What else running this on ROCm needs, each line with its source as an
        # address: a PDF is forwarded without the page.
        rocm = rocm_guidance(cfg) if c["fits"] else []
        if rocm:
            story.append(Spacer(1, 1.5*mm))
            story.append(Paragraph("<b>Running on ROCm</b>", self.styles["Small"]))
            for text, source in rocm:
                story.append(Paragraph(text.replace("`", "") + f" (source: {source})", self.styles["Small"]))
        story.append(Spacer(1, 3*mm))

        # ---- Notes ----
        story.append(Paragraph("Notes and assumptions", self.styles["SectionHead"]))
        notes = []
        notes.append(f"KV cache uses {'FP8 (1 byte/value)' if cfg.get('kv_bpp', 2) < 2 else 'BF16 (2 bytes/value)'} "
                      f"{'— enabled via --kv-cache-dtype fp8' if cfg.get('kv_bpp', 2) < 2 else '— default vLLM behavior'}.")
        if cfg["gpu"].get("vendor") == "amd":
            # The same allowance, which was set for CUDA; nothing here measured ROCm's.
            notes.append(f"VRAM estimates include ~{c['context_gb_per_device']} GB per device for the runtime "
                         f"context: an allowance set for CUDA, not measured on ROCm.")
        else:
            notes.append(f"VRAM estimates include ~{c['context_gb_per_device']} GB CUDA context overhead per device.")
        if device_count_for(cfg) > 1:
            link = interconnect_name(cfg)
            # No bandwidth figure for Infinity Fabric: nothing here measures it,
            # and the NVLink and PCIe figures are the published link rates the
            # interconnect curve was tuned against.
            speed = {"NVLink": 'NVLink provides 600-900 GB/s bidirectional.',
                     "Infinity Fabric": "",
                     # The PCIe loss is the interconnect curve's, withheld with
                     # the throughput figures it prices.
                     "PCIe": 'PCIe (64-128 GB/s) loses 30-50% decode throughput vs NVLink.' if c['throughput_modelled'] else 'PCIe provides 64-128 GB/s.'}[link]
            notes.append(f"{link} interconnect assumed." + (f" {speed}" if speed else ""))
            library = "RCCL" if cfg["gpu"].get("vendor") == "amd" else "NCCL"
            notes.append(f"{library} buffers add ~{c['peer_buffer_gb']} GB per device peer connection.")
        if cfg.get("shared_exp", 0):
            notes.append(f"{cfg['shared_exp']} shared expert(s) are always active and included in activation memory.")
        # FP8 asked for on silicon with no FP8 tensor cores. The weights really
        # are half-size there and the bandwidth figures are right; what is absent
        # is the compute speed-up, so the ceiling and TTFT are the FP16 ones.
        # Top-level, not inside the dp>1 block below: this is a property of the
        # card and the precision, and the single-GPU A100 case is the commonest
        # place it applies. It shipped nested by mistake and said nothing there.
        # And only where those figures exist: with no constants there is no
        # ceiling or TTFT above for the note to qualify.
        if c.get("fp8_no_tensor_cores") and c["throughput_modelled"]:
            notes.append(f"FP8 was selected, but {cfg['gpu']['name']} has no FP8 tensor cores. The weights "
                         f"still store at 8 bits, so the memory and single-stream figures above hold. The "
                         f"aggregate ceiling and TTFT do not gain from it: the kernel dequantizes to FP16 and "
                         f"the GEMM runs at the FP16 rate, so both are the FP16 numbers.")
        if dp > 1:
            # Matches what index.html shows on screen (renderGPUCards' banner) —
            # repeated here because this PDF, not the screen, is the artifact
            # README.md calls procurement-ready and that gets forwarded. It no
            # longer apologises: the per-device figures are now divided by the
            # sharding the command above performs, so the fit verdict on page 1
            # is computed against the deployment it prints. What is left is the
            # divisor each quantity used, the MoE exception, and the fact that
            # the split itself is a heuristic.
            if c["is_moe"]:
                notes.append(f"Per-device weights above is divided by all {device_count_for(cfg)} devices. Under "
                             f"--enable-expert-parallel the routed experts do spread that way, but attention, "
                             f"embeddings and the dense layers shard only {tp} ways, so for a mixture-of-experts "
                             f"model this figure is optimistic by an amount that depends on the expert fraction. "
                             f"Dense models in this report divide by {tp}.")
            else:
                notes.append(f"Per-device weights and activations above are divided by {tp}, the sharding the vLLM "
                             f"command performs, with a full copy of the model in each of the {dp} data-parallel "
                             f"groups. KV cache is divided by all {device_count_for(cfg)} devices, because data "
                             f"parallelism partitions the request stream rather than replicating the cache.")
            domain = "Infinity Fabric" if interconnect_name(cfg) == "Infinity Fabric" else "NVLink"
            notes.append(f"TP={tp} x DP={dp} is a starting point, not an answer. Above one {domain} domain both the "
                         f"split and the interconnect factor priced against it are heuristics; nothing here is "
                         f"measured above 2 devices"
                         + (", so the throughput and TTFT figures inherit that uncertainty."
                            if c["throughput_modelled"] else "."))
        notes.append("Parameter estimates from presets are approximate. Verify against the model's config.json.")
        # Never a composite provider list, and never "estimates" for a
        # sourced price — the same defect the deleted tier-name parentheticals
        # and composite sub-labels were. The cost section above already names
        # each tier's own source or says "not recorded"; this note points
        # there instead of re-describing it with language a sourced,
        # dated, attributed figure does not deserve.
        # The table's wording for a tier with no price, explained beside the
        # rest of the price notes, and only on a card that has one.
        if any(gpu.get(t) is None for t in ("hyper", "spec", "spot")):
            notes.append("\"No confirmed hourly price\" marks a tier for which no provider's own page "
                         "prices this card by the hour.")
        if any(price_leads(gpu, t) for t in ("hyper", "spec", "spot")):
            notes.append("A lead is an hourly price found but not confirmed: it is shown with why, and no "
                         "figure in this report uses it.")
        notes.append("GPU prices are mid-2026 per-board/hr figures across 3 tiers: hyperscaler, "
                     "specialized, spot/marketplace — see each tier's own source above, or "
                     "\"not recorded\" where it has no confirmed source. Reserved instances "
                     "typically 30-60% off.")
        for n in notes:
            story.append(Paragraph(f"• {n}", self.styles["Small"]))
            story.append(Spacer(1, 1*mm))

        # ---- Build PDF ----
        doc = SimpleDocTemplate(
            self.output_path,
            pagesize=A4,
            leftMargin=self.margin,
            rightMargin=self.margin,
            topMargin=20*mm,
            bottomMargin=18*mm,
        )
        doc.build(story, onFirstPage=self._header_footer, onLaterPages=self._header_footer)
        return self.output_path


# =============================================================================
# CLI
# =============================================================================
# PRESETS keys whose short-hand differs from what compute() (and a raw JSON
# config) call them. Everything else in a preset passes through unchanged;
# name/hf are excluded because they're presentation metadata handled
# separately below (hf_model/model_name), and moe because compute() derives
# is_moe from active < 100 and never reads it — carrying it forward would
# just be a stray unused key in every cfg.
PRESET_RENAME = {"p": "params", "l": "layers", "kv": "kv_heads", "hd": "h_dim",
                  "a": "active", "se": "shared_exp"}
PRESET_EXCLUDE = {"hf", "name", "moe"}

def arch_fields(pd):
    """Translate a PRESETS entry into the cfg keys compute() reads.

    Default-allow, not default-deny: a key this function has never heard of —
    a new attention mode's parameter, a new architecture field, anything added
    to PRESETS in the future — passes through unchanged instead of needing
    this function (and every builder that calls it) edited first. That
    inversion is the actual fix for how attn/swa_win/swa_local/mla_dim, and
    separately max_ctx, went missing: naming four keys to forward is a
    whitelist by another name, and drops the fifth one exactly the same way.
    """
    return {PRESET_RENAME.get(k, k): v for k, v in pd.items() if k not in PRESET_EXCLUDE}


def interactive_mode():
    print("\n=== LLM VRAM Planning Report Card ===\n")
    print("Available presets:")
    for i, (k, v) in enumerate(PRESETS.items()):
        print(f"  {i+1:2d}. {k:24s} — {v['name']}")
    choice = input("\nSelect preset number (or 'custom'): ").strip()

    if choice.lower() == "custom":
        arch = {
            "params": float(input("  Parameters (B): ")),
            "active": float(input("  MoE active % (100 for dense): ")),
            "layers": int(input("  Layers: ")),
            "kv_heads": int(input("  KV heads: ")),
            "h_dim": int(input("  Head dimension: ")),
            "shared_exp": int(input("  Shared experts (0 if none): ") or "0"),
        }
        refuse_non_finite({"Parameters (B)": arch["params"], "MoE active %": arch["active"]})
        hf_model = input("  HuggingFace model ID: ").strip() or "/opt/models/YourModel"
        refuse_model_path_the_server_cannot_resolve({"hf_model": hf_model})
        model_name = input("  Display name: ").strip() or f"{arch['params']}B model"
    else:
        # Same construction path as from_cli_args/from_json: this is the
        # no-args default a first-time user hits, so it gets the preset's
        # attention fields (and anything future PRESETS entries add) the same
        # way they do, not a fourth hand-copied field list.
        idx = int(choice) - 1
        key = list(PRESETS.keys())[idx]
        preset_data = PRESETS[key]
        arch = arch_fields(preset_data)
        hf_model = preset_data["hf"]
        model_name = preset_data["name"]

    # Cold-check finding: this menu named neither state, for either price —
    # unlike every other surface, which says "sourced" or "not recorded" for
    # each tier. A full "Provider · SKU · region · read date" per row would
    # not fit a numbered list of a dozen cards, so this is a marker, not the
    # label itself — spot/hyperscaler, since those are the two prices shown;
    # the cost table printed after selection carries every tier's full source.
    print("\nAvailable GPUs (* marks a price with a recorded source; see the cost table after selecting):")
    for i, (k, v) in enumerate(GPUS.items()):
        # Either kind of named, dated source earns the mark: read by the tool,
        # or recorded by hand — the cost table says which.
        ps = {**(v.get("priceRecord") or {}), **(v.get("priceSource") or {})}
        if v["spot"] is not None and v["hyper"] is not None:
            span = (f"${v['spot']}{'*' if 'spot' in ps else ''}"
                    f"-${v['hyper']}{'*' if 'hyper' in ps else ''}/hr")
        else:
            # A card with a null tier: the tiers that do have a price, cheapest
            # tier first, or the null wording when none do. Never "$None".
            priced = [(t, v[t]) for t in ("spot", "spec", "hyper") if v[t] is not None]
            span = ("-".join(f"${p}{'*' if t in ps else ''}" for t, p in priced) + "/hr"
                    if priced else NO_PRICE)
        print(f"  {i+1:2d}. {k:14s} — {v['name']} ({v['bw']} GB/s, {span})")
    gpu_choice = int(input("\nSelect GPU number: ").strip()) - 1
    gpu_key = list(GPUS.keys())[gpu_choice]
    gpu = GPUS[gpu_key]

    n_gpu = int(input("GPU count [1]: ").strip() or "1")
    if n_gpu * (gpu.get("devices", 1) or 1) > 1 and supports_nvlink(gpu):
        nvlink = input("NVLink? [y/n, default y]: ").strip().lower() != "n"
    else:
        nvlink = False
        if n_gpu * (gpu.get("devices", 1) or 1) > 1:
            print(f"{gpu['name']} has no NVLink — "
                  + ("its devices use Infinity Fabric." if gpu.get("form") == "oam" else "assuming PCIe."))

    print("\nPrecision options:")
    # Each choice with the --quantization it means, so the PDF's command names it.
    # Without it the command printed no flag at all: an FP8 plan loaded BF16 weights,
    # twice the memory the report sized it for.
    prec_opts = [(2.0, "BF16", ""), (1.0, "FP8", "fp8"), (0.5, "INT4/AWQ", "awq"),
                 (0.63, "Q4_K_M", "gguf"), (0.82, "Q6_K", "gguf")]
    # No FP8 on a card vLLM has no FP8 weight kernel for, and why. The default is --prec's:
    # FP8, which loads from a preset's own repo, or BF16 where FP8 is not offered.
    blocked = fp8_weights_blocked(gpu)
    if blocked:
        prec_opts = [o for o in prec_opts if o[1] != "FP8"]
        print(f"FP8 is not offered: {blocked}")
    default_label = "BF16" if default_precision(gpu) == "bf16" else "FP8"
    default_prec = next(i for i, (_, l, _q) in enumerate(prec_opts, 1) if l == default_label)
    for i, (v, l, _q) in enumerate(prec_opts):
        print(f"  {i+1}. {l} ({v} B/param)")
    prec_choice = int(input(f"Select [{default_prec}]: ").strip() or str(default_prec)) - 1
    bpp, quant = prec_opts[prec_choice][0], prec_opts[prec_choice][2]

    kv_bpp = 1 if input("FP8 KV cache? [y/n, default n]: ").strip().lower() == "y" else 2
    ctx = int(input("Context length [8192]: ").strip() or "8192")
    conc = int(input("Concurrent requests [1]: ").strip() or "1")

    return {
        **arch, "bpp": bpp, "quant": quant, "ctx": ctx, "conc": conc,
        "n_gpu": n_gpu, "gpu": gpu, "nvlink": nvlink, "vendor": gpu["vendor"],
        "perfKey": gpu["perfKey"],
        "kv_bpp": kv_bpp, "hf_model": hf_model, "model_name": model_name,
        # The preset's own repo, not a path the user typed: see prequantized_stand_in().
        "model_from_preset": choice.lower() != "custom",
    }


# Keys that describe the deployment request, not the model's architecture.
# Both from_json branches resolve these explicitly, with their own defaults,
# regardless of what the JSON says — raw's "gpu" is a lookup string, not the
# resolved dict compute() needs, for instance — so they're excluded from the
# architecture overlay below rather than merged from raw. Everything else in
# the JSON is a deliberate architecture/runtime override and applies
# unconditionally, including keys the selected preset never defines.
# Restricting the overlay to "keys the preset already defines" was the
# previous, broken version of this — it let attn flip to mla while dropping
# mla_dim entirely. validate_arch() below now refuses an attn override that
# arrives without the parameter that gives it meaning, rather than letting it
# quietly compute a confident zero.
REQUEST_KEYS = {"preset", "gpu", "bpp", "ctx", "conc", "n_gpu", "nvlink", "kv_bpp"}

# Expected type for each value that can now reach cfg from a raw JSON config
# without passing through a typed CLI flag or a Python literal in PRESETS.
# Checked once, right before cfg leaves this function, because a bad type
# reaches compute() unfiltered on purpose — that is what default-allow means —
# and a bare TypeError several frames deep names no key and helps nobody.
# bool is deliberately not in here as its own case: it is a subclass of int in
# Python, so isinstance(True, int) is True, and JSON authors routinely write
# 1/0 for true/false — both are handled explicitly in validate_arch() instead
# of by isinstance() alone, which gets both wrong in opposite directions.
ARCH_TYPES = {
    "params": (int, float), "active": (int, float), "layers": int,
    "kv_heads": int, "h_dim": int, "shared_exp": (int, float),
    "attn": str, "swa_win": (int, float), "swa_local": (int, float),
    "mla_dim": (int, float), "max_ctx": (int, float),
    "shared_prefix": (int, float), "prefix_caching": bool,
    "ctx": (int, float), "conc": (int, float), "n_gpu": (int, float),
    # The weights: a JSON config's "quant": 1, true or ["fp8"], or "bpp": "1", died
    # several frames deep with a TypeError that named nothing.
    "bpp": (int, float), "quant": (str, type(None)),
    # The model: "hf_model": 123 or ["~/x"] crashed inside shlex.quote with a TypeError
    # that named nothing, and null planned `vllm serve ''`.
    "hf_model": str,
}

def validate_arch(cfg):
    """Raise a clear, key-named TypeError for a wrong-typed or incomplete cfg
    value instead of letting it reach compute() and fail anonymously several
    frames deep — or, worse, not fail at all and silently report a confident
    zero."""
    for key, types_ in ARCH_TYPES.items():
        if key not in cfg:
            continue
        val = cfg[key]
        if types_ is bool:
            # Accept an actual bool or the 0/1 a JSON author reaches for
            # first; reject anything else, including other ints.
            ok = isinstance(val, bool) or val in (0, 1)
            want = "bool (or 0/1)"
        else:
            # bool is an int subclass — exclude it explicitly, or a stray
            # true/false silently passes as a valid layer count.
            ok = isinstance(val, types_) and not isinstance(val, bool)
            want = " or ".join(t.__name__ for t in types_) if isinstance(types_, tuple) else types_.__name__
        if not ok:
            raise TypeError(f"cfg[{key!r}] must be {want}, got {type(val).__name__}: {val!r}")

    # An attention mode's own parameter must actually be given, not just
    # implied by attn's value. This is the N1 bug's exact shape: attn flips
    # to mla/swa correctly, but mla_dim/swa_win/swa_local stay at their zero
    # default, and compute() silently reports an empty KV cache and fits=True
    # instead of complaining that the config is incomplete.
    attn = cfg.get("attn", "standard")
    if attn == "mla" and not cfg.get("mla_dim", 0) > 0:
        raise TypeError(f"cfg['attn']='mla' requires cfg['mla_dim'] > 0, got {cfg.get('mla_dim', 0)!r}")
    if attn == "swa":
        if not cfg.get("swa_win", 0) > 0:
            raise TypeError(f"cfg['attn']='swa' requires cfg['swa_win'] > 0, got {cfg.get('swa_win', 0)!r}")
        if not cfg.get("swa_local", 0) > 0:
            raise TypeError(f"cfg['attn']='swa' requires cfg['swa_local'] > 0, got {cfg.get('swa_local', 0)!r}")

    # n_gpu passes the generic (int, float) check above, but a fractional GPU
    # count is physically meaningless, and vLLM rejects it loudly at startup
    # (--tensor-parallel-size 3.7 fails to parse) — which is the correct
    # failure mode. Truncating it instead (as an earlier version of this
    # commit did, inside split_parallelism()) turns that loud rejection into
    # a silently under-sharded config: the VRAM math keeps dividing by the
    # untruncated float while the emitted command shards by the truncated
    # integer, so the report's own per-GPU figure understates what the
    # command it prints actually needs — 23% low at n_gpu=3.7. Rejecting it
    # here means split_parallelism()'s own truncation is a defensive guard
    # that should never actually be reached from a JSON config.
    n_gpu = cfg.get("n_gpu")
    if isinstance(n_gpu, (int, float)) and not isinstance(n_gpu, bool) and n_gpu != int(n_gpu):
        raise TypeError(f"cfg['n_gpu'] must be a whole number, got {n_gpu!r}")

    # vLLM names its quantizations in lowercase, and every comparison here does too:
    # "FP8" in a JSON config got past the FP8 refusal and printed --quantization FP8,
    # which vLLM rejects, on a card that can't run FP8 weights at all, and so did
    # " fp8". A config's quantization is read in any case and with any spaces round
    # it, and written in vLLM's.
    if isinstance(cfg.get("quant"), str):
        cfg["quant"] = cfg["quant"].strip().lower()

    # Only a quantization vLLM v0.30.0 serves on the card's vendor (the owner's decision,
    # A1): a name it doesn't know, or a CUDA-only one on AMD, was printed into a command
    # that stops at startup.
    vendor = (cfg.get("gpu") or {}).get("vendor")
    served = VLLM_QUANTIZATIONS.get(vendor, ())
    if cfg.get("quant") and cfg["quant"] not in served:
        raise PlanRefused(f'"quant": {cfg["quant"]!r} isn\'t a quantization vLLM {ROCM["vllm"]} serves on '
                          f'{"AMD" if vendor == "amd" else "NVIDIA"} cards, so the printed command would stop at '
                          f'startup. Use one of: {", ".join(sorted(served))}.')

    # A JSON config's weights (the owner's decision, 2026-09-27): the width comes from
    # the method where the method fixes it, and the plan never guesses. A config that
    # gave no "bpp" was sized at 0.5 whatever it named, so {"quant": "fp8"} planned
    # half the weights its command loads, and a config naming nothing planned a
    # quarter of the BF16 checkpoint its command loads. A config that names a preset and
    # no precision arrives with the card's default already filled in by from_json(), so
    # BF16 for naming nothing is for a config with no known preset.
    quant, bpp = cfg.get("quant") or "", cfg.get("bpp")
    # A width of 0 or less sized the weights at 0 GB or below whenever a method took any
    # width (GGUF, or one the planner doesn't know), and wrote a PDF for it.
    if bpp is not None and bpp <= 0:
        raise PlanRefused(f'"bpp": {bpp} can\'t be a width: a weight takes more than 0 bytes per parameter.')
    if bpp is None:
        if quant and quant not in METHOD_WIDTH:
            raise PlanRefused(
                f'"quant": {quant!r} has no single width, so the plan can\'t size the weights without '
                f'"bpp", their bytes per parameter. Give it{gguf_widths() if quant == "gguf" else ""}.')
        cfg["bpp"] = METHOD_WIDTH.get(quant, 2)
    elif quant in METHOD_WIDTH and bpp != METHOD_WIDTH[quant]:
        width = METHOD_WIDTH[quant]
        raise PlanRefused(f'"quant": {quant!r} is {width:g} byte{"" if width == 1 else "s"} per parameter, but '
                          f'"bpp" says {bpp}. Drop "bpp", or make the two agree.')
    elif not quant and bpp not in (1, 2):
        raise PlanRefused(f'"bpp": {bpp} names no quantization, so the printed command would load the BF16 '
                          f'checkpoint at 2 bytes per parameter. Add "quant" (awq, gptq or gguf), or give '
                          f'"bpp": 2 for BF16.')

    # One byte per parameter is FP8, the same test compute() uses, so a config that
    # says so without naming a quantization gets --quantization fp8 in its command.
    # Without it the command loaded BF16 weights, twice what the report sized. Other
    # widths are left alone: 0.5 is AWQ, GPTQ or a GGUF level, and only the config
    # can say which.
    if cfg.get("bpp") == 1 and not cfg.get("quant"):
        cfg["quant"] = "fp8"
    # A model path is read with the spaces round it trimmed, as the menu reads it: a
    # JSON config's " ~/models" got the reason for a relative path, and " /opt/models/x"
    # was refused outright.
    if isinstance(cfg.get("hf_model"), str):
        cfg["hf_model"] = cfg["hf_model"].strip()
    # A model path the GPU server can't resolve (~, a shell variable, a relative
    # path): refused, with the fix, not printed into a command that fails at startup.
    refuse_model_path_the_server_cannot_resolve(cfg)
    # FP8 weights, by quant or by one byte per parameter, on a card vLLM has no FP8
    # weight kernel for: refused, not planned.
    return refuse_fp8_where_vllm_cannot(cfg)


def refuse_non_finite(named):
    """NaN and Infinity size nothing: they crashed the sizing with a traceback, or, as
    "nvlink", planned NVLink. Python's json reads NaN, Infinity and -Infinity, which
    the JSON standard doesn't have, and reads a number too large for a float, such as
    1e400, as Infinity; the menu's float() takes "nan" and "inf". named maps each
    field's label to its value."""
    for label, value in named.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise PlanRefused(f"{label}: {json.dumps(value)} isn't a finite number, so the plan can't be "
                              f"sized from it. Give a number.")


def from_json(path):
    with open(path) as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        refuse_non_finite({json.dumps(key): value for key, value in raw.items()})
    gpu_key = raw.get("gpu", DEFAULT_GPU_KEY)
    gpu = GPUS.get(gpu_key, GPUS[DEFAULT_GPU_KEY])
    preset = raw.get("preset")
    if preset and preset in PRESETS:
        pd = PRESETS[preset]
        cfg = arch_fields(pd)
        # An explicit value in the JSON overrides the preset's — the same rule
        # ctx/conc/kv_bpp/etc. already follow below. Selecting a preset sets
        # defaults, it doesn't lock them.
        cfg.update({k: v for k, v in raw.items() if k not in REQUEST_KEYS})
        # A preset and no precision is the same request as --preset with no --prec, so it
        # gets the same weights, the card's default (the owner's decision, 2026-12-25):
        # it planned BF16 where the command line planned FP8. A blank "quant" names none;
        # one of the wrong type is left for validate_arch() to name.
        quant = raw.get("quant")
        if "bpp" not in raw and (quant is None or isinstance(quant, str) and not quant.strip()):
            cfg["bpp"], cfg["quant"] = PRECISIONS[default_precision(gpu)]
        # A width the JSON gave wins; with only a quantization named, validate_arch()
        # decides the width.
        if "bpp" in raw:
            cfg["bpp"] = raw["bpp"]
        cfg.update({
            "ctx": raw.get("ctx", 8192),
            "conc": raw.get("conc", 1), "n_gpu": raw.get("n_gpu", 1),
            "gpu": gpu, "nvlink": nvlink_for(gpu, raw.get("nvlink", True)),
            # Not request fields: both are whatever the chosen card is, and
            # perfKey selects the PERF constants the throughput math runs on.
            # Letting a JSON override it would mean another architecture's
            # MBU on this card — or constants on a card that has none.
            "vendor": gpu["vendor"],
            "perfKey": gpu["perfKey"],
            "kv_bpp": raw.get("kv_bpp", 2),
            # Whether hf_model below is the preset's own repo, which a JSON key can't
            # claim: a path the user gave is never replaced (prequantized_stand_in()).
            "model_from_preset": "hf_model" not in raw,
            # Same "raw wins" rule as everything else in this block — this
            # tool's origin story is an air-gapped deployment, and "pick a
            # preset, point it at my local weights" is the obvious thing to
            # write. Defaulting to the preset unconditionally silently served
            # a HuggingFace id that needs network access to resolve instead.
            "hf_model": raw.get("hf_model", pd["hf"]),
            "model_name": raw.get("model_name", pd["name"]),
        })
        return validate_arch(cfg)

    # No preset — cfg is built straight from the user's own JSON. Its keys
    # already use compute()'s names (params, layers, attn, ...), so unlike a
    # PRESETS entry there is nothing to rename: copy the config through and
    # layer the well-known defaults on top. A field the user sets that this
    # function has never heard of reaches compute() unchanged, same as above.
    cfg = dict(raw)
    for required in ("params", "layers", "kv_heads"):
        if required not in cfg:
            raise KeyError(required)
    cfg["gpu"] = gpu
    # The card's own, overwriting anything the JSON said — see the preset branch.
    cfg["vendor"] = gpu["vendor"]
    cfg["perfKey"] = gpu["perfKey"]
    cfg.setdefault("active", 100)
    cfg.setdefault("h_dim", 128)
    cfg.setdefault("shared_exp", 0)
    cfg.setdefault("ctx", 8192)
    cfg.setdefault("conc", 1)
    cfg.setdefault("n_gpu", 1)
    cfg["nvlink"] = nvlink_for(gpu, cfg.get("nvlink", True))
    cfg.setdefault("kv_bpp", 2)
    # No preset, so no preset's repo, whatever the JSON says.
    cfg["model_from_preset"] = False
    cfg.setdefault("hf_model", "/opt/models/YourModel")
    cfg.setdefault("model_name", f"{cfg['params']}B model")
    return validate_arch(cfg)


# What each --prec means: the weights' bytes per parameter, and the --quantization
# vLLM loads them with ("" for none). The command line takes these and nothing
# else: an unknown value, a typo included, used to be planned as AWQ 4-bit without
# a word.
PRECISIONS = {"bf16": (2, ""), "fp8": (1, "fp8"), "int4": (0.5, "awq"), "awq": (0.5, "awq"),
              "gptq": (0.5, "gptq"), "q4km": (0.63, "gguf"), "q6k": (0.82, "gguf"), "q8": (1.1, "gguf")}


def method_widths():
    """The width a method fixes on its own, derived from --prec's table: a method with
    one width there (fp8, awq, gptq) fixes it. GGUF has a width per level, and a method
    the table doesn't know has none the planner can vouch for."""
    widths = {}
    for bpp, quant in PRECISIONS.values():
        if quant:
            widths.setdefault(quant, set()).add(bpp)
    return {quant: next(iter(ws)) for quant, ws in widths.items() if len(ws) == 1}


# The quantizations vLLM v0.30.0 serves, per vendor, pinned with the image like the
# ROCm lines. NVIDIA takes every built-in method (QuantizationMethods in
# vllm/model_executor/layers/quantization/__init__.py; CUDA sets no allow-list), and AMD
# takes ROCm's allow-list (supported_quantization in vllm/platforms/rocm.py). Both take
# gguf, which vLLM serves through vllm-gguf-plugin. Any other name stops the printed
# command at startup, on the GPU server.
VLLM_QUANTIZATIONS = {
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
# vLLM's FP8 methods (the owner's decision, A3): their weights are one byte per
# parameter, so a JSON config naming one gets that width, another width contradicts it,
# and the FP8 refusal sees every one of them, not only "fp8".
FP8_METHODS = ("fp8", "fbgemm_fp8", "deepseek_v4_fp8", "fp8_per_tensor", "fp8_per_block", "fp8_per_channel",
               "mxfp8", "modelopt_mxfp8")
METHOD_WIDTH = {**method_widths(), **{method: 1 for method in FP8_METHODS}}


def gguf_widths():
    """The GGUF levels the report can name, with their bytes per parameter."""
    levels = sorted((bpp, label.split()[-1]) for bpp, label in PREC_LABELS.items() if label.startswith("GGUF"))
    return " (GGUF: " + ", ".join(f"{name} {bpp:g}" for bpp, name in levels) + ")"


def default_precision(gpu):
    """The precision when none is given, by --prec or by a JSON config that names a
    preset, which depends on the card: FP8, which vLLM v0.30.0
    loads from a preset's own checkpoint, quantizing BF16 weights as it loads them, or
    BF16 on a card it has no FP8 weight kernel for. It was AWQ, and a preset's repo is no AWQ checkpoint, so the
    default plan's command did not load (docs/research/fp8-on-load.md)."""
    return "bf16" if fp8_weights_blocked(gpu) else "fp8"


def from_cli_args(args):
    gpu = GPUS.get(args.gpu, GPUS[DEFAULT_GPU_KEY])
    # Resolved once the card is known; a --prec the user gave always wins.
    prec = default_precision(gpu) if args.prec is None else args.prec
    if prec not in PRECISIONS:
        raise ValueError(f"Unknown precision: {prec}. Available: {', '.join(PRECISIONS)}")
    preset = PRESETS.get(args.preset)
    if preset:
        cfg = arch_fields(preset)
        bpp, quant = PRECISIONS[prec]
        cfg.update({
            "bpp": bpp, "quant": quant,
            "ctx": args.ctx, "conc": args.conc,
            "n_gpu": args.ngpu, "gpu": gpu,
            "nvlink": nvlink_for(gpu, not args.no_nvlink),
            "vendor": gpu["vendor"],
            "perfKey": gpu["perfKey"],
            "kv_bpp": 1 if args.fp8_kv else 2,
            "hf_model": preset["hf"], "model_name": preset["name"], "model_from_preset": True,
        })
        # --prec fp8 on a card vLLM has no FP8 weight kernel for is refused, not planned.
        return refuse_fp8_where_vllm_cannot(cfg)
    else:
        raise ValueError(f"Unknown preset: {args.preset}. Available: {', '.join(PRESETS.keys())}")


def build_parser():
    """The command line, built where a test can read its defaults."""
    parser = argparse.ArgumentParser(description="Generate LLM VRAM Planning Report Card (PDF)")
    parser.add_argument("--json", help="Path to JSON config file")
    parser.add_argument("--preset", help=f"Model preset: {', '.join(PRESETS.keys())}")
    parser.add_argument("--gpu", default=DEFAULT_GPU_KEY, help=f"GPU: {', '.join(GPUS.keys())}")
    parser.add_argument("--ngpu", type=int, default=1, help="Number of GPUs")
    # No fixed default: from_cli_args() resolves it once the card is known.
    parser.add_argument("--prec", default=None, choices=list(PRECISIONS),
                        help=f"Precision: {', '.join(PRECISIONS)}. Default: fp8, or bf16 on a card "
                             f"vLLM has no FP8 weight kernel for")
    parser.add_argument("--fp8-kv", action="store_true", help="Use FP8 KV cache")
    parser.add_argument("--no-nvlink", action="store_true", help="PCIe only (no NVLink)")
    parser.add_argument("--ctx", type=int, default=8192, help="Context length")
    parser.add_argument("--conc", type=int, default=1, help="Concurrent requests")
    parser.add_argument("-o", "--output", default="llm-vram-report.pdf", help="Output PDF path")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    # A plan vLLM can't run as asked is refused on every path, with the reason and
    # exit status 2, and no PDF is written for it.
    try:
        if args.json:
            cfg = from_json(args.json)
        elif args.preset:
            cfg = from_cli_args(args)
        else:
            cfg = interactive_mode()
        refuse_fp8_where_vllm_cannot(cfg)
    except PlanRefused as refused:
        print(f"error: {refused}", file=sys.stderr)
        sys.exit(2)

    output = args.output
    report = ReportCard(cfg, output)
    path = report.generate()
    print(f"\nReport generated: {path}")
