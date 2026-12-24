# The model

Every formula the tool uses, why it has that shape, and where it breaks down.

If you only read one section, read [Two throughput numbers](#two-throughput-numbers) — conflating them is the most common error in capacity planning, and it was this tool's own biggest bug.

---

## 1. VRAM

Four components. Only the first two are arithmetic; the other two are heuristics.

```
total = weights + kv_cache + activations + overhead
```

### Weights

```
weights_bytes = params × bytes_per_param
```

Exact. `bytes_per_param` is 2 for BF16/FP16, 1 for FP8, ~0.5 for 4-bit.

The 4-bit figure is slightly optimistic. AWQ and GPTQ at group size 128 store 4 bits per weight plus one FP16 scale and one INT4 zero-point per group: `(4 × 128 + 16 + 4) / 128 / 8 ≈ 0.52` bytes. GGUF K-quants carry more metadata still, which is why `Q4_K_M` is listed at 0.63 rather than 0.5.

**For MoE, all experts are resident.** A 671B model with 5% active parameters still needs 671B worth of weights in VRAM. Only *compute* and *bandwidth* scale with the active fraction. Getting this backwards understates a DeepSeek deployment by 20×.

### KV cache — three regimes

This is where most calculators go wrong, and where the largest errors live.

**Standard (MHA / GQA)** — every layer caches a key and a value for every token:

```
kv_bytes = 2 × layers × kv_heads × head_dim × bytes_per_value × ctx
```

The `2` is K and V. `kv_heads` is *key-value* heads, not attention heads — GQA shares KV across query heads, which is the whole point of it. Llama 3 8B has 32 attention heads but only 8 KV heads, so this term is 4× smaller than MHA would be.

**Sliding-window (SWA)** — Gemma 3/4, Llama 4's "chunked attention". Layers alternate between local and global. Local layers only ever retain `window` tokens:

```
kv_bytes = 2 × kv_heads × head_dim × bytes × (L_local × min(ctx, window) + L_global × ctx)
```

Gemma 4 26B is 25 local layers at a 1024 window plus 5 global. At 128K context, charging all 30 layers as full attention overstates KV by about 5×. Below the window the two formulas agree exactly — the curve only bends once `ctx > window`.

**MLA (Multi-head Latent Attention)** — DeepSeek V2/V3/R1 compress K and V into a single latent vector per layer:

```
kv_bytes = layers × (kv_lora_rank + qk_rope_head_dim) × bytes × ctx
```

For DeepSeek V3 that is `61 × (512 + 64) = 61 × 576`. Note there is **no factor of 2** and **no head multiplier** — there is one latent, not a K/V pair per head. This is why DeepSeek serves 128K context on hardware that could not do it under GQA.

### Activations

```
activations = active_params × 2 bytes × 0.01
```

A flat 1% heuristic, floored at 0.1 GiB. Real activation memory depends on batch composition, chunked-prefill settings and the attention kernel. This is the least principled number in the tool; it is small enough relative to weights and KV that it rarely changes a verdict.

### Overhead

1.5 GiB per GPU for the CUDA context, plus 0.2–0.3 GiB per additional GPU for NCCL buffers: 0.3 over NVLink, 0.2 otherwise, and the notes print whichever one was charged. Also heuristic. Real CUDA context is roughly 0.3–0.8 GiB; the rest is headroom for allocator fragmentation and the framework itself.

On AMD cards the same two allowances stand in for the HIP runtime's context and RCCL's buffers, and the PDF says so. Neither figure has been measured on ROCm.

### Units: GiB, not GB

`nvidia-smi` reports an "80 GB" H100 as 81559 MiB — that is 79.6 GiB, or 85.5 × 10⁹ bytes. A card's marketing number behaves as GiB. Computing model memory in decimal GB and comparing it against that label mixes two units and makes every fit check ~7% pessimistic. Everything here is GiB (2³⁰ bytes).

---

## 2. Two throughput numbers

**These are different quantities and must never be compared to each other.** Published benchmarks almost always report the second; intuition almost always reaches for the first.

Decode is memory-bandwidth bound. Each step reads every active weight once, plus the KV cache of every sequence in the batch. With batch size B:

```
tok/s = (B × achieved_bandwidth) / (active_weight_bytes + B × kv_bytes_per_seq)
```

Both numbers fall out of this one formula:

- **B = 1** → single-stream decode. What one user feels. Roughly `bandwidth / weights`.
- **B = batch** → aggregate throughput. What the server delivers in total.

At B=1 the weight term dominates, so throughput is `bandwidth ÷ weight_bytes`. As B grows, that single weight read is amortised across the whole batch, so aggregate throughput climbs — until the `B × kv_bytes` term starts to dominate the denominator and it flattens out.

**This is why batch benchmarks land 50–100× above single-stream numbers.** An 8B model on an H100 does ~144 tok/s for one user and ~13,800 tok/s aggregate at a saturated batch. Neither is wrong. They answer different questions.

### Why the denominator matters

The `B × kv_bytes_per_seq` term is why long context destroys batch throughput. At 1K context an 8B model on an H100 fits hundreds of sequences and the weight read amortises beautifully. At 32K, KV traffic dominates and adding sequences stops helping. This is also why the tool caps batch by what KV cache can hold — you cannot batch sequences you cannot store.

### MBU — memory bandwidth utilisation

```
achieved_bandwidth = peak_bandwidth × MBU,   MBU = 0.70
```

Real decode kernels sustain roughly 60–80% of peak HBM bandwidth. Peak is a number from a spec sheet; nobody hits it. Omitting this factor makes single-user estimates about 2× optimistic — which is exactly what this tool did before the fix.

### The compute ceiling

Decode costs about 2 FLOPs per active parameter per token, so aggregate throughput cannot exceed:

```
ceiling = MFU_decode × peak_dense_FLOPS × compute_ratio / (2 × active_params),   MFU_decode = 0.35
```

This rarely binds for decode — for an 8B on H100 the raw ceiling is around 21,700 tok/s, and the tool reports 13,775 because the bandwidth roofline caps it first — but it stops the batch model growing without limit.

**`compute_ratio` is about the dtype the GEMM runs in, not the size of the weights.** The catalog's TFLOPS is dense BF16, which is the right rate only for a 16-bit GEMM. FP8 is W8A8 — real 8-bit tensor-core math — and every FP8-capable card here doubles: H100 SXM is 1,979 TFLOPS BF16 against 3,958 FP8 (dense 989.5 / 1979). So `compute_ratio` is 2.0 for FP8 on Ada, Hopper and Blackwell, and 1.0 otherwise.

It is gated on the card, not just the selection. Turing and Ampere have no FP8 tensor cores: vLLM's `fp8_marlin` will load FP8 weights there and the memory saving is real, but the kernel dequantizes to FP16 and the GEMM runs at the FP16 rate. Selecting FP8 on a T4 or an A100 therefore moves the bandwidth figures and not the compute ones, and the UI says so beside the two figures affected.

Before this was modelled, both compute figures ran on the BF16 number regardless of precision, so FP8 was **2× understated** on capable hardware — and TTFT worse than that, since prefill is pure compute with no bandwidth roofline to cap it. The figure labelled a ceiling was not one: real FP8 serving exceeded it.

**TFLOPS figures here are dense, not sparse.** NVIDIA datasheets headline the 2:4-structured-sparsity number: the H100 SXM's "1,979 teraFLOPS" carries a footnote reading *"With sparsity"*. LLM inference does not use structured sparsity, so the real dense figure is half that — 989.5. Using the headline number would overstate the ceiling 2×. This trips up a lot of secondary sources, and several web results during this project's research got it wrong. AMD prints both figures side by side — the MI300X's 1307.4 TFLOPS BF16 beside 2614.9 "with structured sparsity" — and the catalog's AMD rows take the dense one too. The MI250X's 383 TFLOPS is the whole two-GCD board, not one GCD, which the catalog stores as a board figure and divides by its two devices.

### TTFT is a different phase entirely

Prefill is **compute-bound**, not bandwidth-bound. The whole prompt is processed in one parallel pass:

```
ttft = 2 × active_params × prompt_tokens / (MFU_prefill × peak_FLOPS),   MFU_prefill = 0.45
```

Deriving TTFT from decode speed — as if tokens were generated one at a time during prefill — understates it by roughly 10×. That was another real bug here.

Prefill carries the same `compute_ratio` as the ceiling, and feels it more. The decode ceiling is one side of a `min()` against the bandwidth roofline, so correcting it often changes nothing; TTFT has no such cap, so on FP8-capable hardware it was a flat 2× overstatement for every FP8 configuration.

Prefill also gets its own utilisation figure. Decode's 0.35 exists because decode GEMMs have poor arithmetic intensity; prefill is the opposite case — one parallel pass over the whole prompt is dense GEMM work, and published dense-prefill utilisation sits around 40–55%. An earlier version reused 0.35 here, which made TTFT ~1.3× pessimistic. The same constant cannot describe both a bandwidth-starved GEMV and a dense GEMM.

---

## 3. Prefix caching

vLLM V1 enables automatic prefix caching by default (`--no-enable-prefix-caching` opts out). It has two effects, and most summaries only mention the first.

**Latency.** A cached prefix is not prefilled again, so warm TTFT covers only the uncached remainder. The first request still pays full price — quoting only the warm number flatters the system.

**Memory.** This is the one people miss. APC deduplicates the shared prefix across concurrent sequences: it is stored once, not once per request. Sixty-four users sharing an 8K system prompt on an 8B model recovers about 63 GiB of KV cache.

```
kv_total = shareable(prefix) + concurrency × (kv_per_seq − shareable(prefix))
```

**APC never changes decode speed.** It touches prefill only. "Prefix caching made generation faster" is the standard wrong summary — if someone says it, they have not read what it does.

**Under SWA, only global layers share.** Local layers hold a rolling window over the most recent tokens, so a system prompt at position 0 has already slid out of them. There is nothing left to share. Applying prefix dedup across all layers would overstate the saving on exactly the models where SWA matters most.

---

## 4. Parallelism

**Tensor parallel** splits weights, activations and KV cache across the TP ranks; each holds `1/TP`. CUDA context and NCCL buffers are replicated on every device, so total footprint across the cluster is *larger* than a single-device estimate of the same model.

**Data parallel splits nothing.** Each DP replica loads a full copy of the model and the replicas divide the *request stream* between them. That is the distinction the whole per-device breakdown turns on, and getting it wrong is what made this tool claim a 70B needed about 1 GiB per card across 128 devices:

| quantity | divided by | why |
|---|---|---|
| weights | `TP` | each replica holds a whole copy, sharded only inside itself |
| activations | `TP` | sized from the model, so it replicates with the model |
| KV cache | `TP × DP` | DP partitions requests, not the cache — the cluster-wide total is unchanged and still spreads over every device |
| CUDA context, NCCL buffers | not divided | already per-device |

Free KV cache is pooled cluster-wide: `(capacity × 0.9 − fixed per device) × devices`. Both operands are per-device figures scaled by the same count, so they have to move together — raising the weights divisor without following it through here silently doubles the free cache.

The cluster total is the same statement read the other way. Every device holds one share, and there are `devices` devices, so the cluster holds `devices ÷ divisor` whole copies of the model — `DP` for a dense model above one domain, and exactly one everywhere else. KV is counted once, because there is one cluster-wide cache however the model is laid out. The two views must reconcile, and the tool's test suite asserts that they do: the cluster total and the per-device breakdown summed across devices are allowed to differ only through the overhead term, where `total` charges `devices − 1` NCCL peer buffers while each device is given one. That single ~0.3 GiB asymmetry predates this model and is the only permitted gap. It matters beyond tidiness — the "Need N+ boards" recommendation divides the cluster total, so a cluster total that ignores replication under-buys hardware by the DP factor.

Above 8 GPUs the tool splits into TP × DP, because TP beyond a single NVLink domain crosses slower links. TP is the largest power of two that divides the device count, capped at 8; DP absorbs the rest. That split is a starting point, not an answer; the right topology depends on whether you are optimising latency or throughput. Above one domain the tool says so beside each figure the choice affects — the two decode numbers, TTFT, the parallelism tile and the executive view. Below nine devices it does not, and the interconnect factor there is exactly as unmeasured; this section is the only place that says so, which is a gap in the labelling and not in the model.

**Mixture-of-experts is held at `TP × DP`, on purpose.** Both engines emit `--enable-expert-parallel`, and under it vLLM shards two weight classes on two different axes: attention, embeddings and the dense/shared FFN shard `TP` ways, while the routed experts spread across all `TP × DP` ranks. No single divisor describes that, so an MoE keeps the old one rather than taking a wrong one in the expensive direction — a flat `/TP` puts DeepSeek-V3 671B at FP8 across 128 devices near 78 GiB/device against a modelled ~8.5, roughly 9× too much hardware, where leaving it is roughly 1.75× too little. Over-buying is not the safe kind of wrong. Seven of the sixteen presets are MoE, and each one says on screen, in the copy-paste summary and in the PDF that its weights figure is the optimistic one. Modelling the two weight classes separately is its own change.

**Interconnect.** One factor, keyed on the device count. NVLink costs ~15% against a single device, roughly independent of count — NVSwitch gives full bisection bandwidth. PCIe starts at ~45% for 2 devices and worsens about 5 points per doubling (50% at 4, 55% at 8, floored at 60%): decode all-reduces are small, so per-hop latency dominates and grows with the ring. The per-doubling step is a heuristic in the same class as MBU/MFU, and **nothing above 2 devices in this curve is measured.** TP is communication-heavy in a way the VRAM arithmetic does not show, so PCIe-only multi-GPU is worse than the memory numbers suggest.

**Infinity Fabric** — AMD's GPU-to-GPU link on its OAM platforms (`form: 'oam'` in the catalog) — is named as such on every surface, never as PCIe, and it has no curve of its own: nothing here measures it, so the arithmetic prices it like any other link that is not NVLink, NCCL buffers included. That choice has no visible effect today, because every OAM board in the catalog has no measured utilisation constants and so no throughput figure for the factor to scale.

Keying it on the device count rather than on `TP` is known to be wrong and is left alone deliberately. Splitting it into a `TP`-sized factor inside the domain and a `DP`-sized one across domains is the faithful reading of the emitted command — at `TP=1` there is genuinely no all-reduce to price — and it was tried and reverted. The reason is a second defect underneath: single-stream decode pools every device's bandwidth for one user's request, while under data parallelism that request runs on one replica. On nine PCIe devices the tool already reports about 4× the throughput the emitted command can deliver, and removing the all-reduce penalty doubled it rather than fixing it. The penalty is masking an error, not modelling a cost. Replica-scoping single-stream and TTFT is separate work; until it lands, this curve stays where it is.

**Not modelled:** pipeline parallel, multi-node topology beyond the assumed 8-device domain, expert placement beyond the `--enable-expert-parallel` flag. One consequence is visible in the UI: the "Layers per device" tile divides layers by the device count, which is pipeline-parallel arithmetic applied to a command that never emits pipeline parallelism. Under TP × DP every device holds a slice of every layer. That figure is wrong today; it is flagged in the tile and is separate work. So is the single-stream and TTFT scoping described above.

**How many boards you need is asked, not derived.** The "Need N+ boards" line used to divide the cluster total by one device's capacity, which is circular: buying boards changes the split, so the answer describes a machine that stops existing the moment you act on it — 15, then 25, then 42 on the same configuration. The tool now searches for the smallest board count whose own recomputed configuration fits, and where none does it says so rather than printing a number. `TP` is capped at 8, so for a dense model per-device residency has a floor that no board count reaches under; 123B at BF16 on a 16 GB card is under it at every count.

---

## 5. Hard questions

Worth being able to answer without hedging.

**"Your throughput number is way off from my benchmark."**
First question back: single-stream or aggregate? They differ by 50–100×. If aggregate, was the GPU saturated? The tool compares against benchmarks at full batch because that is how benchmarks are run. If it is still off, the roofline runs 1.1–2.5× optimistic against real batch serving — schedulers lose time that physics does not.

**"Why 70% MBU, 35% decode MFU and 45% prefill MFU?"**
Observed ranges, not derived constants. MBU for decode sits at 60–80% across published measurements; MFU for batched decode is lower than training's 40–50% because decode GEMMs have poor arithmetic intensity; prefill MFU is higher than decode's for the same reason in reverse — dense GEMMs over the whole prompt, with published utilisation around 40–55%. They are the three least defensible numbers in the model, which is why the README states them explicitly rather than burying them.

**"Why doesn't INT4 raise the compute ceiling, when FP8 does?"**
Because AWQ and GPTQ are W4A16: the weights are stored 4-bit and the kernel dequantizes them to FP16 before the GEMM, so the matrix multiply still runs at the 16-bit rate. Published measurements put the dequantization step at 40–80% of W4A16 latency, which makes 4-bit *slower* than FP16 in the compute-bound regime, not four times faster. The same is true of every GGUF level. FP8 is different in kind, not degree — W8A8 is genuine 8-bit tensor-core math.

Scaling the ceiling by `1 / bytes_per_param` is the intuitive version of this fix and it is wrong: it would hand AWQ a 4× compute ceiling it does not have. 4-bit's real win is memory traffic, and the model already books it — once — in the decode roofline's denominator.

**"Isn't a roofline just an upper bound?"**
The aggregate figure is, and the UI shows it with the lower range measured batches reach. Single-stream lands within 15% of the two measurements there are, because at B=1 decode is bandwidth-bound and there is less else to lose. It can land on either side of them: 70% MBU is a typical value, not a maximum, so the single-stream figure is an estimate rather than a ceiling. Aggregate runs optimistic because real scheduling, prefill interleaving and preemption are not modelled.

The UI also shows the inverse of that optimism as an observed band: 40–91% of the ceiling, which is the 1.1–2.5× figure turned upside down. The band is not a promise — it is the spread of the measured batch entries in `benchmarks/data.json` against their matching saturated estimates, and the test suite re-derives it from that data so the displayed constants cannot drift from the evidence.

Where that 15% comes from: both measurements are at 16K context, of Qwen3 8B and Qwen3 14B at Q4_K_XL ([Hardware Corner](https://www.hardware-corner.net/gpu-ranking-local-llm/)). The tool has no Q4_K_XL setting; Q4_K_M is the closest. The answer depends on what you assume about the model. Both rows use 8 KV heads, a head dimension of 128 and a BF16 KV cache, and the percentages are taken before the speeds are rounded:

| Assumed model | 8B, 104 tok/s measured | 14B, 69 tok/s measured |
|---|---|---|
| Real sizes: 8.19B with 36 layers, 14.77B with 40; Q4_K_M at 0.63 B/param | 93, 10% low | 59, 15% low |
| As the test suite scores them: 8B and 14B, 32 layers, 0.5 B/param | 115, 10% high | 77, 12% high |

The first row is the closer match to what was run. Earlier versions of this page said "within ~4%"; neither setup gives that.

Caveat on both rows: both single-stream entries in `benchmarks/data.json` (`8b-rtx4090-24`, `14b-rtx4090-24`) are llama.cpp numbers, not vLLM — their `note` fields say so. The agreement is evidence that the bandwidth roofline is roughly right about B=1 decode, which is limited by memory bandwidth in any engine. It is not evidence about vLLM specifically. Single-stream vLLM measurements are the most valuable contribution this dataset could receive.

**"Why is your KV cache smaller than every other calculator for Gemma?"**
Because Gemma 4 interleaves 25 sliding-window layers with 5 global ones. Most calculators charge all 30 as full attention. At 128K that is a 5× overstatement. The config.json is the authority: `layer_types` lists `sliding_attention` and `full_attention` per layer.

**"DeepSeek has 128 KV heads — why is your KV cache so small?"**
DeepSeek uses MLA. The `num_key_value_heads` field is there for config compatibility but the model does not cache per-head K and V; it caches one 576-dimensional latent per layer. Applying the GQA formula to it is not an approximation, it is the wrong formula.

**"Does quantising weights to INT4 shrink the KV cache?"**
No. Weight precision and KV precision are independent. `--kv-cache-dtype fp8` halves KV; `--quantization awq` does not touch it. At long context with high concurrency, KV frequently exceeds weights, so the KV dtype is the more consequential lever.

**"Can I just use the numbers straight for procurement?"**
VRAM, yes, with ~10% headroom — and do not plan to run at 99% utilisation. Throughput, no: use it to pick hardware, then benchmark the real workload before committing spend.

---

## 6. Verifying any of this

```bash
./tests/run.sh
```

51 assertions on the model math, plus a field-by-field diff between the JavaScript in `index.html` and the Python in `generate_report.py` — the model is implemented twice so that the web tool needs no backend and the PDF needs no browser, and the parity suite exists because those two copies silently drifted once already.

Architecture values in `MODEL_PRESETS` were read from each model's `config.json` on HuggingFace on 2026-07-27. If you think one is wrong, that file is the authority and a PR correcting it is welcome.
