# MoE offload decode speedups (GLM-5.2)

Notes and a measurement tool for speeding up **single-stream decode** of large MoE models
(GLM-5.2, UD-Q2 quant class) on a rig where the routed experts do not fit in VRAM and the
overflow is offloaded to host RAM and dequantized by the CPU every token.

These are observations built on top of the public **[glm52-speedup](https://github.com/hikarioyama/glm52-speedup)**
write-up, from a lab running the same model on different hardware (2x Apple M5 Max, Metal,
unified memory). That write-up did the hard measurement work and left an open "got a trick?"
hunt; this repo tries to answer parts of it.

Ground rules held throughout:

- Every claim is grounded in the **published** numbers from that write-up. Per-rig t/s figures
  for the reference machine (2x RTX PRO 6000 Blackwell + Threadripper 9965WX, 24-core Zen5,
  125 GB RAM) are **arithmetic on the published breakdown, not our measurements** - we do not
  own that hardware.
- Nothing here repeats the documented dismissed list (X1-X5, cross-layer prefetch,
  overlapped-copy, fusion re-enable, `-ub 64`, coalesce).
- Where we could only measure on our own (very different) rig, it is flagged as a comparison
  point, never as a claim about the Blackwell box.
- Honest-null is fine. If a claim does not survive measurement, kill it. The tool in
  `mtp_union_counter/` exists to do exactly that.

The reference bottleneck, restated so the ranking is legible: on that machine, **~29.5 ms =
74% of decode is CPU dequant of ~19 host-offloaded MoE layers' Q2_K/Q3_K experts.** Each idea
is ranked by how directly it attacks that term x confidence x distance from the dismissed list.

One caveat worth knowing going in: the source write-up's own documents disagree on whether
that 74% term is compute-bound (README/spec), bandwidth-bound (PLAN_A, where an AVX-512
widening gave 0% end-to-end), or CPU<->GPU-serialization-bound (FINDINGS_K2, 78% cudaSync
spin). The strongest ideas below (expert-count reduction, the union metric) win regardless of
which diagnosis is correct; the bandwidth-contingent one (#3) is hedged behind a measurement.

---

## 1. The lead: the K=2 depth-2 negative is a union-expert-load effect, and accept-length is the wrong metric

This is not a speed lever. It is a predictive law that appears to explain the
`FINDINGS_K2_CHAIN` result from that write-up's own constants, and it bounds how deep MTP
speculative decode can ever pay on an offload rig.

The reported cost law was `per-forward ~= 18 + 20*N ms` (N = verify columns), with the
conclusion that N=2 (K=1) is optimal and depth-2 is dead. The mechanism behind the
un-amortizable `20 ms/column`: **one verify forward that processes K token positions must
dequant the *union* of experts selected across all K positions.** On a near-uniform router
that union is much larger than one position's top-8.

Using the reported adjacent-layer overlap of **o = 0.125**, the union at 2 positions is about
**1.9x** the distinct experts of a single-token forward (an overlap model gives 1.875x, an
occupancy model on 256-choose-top8 gives 1.94x; they agree). So each extra verify column
costs ~1.9x the *dequant* work - which is the 74% term - while accepted tokens grow
sub-linearly and are hard-capped at K. Depth-2 (3 columns) therefore carries roughly a +39%
verify tax it cannot recover against a ceiling of 3 accepted tokens. That is the sign flip,
derived rather than measured-after-the-fact.

Consequences:

- The right metric for MoE speculative decode is **accepted-tokens-per-distinct-offloaded-expert
  (per byte read)**, not mean accept-length. Accept-length overstates the win because it
  ignores the union tax on the verify forward.
- Draft-depth stop-rule: stop deepening when marginal accepted-tokens / marginal union-bytes
  drops below 1. On the reference rig that is already at depth-1.

**Honesty caveat:** the 1.9x uses the *adjacent-layer* overlap as a proxy for same-layer
token-to-token overlap. The *direction* is certain; the *magnitude* is not until measured on
the actual box. If the real multiplier is ~1.3x, depth-2 is merely marginal rather than
clearly negative. That is exactly what `mtp_union_counter` measures.

Cross-rig data point (comparison, not proof for the Blackwell rig): on our 2x M5 Max, real
GLM-5.2, MTP spec decode at draft-n=4 came in at **-12.6%** vs the non-spec f16 baseline
(14.56 vs 16.67 t/s), cold-verified. Ours is bandwidth-bound where the reference is
compute-bound, but the union still has to be *dequantized*, and dequant is the 74% term, so
the tax lands on the exact bottleneck.

---

## 2. The concrete win: reduce active experts (top-8 -> top-6/5), gated on quality

This attacks the 74% term head-on and is a one-flag, load-time change. It is a categorically
different axis from X1: **X1 drops bits on all experts; this cuts the expert count while
keeping UD-Q2_K_XL bit-identical.**

Arithmetic on the published breakdown: the CPU term scales with active-expert bytes read.
top-8 -> top-5 (the shared expert stays) is ~33% fewer expert reads, so 29.5 ms -> ~19.7 ms,
total ~32.1 ms, **~31.2 t/s (+24.7%)**. top-6 is ~28.3 t/s (+13%, not +16% - the GPU 7.6 ms
and cross-backend 4.8 ms terms do not shrink, so do not scale the whole token).

Flag and two gotchas:

- `--override-kv <arch>.expert_used_count=int:5`. **Confirm the GGUF arch string first with
  gguf-dump** - the family is `glm-dsa` (LLM_ARCH_GLM_DSA), not `glm5moe`; a mismatched key
  fails silently. Verify the load log prints `n_expert_used = 5`.
- Warmup forces all 256 experts (`cparams.warmup ? n_expert : n_expert_used`), so benchmark
  steady-state decode only.

**This is a hypothesis to gate, not a delivered result.** GLM-5.2 is top-8 *trained*, and
near-uniform routing means ranks 6-8 carry non-trivial mass, so forcing top-5 is
off-distribution. Sweep k in {7,6,5}, measure wikitext PPL delta plus real coding/agent-task
retention, adopt the smallest k that passes. **top-7 (~+4%) is the safe floor** if 5/6 fail.
Our comparison point: on our 2-box, top-7 ran at 17.3 t/s with fully coherent output (vs 15.6
baseline, ~+11%); top-6 we could not validate (harness failure, not a proven quality
failure). Our quality evidence here is thin (coherence eyeballs, not a retention suite), so
treat it as a lever + mechanism and let the gate decide.

Stacks with MTP (orthogonal: it cuts per-forward cost, not the draft). For the per-layer
version (LExI proper, arXiv:2509.02753), the rig-specific gift is to concentrate all
k-aggression on the ~19 *host-offloaded* layers and spend zero quality budget on the
GPU-resident ones. On our Metal rig this family caps around +20% because expert-FFN is only
~29% of decode; on the reference rig it is 74%, so the identical byte-cut is worth ~2.5x more.
Which 19 layers get offloaded is itself a lever: align the offload set with the most
k-tolerant layers.

---

## 3. Answering the "beat 1.25x on Zen5" ask: requantize only the cold host slab to Q4_0 (or IQ4_NL), not the same Q2_K kernel

X5 was widening the *same* Q2_K/Q3_K dequant kernel, which double-pumps on Zen5 to a ~1.25x
ceiling. This is different: keep Q2_K everywhere else and change only the **format of the
host-resident cold slab** so a genuinely different instruction runs.

Verified in the llama.cpp tree (`ggml/src/ggml-cpu/arch/x86/repack.cpp`):
`gemv_q4_b32_8x8_q8_0_lut_avx` (line 522) applies one fp scale per 32-block *after* the int32
accumulation via `_mm512_dpbusd_epi32` (line 125) - exactly the "no horizontal add every 16
elements" property the ask names. The Q2_K kernel `ggml_gemv_q2_K_8x8_q8_K` (line 1713)
applies per-16-element scales *inside* the accumulation (maddubs). File-wide the split is
stark: 374 maddubs vs 3 dpbusd. The format choice *is* the lever.

Why this is not X5: on Zen5 dpbusd double-pumps exactly like maddubs, so it is **not faster
per cycle** (that finding stands). The win is instruction *count* - one dpbusd replaces
maddubs + madd_epi16 + the per-16 scale-mul and deletes the scale-forced horizontal add -
which converts the cold-expert sub-term from compute-bound toward bandwidth-bound, where
there is headroom. Do not pitch it as "dpbusd is faster" or X5 correctly rebuts it.

Honest numbers (revised down from a first, over-optimistic estimate): 1.75 GB/token at Q2
becomes ~3.0 GB at Q4_0; at 152 GB/s STREAM the bandwidth floor is ~21-28 ms realistic, so
best case 29.5 ms -> ~21-25 ms = **+13-27% e2e (~28-32 t/s)**, stacks with MTP. Not a collapse
to ~5 ms.

**Microbench the break-even first.** Current effective host bandwidth is 1.75 GB / 29.5 ms
~= 59 GB/s; at 1.71x more bytes the dpbusd gemv must sustain >~101 GB/s (66% of triad) on 24
cores to win at all. Decide with a standalone microbench on the 2048x6144 expert shapes
before touching a repack.

Three gates: (a) **offline** requantize the ~19 host layers to true `GGML_TYPE_Q4_0` - a
runtime repack of Q2_K routes to the maddubs kernel (= X5 again, repack.cpp:4627); (b) confirm
the build has AVX-512-VNNI / AVX512VL or the LUT path falls back to maddubs; (c) perf/vtune
the actual `gemv_q4_b32_8x8_q8_0_lut_avx` symbol to prove dispatch, and PPL-gate the result.

RAM budget (measure, do not promise): cold slab ~= 19/76 x 222 GB ~= 55.5 GB at Q2 -> ~92-95
GB at Q4_0, leaving ~22-30 GB of 125 GB for KV + activations + runtime. Marginal, not
comfortable. Convert host layers incrementally and keep mmap. **If the Q4_0 PPL gate fails,
use IQ4_NL** - it shares the identical LUT-dpbusd gemv (line 1692) at ~the same size with a
nonlinear grid, likely better fidelity when requantizing from asymmetric Q2_K.

Trap to avoid: Q5_K/Q6_K stay maddubs+madd_epi16 (all K-quants do), so they spend bandwidth
*and* stay compute-bound. The dpbusd-eligible set is {Q4_0, IQ4_NL, MXFP4, Q8_0}; Q8_0
overflows RAM (~136 GB). So Q4_0 is the simplest fits-and-dpbusd point, IQ4_NL its
higher-accuracy sibling. Q4_K is the sneaky one: it fits and looks quality-friendly, but its
8x8 repack gemv is maddubs-only.

---

## Shorter follow-on notes

**4. q8_0 KV x MTP is an untested interaction.** q8_0 KV landed as a bandwidth win before MTP
was wired. The known spec-decode collapse in llama.cpp (#15039) is at q4_0 *draft* cache;
target-side 8-bit holds acceptance within ~0.2pp of FP16, so q8_0 is not the hazard it first
looks like. The residual real lesson: acceptance is a poor early-warning signal for KV-quant
quality damage, and GLM-5.2's MLA (1 KV head, compressed latent) at q8_0 with MTP is genuinely
untested. Worth a 5-minute A/B of accept-length at f16 vs q8_0 KV before trusting a stacked
MTP win.

**5. DSA indexer tensors are loaded-but-unread, but it is a small win.** In the glm-dsa source
the indexer tensors (indexer_k_norm/_b, indexer_proj, indexer_attn_k, indexer_attn_q_b) are
created TENSOR_NOT_REQUIRED and dense-MLA decode never reads them. Freeing them is ~1.1-2.2 GB
total (gguf-dump to see fp16 vs q8), ~0.68 of one resident expert layer -> ~+0.3-0.8 t/s. Do
it with an `-ot` regex forcing them to host/CPU (reversible, zero decode cost since never
read), not GGUF surgery (irreversible, and it forecloses the future long-context indexer path
#23346). Only worth it stacked under #2/#3 as free headroom.

**7. Offline x8 repack of the cold slab (bit-exact).** Interleaving lets one SIMD pass unpack
8 experts' 2-bit lanes at once, amortizing the mask/shift/maddubs op-count across 8 output
columns even at nr=1. Note: the x8 layout does *not* feed a dpbusd path on the *decode* kernel
(`ggml_gemv_q2_K_8x8_q8_K` at 1713 is AVX2/maddubs; the dpbusd Q2_K lives only in the *prefill*
GEMM at 3526), so at batch=1 the payoff is single-digit percent on the unpack sub-term. Also
there are zero IQ2/IQ1/IQ3 repack targets, and UD-Q2_K_XL is mixed-type, so gguf-dump and count
what fraction of the offloaded ffn_*_exps are literally Q2_K before believing any slab-wide
number. Orthogonal to #3, so it can stack, but lower-leverage.

**9. MTP de-dup / correctness pointer.** We independently wired glm-dsa nextn (blk.78) MTP
self-spec into llama.cpp too (composed from the qwen MTP scaffold + deepseek2 MLA attention +
GLM MoE, plus a bounds-bug fix). This is not a new capability - the glm52-speedup fork already
has working MTP - just a second independent implementation to diff for correctness, and a
heads-up: re-quantizing GLM-5.2 with MTP tensors on a tree predating the merged upstream PR
#24986 ("quant: fix quantizing MoE with MTP", n_layer vs n_layer_all) hits a bad-layer abort.
Worth checking the base commit before any requant run.

---

## The tool: measure the union tax on your own rig

`mtp_union_counter/` is a small, self-contained instrument that turns the #1 hypothesis into a
measurement you can run yourself. It attaches through the public llama.cpp API
(`llama_context_params.cb_eval`), so it needs **no core patch** and works under
llama-cli / llama-server / llama-completion on any backend. It reads the `ffn_moe_topk`
selected-experts tensor per forward, dedups the ids across the forward's token positions, and
logs per-forward NDJSON; a stdlib Python analyzer computes the union multiplier.

See `mtp_union_counter/README.md` for wiring. The load-bearing usage rules:

- Attach it to the **target/main** context only, never the MTP drafter context
  (`LLAMA_CONTEXT_TYPE_MTP`) - the drafter is a different layer population and would corrupt
  the comparison. The `attach()` helper refuses the drafter context for you.
- Run single-slot (`-np 1`); continuous batching mixes sequences into one forward and inflates
  the union.
- Include a short **speculation-off baseline** segment so the n_positions==1 bucket contains
  the same main layers as the n_positions==2 verify forwards. The analyzer restricts the
  headline to the layer intersection and warns loudly if the sets differ.
- Pick the verify bucket K from the printed n_positions histogram (a depth-2 verify may be 3
  positions, not 2).

Result reading: ~1.0x means the union tax is imaginary and #1 is a null (please report it).
~1.3x means depth-2 is marginal. ~1.9x means the depth-2 negative is explained - keep depth-1
MTP and spend the rest on the 74% term (#2, #3). The analyzer ships verified against a
synthetic fixture; the real GLM conclusion needs one live run.

---

## Honest limits

- We do not own the reference hardware. Every per-rig t/s figure is arithmetic on the published
  breakdown. The verify-symbol dispatch (#3), the union multiplier (#1), the reduced-k quality
  (#2), and the repack coverage (#7) all need a run on the actual box before belief.
- Our reduced-k quality evidence is thin (coherence eyeballs, not a retention suite). #2 ships
  as a lever + mechanism, with the quality gate as a mandatory step.
- Our own MTP is net-negative on our 2-box rig. We distrust our own accept-length metric, which
  is exactly why the union metric (#1) exists.
- The idea of MTP and note #9 are redundant with existing published work; we add cross-check
  and de-dup value there, nothing more.

Contributions and corrections welcome. If you measure the union multiplier and it comes back
~1.0, we would genuinely like to know - it would mean the mental model here is wrong.

## License

Public domain (Unlicense). Do whatever you want with it.
