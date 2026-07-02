# GLM union-expert-load counter

This is a llama.cpp scheduler callback for measuring MoE union expert load in GLM speculative/MTP experiments.

It records each evaluated `ffn_moe_topk-<layer>` tensor as one NDJSON forward with `n_positions = tensor.ne[1]`, and stores the number of distinct expert ids touched across those positions. The analyzer compares target-context single-token forwards against target-context verify forwards over the same layer set.

## Critical wiring rule

Attach this callback only to the target/main `llama_context_params`.

Do not attach it to the MTP drafter context. The MTP drafter is a separate `LLAMA_CONTEXT_TYPE_MTP` context with a different layer population, so mixing target and drafter callbacks makes the headline multiplier meaningless. `glm_union_counter_attach()` refuses `LLAMA_CONTEXT_TYPE_MTP`, and `glm_union_counter_cb_eval()` requires a real `glm_union_counter_state *` in `cb_eval_user_data`; null `user_data` records nothing.

`glm_union_counter_attach()` overwrites any existing `cparams.cb_eval` and `cparams.cb_eval_user_data`.

```cpp
#include "union_counter.h"

struct llama_context_params cparams = llama_context_default_params();

// This must be the target/main context params, not the MTP drafter params.
glm_union_counter_state * union_state = nullptr;
glm_union_counter_attach(&cparams, &union_state);

// Create and run the target llama_context with cparams as usual.

glm_union_counter_free(union_state);
```

Manual wiring is also valid, with the same target-only rule:

```cpp
glm_union_counter_state * union_state = glm_union_counter_new_from_env();
if (union_state) {
    cparams.cb_eval = glm_union_counter_cb_eval;
    cparams.cb_eval_user_data = union_state;
}
```

Every state writes a `state_id` field. If the same `GLM_UNION_LOG` path is opened more than once, later states write to a suffixed path such as `/tmp/glm_union.ndjson.state-2` instead of truncating the first log.

## Capture requirements

Use a single-slot run: `-np 1`. Continuous batching or multiple slots mix slots into `ne[1]` and inflate the measured union.

The log must include a short target-context baseline segment with speculation off so the `n_positions == 1` bucket contains the same main layers as the verify bucket. A pure speculative run can put MTP/nextn layers in `@1` and main layers in `@K`, which is not a union multiplier.

Verify forwards are selected by `n_positions`. The default analyzer bucket is `--k 2`, but some paths may report depth-2 verify as `n_draft + 1 == 3`; inspect the printed histogram and use `--k 3` when that is the actual verify bucket.

The analyzer skips `forward_index == 0` by default as warmup. Use `--include-warmup` only if you know the first record is real data.

## Running

```bash
export GLM_UNION_LOG=/tmp/glm_union.ndjson
./your-llama-harness ... -np 1 ...
python3 analyze_union.py /tmp/glm_union.ndjson --k 2
```

Each NDJSON record looks like:

```json
{"state_id":1,"forward_index":0,"n_positions":2,"layers":[{"layer_index":0,"n_expert_used":2,"distinct_experts":4,"host_offloaded":true}]}
```

The `host_offloaded` field is best-effort. The callback infers it by observing MoE expert matmul output nodes during the scheduler `ask=true` phase and checking the source expert weight buffer with `ggml_backend_buffer_is_host()`. If no residency field appears, `analyze_union.py` falls back to all layers.

## Analyzer behavior

`analyze_union.py` computes the headline only over layers present in both compared buckets:

```text
union_multiplier =
    mean(distinct_experts | n_positions == K, common layers only) /
    mean(distinct_experts | n_positions == 1, common layers only)
```

It prints:

- the `n_positions` record histogram,
- warnings for skipped warmup and differing layer sets,
- per-layer means and counts,
- an aggregate restricted to the common layer set.

The synthetic fixture is engineered to include one warmup record, one higher-index MTP/nextn-looking `@1` record, two target baseline records, and two target verify records. The expected common-layer result is:

```text
common layers = 0,1,2,3,4
mean@1 = 2.000
mean@2 = 3.800
union_multiplier = 1.900
```

This repository ships the tool and a verified analyzer fixture only. It does not ship a GLM-5.2 result; the actual hypothesis still needs a live target-context run on the target rig.
