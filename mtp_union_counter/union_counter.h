#ifndef GLM_UNION_COUNTER_H
#define GLM_UNION_COUNTER_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct glm_union_counter_state;

const char * glm_union_counter_env_var(void);
bool glm_union_counter_enabled(void);

// Opens GLM_UNION_LOG and returns a state object, or nullptr when the env var is
// unset or the file cannot be opened. Call glm_union_counter_free() to flush the
// final forward and release the file. Every opened state is tagged with a unique
// state_id in the NDJSON output; if the same env path is opened more than once,
// later states write to a suffixed path instead of truncating the first log.
struct glm_union_counter_state * glm_union_counter_new_from_env(void);
void glm_union_counter_flush(struct glm_union_counter_state * state);
void glm_union_counter_free(struct glm_union_counter_state * state);

// Public llama.cpp scheduler callback. Use as llama_context_params.cb_eval.
// cb_eval_user_data MUST be a glm_union_counter_state*. A null user_data pointer
// is treated as a wiring error and records nothing.
bool glm_union_counter_cb_eval(struct ggml_tensor * t, bool ask, void * user_data);

// Convenience helper: when GLM_UNION_LOG is set, install the callback into
// cparams and return the allocated state through out_state. When the env var is
// unset, leaves cparams untouched and stores nullptr in out_state.
//
// IMPORTANT: call this only on the target/main llama_context_params. Do not
// attach it to an MTP drafter context (LLAMA_CONTEXT_TYPE_MTP); the helper
// refuses that context type because MTP callbacks are a different layer
// population and corrupt the union comparison.
//
// This helper overwrites any existing cparams->cb_eval/cb_eval_user_data.
bool glm_union_counter_attach(struct llama_context_params * cparams, struct glm_union_counter_state ** out_state);

#ifdef __cplusplus
}
#endif

#endif // GLM_UNION_COUNTER_H
