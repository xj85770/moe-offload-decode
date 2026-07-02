#include "union_counter.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace {

constexpr const char * k_env_var = "GLM_UNION_LOG";
constexpr const char * k_topk_name = "ffn_moe_topk";
constexpr int64_t k_no_topk_warning_callbacks = 4096;

struct layer_record {
    int layer_index = -1;
    int64_t n_expert_used = 0;
    int64_t distinct_experts = 0;
    bool host_offloaded_known = false;
    bool host_offloaded = false;
};

bool parse_layered_name(const char * name, const char * stem, int * layer_index) {
    if (!name || !stem || !layer_index) {
        return false;
    }

    const size_t n = std::strlen(stem);
    if (std::strncmp(name, stem, n) != 0) {
        return false;
    }

    if (name[n] == '\0') {
        *layer_index = -1;
        return true;
    }

    if (name[n] != '-') {
        return false;
    }

    char * end = nullptr;
    const long parsed = std::strtol(name + n + 1, &end, 10);
    if (end == name + n + 1 || *end != '\0') {
        return false;
    }

    *layer_index = static_cast<int>(parsed);
    return true;
}

bool parse_topk_name(const char * name, int * layer_index) {
    return parse_layered_name(name, k_topk_name, layer_index);
}

bool parse_expert_output_name(const char * name, int * layer_index) {
    static constexpr const char * k_stems[] = {
        "ffn_moe_gate_up",
        "ffn_moe_up",
        "ffn_moe_gate",
        "ffn_moe_down",
    };

    for (const char * stem : k_stems) {
        if (parse_layered_name(name, stem, layer_index)) {
            return true;
        }
    }

    return false;
}

struct log_target {
    uint64_t state_id = 0;
    std::string path;
    bool reused_path = false;
};

log_target resolve_log_target(const char * path) {
    static std::mutex mu;
    static uint64_t next_state_id = 1;
    static std::map<std::string, uint64_t> opened_by_base_path;

    std::lock_guard<std::mutex> lock(mu);

    const std::string base_path(path ? path : "");
    const uint64_t state_id = next_state_id++;
    const uint64_t previous_opens = opened_by_base_path[base_path]++;

    log_target target;
    target.state_id = state_id;
    target.reused_path = previous_opens > 0;
    target.path = target.reused_path ? base_path + ".state-" + std::to_string(state_id) : base_path;
    return target;
}

void warn_missing_state_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        std::fprintf(stderr,
                "glm_union_counter: cb_eval called without glm_union_counter_state user_data; "
                "ignoring callbacks. Attach explicitly to the target context only.\n");
    });
}

} // namespace

struct glm_union_counter_state {
    explicit glm_union_counter_state(const char * path) :
        target(resolve_log_target(path)),
        out(target.path, std::ios::out | std::ios::trunc) {
        if (target.reused_path) {
            std::fprintf(stderr,
                    "glm_union_counter: GLM_UNION_LOG path was opened more than once; "
                    "state %llu is writing to '%s' instead of truncating the original path\n",
                    static_cast<unsigned long long>(target.state_id),
                    target.path.c_str());
        }
    }

    ~glm_union_counter_state() {
        flush_forward_locked();
    }

    bool ok() const {
        return out.good();
    }

    void add_topk_layer(const struct ggml_tensor * t, int layer_index, int64_t distinct_experts) {
        const int64_t n_expert_used = t->ne[0];
        const int64_t n_positions = t->ne[1];

        std::lock_guard<std::mutex> lock(mu);

        if (!has_forward) {
            start_forward(n_positions);
        } else if (is_forward_boundary(layer_index, n_positions)) {
            flush_forward_locked();
            start_forward(n_positions);
        }

        layer_record rec;
        rec.layer_index = layer_index;
        rec.n_expert_used = n_expert_used;
        rec.distinct_experts = distinct_experts;
        layers.push_back(rec);

        last_layer_index = layer_index;
    }

    void note_expert_weight(int layer_index, bool is_host) {
        std::lock_guard<std::mutex> lock(mu);

        for (layer_record & rec : layers) {
            if (rec.layer_index == layer_index) {
                rec.host_offloaded_known = true;
                rec.host_offloaded = rec.host_offloaded || is_host;
                return;
            }
        }
    }

    void note_callback_name(bool is_topk) {
        std::lock_guard<std::mutex> lock(mu);

        ++callback_names_seen;
        if (is_topk) {
            ++topk_name_matches;
        }

        if (!warned_no_topk && callback_names_seen >= k_no_topk_warning_callbacks && topk_name_matches == 0) {
            warned_no_topk = true;
            std::fprintf(stderr,
                    "glm_union_counter: state %llu saw %lld callback tensor names but no '%s' tensors; "
                    "check graph names or model architecture\n",
                    static_cast<unsigned long long>(target.state_id),
                    static_cast<long long>(callback_names_seen),
                    k_topk_name);
        }
    }

    void flush() {
        std::lock_guard<std::mutex> lock(mu);
        flush_forward_locked();
    }

private:
    void start_forward(int64_t n_positions) {
        has_forward = true;
        current_n_positions = n_positions;
        last_layer_index = -1;
        layers.clear();
    }

    bool is_forward_boundary(int layer_index, int64_t n_positions) const {
        if (n_positions != current_n_positions) {
            return true;
        }

        if (layer_index >= 0 && last_layer_index >= 0 && layer_index <= last_layer_index) {
            return true;
        }

        return false;
    }

    void flush_forward_locked() {
        if (!has_forward || layers.empty() || !out.good()) {
            has_forward = false;
            layers.clear();
            return;
        }

        out << "{\"state_id\":" << target.state_id
            << ",\"forward_index\":" << forward_index
            << ",\"n_positions\":" << current_n_positions
            << ",\"layers\":[";

        for (size_t i = 0; i < layers.size(); ++i) {
            const layer_record & rec = layers[i];
            if (i != 0) {
                out << ',';
            }

            out << "{\"layer_index\":" << rec.layer_index
                << ",\"n_expert_used\":" << rec.n_expert_used
                << ",\"distinct_experts\":" << rec.distinct_experts;

            if (rec.host_offloaded_known) {
                out << ",\"host_offloaded\":" << (rec.host_offloaded ? "true" : "false");
            }

            out << '}';
        }

        out << "]}\n";
        out.flush();

        ++forward_index;
        has_forward = false;
        layers.clear();
    }

    std::mutex mu;
    log_target target;
    std::ofstream out;
    int64_t forward_index = 0;
    int64_t current_n_positions = 0;
    int last_layer_index = -1;
    bool has_forward = false;
    int64_t callback_names_seen = 0;
    int64_t topk_name_matches = 0;
    bool warned_no_topk = false;
    std::vector<layer_record> layers;
};

namespace {

glm_union_counter_state * make_state_from_env() {
    const char * path = std::getenv(k_env_var);
    if (!path || path[0] == '\0') {
        return nullptr;
    }

    glm_union_counter_state * state = new (std::nothrow) glm_union_counter_state(path);
    if (!state || !state->ok()) {
        delete state;
        return nullptr;
    }

    return state;
}

glm_union_counter_state * callback_state(void * user_data) {
    if (!user_data) {
        warn_missing_state_once();
        return nullptr;
    }

    return static_cast<glm_union_counter_state *>(user_data);
}

void note_expert_residency(glm_union_counter_state * state, const struct ggml_tensor * t) {
    if (!state || !t) {
        return;
    }

    int layer_index = -1;
    if (!parse_expert_output_name(t->name, &layer_index)) {
        return;
    }

    const struct ggml_tensor * weight = t->src[0];
    if (!weight || !weight->buffer) {
        return;
    }

    state->note_expert_weight(layer_index, ggml_backend_buffer_is_host(weight->buffer));
}

int64_t count_distinct_i32(const struct ggml_tensor * t) {
    const int64_t n_expert_used = t->ne[0];
    const int64_t n_positions = t->ne[1];
    if (n_expert_used <= 0 || n_positions <= 0 || t->type != GGML_TYPE_I32 || !t->buffer) {
        return 0;
    }

    const size_t n_bytes = ggml_nbytes(t);
    if (n_bytes == 0) {
        return 0;
    }

    std::vector<uint8_t> owned;
    const uint8_t * data = nullptr;

    const bool is_host = ggml_backend_buffer_is_host(t->buffer);
    if (is_host && t->data) {
        data = static_cast<const uint8_t *>(t->data);
    } else {
        owned.resize(n_bytes);
        ggml_backend_tensor_get(t, owned.data(), 0, n_bytes);
        data = owned.data();
    }

    std::vector<int32_t> ids;
    ids.reserve(static_cast<size_t>(n_expert_used * n_positions));

    for (int64_t pos = 0; pos < n_positions; ++pos) {
        for (int64_t k = 0; k < n_expert_used; ++k) {
            const size_t offset = static_cast<size_t>(pos) * t->nb[1] + static_cast<size_t>(k) * t->nb[0];
            if (offset + sizeof(int32_t) > n_bytes) {
                continue;
            }

            int32_t id = 0;
            std::memcpy(&id, data + offset, sizeof(id));
            ids.push_back(id);
        }
    }

    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return static_cast<int64_t>(ids.size());
}

} // namespace

extern "C" const char * glm_union_counter_env_var(void) {
    return k_env_var;
}

extern "C" bool glm_union_counter_enabled(void) {
    const char * path = std::getenv(k_env_var);
    return path && path[0] != '\0';
}

extern "C" glm_union_counter_state * glm_union_counter_new_from_env(void) {
    return make_state_from_env();
}

extern "C" void glm_union_counter_flush(glm_union_counter_state * state) {
    if (state) {
        state->flush();
    }
}

extern "C" void glm_union_counter_free(glm_union_counter_state * state) {
    delete state;
}

extern "C" bool glm_union_counter_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    glm_union_counter_state * state = callback_state(user_data);
    if (!state || !t) {
        return ask ? false : true;
    }

    int layer_index = -1;
    const bool is_topk = parse_topk_name(t->name, &layer_index);

    if (ask) {
        state->note_callback_name(is_topk);

        if (!is_topk) {
            note_expert_residency(state, t);
        }

        return is_topk;
    }

    if (!is_topk) {
        return true;
    }

    const int64_t distinct = count_distinct_i32(t);
    state->add_topk_layer(t, layer_index, distinct);
    return true;
}

extern "C" bool glm_union_counter_attach(struct llama_context_params * cparams, glm_union_counter_state ** out_state) {
    if (out_state) {
        *out_state = nullptr;
    }

    if (!cparams || !glm_union_counter_enabled()) {
        return false;
    }

    if (cparams->ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        std::fprintf(stderr,
                "glm_union_counter: refusing to attach to LLAMA_CONTEXT_TYPE_MTP drafter; "
                "attach only to the target/main context\n");
        return false;
    }

    glm_union_counter_state * state = glm_union_counter_new_from_env();
    if (!state) {
        return false;
    }

    cparams->cb_eval = glm_union_counter_cb_eval;
    cparams->cb_eval_user_data = state;

    if (out_state) {
        *out_state = state;
    }

    return true;
}
