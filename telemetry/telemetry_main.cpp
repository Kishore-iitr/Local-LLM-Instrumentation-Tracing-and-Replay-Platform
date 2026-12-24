#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <unordered_map>
#include <cctype>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>

static std::string json_escape(const std::string& s) {
    std::string escaped;
    for (char c : s) {
        if (c == '\\') escaped += "\\\\";
        else if (c == '"')  escaped += "\\\"";
        else if (c == '\n') escaped += "\\n";
        else if (c == '\r') escaped += "\\r";
        else if (c == '\t') escaped += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20) {
            // other control characters would break the one-JSON-object-per-line protocol
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
            escaped += buf;
        }
        else escaped += c;
    }
    return escaped;
}

static int parse_layer_id(const std::string& name) {
    size_t pos = name.find("blk.");
    if (pos != std::string::npos) {
        size_t dot = name.find(".", pos + 4);
        if (dot != std::string::npos) {
            try { return std::stoi(name.substr(pos + 4, dot - pos - 4)); }
            catch (...) {}
        }
    }
    const char* patterns[] = {"l_out-", "ffn_inp-", "ffn_out-", "attn_out-",
                              "attn_scores-", "norm_out-", "attn_norm-", "ffn_norm-"};
    for (const char* pat : patterns) {
        size_t p = name.rfind(pat);
        if (p != std::string::npos) {
            size_t start = p + strlen(pat);
            if (start < name.size() && isdigit(name[start])) {
                size_t end = start;
                while (end < name.size() && isdigit(name[end])) ++end;
                try { return std::stoi(name.substr(start, end - start)); }
                catch (...) {}
            }
        }
    }
    return -1;
}

static std::string detect_layer_type(const std::string& name) {
    if (name.find("attn") != std::string::npos) return "Attn";
    if (name.find("ffn") != std::string::npos || name.find("mlp") != std::string::npos) return "MLP";
    if (name.find("norm") != std::string::npos) return "Norm";
    if (name.find("l_out") != std::string::npos) return "Block";
    return "";
}

static std::unordered_map<std::string, std::chrono::steady_clock::time_point> node_timers;
static int current_layer_id = -1;
static std::string current_layer_type;
static std::vector<std::string> g_prompt_tokens;

// Trace level, chosen with `--trace off|timing|full` (stripped before llama.cpp parses argv).
//   off    : no eval callback at all (baseline for the overhead measurement)
//   timing : per-node latency events only, no tensor copies
//   full   : latency + tensor stats + anomaly checks + attention capture (original behaviour)
enum class TraceMode { Off, Timing, Full };
static TraceMode g_trace = TraceMode::Full;

static const char* trace_name(TraceMode m) {
    return m == TraceMode::Off ? "off" : (m == TraceMode::Timing ? "timing" : "full");
}

static bool telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
    (void)user_data;
    if (!t) return true;
    std::string name = (t->name[0] != '\0') ? t->name : "";

    int lid = parse_layer_id(name);
    std::string ltype = detect_layer_type(name);
    if (lid != -1 && !ltype.empty()) {
        current_layer_id = lid;
        current_layer_type = ltype;
    }
    int effective_layer = lid != -1 ? lid : current_layer_id;
    std::string effective_type = ltype.empty() ? current_layer_type : ltype;

    if (ask) {
        if (!name.empty()) node_timers[name] = std::chrono::steady_clock::now();
        return true;
    }

    auto end = std::chrono::steady_clock::now();
    float latency = 0.0f;
    auto it = node_timers.find(name);
    if (it != node_timers.end()) {
        latency = std::chrono::duration<float, std::milli>(end - it->second).count();
        node_timers.erase(it);
    }

    if (effective_layer != -1 && (effective_type == "Attn" || effective_type == "MLP" || effective_type == "Norm" || effective_type == "Block")) {
        std::cout << "{\"type\":\"latency\",\"layer_id\":" << effective_layer
                  << ",\"layer_type\":\"" << effective_type
                  << "\",\"latency_ms\":" << std::fixed << std::setprecision(3) << latency
                  << ",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
    }

    if (g_trace == TraceMode::Timing) return true;

    size_t n = ggml_nelements(t);
    if (n == 0) return true;
    std::vector<float> data(n, 0.0f);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, data.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<uint16_t> half(n);
        ggml_backend_tensor_get(t, half.data(), 0, n * sizeof(uint16_t));
        for (size_t i = 0; i < n; ++i) data[i] = ggml_fp16_to_fp32(half[i]);
    } else {
        return true;
    }

    double sum = 0.0, min_val = data[0], max_val = data[0];
    size_t zeros = 0, finite = 0;
    bool nan_found = false, inf_found = false;
    for (size_t i = 0; i < n; ++i) {
        float v = data[i];
        if (std::isnan(v)) { nan_found = true; continue; }
        if (std::isinf(v)) { inf_found = true; continue; }
        sum += v;
        ++finite;
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
        if (std::abs(v) < 1e-8) zeros++;
    }
    if (finite == 0) finite = 1;
    double mean = sum / finite;
    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(data[i]) && !std::isinf(data[i]))
            var += (data[i] - mean) * (data[i] - mean);
    }
    var /= finite;
    double std_dev = std::sqrt(var);
    double sparsity = 100.0 * zeros / n;

    if (effective_layer != -1 && (effective_type == "Attn" || name.find("attn") != std::string::npos)) {
        std::cout << "{\"type\":\"stats\",\"layer_id\":" << effective_layer
                  << ",\"tensor\":\"" << json_escape(name)
                  << "\",\"mean\":" << mean << ",\"min\":" << min_val << ",\"max\":" << max_val
                  << ",\"std_dev\":" << std_dev << ",\"variance\":" << var
                  << ",\"sparsity\":" << sparsity << "}\n" << std::flush;
    }

    if (nan_found || inf_found || max_val > 1000.0 || var > 500.0) {
        std::string sev = "CRITICAL", reason;
        if (nan_found) reason = "NaN detected";
        else if (inf_found) reason = "Infinity detected";
        else if (max_val > 1000.0) reason = "Activation explosion";
        else if (var > 500.0) reason = "Variance spike";

        std::cout << "{\"type\":\"anomaly\",\"layer_id\":" << (effective_layer != -1 ? std::to_string(effective_layer) : "null")
                  << ",\"severity\":\"" << sev << "\",\"issue\":\"" << reason
                  << "\",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
    }

    // ----- Attention Matrix Capture (up to 5x5, skip generation steps) -----
    if (name.find("kq_soft_max") != std::string::npos && effective_layer != -1) {
        int dims = ggml_n_dims(t);
        if (dims >= 2) {
            size_t n_keys   = t->ne[0];
            size_t n_queries = t->ne[1];
            
            // Skip generation steps (single query token)
            if (n_queries <= 1) return true;
            
            const size_t MAX_BLOCK = 5;
            size_t block_rows = std::min(MAX_BLOCK, n_queries);
            size_t block_cols = std::min(MAX_BLOCK, n_keys);
            size_t head_id = 0;
            size_t offset = 0;
            if (dims >= 3 && static_cast<size_t>(t->ne[2]) > head_id) {
                offset = head_id * n_keys * n_queries;
            }
            if (offset + n_keys * n_queries <= n) {
                std::vector<std::vector<float>> matrix(block_rows, std::vector<float>(block_cols));
                for (size_t r = 0; r < block_rows; ++r) {
                    for (size_t c = 0; c < block_cols; ++c) {
                        size_t idx = offset + r * n_keys + c;
                        matrix[r][c] = data[idx];
                    }
                }

                // Build token labels from the global list (prompt + generated so far)
                std::vector<std::string> token_labels;
                for (size_t i = 0; i < block_rows && i < g_prompt_tokens.size(); ++i) {
                    token_labels.push_back(g_prompt_tokens[i]);
                }
                // Pad with placeholders if not enough tokens (should not happen for prompt forward pass)
                while (token_labels.size() < block_rows) {
                    token_labels.push_back("?");
                }

                std::cout << "{\"type\":\"attention_matrix\",\"layer_id\":" << effective_layer
                          << ",\"head_id\":" << head_id << ",\"tokens\":[";
                for (size_t i = 0; i < token_labels.size(); ++i) {
                    if (i > 0) std::cout << ",";
                    std::cout << "\"" << json_escape(token_labels[i]) << "\"";
                }
                std::cout << "],\"matrix\":[";
                for (size_t r = 0; r < block_rows; ++r) {
                    if (r > 0) std::cout << ",";
                    std::cout << "[";
                    for (size_t c = 0; c < block_cols; ++c) {
                        if (c > 0) std::cout << ",";
                        std::cout << std::fixed << std::setprecision(4) << matrix[r][c];
                    }
                    std::cout << "]";
                }
                std::cout << "]}\n" << std::flush;
            }
        }
    }

    return true;
}

int main(int argc, char** argv) {
    // Strip our own `--trace MODE` flag before handing argv to llama.cpp's parser.
    std::vector<char*> args;
    for (int i = 0; i < argc; ++i) {
        if (std::strcmp(argv[i], "--trace") == 0 && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "off") g_trace = TraceMode::Off;
            else if (m == "timing") g_trace = TraceMode::Timing;
            else if (m == "full") g_trace = TraceMode::Full;
            else { fprintf(stderr, "--trace must be off, timing or full\n"); return 1; }
            continue;
        }
        args.push_back(argv[i]);
    }
    int n_args = static_cast<int>(args.size());

    common_params params;
    if (!common_params_parse(n_args, args.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;

    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model_params model_params = common_model_params_to_llama(params);
    llama_model* model = llama_model_load_from_file(params.model.path.c_str(), model_params);
    if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (!vocab) {
        fprintf(stderr, "Failed to get vocab from model\n");
        llama_model_free(model);
        return 1;
    }

    llama_context_params ctx_params = common_context_params_to_llama(params);
    ctx_params.cb_eval = (g_trace == TraceMode::Off) ? nullptr : telemetry_callback;
    ctx_params.cb_eval_user_data = nullptr;
    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) { fprintf(stderr, "Failed to create context\n"); llama_model_free(model); return 1; }

    std::string prompt = params.prompt.empty() ? "Hello" : params.prompt;
    auto prompt_tokens = common_tokenize(ctx, prompt, true);

    // Fill global token labels
    g_prompt_tokens.clear();
    for (auto tok : prompt_tokens) {
        std::string piece = common_token_to_piece(ctx, tok);
        size_t start = piece.find_first_not_of(" \t\n\r");
        size_t end = piece.find_last_not_of(" \t\n\r");
        if (start != std::string::npos && end != std::string::npos)
            piece = piece.substr(start, end - start + 1);
        if (piece.empty()) piece = " ";
        g_prompt_tokens.push_back(piece);
    }

    std::cerr << "[+] Running prompt inference (trace=" << trace_name(g_trace) << ")...\n";
    using clk = std::chrono::steady_clock;
    auto t_prefill0 = clk::now();
    auto batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "Failed to decode prompt\n");
        return 1;
    }
    auto t_prefill1 = clk::now();

    // ---- Generation loop (modified to use llama_get_logits correctly) ----
    // -n / --n-predict sets the number of generated tokens (default 12, as before).
    int n_gen = params.n_predict > 0 ? params.n_predict : 12;
    std::vector<llama_token> generated_tokens = prompt_tokens;
    llama_token eos_token = llama_vocab_eos(vocab);
    int n_vocab = llama_vocab_n_tokens(vocab);

    float* logits = llama_get_logits_ith(ctx, -1);
    int n_decoded = 0;

    for (int i = 0; i < n_gen; ++i) {
        llama_token new_token = std::max_element(logits, logits + n_vocab) - logits;
        generated_tokens.push_back(new_token);

        std::string piece = common_token_to_piece(ctx, new_token);
        size_t start = piece.find_first_not_of(" \t\n\r");
        size_t end = piece.find_last_not_of(" \t\n\r");
        if (start != std::string::npos && end != std::string::npos)
            piece = piece.substr(start, end - start + 1);
        if (piece.empty()) piece = " ";
        g_prompt_tokens.push_back(piece);

        if (new_token == eos_token || i == n_gen - 1) break;

        std::vector<llama_token> single = {new_token};
        auto next_batch = llama_batch_get_one(single.data(), single.size());
        if (llama_decode(ctx, next_batch) != 0) {
            fprintf(stderr, "Failed to decode token %d\n", i+1);
            break;
        }
        ++n_decoded;
        logits = llama_get_logits_ith(ctx, -1);
    }
    auto t_decode1 = clk::now();

    // ---- Emit generated text ----
    std::string generated_text;
    for (size_t i = prompt_tokens.size(); i < generated_tokens.size(); ++i) {
        generated_text += common_token_to_piece(ctx, generated_tokens[i]);
    }
    std::cout << "{\"type\":\"generation\",\"text\":\"" << json_escape(generated_text) << "\"}\n" << std::flush;

    // Final timing summary (in-process, excludes model load). decode_ms covers n_decoded
    // single-token llama_decode calls plus greedy sampling; the first generated token comes
    // from the prompt pass.
    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
    double decode_ms = std::chrono::duration<double, std::milli>(t_decode1 - t_prefill1).count();
    std::cout << "{\"type\":\"summary\",\"trace\":\"" << trace_name(g_trace)
              << "\",\"n_prompt\":" << prompt_tokens.size()
              << ",\"n_gen\":" << (generated_tokens.size() - prompt_tokens.size())
              << ",\"n_decode_calls\":" << n_decoded
              << ",\"prefill_ms\":" << std::fixed << std::setprecision(3) << prefill_ms
              << ",\"decode_ms\":" << decode_ms
              << ",\"total_ms\":" << (prefill_ms + decode_ms) << "}\n" << std::flush;

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
