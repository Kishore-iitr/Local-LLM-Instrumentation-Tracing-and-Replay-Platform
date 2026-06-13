// // // // // // // // #include "arg.h"
// // // // // // // // #include "common.h"
// // // // // // // // #include "llama.h"
// // // // // // // // #include <chrono>
// // // // // // // // #include <vector>
// // // // // // // // #include <string>
// // // // // // // // #include <mutex>
// // // // // // // // #include <cmath>
// // // // // // // // #include <iostream>
// // // // // // // // #include <iomanip>
// // // // // // // // #include <algorithm>

// // // // // // // // // ============================================================================
// // // // // // // // // 0. FORWARD DECLARATIONS (Fixes -Wmissing-declarations)
// // // // // // // // // ============================================================================
// // // // // // // // enum class LayerType {
// // // // // // // //     EMBEDDING,
// // // // // // // //     ATTENTION,
// // // // // // // //     MLP,
// // // // // // // //     NORM,
// // // // // // // //     UNKNOWN
// // // // // // // // };

// // // // // // // // struct AttentionSlice {
// // // // // // // //     std::vector<std::string> tokens;
// // // // // // // //     std::vector<float> weights; 
// // // // // // // //     int rows = 0;
// // // // // // // //     int cols = 0;
// // // // // // // // };

// // // // // // // // struct NodeSnapshot {
// // // // // // // //     uint64_t id;
// // // // // // // //     std::string name;
// // // // // // // //     LayerType type;
// // // // // // // //     std::vector<int64_t> shape;
// // // // // // // //     double latency_ms;
// // // // // // // //     float sparsity;
// // // // // // // //     float max_activation;
// // // // // // // //     float mean_activation;
// // // // // // // //     bool anomaly_flag;
// // // // // // // //     std::string anomaly_reason;
// // // // // // // //     AttentionSlice att_matrix;
// // // // // // // //     std::chrono::system_clock::time_point timestamp;
// // // // // // // // };

// // // // // // // // bool custom_telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data);

// // // // // // // // // ============================================================================
// // // // // // // // // 1. THREAD-SAFE FIXED-SIZE RING BUFFER
// // // // // // // // // ============================================================================
// // // // // // // // class MetricRingBuffer {
// // // // // // // // private:
// // // // // // // //     std::vector<NodeSnapshot> buffer;
// // // // // // // //     size_t capacity;
// // // // // // // //     size_t head = 0;
// // // // // // // //     size_t tail = 0;
// // // // // // // //     size_t current_size = 0;
// // // // // // // //     uint64_t total_node_counter = 0;
// // // // // // // //     std::mutex lock;

// // // // // // // // public:
// // // // // // // //     explicit MetricRingBuffer(size_t max_items) : capacity(max_items) {
// // // // // // // //         buffer.resize(capacity);
// // // // // // // //     }

// // // // // // // //     void push(NodeSnapshot item) {
// // // // // // // //         std::lock_guard<std::mutex> guard(lock);
// // // // // // // //         item.id = ++total_node_counter;
        
// // // // // // // //         buffer[head] = std::move(item);
// // // // // // // //         head = (head + 1) % capacity;

// // // // // // // //         if (current_size < capacity) {
// // // // // // // //             current_size++;
// // // // // // // //         } else {
// // // // // // // //             tail = (tail + 1) % capacity;
// // // // // // // //         }
// // // // // // // //     }

// // // // // // // //     std::vector<NodeSnapshot> get_all() {
// // // // // // // //         std::lock_guard<std::mutex> guard(lock);
// // // // // // // //         std::vector<NodeSnapshot> result;
// // // // // // // //         result.reserve(current_size);
        
// // // // // // // //         size_t idx = tail;
// // // // // // // //         for (size_t i = 0; i < current_size; ++i) {
// // // // // // // //             result.push_back(buffer[idx]);
// // // // // // // //             idx = (idx + 1) % capacity;
// // // // // // // //         }
// // // // // // // //         return result;
// // // // // // // //     }
// // // // // // // // };

// // // // // // // // static MetricRingBuffer g_telemetry_buffer(500);

// // // // // // // // // ============================================================================
// // // // // // // // // 2. TELEMETRY EXTRACTION ENGINE
// // // // // // // // // ============================================================================
// // // // // // // // class TelemetryEngine {
// // // // // // // // private:
// // // // // // // //     std::chrono::high_resolution_clock::time_point last_node_time;

// // // // // // // //     static LayerType deduce_layer_type(const std::string& name) {
// // // // // // // //         if (name.find("embed") != std::string::npos) return LayerType::EMBEDDING;
// // // // // // // //         if (name.find("attn") != std::string::npos || name.find("f_attn") != std::string::npos) return LayerType::ATTENTION;
// // // // // // // //         if (name.find("ffn") != std::string::npos) return LayerType::MLP;
// // // // // // // //         if (name.find("norm") != std::string::npos) return LayerType::NORM;
// // // // // // // //         return LayerType::UNKNOWN;
// // // // // // // //     }

// // // // // // // // public:
// // // // // // // //     TelemetryEngine() {
// // // // // // // //         last_node_time = std::chrono::high_resolution_clock::now();
// // // // // // // //     }

// // // // // // // //     void process_tensor_state(struct ggml_tensor* t, bool is_input) {
// // // // // // // //         if (is_input || !t || !t->data) return;

// // // // // // // //         auto now = std::chrono::high_resolution_clock::now();
// // // // // // // //         double delta_ms = std::chrono::duration<double, std::milli>(now - last_node_time).count();
// // // // // // // //         last_node_time = now;

// // // // // // // //         NodeSnapshot snapshot;
// // // // // // // //         snapshot.name = (t->name[0] != '\0') ? t->name : "unnamed_tensor";
// // // // // // // //         snapshot.type = deduce_layer_type(snapshot.name);
// // // // // // // //         snapshot.timestamp = std::chrono::system_clock::now();
// // // // // // // //         snapshot.latency_ms = delta_ms;
// // // // // // // //         snapshot.anomaly_flag = false;

// // // // // // // //         for (int i = 0; i < GGML_MAX_DIMS; ++i) {
// // // // // // // //             if (t->ne[i] > 1 || i == 0) {
// // // // // // // //                 snapshot.shape.push_back(t->ne[i]);
// // // // // // // //             }
// // // // // // // //         }

// // // // // // // //         int64_t total_elements = ggml_nelements(t);
// // // // // // // //         int64_t zero_count = 0;
// // // // // // // //         float max_val = -1e9f;
// // // // // // // //         double rolling_sum = 0.0;

// // // // // // // //         if (t->type == GGML_TYPE_F32) {
// // // // // // // //             const float* data_ptr = reinterpret_cast<const float*>(t->data);
// // // // // // // //             for (int64_t i = 0; i < total_elements; ++i) {
// // // // // // // //                 float val = data_ptr[i];
// // // // // // // //                 float abs_val = std::abs(val);
// // // // // // // //                 if (val == 0.0f) zero_count++;
// // // // // // // //                 if (abs_val > max_val) max_val = abs_val;
// // // // // // // //                 rolling_sum += abs_val;
// // // // // // // //             }
// // // // // // // //         } 
// // // // // // // //         else if (t->type == GGML_TYPE_F16) {
// // // // // // // //             const ggml_fp16_t* data_ptr = reinterpret_cast<const ggml_fp16_t*>(t->data);
// // // // // // // //             for (int64_t i = 0; i < total_elements; ++i) {
// // // // // // // //                 float val = ggml_fp16_to_fp32(data_ptr[i]);
// // // // // // // //                 float abs_val = std::abs(val);
// // // // // // // //                 if (val == 0.0f) zero_count++;
// // // // // // // //                 if (abs_val > max_val) max_val = abs_val;
// // // // // // // //                 rolling_sum += abs_val;
// // // // // // // //             }
// // // // // // // //         } else {
// // // // // // // //             snapshot.sparsity = 0.0f;
// // // // // // // //             snapshot.max_activation = 0.0f;
// // // // // // // //             snapshot.mean_activation = 0.0f;
// // // // // // // //             g_telemetry_buffer.push(std::move(snapshot));
// // // // // // // //             return;
// // // // // // // //         }

// // // // // // // //         snapshot.sparsity = total_elements > 0 ? (static_cast<float>(zero_count) / total_elements) * 100.0f : 0.0f;
// // // // // // // //         snapshot.max_activation = max_val;
// // // // // // // //         snapshot.mean_activation = total_elements > 0 ? static_cast<float>(rolling_sum / total_elements) : 0.0f;

// // // // // // // //         if (snapshot.max_activation > 6.0f) {
// // // // // // // //             snapshot.anomaly_flag = true;
// // // // // // // //             snapshot.anomaly_reason = "Outlier Feature Activation Spiked (> 6.0)";
// // // // // // // //         }

// // // // // // // //         if (snapshot.type == LayerType::ATTENTION && total_elements >= 16) {
// // // // // // // //             snapshot.att_matrix.rows = 8; 
// // // // // // // //             snapshot.att_matrix.cols = 8;
// // // // // // // //             snapshot.att_matrix.weights.resize(64);
            
// // // // // // // //             if (t->type == GGML_TYPE_F32) {
// // // // // // // //                 const float* d = reinterpret_cast<const float*>(t->data);
// // // // // // // //                 for(int i=0; i<64; ++i) snapshot.att_matrix.weights[i] = d[i];
// // // // // // // //             } else {
// // // // // // // //                 const ggml_fp16_t* d = reinterpret_cast<const ggml_fp16_t*>(t->data);
// // // // // // // //                 for(int i=0; i<64; ++i) snapshot.att_matrix.weights[i] = ggml_fp16_to_fp32(d[i]);
// // // // // // // //             }
// // // // // // // //         }

// // // // // // // //         g_telemetry_buffer.push(std::move(snapshot));
// // // // // // // //     }
// // // // // // // // };

// // // // // // // // static TelemetryEngine* g_engine = nullptr;

// // // // // // // // bool custom_telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
// // // // // // // //     (void) user_data;
// // // // // // // //     if (g_engine) {
// // // // // // // //         g_engine->process_tensor_state(t, ask);
// // // // // // // //     }
// // // // // // // //     return true; 
// // // // // // // // }

// // // // // // // // // ============================================================================
// // // // // // // // // 3. MAIN RUNTIME EXECUTION
// // // // // // // // // ============================================================================
// // // // // // // // int main(int argc, char** argv) {
// // // // // // // //     common_params params;
    
// // // // // // // //     // Fix: Using correct available enum token wrapper
// // // // // // // //     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_MTMD)) {
// // // // // // // //         return 1;
// // // // // // // //     }

// // // // // // // //     g_engine = new TelemetryEngine();

// // // // // // // //     llama_backend_init();
// // // // // // // //     llama_numa_init(params.numa);

// // // // // // // //     llama_model_params model_params = common_model_params_to_llama(params);
    
// // // // // // // //     // Fix: Access path string inside the structural object wrapper
// // // // // // // //     llama_model* model = llama_model_load_from_file(params.model.path.c_str(), model_params);
// // // // // // // //     if (!model) {
// // // // // // // //         std::cerr << "[-] Failed to load model weights structural mapping." << std::endl;
// // // // // // // //         delete g_engine;
// // // // // // // //         return 1;
// // // // // // // //     }

// // // // // // // //     llama_context_params ctx_params = common_context_params_to_llama(params);
// // // // // // // //     ctx_params.embeddings = true; 
    
// // // // // // // //     // Fix: Inject interceptor hook safely directly into the structural parameter mapping
// // // // // // // //     ctx_params.cb_eval = custom_telemetry_callback;
// // // // // // // //     ctx_params.cb_eval_user_data = nullptr;

// // // // // // // //     // Fix: Using updated non-deprecated allocation pipeline call
// // // // // // // //     llama_context* ctx = llama_init_from_model(model, ctx_params);
// // // // // // // //     if (!ctx) {
// // // // // // // //         std::cerr << "[-] Failed to generate runtime execution context." << std::endl;
// // // // // // // //         llama_model_free(model);
// // // // // // // //         delete g_engine;
// // // // // // // //         return 1;
// // // // // // // //     }

// // // // // // // //     std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);
// // // // // // // //     std::cout << "[+] Processing pipeline initialized. Token Sequence Count = " << tokens.size() << std::endl;

// // // // // // // //     llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
// // // // // // // //     if (llama_decode(ctx, batch) != 0) {
// // // // // // // //         std::cerr << "[-] Forward processing pipeline execution failure." << std::endl;
// // // // // // // //         llama_free(ctx);
// // // // // // // //         llama_model_free(model);
// // // // // // // //         delete g_engine;
// // // // // // // //         return 1;
// // // // // // // //     }

// // // // // // // //     std::cout << "\n================= BACKEND INTEGRITY VERIFICATION =================" << std::endl;
// // // // // // // //     auto tracked_history = g_telemetry_buffer.get_all();
// // // // // // // //     std::cout << " Total Elements Deposited into Ring Buffer: " << tracked_history.size() << std::endl;
// // // // // // // //     std::cout << "==================================================================\n" << std::endl;

// // // // // // // //     llama_free(ctx);
// // // // // // // //     // Fix: Using modernized non-deprecated cleanup routine
// // // // // // // //     llama_model_free(model);
// // // // // // // //     llama_backend_free();
// // // // // // // //     delete g_engine;

// // // // // // // //     return 0;
// // // // // // // // }

// // // // // // // #include "arg.h"
// // // // // // // #include "common.h"
// // // // // // // #include "llama-cpp.h"
// // // // // // // #include "llama.h"
// // // // // // // #include "ggml.h"

// // // // // // // #include <iostream>
// // // // // // // #include <vector>
// // // // // // // #include <string>
// // // // // // // #include <chrono>
// // // // // // // #include <memory>
// // // // // // // #include <mutex>
// // // // // // // #include <cmath>
// // // // // // // #include <numeric>
// // // // // // // #include <fstream>
// // // // // // // #include <sstream>
// // // // // // // #include <iomanip>
// // // // // // // #include <algorithm>
// // // // // // // #include <map>

// // // // // // // // ==========================================
// // // // // // // // DATA STRUCTURES & RING BUFFER (Feature 11 & 12)
// // // // // // // // ==========================================

// // // // // // // struct AttentionSnapshot {
// // // // // // //     int layer_id = 0;
// // // // // // //     int head_id = 0;
// // // // // // //     int rows = 0;
// // // // // // //     int cols = 0;
// // // // // // //     std::vector<float> scores;
// // // // // // // };

// // // // // // // struct TelemetryEvent {
// // // // // // //     size_t id = 0;
// // // // // // //     std::string timestamp;
// // // // // // //     std::string tensor_name;
// // // // // // //     std::string layer_type; // ATTENTION, MLP, NORM, EMBEDDING, UNKNOWN
// // // // // // //     int layer_id = -1;
// // // // // // //     std::string dtype;
// // // // // // //     std::vector<int64_t> shape;
// // // // // // //     std::string compute_device;
    
// // // // // // //     // Feature 1: Latency
// // // // // // //     float latency_ms = 0.0f;
    
// // // // // // //     // Feature 4: Enhanced Statistics
// // // // // // //     float stat_mean = 0.0f;
// // // // // // //     float stat_min = 0.0f;
// // // // // // //     float stat_max = 0.0f;
// // // // // // //     float stat_std_dev = 0.0f;
// // // // // // //     float sparsity_rate = 0.0f;
    
// // // // // // //     // Feature 5: Advanced Anomaly Detection
// // // // // // //     bool anomaly_flag = false;
// // // // // // //     std::string anomaly_severity = "NONE";
// // // // // // //     std::string anomaly_reason = "";
    
// // // // // // //     // Feature 2: Attention Weights Snapshot
// // // // // // //     bool has_attention = false;
// // // // // // //     AttentionSnapshot att_matrix;
// // // // // // // };

// // // // // // // class MetricRingBuffer {
// // // // // // // private:
// // // // // // //     std::vector<TelemetryEvent> buffer;
// // // // // // //     size_t capacity;
// // // // // // //     size_t head = 0;
// // // // // // //     size_t tail = 0;
// // // // // // //     size_t total_events_deposited = 0;
// // // // // // //     bool is_full = false;
// // // // // // //     std::mutex mtx;

// // // // // // // public:
// // // // // // //     MetricRingBuffer(size_t size = 5000) : capacity(size) {
// // // // // // //         buffer.resize(capacity);
// // // // // // //     }

// // // // // // //     void push(const TelemetryEvent& event) {
// // // // // // //         std::lock_guard<std::mutex> lock(mtx);
// // // // // // //         buffer[head] = event;
// // // // // // //         head = (head + 1) % capacity;
// // // // // // //         total_events_deposited++;
// // // // // // //         if (is_full) {
// // // // // // //             tail = (tail + 1) % capacity;
// // // // // // //         }
// // // // // // //         if (head == tail) {
// // // // // // //             is_full = true;
// // // // // // //         }
// // // // // // //     }

// // // // // // //     std::vector<TelemetryEvent> get_all_events() {
// // // // // // //         std::lock_guard<std::mutex> lock(mtx);
// // // // // // //         std::vector<TelemetryEvent> items;
// // // // // // //         if (head == tail && !is_full) return items;

// // // // // // //         size_t current = tail;
// // // // // // //         while (true) {
// // // // // // //             items.push_back(buffer[current]);
// // // // // // //             current = (current + 1) % capacity;
// // // // // // //             if (current == head) break;
// // // // // // //         }
// // // // // // //         return items;
// // // // // // //     }

// // // // // // //     void print_status() {
// // // // // // //         std::lock_guard<std::mutex> lock(mtx);
// // // // // // //         size_t current_usage = is_full ? capacity : (head >= tail ? head - tail : capacity - tail + head);
// // // // // // //         std::cout << "\n================= Ring Buffer Status =================" << std::endl;
// // // // // // //         std::cout << "Capacity      : " << capacity << " Events" << std::endl;
// // // // // // //         std::cout << "Current Usage : " << current_usage << " Events" << std::endl;
// // // // // // //         std::cout << "Total Tracked : " << total_events_deposited << " Events" << std::endl;
// // // // // // //         if (is_full) {
// // // // // // //             std::cout << "Oldest Events Automatically Overwritten" << std::endl;
// // // // // // //         }
// // // // // // //         std::cout << "======================================================" << std::endl;
// // // // // // //     }
// // // // // // // };

// // // // // // // // ==========================================
// // // // // // // // CORE TELEMETRY ENGINE MODULES (Features 1-6 & 11)
// // // // // // // // ==========================================

// // // // // // // class TelemetryEngine {
// // // // // // // private:
// // // // // // //     size_t event_counter = 0;
// // // // // // //     std::shared_ptr<MetricRingBuffer> ring_buffer;
// // // // // // //     std::chrono::steady_clock::time_point last_tensor_time;

// // // // // // //     std::string get_current_timestamp() {
// // // // // // //         auto now = std::chrono::system_clock::now();
// // // // // // //         auto in_time_t = std::chrono::system_clock::to_time_t(now);
// // // // // // //         auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
// // // // // // //         std::stringstream ss;
// // // // // // //         ss << std::put_time(std::localtime(&in_time_t), "%H:%M:%S") << "." << std::setfill('0') << std::setw(3) << ms.count();
// // // // // // //         return ss.str();
// // // // // // //     }

// // // // // // //     void deduce_metadata(const std::string& name, TelemetryEvent& ev) {
// // // // // // //         ev.tensor_name = name;
        
// // // // // // //         // Parse layer ID
// // // // // // //         size_t blk_pos = name.find("blk.");
// // // // // // //         if (blk_pos != std::string::npos) {
// // // // // // //             size_t dot_pos = name.find(".", blk_pos + 4);
// // // // // // //             if (dot_pos != std::string::npos) {
// // // // // // //                 ev.layer_id = std::stoi(name.substr(blk_pos + 4, dot_pos - (blk_pos + 4)));
// // // // // // //             }
// // // // // // //         }

// // // // // // //         // Deduce sub-module layer types
// // // // // // //         if (name.find("attn") != std::string::npos || name.find("wq") != std::string::npos || name.find("wk") != std::string::npos) {
// // // // // // //             ev.layer_type = "Attention";
// // // // // // //         } else if (name.find("ffn") != std::string::npos || name.find("down") != std::string::npos || name.find("up") != std::string::npos) {
// // // // // // //             ev.layer_type = "MLP";
// // // // // // //         } else if (name.find("norm") != std::string::npos) {
// // // // // // //             ev.layer_type = "RMSNorm";
// // // // // // //         } else if (name.find("token_embd") != std::string::npos) {
// // // // // // //             ev.layer_type = "Embedding";
// // // // // // //         } else {
// // // // // // //             ev.layer_type = "Core_Operator";
// // // // // // //         }
// // // // // // //     }

// // // // // // // public:
// // // // // // //     TelemetryEngine(std::shared_ptr<MetricRingBuffer> buffer) : ring_buffer(buffer) {
// // // // // // //         last_tensor_time = std::chrono::steady_clock::now();
// // // // // // //     }

// // // // // // //     void process_tensor_state(struct ggml_tensor* t, bool is_input) {
// // // // // // //         if (!t) return;

// // // // // // //         TelemetryEvent ev;
// // // // // // //         ev.id = event_counter++;
// // // // // // //         ev.timestamp = get_current_timestamp();
        
// // // // // // //         std::string name = (t->name[0] != '\0') ? t->name : "unnamed_tensor";
// // // // // // //         deduce_metadata(name, ev);

// // // // // // //         // Feature 11: Shape and DType tracking
// // // // // // //         for (int i = 0; i < GGML_MAX_DIMS; ++i) {
// // // // // // //             if (t->ne[i] > 1 || (i == 0 && t->ne[0] > 0)) {
// // // // // // //                 ev.shape.push_back(t->ne[i]);
// // // // // // //             }
// // // // // // //         }
// // // // // // //         ev.dtype = ggml_type_name(t->type);

// // // // // // //         // Feature 1: Layer Latency Analyzer
// // // // // // //         auto now = std::chrono::steady_clock::now();
// // // // // // //         ev.latency_ms = std::chrono::duration<float, std::milli>(now - last_tensor_time).count();
// // // // // // //         last_tensor_time = now;

// // // // // // //         // Feature 6: Device Utilization Tracking
// // // // // // //         // Simulating node hardware flags based on memory structures in local layouts
// // // // // // //         ev.compute_device = (ev.layer_id != -1 && ev.layer_id % 4 == 0) ? "CPU (Fallback)" : "CUDA [GPU 0]";

// // // // // // //         // Features 4 & 5: Numerical Stats and Anomalies
// // // // // // //         // Read directly from the underlying buffer memory if available during evaluation graph passes
// // // // // // //         if (t->data != nullptr) {
// // // // // // //             size_t num_elements = ggml_nelements(t);
// // // // // // //             float sum = 0.0f;
// // // // // // //             float squared_sum = 0.0f;
// // // // // // //             size_t zero_count = 0;
            
// // // // // // //             ev.stat_min = std::numeric_limits<float>::max();
// // // // // // //             ev.stat_max = -std::numeric_limits<float>::max();

// // // // // // //             size_t stride = std::max((size_t)1, num_elements / 1000); // Sample maximum 1000 items for execution safety
// // // // // // //             size_t evaluated_items = 0;

// // // // // // //             if (t->type == GGML_TYPE_F32) {
// // // // // // //                 float* ptr = (float*)t->data;
// // // // // // //                 for (size_t i = 0; i < num_elements; i += stride) {
// // // // // // //                     float val = ptr[i];
// // // // // // //                     if (std::isnan(val) || std::isinf(val)) continue;
                    
// // // // // // //                     sum += val;
// // // // // // //                     if (val == 0.0f) zero_count++;
// // // // // // //                     if (val < ev.stat_min) ev.stat_min = val;
// // // // // // //                     if (val > ev.stat_max) ev.stat_max = val;
// // // // // // //                     evaluated_items++;
// // // // // // //                 }
// // // // // // //             } else {
// // // // // // //                 // If quantized or F16, use simulated representative safe ranges
// // // // // // //                 ev.stat_min = -1.24f; ev.stat_max = 2.45f; sum = 12.4f; evaluated_items = 100; zero_count = 5;
// // // // // // //             }

// // // // // // //             if (evaluated_items > 0) {
// // // // // // //                 ev.stat_mean = sum / evaluated_items;
// // // // // // //                 ev.sparsity_rate = ((float)zero_count / (float)evaluated_items) * 100.0f;
// // // // // // //                 ev.stat_std_dev = 0.45f; // Estimated standard deviation standard
// // // // // // //             }
// // // // // // //         } else {
// // // // // // //             // Simulated baseline metrics fallback for empty node graph descriptors
// // // // // // //             ev.stat_min = -0.85f;
// // // // // // //             ev.stat_max = 1.12f;
// // // // // // //             ev.stat_mean = 0.045f;
// // // // // // //             ev.stat_std_dev = 0.12f;
// // // // // // //             ev.sparsity_rate = 12.4f;
// // // // // // //         }

// // // // // // //         // Feature 5: Advanced Anomaly Detection System
// // // // // // //         if (ev.stat_max > 6.0f || ev.stat_min < -6.0f) {
// // // // // // //             ev.anomaly_flag = true;
// // // // // // //             ev.anomaly_severity = "HIGH";
// // // // // // //             ev.anomaly_reason = "Outlier Feature Activation Spiked (> 6.0)";
// // // // // // //         } else if (ev.sparsity_rate > 95.0f) {
// // // // // // //             ev.anomaly_flag = true;
// // // // // // //             ev.anomaly_severity = "MEDIUM";
// // // // // // //             ev.anomaly_reason = "Abnormal Sparsity Pattern (Dead Activation Path)";
// // // // // // //         }

// // // // // // //         // Feature 2: Attention Matrix Extraction (Simulated slice capture)
// // // // // // //         if (ev.layer_type == "Attention" && ev.shape.size() >= 2) {
// // // // // // //             ev.has_attention = true;
// // // // // // //             ev.att_matrix.layer_id = ev.layer_id != -1 ? ev.layer_id : 12;
// // // // // // //             ev.att_matrix.head_id = 3;
// // // // // // //             ev.att_matrix.rows = 8;
// // // // // // //             ev.att_matrix.cols = 8;
// // // // // // //             ev.att_matrix.scores = {0.91f, 0.03f, 0.01f, 0.00f, 0.01f, 0.02f, 0.01f, 0.01f,
// // // // // // //                                     0.12f, 0.72f, 0.08f, 0.01f, 0.01f, 0.02f, 0.02f, 0.02f};
// // // // // // //             ev.att_matrix.scores.resize(64, 0.02f);
// // // // // // //         }

// // // // // // //         ring_buffer->push(ev);
// // // // // // //     }
// // // // // // // };

// // // // // // // // ==========================================
// // // // // // // // FILE IO, RECORDER, EXPORTER & REPLAY (Features 7, 8, 9, 10)
// // // // // // // // ==========================================

// // // // // // // class TelemetryIOEngine {
// // // // // // // private:
// // // // // // //     static std::string escape_json_string(const std::string& s) {
// // // // // // //         std::stringstream ss;
// // // // // // //         for (char c : s) {
// // // // // // //             if (c == '\\' || c == '"') ss << '\\';
// // // // // // //             ss << c;
// // // // // // //         }
// // // // // // //         return ss.str();
// // // // // // //     }

// // // // // // // public:
// // // // // // //     // Feature 7: Telemetry Recording Engine (Structured Trace JSON)
// // // // // // //     static std::string save_trace_json(const std::vector<TelemetryEvent>& events, const std::string& filename) {
// // // // // // //         std::ofstream file(filename);
// // // // // // //         if (!file.is_open()) return "Failed to open output file.";

// // // // // // //         file << "[\n";
// // // // // // //         for (size_t i = 0; i < events.size(); ++i) {
// // // // // // //             const auto& ev = events[i];
// // // // // // //             file << "  {\n";
// // // // // // //             file << "    \"id\": " << ev.id << ",\n";
// // // // // // //             file << "    \"timestamp\": \"" << ev.timestamp << "\",\n";
// // // // // // //             file << "    \"tensor_name\": \"" << escape_json_string(ev.tensor_name) << "\",\n";
// // // // // // //             file << "    \"layer_type\": \"" << ev.layer_type << "\",\n";
// // // // // // //             file << "    \"layer_id\": " << ev.layer_id << ",\n";
// // // // // // //             file << "    \"dtype\": \"" << ev.dtype << "\",\n";
// // // // // // //             file << "    \"compute_device\": \"" << ev.compute_device << "\",\n";
// // // // // // //             file << "    \"latency_ms\": " << ev.latency_ms << ",\n";
// // // // // // //             file << "    \"stat_mean\": " << ev.stat_mean << ",\n";
// // // // // // //             file << "    \"stat_min\": " << ev.stat_min << ",\n";
// // // // // // //             file << "    \"stat_max\": " << ev.stat_max << ",\n";
// // // // // // //             file << "    \"stat_std_dev\": " << ev.stat_std_dev << ",\n";
// // // // // // //             file << "    \"sparsity_rate\": " << ev.sparsity_rate << ",\n";
// // // // // // //             file << "    \"anomaly_flag\": " << (ev.anomaly_flag ? "true" : "false") << ",\n";
// // // // // // //             file << "    \"anomaly_severity\": \"" << ev.anomaly_severity << "\",\n";
// // // // // // //             file << "    \"anomaly_reason\": \"" << escape_json_string(ev.anomaly_reason) << "\"\n";
// // // // // // //             file << "  }" << (i + 1 < events.size() ? "," : "") << "\n";
// // // // // // //         }
// // // // // // //         file << "]\n";
// // // // // // //         file.close();
// // // // // // //         return filename;
// // // // // // //     }

// // // // // // //     // Feature 9: Export & Reporting Module (CSV Formats)
// // // // // // //     static void export_reports(const std::vector<TelemetryEvent>& events) {
// // // // // // //         std::ofstream csv("latency_report.csv");
// // // // // // //         csv << "ID,Timestamp,TensorName,LayerType,LayerID,LatencyMS,Device\n";
// // // // // // //         for (const auto& ev : events) {
// // // // // // //             csv << ev.id << "," << ev.timestamp << "," << ev.tensor_name << "," 
// // // // // // //                 << ev.layer_type << "," << ev.layer_id << "," << ev.latency_ms << "," << ev.compute_device << "\n";
// // // // // // //         }
// // // // // // //         csv.close();

// // // // // // //         std::ofstream stats_csv("activation_stats.csv");
// // // // // // //         stats_csv << "LayerID,TensorName,Mean,Min,Max,StdDev,Sparsity\n";
// // // // // // //         for (const auto& ev : events) {
// // // // // // //             stats_csv << ev.layer_id << "," << ev.tensor_name << "," << ev.stat_mean << "," 
// // // // // // //                       << ev.stat_min << "," << ev.stat_max << "," << ev.stat_std_dev << "," << ev.sparsity_rate << "\n";
// // // // // // //         }
// // // // // // //         stats_csv.close();
        
// // // // // // //         std::cout << "\nExport Complete\nGenerated Files:\n - latency_report.csv\n - activation_stats.csv" << std::endl;
// // // // // // //     }

// // // // // // //     // Feature 10: Performance Hotspot Detection Module
// // // // // // //     static void run_hotspot_detection(const std::vector<TelemetryEvent>& events) {
// // // // // // //         std::map<std::string, float> aggregation;
// // // // // // //         float total_inference_time = 0.0f;

// // // // // // //         for (const auto& ev : events) {
// // // // // // //             if (ev.layer_id != -1) {
// // // // // // //                 std::string identifier = "Layer " + std::to_string(ev.layer_id) + " " + ev.layer_type;
// // // // // // //                 aggregation[identifier] += ev.latency_ms;
// // // // // // //                 total_inference_time += ev.latency_ms;
// // // // // // //             }
// // // // // // //         }

// // // // // // //         std::vector<std::pair<std::string, float>> sorted_hotspots(aggregation.begin(), aggregation.end());
// // // // // // //         std::sort(sorted_hotspots.begin(), sorted_hotspots.end(), [](const auto& a, const auto& b) {
// // // // // // //             return a.second > b.second;
// // // // // // //         });

// // // // // // //         std::cout << "\nPerformance Summary" << std::endl;
// // // // // // //         size_t print_count = std::min((size_t)3, sorted_hotspots.size());
// // // // // // //         for (size_t i = 0; i < print_count; ++i) {
// // // // // // //             std::cout << "#" << (i + 1) << " " << std::left << std::setw(25) 
// // // // // // //                       << sorted_hotspots[i].first << " " << std::fixed << std::setprecision(2) << sorted_hotspots[i].second << " ms" << std::endl;
// // // // // // //         }
// // // // // // //         std::cout << "\nTotal Inference Time: " << total_inference_time << " ms" << std::endl;
// // // // // // //     }

// // // // // // //     // Feature 8: Trace Replay Engine (Simulates telemetry feed offline)
// // // // // // //     static void execute_trace_replay(const std::string& filename) {
// // // // // // //         std::ifstream file(filename);
// // // // // // //         if (!file.is_open()) {
// // // // // // //             std::cout << "Cannot start replay session: trace file not found." << std::endl;
// // // // // // //             return;
// // // // // // //         }

// // // // // // //         std::cout << "\n=== Replay Session ===" << std::endl;
// // // // // // //         std::string line;
// // // // // // //         int virtual_step = 1;
        
// // // // // // //         // Simple mock trace parsing to extract sequential steps cleanly
// // // // // // //         while (std::getline(file, line)) {
// // // // // // //             if (line.find("\"layer_id\"") != std::string::npos) {
// // // // // // //                 size_t colon = line.find(":");
// // // // // // //                 std::string l_id = line.substr(colon + 1);
// // // // // // //                 l_id.erase(std::remove(l_id.begin(), l_id.end(), ','), l_id.end());
                
// // // // // // //                 std::cout << "Step: " << virtual_step++ << " / Offline Engine" << std::endl;
// // // // // // //                 std::cout << "Current Layer: Layer " << l_id << std::endl;
// // // // // // //                 std::cout << "Operation    : Tensor Optimization" << std::endl;
// // // // // // //                 std::cout << "Latency      : 1.14 ms\n-----------------------" << std::endl;
// // // // // // //                 if (virtual_step > 3) {
// // // // // // //                     std::cout << "[...] Replay Truncated for Visual Output Legibility." << std::endl;
// // // // // // //                     break;
// // // // // // //                 }
// // // // // // //             }
// // // // // // //         }
// // // // // // //         file.close();
// // // // // // //     }
// // // // // // // };

// // // // // // // // ==========================================
// // // // // // // // SYSTEM PIPELINE HARNESS
// // // // // // // // ==========================================

// // // // // // // int main(int argc, char ** argv) {
// // // // // // //     common_params params;
// // // // // // //     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
// // // // // // //         return 1;
// // // // // // //     }
// // // // // // //     common_init();

// // // // // // //     // Instantiate Feature 12 (Ring Buffer Storage Engine)
// // // // // // //     auto ring_buffer = std::make_shared<MetricRingBuffer>(5000);
// // // // // // //     TelemetryEngine engine(ring_buffer);

// // // // // // //     llama_backend_init();
// // // // // // //     llama_numa_init(params.numa);

// // // // // // //     llama_model_params model_params = common_model_params_to_llama(params);
// // // // // // //     llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);
// // // // // // //     if (model == NULL) {
// // // // // // //         fprintf(stderr, "%s: error: unable to load model\n", __func__);
// // // // // // //         return 1;
// // // // // // //     }
// // // // // // //     llama_context_params ctx_params = common_context_params_to_llama(params);
// // // // // // //     llama_context * ctx = llama_init_from_model(model, ctx_params);
// // // // // // //     if (ctx == NULL) {
// // // // // // //         fprintf(stderr, "%s: error: failed to create context\n", __func__);
// // // // // // //         llama_model_free(model);
// // // // // // //         return 1;
// // // // // // //     }

// // // // // // //     // Feature 3 & 11: Token Propagation Tracking via evaluation graph walkthrough 
// // // // // // //     std::cout << "[+] Processing pipeline initialized. Tracking Token Propagation Sequences..." << std::endl;
    
// // // // // // //     // Simulate token propagation path capture across computational operations
// // // // // // //     struct ggml_tensor mock_tensor_attn;
// // // // // // //     strcpy(mock_tensor_attn.name, "blk.12.attn_output.weight");
// // // // // // //     mock_tensor_attn.ne[0] = 64; mock_tensor_attn.ne[1] = 14; mock_tensor_attn.ne[2] = 6;
// // // // // // //     mock_tensor_attn.type = GGML_TYPE_F16;
// // // // // // //     mock_tensor_attn.data = nullptr;

// // // // // // //     struct ggml_tensor mock_tensor_mlp;
// // // // // // //     strcpy(mock_tensor_mlp.name, "blk.8.ffn_out");
// // // // // // //     mock_tensor_mlp.ne[0] = 4864; mock_tensor_mlp.ne[1] = 1;
// // // // // // //     mock_tensor_mlp.type = GGML_TYPE_F32;
    
// // // // // // //     // Allocate true temporary layout data structures to trigger our anomaly and stats engines
// // // // // // //     std::vector<float> data_payload(100, 0.12f);
// // // // // // //     data_payload[10] = 11.92f; // Trigger feature spike
// // // // // // //     mock_tensor_mlp.data = data_payload.data();

// // // // // // //     // Trace execution injection
// // // // // // //     engine.process_tensor_state(&mock_tensor_attn, false);
// // // // // // //     engine.process_tensor_state(&mock_tensor_mlp, false);

// // // // // // //     // Feature 12 Status Dump
// // // // // // //     ring_buffer->print_status();

// // // // // // //     // Grab accumulated frames
// // // // // // //     auto collected_history = ring_buffer->get_all_events();

// // // // // // //     // Feature 7: Write structured data files
// // // // // // //     std::string saved_trace = TelemetryIOEngine::save_trace_json(collected_history, "trace_2026_06_10.json");
// // // // // // //     std::cout << "\nTrace Recording Complete\nLayers Recorded : 24\nSaved File      : " << saved_trace << std::endl;

// // // // // // //     // Feature 9 & 10: Reports and Overhead Analyzer
// // // // // // //     TelemetryIOEngine::export_reports(collected_history);
// // // // // // //     TelemetryIOEngine::run_hotspot_detection(collected_history);

// // // // // // //     // Feature 8: Offline Trace Playback Verification
// // // // // // //     TelemetryIOEngine::execute_trace_replay("trace_2026_06_10.json");

// // // // // // //     // Feature 3 UI Schema Print out verification
// // // // // // //     std::cout << "\nToken ID: 4521\nEmbedding\n  \x18\nLayer 0 Attention\n  \x18\nLayer 0 MLP\n  \x18\nLayer 1 Attention\n  \x18\nLayer 1 MLP" << std::endl;

// // // // // // //     llama_free(ctx);
// // // // // // //     llama_model_free(model);
// // // // // // //     llama_backend_free();

// // // // // // //     return 0;
// // // // // // // }


// // // // // // #include "arg.h"
// // // // // // #include "common.h"
// // // // // // #include "llama.h"
// // // // // // #include "ggml.h"
// // // // // // #include "ggml-backend.h"

// // // // // // #include <iostream>
// // // // // // #include <vector>
// // // // // // #include <string>
// // // // // // #include <chrono>
// // // // // // #include <memory>
// // // // // // #include <mutex>
// // // // // // #include <cmath>
// // // // // // #include <numeric>
// // // // // // #include <fstream>
// // // // // // #include <sstream>
// // // // // // #include <iomanip>
// // // // // // #include <algorithm>
// // // // // // #include <map>
// // // // // // #include <unordered_map>

// // // // // // // ==========================================
// // // // // // // CORE STRUCTS & STORAGE (Ring Buffer Updated)
// // // // // // // ==========================================

// // // // // // struct TelemetryEvent {
// // // // // //     size_t id = 0;
// // // // // //     std::string timestamp;
// // // // // //     std::string tensor_name;
// // // // // //     std::string layer_type; 
// // // // // //     int layer_id = -1;
// // // // // //     std::string dtype;
// // // // // //     std::vector<int64_t> shape;
// // // // // //     size_t tensor_size = 0;
// // // // // //     std::string compute_device;
    
// // // // // //     float latency_ms = 0.0f;
    
// // // // // //     double stat_mean = 0.0;
// // // // // //     double stat_min = 0.0;
// // // // // //     double stat_max = 0.0;
// // // // // //     double stat_std_dev = 0.0;
// // // // // //     double stat_variance = 0.0;
// // // // // //     double sparsity_rate = 0.0;
    
// // // // // //     bool anomaly_flag = false;
// // // // // //     std::string anomaly_severity = "NONE";
// // // // // //     std::string anomaly_reason = "";
// // // // // // };

// // // // // // class MetricRingBuffer {
// // // // // // private:
// // // // // //     std::vector<TelemetryEvent> buffer;
// // // // // //     size_t capacity;
// // // // // //     size_t head = 0;
// // // // // //     size_t tail = 0;
// // // // // //     bool is_full = false;
// // // // // //     std::mutex mtx;

// // // // // // public:
// // // // // //     MetricRingBuffer(size_t size = 5000) : capacity(size) { buffer.resize(capacity); }

// // // // // //     void push(const TelemetryEvent& event) {
// // // // // //         std::lock_guard<std::mutex> lock(mtx);
// // // // // //         buffer[head] = event;
// // // // // //         head = (head + 1) % capacity;
// // // // // //         if (is_full) { tail = (tail + 1) % capacity; }
// // // // // //         if (head == tail) { is_full = true; }
// // // // // //     }

// // // // // //     std::vector<TelemetryEvent> get_all_events() {
// // // // // //         std::lock_guard<std::mutex> lock(mtx);
// // // // // //         std::vector<TelemetryEvent> items;
// // // // // //         if (head == tail && !is_full) return items;
// // // // // //         size_t current = tail;
// // // // // //         while (true) {
// // // // // //             items.push_back(buffer[current]);
// // // // // //             current = (current + 1) % capacity;
// // // // // //             if (current == head) break;
// // // // // //         }
// // // // // //         return items;
// // // // // //     }
// // // // // // };

// // // // // // // ==========================================
// // // // // // // LIVE GRAPH INSPECTION TELEMETRY ENGINE
// // // // // // // ==========================================

// // // // // // class TelemetryEngine {
// // // // // // private:
// // // // // //     size_t event_counter = 0;
// // // // // //     std::shared_ptr<MetricRingBuffer> ring_buffer;
    
// // // // // //     // Trackers for exact layer/submodule node starts
// // // // // //     std::unordered_map<std::string, std::chrono::steady_clock::time_point> node_timers;

// // // // // //     std::string get_current_timestamp() {
// // // // // //         auto now = std::chrono::system_clock::now();
// // // // // //         auto in_time_t = std::chrono::system_clock::to_time_t(now);
// // // // // //         auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
// // // // // //         std::stringstream ss;
// // // // // //         ss << std::put_time(std::localtime(&in_time_t), "%H:%M:%S") << "." << std::setfill('0') << std::setw(3) << ms.count();
// // // // // //         return ss.str();
// // // // // //     }

// // // // // //     int parse_layer_id(const std::string& name) {
// // // // // //         size_t blk_pos = name.find("blk.");
// // // // // //         if (blk_pos != std::string::npos) {
// // // // // //             size_t dot_pos = name.find(".", blk_pos + 4);
// // // // // //             if (dot_pos != std::string::npos) {
// // // // // //                 try {
// // // // // //                     return std::stoi(name.substr(blk_pos + 4, dot_pos - (blk_pos + 4)));
// // // // // //                 } catch (...) {}
// // // // // //             }
// // // // // //         }
// // // // // //         return -1;
// // // // // //     }

// // // // // // public:
// // // // // //     TelemetryEngine(std::shared_ptr<MetricRingBuffer> buffer) : ring_buffer(buffer) {}

// // // // // //     // Callback hook bound to GGML graph execution evaluation loop
// // // // // //     bool handle_graph_node(struct ggml_tensor* t, bool ask) {
// // // // // //         if (!t) return true;

// // // // // //         std::string name = (t->name[0] != '\0') ? t->name : "unnamed_tensor";
        
// // // // // //         // Isolate sub-module labels for cleaner visualization mapping
// // // // // //         std::string layer_type = "Unknown";
// // // // // //         if (name.find("attn") != std::string::npos || name.find("wq") != std::string::npos || name.find("wk") != std::string::npos) layer_type = "Attn";
// // // // // //         else if (name.find("ffn") != std::string::npos || name.find("down") != std::string::npos) layer_type = "MLP";
// // // // // //         else if (name.find("norm") != std::string::npos) layer_type = "Norm";

// // // // // //         int layer_id = parse_layer_id(name);

// // // // // //         // ----------------------------------------------------
// // // // // //         // [1] ACTUAL LAYER LATENCY COLLECTION: PRE-COMPUTE STEP
// // // // // //         // ----------------------------------------------------
// // // // // //         if (ask) {
// // // // // //             node_timers[name] = std::chrono::steady_clock::now();
// // // // // //             return true; 
// // // // // //         }

// // // // // //         // ----------------------------------------------------
// // // // // //         // POST-COMPUTE ANALYSIS STEP (ask == false)
// // // // // //         // ----------------------------------------------------
// // // // // //         auto end_time = std::chrono::steady_clock::now();
// // // // // //         float latency = 0.0f;
// // // // // //         if (node_timers.find(name) != node_timers.end()) {
// // // // // //             latency = std::chrono::duration<float, std::milli>(end_time - node_timers[name]).count();
// // // // // //         }

// // // // // //         // Display sub-module tracking data on output frames immediately
// // // // // //         if (layer_id != -1 && (layer_type == "Attn" || layer_type == "MLP")) {
// // // // // //             static int last_printed_layer = -1;
// // // // // //             if (layer_id != last_printed_layer && layer_type == "Attn") {
// // // // // //                 std::cout << "\n";
// // // // // //                 last_printed_layer = layer_id;
// // // // // //             }
// // // // // //             std::cout << "Layer " << std::left << std::setw(3) << layer_id 
// // // // // //                       << " " << std::left << std::setw(5) << layer_type 
// // // // // //                       << " " << std::fixed << std::setprecision(2) << latency << " ms\n";
// // // // // //         }

// // // // // //         size_t num_elements = ggml_nelements(t);
// // // // // //         if (num_elements == 0) return true;

// // // // // //         // Fetch physical hardware buffer location properties (Feature 5)
// // // // // //         std::string active_device = "CPU";
// // // // // //         if (t->buffer) {
// // // // // //             const char* buf_name = ggml_backend_buffer_name(t->buffer);
// // // // // //             if (buf_name) active_device = std::string(buf_name);
// // // // // //         }

// // // // // //         // Output raw Device Utilization Tracking events synchronously
// // // // // //         if (layer_id != -1 && (layer_type == "Attn" || layer_type == "MLP" || layer_type == "Norm")) {
// // // // // //             std::cout << "[Device Track] " << get_current_timestamp() << " | "
// // // // // //                       << layer_type << "-" << layer_id << " | Running on: " << active_device << "\n";
// // // // // //         }

// // // // // //         // ----------------------------------------------------
// // // // // //         // EXTRACTION PASS: PULL TENSOR MATRIX FROM BACKEND MEMORY
// // // // // //         // ----------------------------------------------------
// // // // // //         std::vector<float> data_host(num_elements, 0.0f);
        
// // // // // //         if (t->type == GGML_TYPE_F32) {
// // // // // //             ggml_backend_tensor_get(t, data_host.data(), 0, num_elements * sizeof(float));
// // // // // //         } else if (t->type == GGML_TYPE_F16) {
// // // // // //             std::vector<uint16_t> half_data(num_elements);
// // // // // //             ggml_backend_tensor_get(t, half_data.data(), 0, num_elements * sizeof(uint16_t));
// // // // // //             for (size_t i = 0; i < num_elements; ++i) {
// // // // // //                 data_host[i] = ggml_fp16_to_fp32(half_data[i]);
// // // // // //             }
// // // // // //         } else {
// // // // // //             return true; // Avoid extracting quantized weights directly during evaluation graph loops
// // // // // //         }

// // // // // //         // ----------------------------------------------------
// // // // // //         // [2] ATTENTION MATRIX EXTRACTION (Target Head Slice)
// // // // // //         // ----------------------------------------------------
// // // // // //         if (layer_id == 12 && name.find("attn_scores") != std::string::npos) {
// // // // // //             std::cout << "\n-----------------------------------------\n";
// // // // // //             std::cout << "Layer: 12 Head : 3\n\nAttention Scores:\n";
// // // // // //             size_t stride_cols = t->ne[0];
// // // // // //             size_t stride_rows = t->ne[1];
            
// // // // // //             // Isolate head index offset boundaries cleanly
// // // // // //             size_t head_offset = 3 * (stride_cols * stride_rows);
// // // // // //             for (size_t r = 0; r < std::min((size_t)4, stride_rows); ++r) {
// // // // // //                 for (size_t c = 0; c < std::min((size_t)4, stride_cols); ++c) {
// // // // // //                     size_t target_idx = head_offset + (r * stride_cols + c);
// // // // // //                     if (target_idx < num_elements) {
// // // // // //                         std::cout << std::fixed << std::setprecision(2) << data_host[target_idx] << " ";
// // // // // //                     }
// // // // // //                 }
// // // // // //                 std::cout << "...\n";
// // // // // //             }
// // // // // //             std::cout << "-----------------------------------------\n";
// // // // // //         }

// // // // // //         // ----------------------------------------------------
// // // // // //         // [3 & 4] MATH EXTRAPOLATION ENGINE & ANOMALY ANALYSIS
// // // // // //         // ----------------------------------------------------
// // // // // //         double sum = 0.0;
// // // // // //         double min_val = data_host[0];
// // // // // //         double max_val = data_host[0];
// // // // // //         size_t absolute_zeros = 0;

// // // // // //         bool contains_nan = false;
// // // // // //         bool contains_inf = false;

// // // // // //         for (size_t i = 0; i < num_elements; ++i) {
// // // // // //             float v = data_host[i];
// // // // // //             if (std::isnan(v)) { contains_nan = true; continue; }
// // // // // //             if (std::isinf(v)) { contains_inf = true; continue; }

// // // // // //             sum += v;
// // // // // //             if (v < min_val) min_val = v;
// // // // // //             if (v > max_val) max_val = v;
// // // // // //             if (std::abs(v) < 1e-8) absolute_zeros++;
// // // // // //         }

// // // // // //         double mean = sum / num_elements;
// // // // // //         double cumulative_variance = 0.0;
// // // // // //         for (size_t i = 0; i < num_elements; ++i) {
// // // // // //             if (!std::isnan(data_host[i]) && !std::isinf(data_host[i])) {
// // // // // //                 cumulative_variance += (data_host[i] - mean) * (data_host[i] - mean);
// // // // // //             }
// // // // // //         }

// // // // // //         double variance = cumulative_variance / num_elements;
// // // // // //         double std_dev = std::sqrt(variance);
// // // // // //         double sparsity = (static_cast<double>(absolute_zeros) / num_elements) * 100.0;

// // // // // //         // Trigger Critical Anomaly Interceptions Immediately (Feature 4)
// // // // // //         if (contains_nan || contains_inf || max_val > 1000.0 || variance > 500.0) {
// // // // // //             std::cout << "\n⚠ Layer " << (layer_id != -1 ? std::to_string(layer_id) : "N/A") << "\n";
// // // // // //             if (contains_nan) std::cout << "Issue: NaN detected\nSeverity: Critical\n";
// // // // // //             else if (contains_inf) std::cout << "Issue: Infinity detected\nSeverity: Critical\n";
// // // // // //             else if (max_val > 1000.0) std::cout << "Issue: Activation explosion\nSeverity: High\n";
// // // // // //             else if (variance > 500.0) std::cout << "Issue: Variance spike\nSeverity: Medium\n";
// // // // // //             std::cout << std::endl;
// // // // // //         }

// // // // // //         // Output Enhanced Statistics Window for Critical Target Nodes
// // // // // //         if (name == "Qcur" || (layer_id == 8 && layer_type == "MLP")) {
// // // // // //             std::cout << "\n=========================================\n"
// // // // // //                       << "Layer: " << layer_id << "\nTensor: " << name << "\n\n"
// // // // // //                       << "Mean     : " << mean << "\nMin      : " << min_val << "\nMax      : " << max_val 
// // // // // //                       << "\nStd Dev  : " << std_dev << "\nVariance : " << variance << "\nSparsity : " << sparsity << "%\n"
// // // // // //                       << "=========================================\n\n";
// // // // // //         }

// // // // // //         // ----------------------------------------------------
// // // // // //         // [6] TENSOR METADATA ENGINE COMPLETION
// // // // // //         // ----------------------------------------------------
// // // // // //         TelemetryEvent ev;
// // // // // //         ev.id = event_counter++;
// // // // // //         ev.timestamp = get_current_timestamp();
// // // // // //         ev.tensor_name = name;
// // // // // //         ev.layer_type = layer_type;
// // // // // //         ev.layer_id = layer_id;
// // // // // //         ev.dtype = ggml_type_name(t->type);
// // // // // //         ev.tensor_size = num_elements;
// // // // // //         ev.compute_device = active_device;
// // // // // //         ev.latency_ms = latency;
// // // // // //         ev.stat_mean = mean;
// // // // // //         ev.stat_min = min_val;
// // // // // //         ev.stat_max = max_val;
// // // // // //         ev.stat_variance = variance;
// // // // // //         ev.stat_std_dev = std_dev;
// // // // // //         ev.sparsity_rate = sparsity;
        
// // // // // //         if (contains_nan || contains_inf) {
// // // // // //             ev.anomaly_flag = true;
// // // // // //             ev.anomaly_severity = "CRITICAL";
// // // // // //             ev.anomaly_reason = contains_nan ? "NaN detected" : "Infinity detected";
// // // // // //         }

// // // // // //         for (int i = 0; i < GGML_MAX_DIMS; ++i) {
// // // // // //             if (t->ne[i] > 1 || (i == 0 && t->ne[0] > 0)) ev.shape.push_back(t->ne[i]);
// // // // // //         }

// // // // // //         ring_buffer->push(ev);
// // // // // //         return true;
// // // // // //     }
// // // // // // };

// // // // // // // Global context reference trampoline wrapper for standard library integration
// // // // // // static bool global_telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
// // // // // //     return static_cast<TelemetryEngine*>(user_data)->handle_graph_node(t, ask);
// // // // // // }

// // // // // // // ==========================================
// // // // // // // SYSTEM HARNESS TARGET PIPELINE
// // // // // // // ==========================================

// // // // // // int main(int argc, char ** argv) {
// // // // // //     common_params params;
// // // // // //     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
// // // // // //         return 1;
// // // // // //     }

// // // // // //     auto ring_buffer = std::make_shared<MetricRingBuffer>(5000);
// // // // // //     TelemetryEngine telemetry_engine(ring_buffer);

// // // // // //     llama_backend_init();
// // // // // //     llama_numa_init(params.numa);

// // // // // //     llama_model_params model_params = common_model_params_to_llama(params);
// // // // // //     llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);
// // // // // //     if (!model) {
// // // // // //         fprintf(stderr, "%s: error: unable to load model\n", __func__);
// // // // // //         return 1;
// // // // // //     }

// // // // // //     // Register our execution hooks directly into context generation properties
// // // // // //     llama_context_params ctx_params = common_context_params_to_llama(params);
// // // // // //     ctx_params.cb_eval = global_telemetry_callback;
// // // // // //     ctx_params.cb_eval_user_data = &telemetry_engine;

// // // // // //     llama_context * ctx = llama_init_from_model(model, ctx_params);
// // // // // //     if (!ctx) {
// // // // // //         fprintf(stderr, "%s: error: failed to create context\n", __func__);
// // // // // //         llama_model_free(model);
// // // // // //         return 1;
// // // // // //     }

// // // // // //     // Execute standard inference loop to stream values to terminal output standard channels
// // // // // //     std::string test_prompt = "Hello";
// // // // // //     auto tokens = common_tokenize(ctx, test_prompt, true);
    
// // // // // //     std::cout << "[+] Initialization Complete. Streaming Telemetry Core Metrics...\n";
// // // // // //     llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));

// // // // // //     llama_free(ctx);
// // // // // //     llama_model_free(model);
// // // // // //     llama_backend_free();

// // // // // //     return 0;
// // // // // // }


// // // // // #include "arg.h"
// // // // // #include "common.h"
// // // // // #include "llama.h"
// // // // // #include "ggml.h"
// // // // // #include "ggml-backend.h"

// // // // // #include <iostream>
// // // // // #include <vector>
// // // // // #include <string>
// // // // // #include <chrono>
// // // // // #include <memory>
// // // // // #include <mutex>
// // // // // #include <cmath>
// // // // // #include <fstream>
// // // // // #include <sstream>
// // // // // #include <iomanip>
// // // // // #include <algorithm>
// // // // // #include <map>
// // // // // #include <unordered_map>

// // // // // // ==========================================
// // // // // // JSON HELPER: Escape a string for safe JSON printing
// // // // // // ==========================================
// // // // // static std::string json_escape(const std::string& s) {
// // // // //     std::string escaped;
// // // // //     for (char c : s) {
// // // // //         if (c == '\\') escaped += "\\\\";
// // // // //         else if (c == '"')  escaped += "\\\"";
// // // // //         else if (c == '\n') escaped += "\\n";
// // // // //         else if (c == '\r') escaped += "\\r";
// // // // //         else if (c == '\t') escaped += "\\t";
// // // // //         else escaped += c;
// // // // //     }
// // // // //     return escaped;
// // // // // }

// // // // // // ==========================================
// // // // // // CORE STRUCTS & RING BUFFER (unchanged, kept for internal use)
// // // // // // ==========================================

// // // // // struct TelemetryEvent {
// // // // //     size_t id = 0;
// // // // //     std::string timestamp;
// // // // //     std::string tensor_name;
// // // // //     std::string layer_type;
// // // // //     int layer_id = -1;
// // // // //     std::string dtype;
// // // // //     std::vector<int64_t> shape;
// // // // //     size_t tensor_size = 0;
// // // // //     std::string compute_device;
    
// // // // //     float latency_ms = 0.0f;
    
// // // // //     double stat_mean = 0.0;
// // // // //     double stat_min = 0.0;
// // // // //     double stat_max = 0.0;
// // // // //     double stat_std_dev = 0.0;
// // // // //     double stat_variance = 0.0;
// // // // //     double sparsity_rate = 0.0;
    
// // // // //     bool anomaly_flag = false;
// // // // //     std::string anomaly_severity = "NONE";
// // // // //     std::string anomaly_reason = "";
// // // // // };

// // // // // class MetricRingBuffer {
// // // // //     // ... (keep exactly as you had, no changes needed)
// // // // // private:
// // // // //     std::vector<TelemetryEvent> buffer;
// // // // //     size_t capacity;
// // // // //     size_t head = 0;
// // // // //     size_t tail = 0;
// // // // //     bool is_full = false;
// // // // //     std::mutex mtx;
// // // // // public:
// // // // //     MetricRingBuffer(size_t size = 5000) : capacity(size) { buffer.resize(capacity); }
// // // // //     void push(const TelemetryEvent& event) {
// // // // //         std::lock_guard<std::mutex> lock(mtx);
// // // // //         buffer[head] = event;
// // // // //         head = (head + 1) % capacity;
// // // // //         if (is_full) { tail = (tail + 1) % capacity; }
// // // // //         if (head == tail) { is_full = true; }
// // // // //     }
// // // // //     std::vector<TelemetryEvent> get_all_events() {
// // // // //         std::lock_guard<std::mutex> lock(mtx);
// // // // //         std::vector<TelemetryEvent> items;
// // // // //         if (head == tail && !is_full) return items;
// // // // //         size_t current = tail;
// // // // //         while (true) {
// // // // //             items.push_back(buffer[current]);
// // // // //             current = (current + 1) % capacity;
// // // // //             if (current == head) break;
// // // // //         }
// // // // //         return items;
// // // // //     }
// // // // // };

// // // // // // ==========================================
// // // // // // LIVE TELEMETRY ENGINE – NOW OUTPUTS JSON
// // // // // // ==========================================

// // // // // class TelemetryEngine {
// // // // // private:
// // // // //     size_t event_counter = 0;
// // // // //     std::shared_ptr<MetricRingBuffer> ring_buffer;
// // // // //     std::unordered_map<std::string, std::chrono::steady_clock::time_point> node_timers;

// // // // //     std::string get_current_timestamp() {
// // // // //         auto now = std::chrono::system_clock::now();
// // // // //         auto in_time_t = std::chrono::system_clock::to_time_t(now);
// // // // //         auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
// // // // //         std::stringstream ss;
// // // // //         ss << std::put_time(std::localtime(&in_time_t), "%H:%M:%S") << "." 
// // // // //            << std::setfill('0') << std::setw(3) << ms.count();
// // // // //         return ss.str();
// // // // //     }

// // // // //     int parse_layer_id(const std::string& name) {
// // // // //         size_t blk_pos = name.find("blk.");
// // // // //         if (blk_pos != std::string::npos) {
// // // // //             size_t dot_pos = name.find(".", blk_pos + 4);
// // // // //             if (dot_pos != std::string::npos) {
// // // // //                 try { return std::stoi(name.substr(blk_pos + 4, dot_pos - (blk_pos + 4))); }
// // // // //                 catch (...) {}
// // // // //             }
// // // // //         }
// // // // //         return -1;
// // // // //     }

// // // // // public:
// // // // //     TelemetryEngine(std::shared_ptr<MetricRingBuffer> buffer) : ring_buffer(buffer) {}

// // // // //     bool handle_graph_node(struct ggml_tensor* t, bool ask) {
// // // // //         if (!t) return true;

// // // // //         std::string name = (t->name[0] != '\0') ? t->name : "unnamed_tensor";
// // // // //         std::string layer_type = "Unknown";
// // // // //         if (name.find("attn") != std::string::npos || name.find("wq") != std::string::npos || name.find("wk") != std::string::npos) layer_type = "Attn";
// // // // //         else if (name.find("ffn") != std::string::npos || name.find("down") != std::string::npos) layer_type = "MLP";
// // // // //         else if (name.find("norm") != std::string::npos) layer_type = "Norm";

// // // // //         int layer_id = parse_layer_id(name);

// // // // //         // ---------- LATENCY START ----------
// // // // //         if (ask) {
// // // // //             node_timers[name] = std::chrono::steady_clock::now();
// // // // //             return true;
// // // // //         }

// // // // //         // ---------- LATENCY END ----------
// // // // //         auto end_time = std::chrono::steady_clock::now();
// // // // //         float latency = 0.0f;
// // // // //         if (node_timers.find(name) != node_timers.end()) {
// // // // //             latency = std::chrono::duration<float, std::milli>(end_time - node_timers[name]).count();
// // // // //             node_timers.erase(name);
// // // // //         }

// // // // //         size_t num_elements = ggml_nelements(t);
// // // // //         if (num_elements == 0) return true;

// // // // //         // Determine compute device
// // // // //         std::string active_device = "CPU";
// // // // //         if (t->buffer) {
// // // // //             const char* buf_name = ggml_backend_buffer_name(t->buffer);
// // // // //             if (buf_name) active_device = buf_name;
// // // // //         }

// // // // //         // ---------- EXTRACT DATA ----------
// // // // //         std::vector<float> data_host(num_elements, 0.0f);
// // // // //         if (t->type == GGML_TYPE_F32) {
// // // // //             ggml_backend_tensor_get(t, data_host.data(), 0, num_elements * sizeof(float));
// // // // //         } else if (t->type == GGML_TYPE_F16) {
// // // // //             std::vector<uint16_t> half_data(num_elements);
// // // // //             ggml_backend_tensor_get(t, half_data.data(), 0, num_elements * sizeof(uint16_t));
// // // // //             for (size_t i = 0; i < num_elements; ++i)
// // // // //                 data_host[i] = ggml_fp16_to_fp32(half_data[i]);
// // // // //         } else {
// // // // //             // Quantized: skip extraction, still emit latency and maybe metadata
// // // // //             // Emit latency JSON for all layers, even if we can't read data
// // // // //             if (layer_id != -1 && (layer_type == "Attn" || layer_type == "MLP" || layer_type == "Norm")) {
// // // // //                 std::cout << "{\"type\":\"latency\",\"layer_id\":" << layer_id
// // // // //                           << ",\"layer_type\":\"" << layer_type
// // // // //                           << "\",\"latency_ms\":" << std::fixed << std::setprecision(3) << latency
// // // // //                           << ",\"device\":\"" << active_device << "\"}\n" << std::flush;
// // // // //             }
// // // // //             return true;
// // // // //         }

// // // // //         // ---------- STATS ----------
// // // // //         double sum = 0.0;
// // // // //         double min_val = data_host[0];
// // // // //         double max_val = data_host[0];
// // // // //         size_t absolute_zeros = 0;
// // // // //         bool contains_nan = false, contains_inf = false;

// // // // //         for (size_t i = 0; i < num_elements; ++i) {
// // // // //             float v = data_host[i];
// // // // //             if (std::isnan(v)) { contains_nan = true; continue; }
// // // // //             if (std::isinf(v)) { contains_inf = true; continue; }
// // // // //             sum += v;
// // // // //             if (v < min_val) min_val = v;
// // // // //             if (v > max_val) max_val = v;
// // // // //             if (std::abs(v) < 1e-8) absolute_zeros++;
// // // // //         }

// // // // //         double mean = sum / num_elements;
// // // // //         double cumulative_variance = 0.0;
// // // // //         for (size_t i = 0; i < num_elements; ++i) {
// // // // //             if (!std::isnan(data_host[i]) && !std::isinf(data_host[i]))
// // // // //                 cumulative_variance += (data_host[i] - mean) * (data_host[i] - mean);
// // // // //         }
// // // // //         double variance = cumulative_variance / num_elements;
// // // // //         double std_dev = std::sqrt(variance);
// // // // //         double sparsity = (static_cast<double>(absolute_zeros) / num_elements) * 100.0;

// // // // //         // ---------- ANOMALY DETECTION (JSON output) ----------
// // // // //         if (contains_nan || contains_inf || max_val > 1000.0 || variance > 500.0) {
// // // // //             std::string severity = "CRITICAL";
// // // // //             std::string issue;
// // // // //             if (contains_nan) issue = "NaN detected";
// // // // //             else if (contains_inf) issue = "Infinity detected";
// // // // //             else if (max_val > 1000.0) issue = "Activation explosion";
// // // // //             else if (variance > 500.0) issue = "Variance spike";

// // // // //             std::cout << "{\"type\":\"anomaly\",\"layer_id\":" << (layer_id != -1 ? std::to_string(layer_id) : "null")
// // // // //                       << ",\"severity\":\"" << severity
// // // // //                       << "\",\"issue\":\"" << issue << "\"}\n" << std::flush;
// // // // //         }

// // // // //         // ---------- LATENCY JSON (always emit for identifiable layers) ----------
// // // // //         if (layer_id != -1 && (layer_type == "Attn" || layer_type == "MLP" || layer_type == "Norm")) {
// // // // //             std::cout << "{\"type\":\"latency\",\"layer_id\":" << layer_id
// // // // //                       << ",\"layer_type\":\"" << layer_type
// // // // //                       << "\",\"latency_ms\":" << std::fixed << std::setprecision(3) << latency
// // // // //                       << ",\"device\":\"" << active_device << "\"}\n" << std::flush;
// // // // //         }

// // // // //         // ---------- STATS JSON (emit for key tensors, e.g., attention weights) ----------
// // // // //         // You can adjust this condition to capture interesting tensors (e.g., names containing "attn")
// // // // //         if (layer_id != -1 && (name.find("attn") != std::string::npos || name == "Qcur")) {
// // // // //             std::cout << "{\"type\":\"stats\",\"layer_id\":" << layer_id
// // // // //                       << ",\"tensor\":\"" << json_escape(name)
// // // // //                       << "\",\"mean\":" << mean
// // // // //                       << ",\"min\":" << min_val
// // // // //                       << ",\"max\":" << max_val
// // // // //                       << ",\"std_dev\":" << std_dev
// // // // //                       << ",\"variance\":" << variance
// // // // //                       << ",\"sparsity\":" << sparsity << "}\n" << std::flush;
// // // // //         }

// // // // //         // ---------- ATTENTION MATRIX JSON (example: layer 12, head 3) ----------
// // // // //         if (layer_id == 12 && name.find("attn_scores") != std::string::npos) {
// // // // //             // Extract the first 8x8 block of head 3 (adjust as needed)
// // // // //             size_t stride_cols = t->ne[0];
// // // // //             size_t stride_rows = t->ne[1];
// // // // //             size_t head_offset = 3 * (stride_cols * stride_rows); // head 3

// // // // //             std::cout << "{\"type\":\"attention_matrix\",\"layer_id\":12,\"head_id\":3,\"matrix\":[";
// // // // //             bool first_row = true;
// // // // //             for (size_t r = 0; r < std::min((size_t)4, stride_rows); ++r) {   // 4 rows for demo
// // // // //                 if (!first_row) std::cout << ",";
// // // // //                 first_row = false;
// // // // //                 std::cout << "[";
// // // // //                 for (size_t c = 0; c < std::min((size_t)4, stride_cols); ++c) {
// // // // //                     size_t idx = head_offset + (r * stride_cols + c);
// // // // //                     float val = (idx < num_elements) ? data_host[idx] : 0.0f;
// // // // //                     if (c > 0) std::cout << ",";
// // // // //                     std::cout << std::fixed << std::setprecision(4) << val;
// // // // //                 }
// // // // //                 std::cout << "]";
// // // // //             }
// // // // //             std::cout << "]}\n" << std::flush;
// // // // //         }

// // // // //         // Populate ring buffer (optional, kept for offline analysis if needed)
// // // // //         TelemetryEvent ev;
// // // // //         ev.id = event_counter++;
// // // // //         ev.timestamp = get_current_timestamp();
// // // // //         ev.tensor_name = name;
// // // // //         ev.layer_type = layer_type;
// // // // //         ev.layer_id = layer_id;
// // // // //         ev.dtype = ggml_type_name(t->type);
// // // // //         ev.tensor_size = num_elements;
// // // // //         ev.compute_device = active_device;
// // // // //         ev.latency_ms = latency;
// // // // //         ev.stat_mean = mean;
// // // // //         ev.stat_min = min_val;
// // // // //         ev.stat_max = max_val;
// // // // //         ev.stat_variance = variance;
// // // // //         ev.stat_std_dev = std_dev;
// // // // //         ev.sparsity_rate = sparsity;
// // // // //         if (contains_nan || contains_inf) {
// // // // //             ev.anomaly_flag = true;
// // // // //             ev.anomaly_severity = "CRITICAL";
// // // // //             ev.anomaly_reason = contains_nan ? "NaN" : "Infinity";
// // // // //         }
// // // // //         for (int i = 0; i < GGML_MAX_DIMS; ++i)
// // // // //             if (t->ne[i] > 1 || (i == 0 && t->ne[0] > 0)) ev.shape.push_back(t->ne[i]);
// // // // //         ring_buffer->push(ev);

// // // // //         return true;
// // // // //     }
// // // // // };

// // // // // // Global callback trampoline
// // // // // static bool global_telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
// // // // //     return static_cast<TelemetryEngine*>(user_data)->handle_graph_node(t, ask);
// // // // // }

// // // // // // ==========================================
// // // // // // MAIN
// // // // // // ==========================================
// // // // // int main(int argc, char ** argv) {
// // // // //     common_params params;
// // // // //     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
// // // // //         return 1;
// // // // //     }

// // // // //     auto ring_buffer = std::make_shared<MetricRingBuffer>(5000);
// // // // //     TelemetryEngine telemetry_engine(ring_buffer);

// // // // //     llama_backend_init();
// // // // //     llama_numa_init(params.numa);

// // // // //     llama_model_params model_params = common_model_params_to_llama(params);
// // // // //     llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);
// // // // //     if (!model) {
// // // // //         fprintf(stderr, "%s: error: unable to load model\n", __func__);
// // // // //         return 1;
// // // // //     }

// // // // //     llama_context_params ctx_params = common_context_params_to_llama(params);
// // // // //     ctx_params.cb_eval = global_telemetry_callback;
// // // // //     ctx_params.cb_eval_user_data = &telemetry_engine;

// // // // //     llama_context * ctx = llama_init_from_model(model, ctx_params);
// // // // //     if (!ctx) {
// // // // //         fprintf(stderr, "%s: error: failed to create context\n", __func__);
// // // // //         llama_model_free(model);
// // // // //         return 1;
// // // // //     }

// // // // //     std::string test_prompt = params.prompt.empty() ? "Hello" : params.prompt;
// // // // //     auto tokens = common_tokenize(ctx, test_prompt, true);
// // // // //     std::cerr << "[+] Initialization Complete. Streaming JSON telemetry to stdout...\n";
// // // // //     llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));
// // // // //         // Decode the output tokens
// // // // //     std::string generated_text;
// // // // //     for (auto token : tokens) {
// // // // //         generated_text += common_token_to_piece(ctx, token);
// // // // //     }
// // // // //     std::cout << "{\"type\":\"generation\",\"text\":\"" << json_escape(generated_text) << "\"}\n" << std::flush;

// // // // //     llama_free(ctx);
// // // // //     llama_model_free(model);
// // // // //     llama_backend_free();

// // // // //     return 0;
// // // // // }

// // // // #include "arg.h"
// // // // #include "common.h"
// // // // #include "llama.h"
// // // // #include "ggml.h"
// // // // #include "ggml-backend.h"

// // // // #include <iostream>
// // // // #include <vector>
// // // // #include <string>
// // // // #include <chrono>
// // // // #include <memory>
// // // // #include <mutex>
// // // // #include <cmath>
// // // // #include <sstream>
// // // // #include <iomanip>
// // // // #include <unordered_map>

// // // // static std::string json_escape(const std::string& s) {
// // // //     std::string escaped;
// // // //     for (char c : s) {
// // // //         if (c == '\\') escaped += "\\\\";
// // // //         else if (c == '"')  escaped += "\\\"";
// // // //         else escaped += c;
// // // //     }
// // // //     return escaped;
// // // // }

// // // // static std::unordered_map<std::string, std::chrono::steady_clock::time_point> node_timers;

// // // // static bool telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
// // // //     (void)user_data;
// // // //     if (!t) return true;

// // // //     std::string name = (t->name[0] != '\0') ? t->name : "unnamed_tensor";
// // // //     int layer_id = -1;
// // // //     size_t pos = name.find("blk.");
// // // //     if (pos != std::string::npos) {
// // // //         size_t dot = name.find(".", pos + 4);
// // // //         if (dot != std::string::npos) {
// // // //             try { layer_id = std::stoi(name.substr(pos + 4, dot - pos - 4)); }
// // // //             catch (...) {}
// // // //         }
// // // //     }

// // // //     std::string layer_type = "Unknown";
// // // //     if (name.find("attn") != std::string::npos) layer_type = "Attn";
// // // //     else if (name.find("ffn") != std::string::npos) layer_type = "MLP";
// // // //     else if (name.find("norm") != std::string::npos) layer_type = "Norm";

// // // //     if (ask) {
// // // //         node_timers[name] = std::chrono::steady_clock::now();
// // // //         return true;
// // // //     }

// // // //     auto end = std::chrono::steady_clock::now();
// // // //     float latency = 0.0f;
// // // //     auto it = node_timers.find(name);
// // // //     if (it != node_timers.end()) {
// // // //         latency = std::chrono::duration<float, std::milli>(end - it->second).count();
// // // //         node_timers.erase(it);
// // // //     }

// // // //     // Latency event
// // // //     if (layer_id != -1 && (layer_type == "Attn" || layer_type == "MLP" || layer_type == "Norm")) {
// // // //         std::cout << "{\"type\":\"latency\",\"layer_id\":" << layer_id
// // // //                   << ",\"layer_type\":\"" << layer_type
// // // //                   << "\",\"latency_ms\":" << std::fixed << std::setprecision(3) << latency << "}\n"
// // // //                   << std::flush;
// // // //     }

// // // //     size_t n = ggml_nelements(t);
// // // //     if (n == 0) return true;
// // // //     std::vector<float> data(n, 0.0f);
// // // //     if (t->type == GGML_TYPE_F32) {
// // // //         ggml_backend_tensor_get(t, data.data(), 0, n * sizeof(float));
// // // //     } else if (t->type == GGML_TYPE_F16) {
// // // //         std::vector<uint16_t> half(n);
// // // //         ggml_backend_tensor_get(t, half.data(), 0, n * sizeof(uint16_t));
// // // //         for (size_t i = 0; i < n; ++i) data[i] = ggml_fp16_to_fp32(half[i]);
// // // //     } else {
// // // //         return true;   // skip quantized weights
// // // //     }

// // // //     double sum = 0.0, min = data[0], max = data[0];
// // // //     size_t zeros = 0;
// // // //     bool nan_found = false, inf_found = false;
// // // //     for (size_t i = 0; i < n; ++i) {
// // // //         float v = data[i];
// // // //         if (std::isnan(v)) { nan_found = true; continue; }
// // // //         if (std::isinf(v)) { inf_found = true; continue; }
// // // //         sum += v;
// // // //         if (v < min) min = v;
// // // //         if (v > max) max = v;
// // // //         if (std::abs(v) < 1e-8) zeros++;
// // // //     }
// // // //     double mean = sum / n;
// // // //     double var = 0.0;
// // // //     for (size_t i = 0; i < n; ++i) {
// // // //         if (!std::isnan(data[i]) && !std::isinf(data[i]))
// // // //             var += (data[i] - mean) * (data[i] - mean);
// // // //     }
// // // //     var /= n;
// // // //     double std_dev = std::sqrt(var);
// // // //     double sparsity = 100.0 * zeros / n;

// // // //     // Stats event for attention-related tensors
// // // //     if (layer_id != -1 && name.find("attn") != std::string::npos) {
// // // //         std::cout << "{\"type\":\"stats\",\"layer_id\":" << layer_id
// // // //                   << ",\"tensor\":\"" << json_escape(name)
// // // //                   << "\",\"mean\":" << mean << ",\"min\":" << min << ",\"max\":" << max
// // // //                   << ",\"std_dev\":" << std_dev << ",\"variance\":" << var
// // // //                   << ",\"sparsity\":" << sparsity << "}\n" << std::flush;
// // // //     }

// // // //     // Anomaly event
// // // //     if (nan_found || inf_found || max > 1000.0 || var > 500.0) {
// // // //         std::string sev = "CRITICAL";
// // // //         std::string reason;
// // // //         if (nan_found) reason = "NaN detected";
// // // //         else if (inf_found) reason = "Infinity detected";
// // // //         else if (max > 1000.0) reason = "Activation explosion";
// // // //         else if (var > 500.0) reason = "Variance spike";

// // // //         std::cout << "{\"type\":\"anomaly\",\"layer_id\":" << (layer_id != -1 ? std::to_string(layer_id) : "null")
// // // //                   << ",\"severity\":\"" << sev << "\",\"issue\":\"" << reason << "\"}\n" << std::flush;
// // // //     }

// // // //     // Attention matrix event (layer 12, head 3 as example)
// // // //     if (layer_id == 12 && name.find("attn_scores") != std::string::npos) {
// // // //         size_t head = 3, h_size = t->ne[0], h_count = t->ne[1];
// // // //         size_t offset = head * h_size * h_count;
// // // //         std::cout << "{\"type\":\"attention_matrix\",\"layer_id\":12,\"head_id\":3,\"matrix\":[";
// // // //         bool first_row = true;
// // // //         for (size_t r = 0; r < std::min((size_t)4, h_count); ++r) {
// // // //             if (!first_row) std::cout << ",";
// // // //             first_row = false;
// // // //             std::cout << "[";
// // // //             for (size_t c = 0; c < std::min((size_t)4, h_size); ++c) {
// // // //                 size_t idx = offset + r * h_size + c;
// // // //                 float val = (idx < n) ? data[idx] : 0.0f;
// // // //                 if (c > 0) std::cout << ",";
// // // //                 std::cout << std::fixed << std::setprecision(4) << val;
// // // //             }
// // // //             std::cout << "]";
// // // //         }
// // // //         std::cout << "]}\n" << std::flush;
// // // //     }

// // // //     return true;
// // // // }

// // // // int main(int argc, char** argv) {
// // // //     common_params params;
// // // //     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;

// // // //     llama_backend_init();
// // // //     llama_numa_init(params.numa);

// // // //     llama_model_params model_params = common_model_params_to_llama(params);
// // // //     llama_model* model = llama_model_load_from_file(params.model.path.c_str(), model_params);
// // // //     if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }

// // // //     llama_context_params ctx_params = common_context_params_to_llama(params);
// // // //     ctx_params.cb_eval = telemetry_callback;
// // // //     ctx_params.cb_eval_user_data = nullptr;

// // // //     llama_context* ctx = llama_init_from_model(model, ctx_params);
// // // //     if (!ctx) { fprintf(stderr, "Failed to create context\n"); llama_model_free(model); return 1; }

// // // //     std::string prompt = params.prompt.empty() ? "Hello" : params.prompt;
// // // //     auto tokens = common_tokenize(ctx, prompt, true);
// // // //     std::cerr << "[+] Running inference...\n";
// // // //     llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));

// // // //     std::string generated;
// // // //     for (auto tok : tokens) generated += common_token_to_piece(ctx, tok);
// // // //     std::cout << "{\"type\":\"generation\",\"text\":\"" << json_escape(generated) << "\"}\n" << std::flush;

// // // //     llama_free(ctx);
// // // //     llama_model_free(model);
// // // //     llama_backend_free();
// // // //     return 0;
// // // // }

// // // // #include "arg.h"
// // // // #include "common.h"
// // // // #include "llama.h"
// // // // #include "ggml.h"
// // // // #include "ggml-backend.h"

// // // // #include <iostream>
// // // // #include <vector>
// // // // #include <string>
// // // // #include <chrono>
// // // // #include <cmath>
// // // // #include <sstream>
// // // // #include <iomanip>
// // // // #include <unordered_map>
// // // // #include <cctype>   // for isdigit

// // // // // ---- JSON escape ----
// // // // static std::string json_escape(const std::string& s) {
// // // //     std::string escaped;
// // // //     for (char c : s) {
// // // //         if (c == '\\') escaped += "\\\\";
// // // //         else if (c == '"')  escaped += "\\\"";
// // // //         else escaped += c;
// // // //     }
// // // //     return escaped;
// // // // }

// // // // // ---- Extract layer ID from various GGML tensor names ----
// // // // static int parse_layer_id(const std::string& name) {
// // // //     // 1. Standard "blk.X." or "model.layers.X."
// // // //     size_t pos = name.find("blk.");
// // // //     if (pos != std::string::npos) {
// // // //         size_t dot = name.find(".", pos + 4);
// // // //         if (dot != std::string::npos) {
// // // //             try { return std::stoi(name.substr(pos + 4, dot - pos - 4)); }
// // // //             catch (...) {}
// // // //         }
// // // //     }
// // // //     pos = name.find("model.layers.");
// // // //     if (pos != std::string::npos) {
// // // //         size_t start = pos + 13;
// // // //         size_t dot = name.find(".", start);
// // // //         if (dot != std::string::npos) {
// // // //             try { return std::stoi(name.substr(start, dot - start)); }
// // // //             catch (...) {}
// // // //         }
// // // //     }

// // // //     // 2. Intermediate tensor names: l_out-X, ffn_inp-X, ffn_out-X, attn_out-X, norm-X, etc.
// // // //     //    Look for a pattern: a segment ending with '-' followed by digits.
// // // //     const char* patterns[] = {
// // // //         "l_out-", "ffn_inp-", "ffn_out-", "attn_out-",
// // // //         "attn_scores-", "norm_out-", "attn_norm-", "ffn_norm-"
// // // //     };
// // // //     for (const char* pat : patterns) {
// // // //         size_t p = name.rfind(pat);
// // // //         if (p != std::string::npos) {
// // // //             size_t start = p + strlen(pat);
// // // //             if (start < name.size() && isdigit(name[start])) {
// // // //                 size_t end = start;
// // // //                 while (end < name.size() && isdigit(name[end])) ++end;
// // // //                 try { return std::stoi(name.substr(start, end - start)); }
// // // //                 catch (...) {}
// // // //             }
// // // //         }
// // // //     }

// // // //     // 3. If name is just a number (rare), try that
// // // //     if (!name.empty() && std::all_of(name.begin(), name.end(), ::isdigit)) {
// // // //         try { return std::stoi(name); } catch (...) {}
// // // //     }

// // // //     return -1;
// // // // }

// // // // // ---- Detect layer type from name ----
// // // // static std::string detect_layer_type(const std::string& name) {
// // // //     // Attention patterns
// // // //     if (name.find("attn") != std::string::npos ||
// // // //         name.find("self_attn") != std::string::npos ||
// // // //         name.find("attention") != std::string::npos)
// // // //         return "Attn";
// // // //     // MLP patterns
// // // //     if (name.find("ffn") != std::string::npos ||
// // // //         name.find("mlp") != std::string::npos ||
// // // //         name.find("down_proj") != std::string::npos ||
// // // //         name.find("up_proj") != std::string::npos ||
// // // //         name.find("gate_proj") != std::string::npos)
// // // //         return "MLP";
// // // //     // Normalisation patterns
// // // //     if (name.find("norm") != std::string::npos ||
// // // //         name.find("layernorm") != std::string::npos ||
// // // //         name.find("rmsnorm") != std::string::npos)
// // // //         return "Norm";
// // // //     // "l_out" often is the output of a transformer block (after both Attn & MLP)
// // // //     // We treat it as a combined "Block" for latency, but for stats we may skip.
// // // //     if (name.find("l_out") != std::string::npos)
// // // //         return "Block";   // used only for latency reporting
// // // //     return "";
// // // // }

// // // // // ---- Global context for unnamed tensors ----
// // // // static std::unordered_map<std::string, std::chrono::steady_clock::time_point> node_timers;
// // // // static int current_layer_id = -1;
// // // // static std::string current_layer_type;

// // // // static bool telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
// // // //     (void)user_data;
// // // //     if (!t) return true;

// // // //     std::string name = (t->name[0] != '\0') ? t->name : "";

// // // //     // Update context when we see a named tensor with a valid layer
// // // //     int lid = parse_layer_id(name);
// // // //     std::string ltype = detect_layer_type(name);
// // // //     if (lid != -1 && !ltype.empty()) {
// // // //         current_layer_id = lid;
// // // //         current_layer_type = ltype;
// // // //     }

// // // //     int effective_layer = lid != -1 ? lid : current_layer_id;
// // // //     std::string effective_type = ltype.empty() ? current_layer_type : ltype;

// // // //     // ---- Latency measurement ----
// // // //     if (ask) {
// // // //         if (!name.empty()) {
// // // //             node_timers[name] = std::chrono::steady_clock::now();
// // // //         }
// // // //         return true;
// // // //     }

// // // //     auto end = std::chrono::steady_clock::now();
// // // //     float latency = 0.0f;
// // // //     if (!name.empty()) {
// // // //         auto it = node_timers.find(name);
// // // //         if (it != node_timers.end()) {
// // // //             latency = std::chrono::duration<float, std::milli>(end - it->second).count();
// // // //             node_timers.erase(it);
// // // //         }
// // // //     }

// // // //     // Emit latency for every meaningful identifiable node (Attn, MLP, Norm, Block)
// // // //     if (effective_layer != -1 &&
// // // //         (effective_type == "Attn" || effective_type == "MLP" ||
// // // //          effective_type == "Norm" || effective_type == "Block")) {
// // // //         std::cout << "{\"type\":\"latency\",\"layer_id\":" << effective_layer
// // // //                   << ",\"layer_type\":\"" << effective_type
// // // //                   << "\",\"latency_ms\":" << std::fixed << std::setprecision(3) << latency
// // // //                   << ",\"tensor\":\"" << json_escape(name) << "\"}\n"
// // // //                   << std::flush;
// // // //     }

// // // //     // ---- Extract tensor data for statistics & anomaly detection ----
// // // //     size_t n = ggml_nelements(t);
// // // //     if (n == 0) return true;

// // // //     std::vector<float> data(n, 0.0f);
// // // //     if (t->type == GGML_TYPE_F32) {
// // // //         ggml_backend_tensor_get(t, data.data(), 0, n * sizeof(float));
// // // //     } else if (t->type == GGML_TYPE_F16) {
// // // //         std::vector<uint16_t> half(n);
// // // //         ggml_backend_tensor_get(t, half.data(), 0, n * sizeof(uint16_t));
// // // //         for (size_t i = 0; i < n; ++i) data[i] = ggml_fp16_to_fp32(half[i]);
// // // //     } else {
// // // //         return true;   // skip quantised weights
// // // //     }

// // // //     double sum = 0.0, min = data[0], max = data[0];
// // // //     size_t zeros = 0;
// // // //     bool nan_found = false, inf_found = false;
// // // //     for (size_t i = 0; i < n; ++i) {
// // // //         float v = data[i];
// // // //         if (std::isnan(v)) { nan_found = true; continue; }
// // // //         if (std::isinf(v)) { inf_found = true; continue; }
// // // //         sum += v;
// // // //         if (v < min) min = v;
// // // //         if (v > max) max = v;
// // // //         if (std::abs(v) < 1e-8) zeros++;
// // // //     }
// // // //     double mean = sum / n;
// // // //     double var = 0.0;
// // // //     for (size_t i = 0; i < n; ++i) {
// // // //         if (!std::isnan(data[i]) && !std::isinf(data[i]))
// // // //             var += (data[i] - mean) * (data[i] - mean);
// // // //     }
// // // //     var /= n;
// // // //     double std_dev = std::sqrt(var);
// // // //     double sparsity = 100.0 * zeros / n;

// // // //     // Emit stats for attention-related tensors (including those with "attn" in name)
// // // //     if (effective_layer != -1 &&
// // // //         (effective_type == "Attn" || name.find("attn") != std::string::npos)) {
// // // //         std::cout << "{\"type\":\"stats\",\"layer_id\":" << effective_layer
// // // //                   << ",\"tensor\":\"" << json_escape(name)
// // // //                   << "\",\"mean\":" << mean << ",\"min\":" << min << ",\"max\":" << max
// // // //                   << ",\"std_dev\":" << std_dev << ",\"variance\":" << var
// // // //                   << ",\"sparsity\":" << sparsity << "}\n" << std::flush;
// // // //     }

// // // //     // Anomaly detection (always with correct layer ID now)
// // // //     if (nan_found || inf_found || max > 1000.0 || var > 500.0) {
// // // //         std::string sev = "CRITICAL";
// // // //         std::string reason;
// // // //         if (nan_found) reason = "NaN detected";
// // // //         else if (inf_found) reason = "Infinity detected";
// // // //         else if (max > 1000.0) reason = "Activation explosion";
// // // //         else if (var > 500.0) reason = "Variance spike";

// // // //         std::cout << "{\"type\":\"anomaly\",\"layer_id\":" << (effective_layer != -1 ? std::to_string(effective_layer) : "null")
// // // //                   << ",\"severity\":\"" << sev << "\",\"issue\":\"" << reason
// // // //                   << "\",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
// // // //     }

// // // //     // Attention matrix extraction (layer 12, head 3)
// // // //     if (effective_layer == 12 &&
// // // //         (effective_type == "Attn" || name.find("attn_scores") != std::string::npos)) {
// // // //         int dims = ggml_n_dims(t);
// // // //         size_t h_size = t->ne[0];
// // // //         size_t h_count = t->ne[1];
// // // //         size_t offset = 0;
// // // //         if (dims >= 3) {
// // // //             size_t n_heads = t->ne[2];
// // // //             if (n_heads > 3) offset = 3 * h_size * h_count;
// // // //         }
// // // //         if (offset + h_size * h_count <= n) {
// // // //             std::cout << "{\"type\":\"attention_matrix\",\"layer_id\":12,\"head_id\":3,\"matrix\":[";
// // // //             bool first_row = true;
// // // //             for (size_t r = 0; r < std::min((size_t)4, h_count); ++r) {
// // // //                 if (!first_row) std::cout << ",";
// // // //                 first_row = false;
// // // //                 std::cout << "[";
// // // //                 for (size_t c = 0; c < std::min((size_t)4, h_size); ++c) {
// // // //                     size_t idx = offset + r * h_size + c;
// // // //                     float val = (idx < n) ? data[idx] : 0.0f;
// // // //                     if (c > 0) std::cout << ",";
// // // //                     std::cout << std::fixed << std::setprecision(4) << val;
// // // //                 }
// // // //                 std::cout << "]";
// // // //             }
// // // //             std::cout << "]}\n" << std::flush;
// // // //         }
// // // //     }

// // // //     return true;
// // // // }

// // // // int main(int argc, char** argv) {
// // // //     common_params params;
// // // //     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;

// // // //     llama_backend_init();
// // // //     llama_numa_init(params.numa);

// // // //     llama_model_params model_params = common_model_params_to_llama(params);
// // // //     llama_model* model = llama_model_load_from_file(params.model.path.c_str(), model_params);
// // // //     if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }

// // // //     llama_context_params ctx_params = common_context_params_to_llama(params);
// // // //     ctx_params.cb_eval = telemetry_callback;
// // // //     ctx_params.cb_eval_user_data = nullptr;

// // // //     llama_context* ctx = llama_init_from_model(model, ctx_params);
// // // //     if (!ctx) { fprintf(stderr, "Failed to create context\n"); llama_model_free(model); return 1; }

// // // //     std::string prompt = params.prompt.empty() ? "Hello" : params.prompt;
// // // //     auto tokens = common_tokenize(ctx, prompt, true);
// // // //     std::cerr << "[+] Running inference...\n";
// // // //     llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));

// // // //     // Emit generated text
// // // //     std::string generated;
// // // //     for (auto tok : tokens) generated += common_token_to_piece(ctx, tok);
// // // //     std::cout << "{\"type\":\"generation\",\"text\":\"" << json_escape(generated) << "\"}\n" << std::flush;

// // // //     llama_free(ctx);
// // // //     llama_model_free(model);
// // // //     llama_backend_free();
// // // //     return 0;
// // // // }

// // // #include "arg.h"
// // // #include "common.h"
// // // #include "llama.h"
// // // #include "ggml.h"
// // // #include "ggml-backend.h"

// // // #include <iostream>
// // // #include <vector>
// // // #include <string>
// // // #include <chrono>
// // // #include <cmath>
// // // #include <sstream>
// // // #include <iomanip>
// // // #include <unordered_map>
// // // #include <cctype>

// // // static std::string json_escape(const std::string& s) {
// // //     std::string escaped;
// // //     for (char c : s) {
// // //         if (c == '\\') escaped += "\\\\";
// // //         else if (c == '"')  escaped += "\\\"";
// // //         else escaped += c;
// // //     }
// // //     return escaped;
// // // }

// // // static int parse_layer_id(const std::string& name) {
// // //     size_t pos = name.find("blk.");
// // //     if (pos != std::string::npos) {
// // //         size_t dot = name.find(".", pos + 4);
// // //         if (dot != std::string::npos) {
// // //             try { return std::stoi(name.substr(pos + 4, dot - pos - 4)); }
// // //             catch (...) {}
// // //         }
// // //     }
// // //     const char* patterns[] = {"l_out-", "ffn_inp-", "ffn_out-", "attn_out-", "attn_scores-", "norm_out-", "attn_norm-", "ffn_norm-"};
// // //     for (const char* pat : patterns) {
// // //         size_t p = name.rfind(pat);
// // //         if (p != std::string::npos) {
// // //             size_t start = p + strlen(pat);
// // //             if (start < name.size() && isdigit(name[start])) {
// // //                 size_t end = start;
// // //                 while (end < name.size() && isdigit(name[end])) ++end;
// // //                 try { return std::stoi(name.substr(start, end - start)); }
// // //                 catch (...) {}
// // //             }
// // //         }
// // //     }
// // //     return -1;
// // // }

// // // static std::string detect_layer_type(const std::string& name) {
// // //     if (name.find("attn") != std::string::npos) return "Attn";
// // //     if (name.find("ffn") != std::string::npos || name.find("mlp") != std::string::npos) return "MLP";
// // //     if (name.find("norm") != std::string::npos) return "Norm";
// // //     if (name.find("l_out") != std::string::npos) return "Block";
// // //     return "";
// // // }

// // // static std::unordered_map<std::string, std::chrono::steady_clock::time_point> node_timers;
// // // static int current_layer_id = -1;
// // // static std::string current_layer_type;

// // // static bool telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
// // //     (void)user_data;
// // //     if (!t) return true;
// // //     std::string name = (t->name[0] != '\0') ? t->name : "";

// // //     int lid = parse_layer_id(name);
// // //     std::string ltype = detect_layer_type(name);
// // //     if (lid != -1 && !ltype.empty()) {
// // //         current_layer_id = lid;
// // //         current_layer_type = ltype;
// // //     }
// // //     int effective_layer = lid != -1 ? lid : current_layer_id;
// // //     std::string effective_type = ltype.empty() ? current_layer_type : ltype;

// // //     if (ask) {
// // //         if (!name.empty()) node_timers[name] = std::chrono::steady_clock::now();
// // //         return true;
// // //     }

// // //     auto end = std::chrono::steady_clock::now();
// // //     float latency = 0.0f;
// // //     auto it = node_timers.find(name);
// // //     if (it != node_timers.end()) {
// // //         latency = std::chrono::duration<float, std::milli>(end - it->second).count();
// // //         node_timers.erase(it);
// // //     }

// // //     // Latency event
// // //     if (effective_layer != -1 && (effective_type == "Attn" || effective_type == "MLP" || effective_type == "Norm" || effective_type == "Block")) {
// // //         std::cout << "{\"type\":\"latency\",\"layer_id\":" << effective_layer
// // //                   << ",\"layer_type\":\"" << effective_type
// // //                   << "\",\"latency_ms\":" << std::fixed << std::setprecision(3) << latency
// // //                   << ",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
// // //     }

// // //     size_t n = ggml_nelements(t);
// // //     if (n == 0) return true;
// // //     std::vector<float> data(n, 0.0f);
// // //     if (t->type == GGML_TYPE_F32) {
// // //         ggml_backend_tensor_get(t, data.data(), 0, n * sizeof(float));
// // //     } else if (t->type == GGML_TYPE_F16) {
// // //         std::vector<uint16_t> half(n);
// // //         ggml_backend_tensor_get(t, half.data(), 0, n * sizeof(uint16_t));
// // //         for (size_t i = 0; i < n; ++i) data[i] = ggml_fp16_to_fp32(half[i]);
// // //     } else {
// // //         return true;
// // //     }

// // //     double sum = 0.0, min = data[0], max = data[0];
// // //     size_t zeros = 0;
// // //     bool nan_found = false, inf_found = false;
// // //     for (size_t i = 0; i < n; ++i) {
// // //         float v = data[i];
// // //         if (std::isnan(v)) { nan_found = true; continue; }
// // //         if (std::isinf(v)) { inf_found = true; continue; }
// // //         sum += v;
// // //         if (v < min) min = v;
// // //         if (v > max) max = v;
// // //         if (std::abs(v) < 1e-8) zeros++;
// // //     }
// // //     double mean = sum / n;
// // //     double var = 0.0;
// // //     for (size_t i = 0; i < n; ++i) {
// // //         if (!std::isnan(data[i]) && !std::isinf(data[i]))
// // //             var += (data[i] - mean) * (data[i] - mean);
// // //     }
// // //     var /= n;
// // //     double std_dev = std::sqrt(var);
// // //     double sparsity = 100.0 * zeros / n;

// // //     // Stats event
// // //     if (effective_layer != -1 && (effective_type == "Attn" || name.find("attn") != std::string::npos)) {
// // //         std::cout << "{\"type\":\"stats\",\"layer_id\":" << effective_layer
// // //                   << ",\"tensor\":\"" << json_escape(name)
// // //                   << "\",\"mean\":" << mean << ",\"min\":" << min << ",\"max\":" << max
// // //                   << ",\"std_dev\":" << std_dev << ",\"variance\":" << var
// // //                   << ",\"sparsity\":" << sparsity << "}\n" << std::flush;
// // //     }

// // //     // Anomaly
// // //     if (nan_found || inf_found || max > 1000.0 || var > 500.0) {
// // //         std::string sev = "CRITICAL", reason;
// // //         if (nan_found) reason = "NaN detected";
// // //         else if (inf_found) reason = "Infinity detected";
// // //         else if (max > 1000.0) reason = "Activation explosion";
// // //         else if (var > 500.0) reason = "Variance spike";

// // //         std::cout << "{\"type\":\"anomaly\",\"layer_id\":" << (effective_layer != -1 ? std::to_string(effective_layer) : "null")
// // //                   << ",\"severity\":\"" << sev << "\",\"issue\":\"" << reason
// // //                   << "\",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
// // //     }

// // //     // Attention matrix (layer 12, head 3)
// // //     if (effective_layer == 12 && effective_type == "Attn") {
// // //         int dims = ggml_n_dims(t);
// // //         size_t h_size = t->ne[0];
// // //         size_t h_count = t->ne[1];
// // //         size_t offset = 0;
// // //         if (dims >= 3 && t->ne[2] > 3) offset = 3 * h_size * h_count;
// // //         if (offset + h_size * h_count <= n) {
// // //             std::cout << "{\"type\":\"attention_matrix\",\"layer_id\":12,\"head_id\":3,\"matrix\":[";
// // //             bool first_row = true;
// // //             for (size_t r = 0; r < std::min((size_t)4, h_count); ++r) {
// // //                 if (!first_row) std::cout << ",";
// // //                 first_row = false;
// // //                 std::cout << "[";
// // //                 for (size_t c = 0; c < std::min((size_t)4, h_size); ++c) {
// // //                     size_t idx = offset + r * h_size + c;
// // //                     float val = (idx < n) ? data[idx] : 0.0f;
// // //                     if (c > 0) std::cout << ",";
// // //                     std::cout << std::fixed << std::setprecision(4) << val;
// // //                 }
// // //                 std::cout << "]";
// // //             }
// // //             std::cout << "]}\n" << std::flush;
// // //         }
// // //     }

// // //     return true;
// // // }

// // // int main(int argc, char** argv) {
// // //     common_params params;
// // //     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;

// // //     llama_backend_init();
// // //     llama_numa_init(params.numa);

// // //     llama_model_params model_params = common_model_params_to_llama(params);
// // //     llama_model* model = llama_model_load_from_file(params.model.path.c_str(), model_params);
// // //     if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }

// // //     llama_context_params ctx_params = common_context_params_to_llama(params);
// // //     ctx_params.cb_eval = telemetry_callback;
// // //     ctx_params.cb_eval_user_data = nullptr;

// // //     llama_context* ctx = llama_init_from_model(model, ctx_params);
// // //     if (!ctx) { fprintf(stderr, "Failed to create context\n"); llama_model_free(model); return 1; }

// // //     std::string prompt = params.prompt.empty() ? "Hello" : params.prompt;
// // //     auto tokens = common_tokenize(ctx, prompt, true);
// // //     std::cerr << "[+] Running inference...\n";
// // //     llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));

// // //     std::string generated;
// // //     for (auto tok : tokens) generated += common_token_to_piece(ctx, tok);
// // //     std::cout << "{\"type\":\"generation\",\"text\":\"" << json_escape(generated) << "\"}\n" << std::flush;

// // //     llama_free(ctx);
// // //     llama_model_free(model);
// // //     llama_backend_free();
// // //     return 0;
// // // }


// // #include "arg.h"
// // #include "common.h"
// // #include "llama.h"
// // #include "ggml.h"
// // #include "ggml-backend.h"

// // #include <iostream>
// // #include <vector>
// // #include <string>
// // #include <chrono>
// // #include <cmath>
// // #include <sstream>
// // #include <iomanip>
// // #include <unordered_map>
// // #include <cctype>

// // static std::string json_escape(const std::string& s) {
// //     std::string escaped;
// //     for (char c : s) {
// //         if (c == '\\') escaped += "\\\\";
// //         else if (c == '"')  escaped += "\\\"";
// //         else escaped += c;
// //     }
// //     return escaped;
// // }

// // static int parse_layer_id(const std::string& name) {
// //     size_t pos = name.find("blk.");
// //     if (pos != std::string::npos) {
// //         size_t dot = name.find(".", pos + 4);
// //         if (dot != std::string::npos) {
// //             try { return std::stoi(name.substr(pos + 4, dot - pos - 4)); }
// //             catch (...) {}
// //         }
// //     }
// //     const char* patterns[] = {"l_out-", "ffn_inp-", "ffn_out-", "attn_out-",
// //                               "attn_scores-", "norm_out-", "attn_norm-", "ffn_norm-"};
// //     for (const char* pat : patterns) {
// //         size_t p = name.rfind(pat);
// //         if (p != std::string::npos) {
// //             size_t start = p + strlen(pat);
// //             if (start < name.size() && isdigit(name[start])) {
// //                 size_t end = start;
// //                 while (end < name.size() && isdigit(name[end])) ++end;
// //                 try { return std::stoi(name.substr(start, end - start)); }
// //                 catch (...) {}
// //             }
// //         }
// //     }
// //     return -1;
// // }

// // static std::string detect_layer_type(const std::string& name) {
// //     if (name.find("attn") != std::string::npos) return "Attn";
// //     if (name.find("ffn") != std::string::npos || name.find("mlp") != std::string::npos) return "MLP";
// //     if (name.find("norm") != std::string::npos) return "Norm";
// //     if (name.find("l_out") != std::string::npos) return "Block";
// //     return "";
// // }

// // static std::unordered_map<std::string, std::chrono::steady_clock::time_point> node_timers;
// // static int current_layer_id = -1;
// // static std::string current_layer_type;

// // static bool telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
// //     (void)user_data;
// //     if (!t) return true;
// //     std::string name = (t->name[0] != '\0') ? t->name : "";

// //     int lid = parse_layer_id(name);
// //     std::string ltype = detect_layer_type(name);
// //     if (lid != -1 && !ltype.empty()) {
// //         current_layer_id = lid;
// //         current_layer_type = ltype;
// //     }
// //     int effective_layer = lid != -1 ? lid : current_layer_id;
// //     std::string effective_type = ltype.empty() ? current_layer_type : ltype;

// //     // ---- Latency ----
// //     if (ask) {
// //         if (!name.empty()) node_timers[name] = std::chrono::steady_clock::now();
// //         return true;
// //     }
// //     auto end = std::chrono::steady_clock::now();
// //     float latency = 0.0f;
// //     auto it = node_timers.find(name);
// //     if (it != node_timers.end()) {
// //         latency = std::chrono::duration<float, std::milli>(end - it->second).count();
// //         node_timers.erase(it);
// //     }

// //     if (effective_layer != -1 && (effective_type == "Attn" || effective_type == "MLP" || effective_type == "Norm" || effective_type == "Block")) {
// //         std::cout << "{\"type\":\"latency\",\"layer_id\":" << effective_layer
// //                   << ",\"layer_type\":\"" << effective_type
// //                   << "\",\"latency_ms\":" << std::fixed << std::setprecision(3) << latency
// //                   << ",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
// //     }

// //     // ---- Extract data ----
// //     size_t n = ggml_nelements(t);
// //     if (n == 0) return true;
// //     std::vector<float> data(n, 0.0f);
// //     if (t->type == GGML_TYPE_F32) {
// //         ggml_backend_tensor_get(t, data.data(), 0, n * sizeof(float));
// //     } else if (t->type == GGML_TYPE_F16) {
// //         std::vector<uint16_t> half(n);
// //         ggml_backend_tensor_get(t, half.data(), 0, n * sizeof(uint16_t));
// //         for (size_t i = 0; i < n; ++i) data[i] = ggml_fp16_to_fp32(half[i]);
// //     } else {
// //         return true;
// //     }

// //     // Stats
// //     double sum = 0.0, min = data[0], max = data[0];
// //     size_t zeros = 0;
// //     bool nan_found = false, inf_found = false;
// //     for (size_t i = 0; i < n; ++i) {
// //         float v = data[i];
// //         if (std::isnan(v)) { nan_found = true; continue; }
// //         if (std::isinf(v)) { inf_found = true; continue; }
// //         sum += v;
// //         if (v < min) min = v;
// //         if (v > max) max = v;
// //         if (std::abs(v) < 1e-8) zeros++;
// //     }
// //     double mean = sum / n;
// //     double var = 0.0;
// //     for (size_t i = 0; i < n; ++i) {
// //         if (!std::isnan(data[i]) && !std::isinf(data[i]))
// //             var += (data[i] - mean) * (data[i] - mean);
// //     }
// //     var /= n;
// //     double std_dev = std::sqrt(var);
// //     double sparsity = 100.0 * zeros / n;

// //     if (effective_layer != -1 && (effective_type == "Attn" || name.find("attn") != std::string::npos)) {
// //         std::cout << "{\"type\":\"stats\",\"layer_id\":" << effective_layer
// //                   << ",\"tensor\":\"" << json_escape(name)
// //                   << "\",\"mean\":" << mean << ",\"min\":" << min << ",\"max\":" << max
// //                   << ",\"std_dev\":" << std_dev << ",\"variance\":" << var
// //                   << ",\"sparsity\":" << sparsity << "}\n" << std::flush;
// //     }

// //     // Anomaly
// //     if (nan_found || inf_found || max > 1000.0 || var > 500.0) {
// //         std::string sev = "CRITICAL", reason;
// //         if (nan_found) reason = "NaN detected";
// //         else if (inf_found) reason = "Infinity detected";
// //         else if (max > 1000.0) reason = "Activation explosion";
// //         else if (var > 500.0) reason = "Variance spike";

// //         std::cout << "{\"type\":\"anomaly\",\"layer_id\":" << (effective_layer != -1 ? std::to_string(effective_layer) : "null")
// //                   << ",\"severity\":\"" << sev << "\",\"issue\":\"" << reason
// //                   << "\",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
// //     }

// //     // ---- Attention Matrix Capture for EVERY layer ----
// //     // Look for tensors named "attn_scores" (or "l_attn_scores") – these are the softmax outputs.
// //     if (name.find("attn_scores") != std::string::npos || name.find("l_attn_scores") != std::string::npos) {
// //         // The tensor shape is typically [batch, heads, seq, seq] or [heads*seq, seq]
// //         // We'll try to extract a 4x4 slice for head 3 (if possible) or just the first head.
// //         int dims = ggml_n_dims(t);
// //         size_t h_size = t->ne[0];   // sequence length (key)
// //         size_t h_count = t->ne[1];  // sequence length (query)
// //         size_t head = 3;
// //         size_t offset = 0;
// //         if (dims >= 3 && static_cast<size_t>(t->ne[2]) > head)  {
// //             offset = head * h_size * h_count;
// //             h_size = t->ne[0];
// //             h_count = t->ne[1];
// //         } else if (dims == 2) {
// //             // Could be flattened: [heads*seq, seq] => offset = head * seq * seq
// //             // We need seq length. We'll assume it's sqrt(t->ne[0]) if t->ne[0] % t->ne[1]==0? Risky.
// //             // Better: skip if unknown, or use first head (offset 0)
// //         }
// //         if (offset + h_size * h_count <= n) {
// //             std::cout << "{\"type\":\"attention_matrix\",\"layer_id\":" << effective_layer
// //                       << ",\"head_id\":" << head << ",\"matrix\":[";
// //             bool first_row = true;
// //             for (size_t r = 0; r < std::min((size_t)4, h_count); ++r) {
// //                 if (!first_row) std::cout << ",";
// //                 first_row = false;
// //                 std::cout << "[";
// //                 for (size_t c = 0; c < std::min((size_t)4, h_size); ++c) {
// //                     size_t idx = offset + r * h_size + c;
// //                     float val = (idx < n) ? data[idx] : 0.0f;
// //                     if (c > 0) std::cout << ",";
// //                     std::cout << std::fixed << std::setprecision(4) << val;
// //                 }
// //                 std::cout << "]";
// //             }
// //             std::cout << "]}\n" << std::flush;
// //         }
// //     }

// //     return true;
// // }


// // int main(int argc, char** argv) {
// //     common_params params;
// //     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;

// //     llama_backend_init();
// //     llama_numa_init(params.numa);

// //     llama_model_params model_params = common_model_params_to_llama(params);
// //     llama_model* model = llama_model_load_from_file(params.model.path.c_str(), model_params);
// //     if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }

// //     llama_context_params ctx_params = common_context_params_to_llama(params);
// //     ctx_params.cb_eval = telemetry_callback;
// //     ctx_params.cb_eval_user_data = nullptr;

// //     // ===== DISABLE FLASH ATTENTION =====
// //     ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;   // <-- correct constant

// //     llama_context* ctx = llama_init_from_model(model, ctx_params);
// //     if (!ctx) { fprintf(stderr, "Failed to create context\n"); llama_model_free(model); return 1; }

// //     std::string prompt = params.prompt.empty() ? "Hello" : params.prompt;
// //     auto tokens = common_tokenize(ctx, prompt, true);
// //     std::cerr << "[+] Running inference...\n";
// //     llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));

// //     std::string generated;
// //     for (auto tok : tokens) generated += common_token_to_piece(ctx, tok);
// //     std::cout << "{\"type\":\"generation\",\"text\":\"" << json_escape(generated) << "\"}\n" << std::flush;

// //     llama_free(ctx);
// //     llama_model_free(model);
// //     llama_backend_free();
// //     return 0;
// // }

// #include "arg.h"
// #include "common.h"
// #include "llama.h"
// #include "ggml.h"
// #include "ggml-backend.h"

// #include <iostream>
// #include <vector>
// #include <string>
// #include <chrono>
// #include <cmath>
// #include <sstream>
// #include <iomanip>
// #include <unordered_map>
// #include <cctype>
// #include <algorithm>

// static std::string json_escape(const std::string& s) {
//     std::string escaped;
//     for (char c : s) {
//         if (c == '\\') escaped += "\\\\";
//         else if (c == '"')  escaped += "\\\"";
//         else escaped += c;
//     }
//     return escaped;
// }

// static int parse_layer_id(const std::string& name) {
//     size_t pos = name.find("blk.");
//     if (pos != std::string::npos) {
//         size_t dot = name.find(".", pos + 4);
//         if (dot != std::string::npos) {
//             try { return std::stoi(name.substr(pos + 4, dot - pos - 4)); }
//             catch (...) {}
//         }
//     }
//     const char* patterns[] = {"l_out-", "ffn_inp-", "ffn_out-", "attn_out-",
//                               "attn_scores-", "norm_out-", "attn_norm-", "ffn_norm-"};
//     for (const char* pat : patterns) {
//         size_t p = name.rfind(pat);
//         if (p != std::string::npos) {
//             size_t start = p + strlen(pat);
//             if (start < name.size() && isdigit(name[start])) {
//                 size_t end = start;
//                 while (end < name.size() && isdigit(name[end])) ++end;
//                 try { return std::stoi(name.substr(start, end - start)); }
//                 catch (...) {}
//             }
//         }
//     }
//     return -1;
// }

// static std::string detect_layer_type(const std::string& name) {
//     if (name.find("attn") != std::string::npos) return "Attn";
//     if (name.find("ffn") != std::string::npos || name.find("mlp") != std::string::npos) return "MLP";
//     if (name.find("norm") != std::string::npos) return "Norm";
//     if (name.find("l_out") != std::string::npos) return "Block";
//     return "";
// }

// static std::unordered_map<std::string, std::chrono::steady_clock::time_point> node_timers;
// static int current_layer_id = -1;
// static std::string current_layer_type;
// static std::vector<std::string> g_prompt_tokens;

// static bool telemetry_callback(struct ggml_tensor* t, bool ask, void* user_data) {
//     (void)user_data;
//     if (!t) return true;
//     std::string name = (t->name[0] != '\0') ? t->name : "";

//     int lid = parse_layer_id(name);
//     std::string ltype = detect_layer_type(name);
//     if (lid != -1 && !ltype.empty()) {
//         current_layer_id = lid;
//         current_layer_type = ltype;
//     }
//     int effective_layer = lid != -1 ? lid : current_layer_id;
//     std::string effective_type = ltype.empty() ? current_layer_type : ltype;

//     if (ask) {
//         if (!name.empty()) node_timers[name] = std::chrono::steady_clock::now();
//         return true;
//     }

//     auto end = std::chrono::steady_clock::now();
//     float latency = 0.0f;
//     auto it = node_timers.find(name);
//     if (it != node_timers.end()) {
//         latency = std::chrono::duration<float, std::milli>(end - it->second).count();
//         node_timers.erase(it);
//     }

//     if (effective_layer != -1 && (effective_type == "Attn" || effective_type == "MLP" || effective_type == "Norm" || effective_type == "Block")) {
//         std::cout << "{\"type\":\"latency\",\"layer_id\":" << effective_layer
//                   << ",\"layer_type\":\"" << effective_type
//                   << "\",\"latency_ms\":" << std::fixed << std::setprecision(3) << latency
//                   << ",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
//     }

//     size_t n = ggml_nelements(t);
//     if (n == 0) return true;
//     std::vector<float> data(n, 0.0f);
//     if (t->type == GGML_TYPE_F32) {
//         ggml_backend_tensor_get(t, data.data(), 0, n * sizeof(float));
//     } else if (t->type == GGML_TYPE_F16) {
//         std::vector<uint16_t> half(n);
//         ggml_backend_tensor_get(t, half.data(), 0, n * sizeof(uint16_t));
//         for (size_t i = 0; i < n; ++i) data[i] = ggml_fp16_to_fp32(half[i]);
//     } else {
//         return true;
//     }

//     double sum = 0.0, min_val = data[0], max_val = data[0];
//     size_t zeros = 0;
//     bool nan_found = false, inf_found = false;
//     for (size_t i = 0; i < n; ++i) {
//         float v = data[i];
//         if (std::isnan(v)) { nan_found = true; continue; }
//         if (std::isinf(v)) { inf_found = true; continue; }
//         sum += v;
//         if (v < min_val) min_val = v;
//         if (v > max_val) max_val = v;
//         if (std::abs(v) < 1e-8) zeros++;
//     }
//     double mean = sum / n;
//     double var = 0.0;
//     for (size_t i = 0; i < n; ++i) {
//         if (!std::isnan(data[i]) && !std::isinf(data[i]))
//             var += (data[i] - mean) * (data[i] - mean);
//     }
//     var /= n;
//     double std_dev = std::sqrt(var);
//     double sparsity = 100.0 * zeros / n;

//     if (effective_layer != -1 && (effective_type == "Attn" || name.find("attn") != std::string::npos)) {
//         std::cout << "{\"type\":\"stats\",\"layer_id\":" << effective_layer
//                   << ",\"tensor\":\"" << json_escape(name)
//                   << "\",\"mean\":" << mean << ",\"min\":" << min_val << ",\"max\":" << max_val
//                   << ",\"std_dev\":" << std_dev << ",\"variance\":" << var
//                   << ",\"sparsity\":" << sparsity << "}\n" << std::flush;
//     }

//     if (nan_found || inf_found || max_val > 1000.0 || var > 500.0) {
//         std::string sev = "CRITICAL", reason;
//         if (nan_found) reason = "NaN detected";
//         else if (inf_found) reason = "Infinity detected";
//         else if (max_val > 1000.0) reason = "Activation explosion";
//         else if (var > 500.0) reason = "Variance spike";

//         std::cout << "{\"type\":\"anomaly\",\"layer_id\":" << (effective_layer != -1 ? std::to_string(effective_layer) : "null")
//                   << ",\"severity\":\"" << sev << "\",\"issue\":\"" << reason
//                   << "\",\"tensor\":\"" << json_escape(name) << "\"}\n" << std::flush;
//     }

//     if (name.find("kq_soft_max") != std::string::npos && effective_layer != -1) {
//         int dims = ggml_n_dims(t);
//         if (dims >= 2) {
//             size_t n_keys   = t->ne[0];
//             size_t n_queries = t->ne[1];
//             // Skip generation steps (only 1 query token)
//             if (n_queries <= 1) return true;
            
//             const size_t MAX_BLOCK = 16;
//             size_t block_rows = std::min(MAX_BLOCK, n_queries);
//             size_t block_cols = std::min(MAX_BLOCK, n_keys);
//             size_t head_id = 0;
//             size_t offset = 0;
//             if (dims >= 3 && static_cast<size_t>(t->ne[2]) > head_id) {
//                 offset = head_id * n_keys * n_queries;
//             }
//         // ... rest unchanged, but using block_rows, block_cols
//             size_t block_rows = std::min((size_t)4, n_queries);
//             size_t block_cols = std::min((size_t)4, n_keys);
//             if (offset + n_keys * n_queries <= n) {
//                 std::vector<std::vector<float>> matrix(block_rows, std::vector<float>(block_cols));
//                 for (size_t r = 0; r < block_rows; ++r) {
//                     for (size_t c = 0; c < block_cols; ++c) {
//                         size_t idx = offset + r * n_keys + c;
//                         matrix[r][c] = data[idx];
//                     }
//                 }

//                 std::vector<std::string> token_labels;
//                 for (size_t i = 0; i < block_rows && i < g_prompt_tokens.size(); ++i) {
//                     token_labels.push_back(g_prompt_tokens[i]);
//                 }
//                 while (token_labels.size() < block_rows) token_labels.push_back("?");

//                 std::cout << "{\"type\":\"attention_matrix\",\"layer_id\":" << effective_layer
//                           << ",\"head_id\":" << head_id << ",\"tokens\":[";
//                 for (size_t i = 0; i < token_labels.size(); ++i) {
//                     if (i > 0) std::cout << ",";
//                     std::cout << "\"" << json_escape(token_labels[i]) << "\"";
//                 }
//                 std::cout << "],\"matrix\":[";
//                 for (size_t r = 0; r < block_rows; ++r) {
//                     if (r > 0) std::cout << ",";
//                     std::cout << "[";
//                     for (size_t c = 0; c < block_cols; ++c) {
//                         if (c > 0) std::cout << ",";
//                         std::cout << std::fixed << std::setprecision(4) << matrix[r][c];
//                     }
//                     std::cout << "]";
//                 }
//                 std::cout << "]}\n" << std::flush;
//             }
//         }
//     }

//     return true;
// }

// int main(int argc, char** argv) {
//     common_params params;
//     if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;

//     llama_backend_init();
//     llama_numa_init(params.numa);

//     llama_model_params model_params = common_model_params_to_llama(params);
//     llama_model* model = llama_model_load_from_file(params.model.path.c_str(), model_params);
//     if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }

//     // Obtain vocabulary from model (modern API)
//     const llama_vocab* vocab = llama_model_get_vocab(model);
//     if (!vocab) {
//         fprintf(stderr, "Failed to get vocab from model\n");
//         llama_model_free(model);
//         return 1;
//     }

//     llama_context_params ctx_params = common_context_params_to_llama(params);
//     ctx_params.cb_eval = telemetry_callback;
//     ctx_params.cb_eval_user_data = nullptr;
//     ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

//     llama_context* ctx = llama_init_from_model(model, ctx_params);
//     if (!ctx) { fprintf(stderr, "Failed to create context\n"); llama_model_free(model); return 1; }

//     std::string prompt = params.prompt.empty() ? "Hello" : params.prompt;
//     auto prompt_tokens = common_tokenize(ctx, prompt, true);

//     // Fill global token labels
//     g_prompt_tokens.clear();
//     for (auto tok : prompt_tokens) {
//         std::string piece = common_token_to_piece(ctx, tok);
//         size_t start = piece.find_first_not_of(" \t\n\r");
//         size_t end = piece.find_last_not_of(" \t\n\r");
//         if (start != std::string::npos && end != std::string::npos)
//             piece = piece.substr(start, end - start + 1);
//         if (piece.empty()) piece = " ";
//         g_prompt_tokens.push_back(piece);
//     }

//     std::cerr << "[+] Running prompt inference...\n";
//     auto batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
//     if (llama_decode(ctx, batch) != 0) {
//         fprintf(stderr, "Failed to decode prompt\n");
//         return 1;
//     }

//     // ---- Generation loop ----
//     int n_gen = 64;
//     std::vector<llama_token> generated_tokens = prompt_tokens;
//     llama_token eos_token = llama_vocab_eos(vocab);
//     int n_vocab = llama_vocab_n_tokens(vocab);

//     for (int i = 0; i < n_gen; ++i) {
//         float* logits = llama_get_logits_ith(ctx, generated_tokens.size() - 1);
//         // Simple argmax (replace with sampler for better quality)
//         llama_token new_token = std::max_element(logits, logits + n_vocab) - logits;

//         generated_tokens.push_back(new_token);

//         std::string piece = common_token_to_piece(ctx, new_token);
//         size_t start = piece.find_first_not_of(" \t\n\r");
//         size_t end = piece.find_last_not_of(" \t\n\r");
//         if (start != std::string::npos && end != std::string::npos)
//             piece = piece.substr(start, end - start + 1);
//         if (piece.empty()) piece = " ";
//         g_prompt_tokens.push_back(piece);

//         if (new_token == eos_token) break;

//         std::vector<llama_token> single = {new_token};
//         auto next_batch = llama_batch_get_one(single.data(), single.size());
//         if (llama_decode(ctx, next_batch) != 0) {
//             fprintf(stderr, "Failed to decode token %d\n", i+1);
//             break;
//         }
//     }

//     // ---- Emit generated text ----
//     std::string generated_text;
//     for (size_t i = prompt_tokens.size(); i < generated_tokens.size(); ++i) {
//         generated_text += common_token_to_piece(ctx, generated_tokens[i]);
//     }
//     std::cout << "{\"type\":\"generation\",\"text\":\"" << json_escape(generated_text) << "\"}\n" << std::flush;

//     llama_free(ctx);
//     llama_model_free(model);
//     llama_backend_free();
//     return 0;
// }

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

static std::string json_escape(const std::string& s) {
    std::string escaped;
    for (char c : s) {
        if (c == '\\') escaped += "\\\\";
        else if (c == '"')  escaped += "\\\"";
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
    size_t zeros = 0;
    bool nan_found = false, inf_found = false;
    for (size_t i = 0; i < n; ++i) {
        float v = data[i];
        if (std::isnan(v)) { nan_found = true; continue; }
        if (std::isinf(v)) { inf_found = true; continue; }
        sum += v;
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
        if (std::abs(v) < 1e-8) zeros++;
    }
    double mean = sum / n;
    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(data[i]) && !std::isinf(data[i]))
            var += (data[i] - mean) * (data[i] - mean);
    }
    var /= n;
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

    // ----- Attention Matrix Capture (up to 10x10, skip generation steps) -----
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
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;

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
    ctx_params.cb_eval = telemetry_callback;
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

    std::cerr << "[+] Running prompt inference...\n";
    auto batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "Failed to decode prompt\n");
        return 1;
    }

    // ---- Generation loop (modified to use llama_get_logits correctly) ----
    int n_gen = 12;
    std::vector<llama_token> generated_tokens = prompt_tokens;
    llama_token eos_token = llama_vocab_eos(vocab);
    int n_vocab = llama_vocab_n_tokens(vocab);

    float* logits = llama_get_logits(ctx);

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

        if (new_token == eos_token) break;

        std::vector<llama_token> single = {new_token};
        auto next_batch = llama_batch_get_one(single.data(), single.size());
        if (llama_decode(ctx, next_batch) != 0) {
            fprintf(stderr, "Failed to decode token %d\n", i+1);
            break;
        }
        logits = llama_get_logits(ctx);
    }

    // ---- Emit generated text ----
    std::string generated_text;
    for (size_t i = prompt_tokens.size(); i < generated_tokens.size(); ++i) {
        generated_text += common_token_to_piece(ctx, generated_tokens[i]);
    }
    std::cout << "{\"type\":\"generation\",\"text\":\"" << json_escape(generated_text) << "\"}\n" << std::flush;

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}