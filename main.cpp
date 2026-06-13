#include "telemetry.hpp"
#include <thread>

// Helper to simulate dummy tensor weights coming from an execution pipeline
void generate_mock_tensor_data(std::vector<float>& buffer, LayerType type) {
    for (size_t i = 0; i < buffer.size(); ++i) {
        if (type == LayerType::MLP_SWIGLU && (i % 3 == 0)) {
            buffer[i] = 0.0f; // Intentionally inject high sparsity rates
        } else {
            buffer[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX) * 2.0f;
        }
    }
    // Simulate an outlier feature bump occasionally
    if (type == LayerType::EMBEDDING && (rand() % 10 == 0)) {
        buffer[5] = 12.4f; 
    }
}

int main() {
    srand(static_cast<unsigned>(time(nullptr)));
    TelemetryCollector collector;

    std::cout << "Telemetry Collection engine started. Hooking pipeline...\n";

    // Simulate an inference loop running inside a worker thread
    for (int token_step = 0; token_step < 3; ++token_step) {
        std::cout << "\n--- Processing Token Propagation Step [" << token_step << "] ---\n";

        // 1. Intercept Embedding Layer
        {
            auto start = std::chrono::high_resolution_clock::now();
            std::vector<float> tensor_data(4096);
            generate_mock_tensor_data(tensor_data, LayerType::EMBEDDING);
            std::this_thread::sleep_for(std::chrono::milliseconds(2)); // Simulated compute overhead
            auto end = std::chrono::high_resolution_clock::now();
            double duration = std::chrono::duration<double, std::milli>(end - start).count();

            collector.intercept_layer("layers.0.embed_tokens", LayerType::EMBEDDING, ComputeDevice::CUDA, duration, tensor_data.data(), tensor_data.size(), {1, 4096});
        }

        // 2. Intercept Attention Blocks
        {
            auto start = std::chrono::high_resolution_clock::now();
            std::vector<float> tensor_data(64); // Mini view map representation
            generate_mock_tensor_data(tensor_data, LayerType::ATTENTION_SELF);
            std::this_thread::sleep_for(std::chrono::milliseconds(8)); 
            auto end = std::chrono::high_resolution_clock::now();
            double duration = std::chrono::duration<double, std::milli>(end - start).count();

            collector.intercept_layer("layers.1.attn", LayerType::ATTENTION_SELF, ComputeDevice::CUDA, duration, tensor_data.data(), tensor_data.size(), {1, 32, 4096});
        }

        // 3. Intercept MLP Blocks
        {
            auto start = std::chrono::high_resolution_clock::now();
            std::vector<float> tensor_data(4096);
            generate_mock_tensor_data(tensor_data, LayerType::MLP_SWIGLU);
            std::this_thread::sleep_for(std::chrono::milliseconds(5)); 
            auto end = std::chrono::high_resolution_clock::now();
            double duration = std::chrono::duration<double, std::milli>(end - start).count();

            collector.intercept_layer("layers.1.mlp", LayerType::MLP_SWIGLU, ComputeDevice::CPU, duration, tensor_data.data(), tensor_data.size(), {1, 4096});
        }
    }

    // --- Verification Check: Print what the Ring Buffer stored for the TUI ---
    auto stored_packets = TelemetryCollector::get_buffer().get_all();
    std::cout << "\n============ TELEMETRY RING BUFFER DUMP (" << stored_packets.size() << " packets) ============\n";
    
    for (const auto& packet : stored_packets) {
        std::cout << "[" << packet.timestamp << "] " << packet.layer_name 
                  << " | Latency: " << packet.latency_ms << " ms"
                  << " | Sparsity: " << (packet.activations.sparsity_rate * 100.0f) << "%"
                  << " | Max Activation Value: " << packet.activations.max_value;
        if (packet.activations.has_numerical_anomaly) {
            std::cout << "  ⚠️  [ANOMALY FLAGGED]";
        }
        std::cout << "\n";
    }

    return 0;
}