#include <ap_fixed.h>

// =============================================================================
// == CONFIGURATION & DEFINITIONS
// =============================================================================

// --- Data Types ---
// Use fixed-point numbers for hardware efficiency. This represents a number
// with 16 total bits, with 8 bits for the integer part. This is a good
// balance between precision and resource usage on the FPGA.
typedef ap_fixed<16, 8> fixed_t;

// --- Network Architecture ---
// These dimensions MUST match the Stable Baselines3 PPO MlpPolicy default.
#define NUM_FEATURES    4   // sma_12, rsi_14, volume, price_change
#define L1_NEURONS      64  // Layer 1 has 64 neurons
#define L2_NEURONS      64  // Layer 2 has 64 neurons
#define NUM_ACTIONS     3   // 0: Hold, 1: Buy, 2: Sell

// =============================================================================
// == HLS HARDWARE FUNCTION
// =============================================================================
// This is the top-level function that will be synthesized into a hardware block.
// It takes the input features and the pre-trained model weights/biases,
// and it outputs the predicted action.

void trading_accelerator(
    // --- Inputs ---
    fixed_t input_features[NUM_FEATURES],
    
    // --- Outputs ---
    int* predicted_action,

    // --- Model Parameters (Weights & Biases) ---
    // In a real implementation, these arrays would be loaded with the values
    // extracted from the trained Python model.
    const fixed_t w1[NUM_FEATURES][L1_NEURONS],
    const fixed_t b1[L1_NEURONS],
    const fixed_t w2[L1_NEURONS][L2_NEURONS],
    const fixed_t b2[L2_NEURONS],
    const fixed_t w_out[L2_NEURONS][NUM_ACTIONS],
    const fixed_t b_out[NUM_ACTIONS]
) {
    // --- HLS Pragmas (Compiler Directives) ---
    // These pragmas are instructions for the HLS compiler to optimize the
    // hardware design for performance and connectivity.
    #pragma HLS INTERFACE m_axi port=input_features offset=slave bundle=gmem0
    #pragma HLS INTERFACE m_axi port=predicted_action offset=slave bundle=gmem0
    // Add pragmas for all weight/bias arrays to map them to memory
    #pragma HLS INTERFACE m_axi port=w1 offset=slave bundle=gmem1
    #pragma HLS INTERFACE m_axi port=b1 offset=slave bundle=gmem1
    #pragma HLS INTERFACE m_axi port=w2 offset=slave bundle=gmem1
    #pragma HLS INTERFACE m_axi port=b2 offset=slave bundle=gmem1
    #pragma HLS INTERFACE m_axi port=w_out offset=slave bundle=gmem1
    #pragma HLS INTERFACE m_axi port=b_out offset=slave bundle=gmem1
    
    #pragma HLS INTERFACE s_axilite port=return bundle=control

    // --- Internal Buffers ---
    // These arrays will hold the intermediate results between layers.
    fixed_t layer1_out[L1_NEURONS];
    fixed_t layer2_out[L2_NEURONS];
    fixed_t final_out[NUM_ACTIONS];
    
    // =========================================================================
    // == Layer 1 Calculation (Input -> Hidden Layer 1)
    // =========================================================================
    L1_LOOP: for (int j = 0; j < L1_NEURONS; j++) {
        // The PIPELINE pragma tells HLS to overlap the execution of loop
        // iterations, dramatically increasing throughput.
        #pragma HLS PIPELINE
        
        fixed_t sum = b1[j]; // Start with the bias
        L1_SUM_LOOP: for (int i = 0; i < NUM_FEATURES; i++) {
            sum += input_features[i] * w1[i][j];
        }
        // The Tanh activation function (common in SB3 PPO)
        // We use a hardware-friendly approximation or a built-in HLS math function.
        layer1_out[j] = hls::tanh(sum);
    }

    // =========================================================================
    // == Layer 2 Calculation (Hidden Layer 1 -> Hidden Layer 2)
    // =========================================================================
    L2_LOOP: for (int j = 0; j < L2_NEURONS; j++) {
        #pragma HLS PIPELINE
        
        fixed_t sum = b2[j];
        L2_SUM_LOOP: for (int i = 0; i < L1_NEURONS; i++) {
            sum += layer1_out[i] * w2[i][j];
        }
        layer2_out[j] = hls::tanh(sum);
    }

    // =========================================================================
    // == Output Layer Calculation (Hidden Layer 2 -> Action)
    // =========================================================================
    OUT_LOOP: for (int j = 0; j < NUM_ACTIONS; j++) {
        #pragma HLS PIPELINE
        
        fixed_t sum = b_out[j];
        OUT_SUM_LOOP: for (int i = 0; i < L2_NEURONS; i++) {
            sum += layer2_out[i] * w_out[i][j];
        }
        final_out[j] = sum; // No activation function on the final layer
    }

    // =========================================================================
    // == Find Best Action (Argmax)
    // =========================================================================
    // This logic finds the index (0, 1, or 2) of the output neuron with the
    // highest value. This index corresponds to the predicted action.
    int max_idx = 0;
    fixed_t max_val = final_out[0];
    ARGMAX_LOOP: for (int i = 1; i < NUM_ACTIONS; i++) {
        if (final_out[i] > max_val) {
            max_val = final_out[i];
            max_idx = i;
        }
    }

    // Assign the final result to the output pointer
    *predicted_action = max_idx;
}
