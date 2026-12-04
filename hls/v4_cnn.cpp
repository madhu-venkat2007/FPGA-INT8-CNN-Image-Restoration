#include "v4_cnn.h"
#include "v4_int8_params.h"
#include <math.h>
#include <stdint.h>

// These functions route const ROM parameters in the exported header.
static int8_t layer_weight(int l, int k) {
#pragma HLS INLINE
    switch (l) {
    case 0: return V4_W_0[k];
    case 1: return V4_W_1[k];
    case 2: return V4_W_2[k];
    case 3: return V4_W_3[k];
    case 4: return V4_W_4[k];
    case 5: return V4_W_5[k];
    case 6: return V4_W_6[k];
    case 7: return V4_W_7[k];
    default: return V4_W_8[k];
    }
}
static int32_t layer_bias(int l, int c) {
#pragma HLS INLINE
    switch (l) {
    case 0: return V4_B_0[c];
    case 1: return V4_B_1[c];
    case 2: return V4_B_2[c];
    case 3: return V4_B_3[c];
    case 4: return V4_B_4[c];
    case 5: return V4_B_5[c];
    case 6: return V4_B_6[c];
    case 7: return V4_B_7[c];
    default: return V4_B_8[c];
    }
}
static int64_t layer_multiplier(int l, int c) {
#pragma HLS INLINE
    switch (l) {
    case 0: return V4_M_0[c];
    case 1: return V4_M_1[c];
    case 2: return V4_M_2[c];
    case 3: return V4_M_3[c];
    case 4: return V4_M_4[c];
    case 5: return V4_M_5[c];
    case 6: return V4_M_6[c];
    case 7: return V4_M_7[c];
    default: return V4_M_8[c];
    }
}
static float layer_input_scale(int l) {
#pragma HLS INLINE
    switch (l) {
    case 0: return V4_INPUT_SCALE_0;
    case 1: return V4_INPUT_SCALE_1;
    case 2: return V4_INPUT_SCALE_2;
    case 3: return V4_INPUT_SCALE_3;
    case 4: return V4_INPUT_SCALE_4;
    case 5: return V4_INPUT_SCALE_5;
    case 6: return V4_INPUT_SCALE_6;
    case 7: return V4_INPUT_SCALE_7;
    default: return V4_INPUT_SCALE_8;
    }
}

// Equivalent to torch.round(x): round-to-nearest, ties-to-even.
static int8_t quantize_int8(float value, float scale) {
#pragma HLS INLINE
    // Double division matches the Python CPU export verifier's
    // float64 quantization. Hardware optimization can replace this later.
    double ratio = ((double)value) / ((double)scale);
    if (ratio >= 127.0) return (int8_t)127;
    if (ratio <= -127.0) return (int8_t)-127;
    double lo = floor(ratio);
    double fraction = ratio - lo;
    int32_t r = (int32_t)lo;
    if (fraction > 0.5 || (fraction == 0.5 && (r & 1))) r++;
    return (int8_t)r;
}

extern "C" void v4_cnn(const float *input, float *output,
                        int height, int width, int layer_id) {
#pragma HLS INTERFACE mode=m_axi port=input offset=slave bundle=gmem0 depth=524288
#pragma HLS INTERFACE mode=m_axi port=output offset=slave bundle=gmem1 depth=524288
#pragma HLS INTERFACE mode=s_axilite port=height bundle=control
#pragma HLS INTERFACE mode=s_axilite port=width bundle=control
#pragma HLS INTERFACE mode=s_axilite port=layer_id bundle=control
#pragma HLS INTERFACE mode=s_axilite port=return bundle=control

    if (!input || !output || height < 1 || width < 1 ||
        height > V4_MAX_H || width > V4_MAX_W ||
        layer_id < 0 || layer_id > 8) return;

    const int in_channels = (layer_id == 0) ? 1 : 32;
    const int out_channels = (layer_id == 8) ? 4 : 32;
    const float act_scale = layer_input_scale(layer_id);
    const int plane = height * width;

    OUT_CHANNEL:
    for (int oc = 0; oc < out_channels; ++oc) {
        ROW:
        for (int row = 0; row < height; ++row) {
            COL:
            for (int col = 0; col < width; ++col) {
                int64_t accumulator = (int64_t)layer_bias(layer_id, oc);

                IN_CHANNEL:
                for (int ic = 0; ic < in_channels; ++ic) {
                    KERNEL_Y:
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = row + ky - 1;
                        if (iy < 0 || iy >= height) continue;
                        KERNEL_X:
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = col + kx - 1;
                            if (ix < 0 || ix >= width) continue;
                            const int input_index = ic * plane + iy * width + ix;
                            const int weight_index =
                                ((oc * in_channels + ic) * 3 + ky) * 3 + kx;
                            const int8_t q = quantize_int8(input[input_index], act_scale);
                            const int8_t w = layer_weight(layer_id, weight_index);
                            accumulator += (int64_t)q * (int64_t)w;
                        }
                    }
                }

                // Python CPU verifier: (acc + bias_int32) * scale_q40 / 2^40.
                // The exported parameter set must satisfy INT64 product bounds.
                const int64_t product = accumulator * layer_multiplier(layer_id, oc);
                float value = (float)(((double)product) / 1099511627776.0);
                if (layer_id != 8 && value < 0.0f) value = 0.0f;
                output[oc * plane + row * width + col] = value;
            }
        }
    }
}
