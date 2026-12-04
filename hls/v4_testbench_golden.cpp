// Stage 2: independent comparison with Colab's stored CPU integer golden vectors.
// Use INSTEAD of the Stage-1 v4_testbench.cpp; don't compile both (two mains).
// Expects v4_goldens.h generated from cpu_vectors_001.npz in Colab.
#include "v4_cnn.h"
#include "v4_int8_params.h"
#include "v4_goldens.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <limits>

static inline int quantize_correction(float v) {
    double r = std::nearbyint((double)v / (double)V4_CORRECTION_SCALE);
    if (r > 127.0) r = 127.0;
    if (r < -127.0) r = -127.0;
    return (int)r;
}

static inline unsigned char pixel_from_float(float v) {
    if (v < 0.f) v = 0.f;
    if (v > 1.f) v = 1.f;
    double r = std::nearbyint((double)(v * 255.0f));
    if (r < 0.0) r = 0.0;
    if (r > 255.0) r = 255.0;
    return (unsigned char)((int)r);
}

int main() {
    static const int H = 16, W = 16, PLANE = H*W;
    static const int OH = 32, OW = 32, NPIX = OH*OW;
    static const int BUFSIZE = 32 * 128 * 128;  // 524288 floats
    static const int CASES = 2;

    std::vector<float> input(BUFSIZE, 0.f);
    std::vector<float> output(BUFSIZE, 0.f);

    double sum_abs = 0.0;
    int exact = 0;
    int max_pixel_delta = 0;
    double max_float_delta = 0.0;
    int nonfinite = 0;
    const int total = CASES * NPIX;

    for (int test = 0; test < CASES; ++test) {
        std::fill(input.begin(), input.end(), 0.f);
        for (int k = 0; k < PLANE; ++k)
            input[k] = V4_GOLDEN_INPUT[test][k];

        // Nine calls to the actual HLS top function, layer_id = 0..8.
        for (int layer = 0; layer < 9; ++layer) {
            std::fill(output.begin(), output.end(), 0.f);
            v4_cnn(input.data(), output.data(), H, W, layer);
            const int n = (layer == 8 ? 4 : 32) * PLANE;
            for (int k = 0; k < n; ++k) {
                if (!std::isfinite(output[k])) {
                    std::printf("FAIL: nonfinite output, image %d layer %d offset %d\n",
                                test, layer, k);
                    return 1;
                }
                input[k] = output[k];
            }
        }

        int local_max_pixel_delta = 0;
        int local_exact = 0;
        double local_sum_abs = 0.0;

        // Host CPU logic: correction INT8 quantization -> PixelShuffle x2
        // -> add precomputed PyTorch bicubic base -> clamp -> uint8.
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int feature_offset = y*W + x;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int c = dy*2 + dx;
                        const int out_idx = (2*y + dy)*OW + (2*x + dx);
                        const float tail = input[c*PLANE + feature_offset];
                        const int q = quantize_correction(tail);
                        const float correction = (float)q * V4_CORRECTION_SCALE;
                        float predicted = V4_GOLDEN_BASE[test][out_idx] + correction;
                        predicted = std::max(0.0f, std::min(1.0f, predicted));
                        if (!std::isfinite(predicted)) { nonfinite++; continue; }
                        const float delta = std::fabs(predicted - V4_GOLDEN_EXPECTED[test][out_idx]);
                        const int pred_px = (int)pixel_from_float(predicted);
                        const int ref_px = (int)V4_GOLDEN_PIXELS[test][out_idx];
                        const int pdelta = std::abs(pred_px - ref_px);
                        local_sum_abs += delta;
                        if (pdelta > local_max_pixel_delta) local_max_pixel_delta = pdelta;
                        if (pdelta == 0) local_exact++;
                        if (delta > max_float_delta) max_float_delta = delta;
                    }
                }
            }
        }
        sum_abs += local_sum_abs;
        exact += local_exact;
        if (local_max_pixel_delta > max_pixel_delta)
            max_pixel_delta = local_max_pixel_delta;
        std::printf("GOLDEN CASE %d: exact=%d/%d, mean_abs=%.9g, max_pixel_error=%d\n",
                    test+1, local_exact, NPIX,
                    local_sum_abs/(double)NPIX, local_max_pixel_delta);
    }

    const double mae = sum_abs / (double)total;
    const double exact_pct = 100.0 * (double)exact/(double)total;
    std::printf("GOLDEN SUMMARY: exact=%.3f%% mean_abs=%.9g max_float=%.9g max_pixel_error=%d\n",
                exact_pct, mae, max_float_delta, max_pixel_delta);

    // A small tolerance reflects per-layer floating-point Q40 reconstruction.
    // This is NOT bit-exact validation or RTL co-simulation.
    const bool ok = (nonfinite == 0) &&
                    (max_pixel_delta <= 2) &&
                    (max_float_delta <= 2.0 / 255.0) &&
                    (mae <= 0.002);
    if (!ok) {
        std::puts("V4 PYTHON GOLDEN COMPARISON: CHECK_REQUIRED");
        return 1;
    }
    std::puts("V4 PYTHON GOLDEN COMPARISON: PASS");
    std::puts("Scope: 2x16x16 inputs, 9 HLS CNN calls, host-side bicubic+PixelShuffle.");
    return 0;
}
