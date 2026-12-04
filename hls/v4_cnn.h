#ifndef V4_CNN_H
#define V4_CNN_H

// V4 INT8 CNN, one 3x3 convolution layer per invocation.
// Planar NCHW: channel * (height*width) + row * width + col.
// Layer 0: 1 -> 32; layers 1..7: 32 -> 32; layer 8: 32 -> 4.
// CPU/ARM must call the accelerator for layer indices 0..8 in order.
// This version produces the float activation after INT8 integer MAC,
// INT32 bias, Q40 rescale and ReLU (ReLU omitted for layer 8).
// PixelShuffle x2 and bicubic residual skip stay on the CPU/ARM.

#define V4_MAX_H 128
#define V4_MAX_W 128
#define V4_MAX_CHANNELS 32

#ifdef __cplusplus
extern "C" {
#endif

void v4_cnn(const float *input, float *output,
            int height, int width, int layer_id);

#ifdef __cplusplus
}
#endif

#endif  // V4_CNN_H
