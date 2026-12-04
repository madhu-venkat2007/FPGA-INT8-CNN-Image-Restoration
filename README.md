
# FPGA-Based INT8 CNN Image Restoration

![Platform](https://img.shields.io/badge/Platform-PYNQ--Z2-blue)
![FPGA](https://img.shields.io/badge/FPGA-Zynq--7020-orange)
![Clock](https://img.shields.io/badge/Clock-100MHz-green)
![Quantization](https://img.shields.io/badge/Quantization-INT8-purple)
![Status](https://img.shields.io/badge/Status-Hardware_Validated-brightgreen)
[![Golden Verification](https://github.com/madhu-venkat2007/FPGA-INT8-CNN-Image-Restoration/actions/workflows/golden-test.yml/badge.svg)](https://github.com/madhu-venkat2007/FPGA-INT8-CNN-Image-Restoration/actions/workflows/golden-test.yml)


## 1. Project Overview

This project implements a compact nine-layer CNN accelerator for grayscale image restoration and 2x super-resolution on the PYNQ-Z2 FPGA platform.

The implementation covers the complete engineering workflow, from neural network training and quantization to hardware synthesis, FPGA deployment and numerical verification.

## 2. Project Highlights

- Iterative CNN development from V1 to V4.
- Nine-layer residual CNN architecture.
- INT8 Quantization-Aware Training (QAT).
- Integer MAC operations and Q40 fixed-point rescaling.
- AXI-Lite control and DDR memory communication.
- Physical FPGA hardware validation.
- 100% pixel agreement on two golden test cases.
- 99.9992% full-size CPU-FPGA pixel agreement on two tested inputs.

## 3. System Architecture

```mermaid
flowchart TD
    A[Input Image 128 x 128] --> B[Preprocessing]
    B --> C[DDR Memory]
    C --> D[FPGA CNN Accelerator]
    E[ARM Processor] -->|AXI-Lite Control| D
    D -->|Nine CNN Layers| C
    C --> F[CPU PixelShuffle]
    B --> G[Bicubic Upsampling]
    F --> H[Residual Addition]
    G --> H
    H --> I[Output Image 256 x 256]
```

## 4. CNN Architecture

| Parameter | Specification |
|---|---|
| Input | 128 x 128 grayscale |
| Output | 256 x 256 grayscale |
| Convolution layers | 9 |
| Feature channels | 32 |
| Kernel size | 3 x 3 |
| Trainable parameters | 66,212 |
| Activation | ReLU |
| Upscaling | PixelShuffle 2x |
| Quantization | Signed INT8 |
| Fixed-point scaling | Q40 |

## 5. Technologies Used

- Python
- PyTorch
- NumPy
- C/C++
- AMD Vitis HLS 2025.2
- AMD Vivado 2025.2
- PYNQ Framework
- Zynq-7000 SoC
- AXI Protocol
- Jupyter Notebook

## 6. Model Development

| Version | Development |
|---|---|
| V1 | Initial CNN implementation |
| V2 | Compact nine-layer architecture |
| V3 | Residual learning and PixelShuffle |
| V4 | Clean/mild-noise specialization and INT8 QAT |

## 7. Software Benchmark Results

Evaluated on 200 held-out BSDS500 photographs under synthetic clean and mild-noise conditions.

| Condition | Bicubic PSNR | V4 QAT PSNR | Gain |
|---|---:|---:|---:|
| Clean | 27.9418 dB | 28.3268 dB | +0.3850 dB |
| Mild noise | 27.0393 dB | 27.5245 dB | +0.4852 dB |

| Condition | Bicubic SSIM | V4 QAT SSIM |
|---|---:|---:|
| Clean | 0.8640 | 0.8678 |
| Mild noise | 0.7967 | 0.8170 |

These are software evaluation results, not FPGA measurements.

## 8. FPGA Hardware Specifications

| Parameter | Value |
|---|---|
| Board | PYNQ-Z2 |
| Device | XC7Z020CLG400-1 |
| Clock frequency | 100 MHz |
| DDR memory aperture | 512 MiB |
| Control interface | AXI-Lite |
| Memory interface | AXI Master |
| Execution | Shared convolution engine |

## 9. FPGA Resource Utilization

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| LUT | 11,073 | 53,200 | 20.81% |
| Flip-Flops | 12,172 | 106,400 | 11.44% |
| BRAM | 29.5 | 140 | 21.07% |
| DSP | 30 | 220 | 13.64% |
| BUFG | 1 | 32 | 3.13% |

## 10. Timing and Implementation

| Parameter | Result |
|---|---:|
| Worst Negative Slack | +0.493 ns |
| Total Negative Slack | 0 ns |
| Worst Hold Slack | +0.018 ns |
| Total Hold Slack | 0 ns |
| Routing errors | 0 |
| DRC errors | 0 |
| DRC warnings | 44 |

Synthesis, implementation, timing closure and bitstream generation were completed successfully.

## 11. Physical Hardware Validation

| Test | Result |
|---|---|
| Overlay loading | PASS |
| AXI communication | PASS |
| DDR communication | PASS |
| Accelerator idle verification | PASS |
| Nine-layer execution | PASS |
| Golden pixel agreement | 100% |
| Full-size CPU-FPGA agreement | 99.9992% |
| Maximum full-size pixel error | 1 intensity level |

### Execution Performance

| Test | Execution time |
|---|---:|
| First layer, 16 x 16 | 15.25 ms |
| Nine layers, 16 x 16 | 0.853 s |
| Full-size CNN execution | 56.327 s |
| Full-size inference wrapper | 57.984 s |

The previous accelerator hanging issue was not observed during the completed V4 hardware tests.

## 12. Actual FPGA Image Restoration Results

| Metric | Clean | Mild Noise |
|---|---:|---:|
| Bicubic PSNR | 32.4215 dB | 30.6263 dB |
| FPGA PSNR | 31.8598 dB | 30.5384 dB |
| Bicubic SSIM | 0.9072 | 0.8401 |
| FPGA SSIM | 0.8879 | 0.8369 |

The FPGA outputs closely matched the CPU integer reference. However, bicubic interpolation achieved better image quality on the selected hardware-test photograph.

## 13. Project Documentation

The complete 44-page technical documentation covers 27 modules, including:

- CNN fundamentals and architecture
- Model evolution and training
- INT8 quantization mathematics
- Vitis HLS implementation
- Vivado block design
- AXI and DDR communication
- Register mapping
- FPGA deployment
- Numerical verification
- Debugging and optimization
- Viva preparation

Documentation and experimental images will be added to this repository.

## 14. Current Project Status

- [x] CNN model development
- [x] INT8 quantization
- [x] HLS C-level verification
- [x] HLS synthesis
- [x] Vivado integration
- [x] Bitstream generation
- [x] Physical FPGA deployment
- [x] Golden output verification
- [x] Full-size image restoration
- [x] CPU-FPGA numerical comparison
- [ ] Complete RTL co-simulation
- [ ] Broader hardware quality evaluation
- [ ] Inference speed optimization

## 15. Future Improvements

- Improve convolution parallelism.
- Optimize loop pipelining and unrolling.
- Improve DSP utilization and memory bandwidth.
- Reduce inference latency.
- Improve image restoration quality.
- Evaluate additional independent test images.
- Benchmark CPU versus FPGA execution speed.

## 16. Engineering Conclusion

This project demonstrates the successful deployment and numerical validation of an INT8-oriented CNN on physical FPGA hardware.

Further work focuses on performance optimization and model generalization. Real-time inference and universal image-quality improvement have not yet been demonstrated.

---

## 17. Experimental Results and Visual Demonstration

### Clean Image Restoration

128 × 128 grayscale input reconstructed into a 256 × 256 output using the FPGA CNN accelerator.

![Clean Image Restoration](assets/LinkedIn_01_Clean_Restoration.png)

### Vivado Hardware Architecture

Zynq Processing System, CNN accelerator, AXI interfaces, DDR memory, clock and reset integration.

![Vivado Architecture](assets/LinkedIn_02_Vivado_Architecture.png)

### Mild-Noise Image Restoration

Experimental evaluation using Gaussian noise with a standard deviation of 0.02.

![Mild Noise Restoration](assets/LinkedIn_03_Mild_Noise.png)

### FPGA Hardware Validation
Physical hardware execution, numerical verification, timing closure and resource utilization.

![Hardware Validation](assets/LinkedIn_04_Hardware_Validation.png)


---

## 18. Complete Technical Documentation

The comprehensive project report contains 44 pages and 27 modules covering the complete engineering journey from CNN development to physical FPGA validation.

### Documentation Highlights

- Model evolution from V1 to V4
- CNN architecture and mathematical foundations
- Training and INT8 quantization
- Vitis HLS implementation
- Vivado block design and AXI integration
- Register mapping and DDR communication
- Physical FPGA testing
- Experimental results and output images
- CPU-FPGA numerical verification
- Debugging and future optimization

[Download Complete Project Documentation (PDF)](docs/CNN_V4_Master_Project_and_Learning_Documentation.pdf)

---

---

## 19. Repository Structure

```text
FPGA-INT8-CNN-Image-Restoration/
├── assets/         # Architecture and experimental images
├── docs/           # Complete technical documentation
├── fpga/           # FPGA bitstream and hardware metadata
├── hls/            # HLS source code and golden testbench
├── model/          # Trained FP32 and QAT checkpoints
├── notebooks/      # Training and testing workflows
├── quantization/   # INT8 parameters and golden vectors
├── results/        # Actual FPGA experimental data
└── README.md
```

## 20. Getting Started

### Software Requirements

- Python 3
- PyTorch
- NumPy
- Matplotlib
- Pillow
- OpenCV
- Scikit-image
- Jupyter Notebook
- AMD Vitis HLS 2025.2
- AMD Vivado 2025.2

### Clone the Repository

```bash
git clone https://github.com/madhu-venkat2007/FPGA-INT8-CNN-Image-Restoration.git

cd FPGA-INT8-CNN-Image-Restoration
```

Repository access is required while it remains private.

### Install Software Dependencies

```bash
pip install torch numpy matplotlib pillow opencv-python scikit-image notebook
```

### Software Image Testing

Open:

[Software Testing Notebook](notebooks/V4_Reusable_Colab_Image_Test.ipynb)

This notebook supports FP32 and INT8 software inference,
custom image testing, PSNR and SSIM evaluation.

### HLS C++ Verification

With a compatible C++ compiler installed:

```bash
cd hls
g++ -O2 -std=c++11 v4_cnn.cpp v4_testbench_golden.cpp -o golden_test
./golden_test
```

The golden testbench evaluates two 16 x 16 input cases
against stored CPU integer reference outputs.

### FPGA Hardware Testing

Hardware requirements:

- PYNQ-Z2 development board
- Compatible PYNQ Linux image
- Jupyter Notebook environment
- FPGA bitstream and HWH metadata

Open:

[FPGA Testing Notebook](notebooks/CNN_V4_Testing.ipynb)

Required hardware files:

- fpga/cnn_v4.bit
- fpga/cnn_v4.hwh

The notebook implements overlay loading, DDR buffer
allocation, AXI register communication, CNN execution
and image reconstruction.

This notebook is a reconstructed implementation based
on the original hardware workflow. Physical board
retesting of this notebook remains pending.

### Model Development

[Model Development and Training Notebook](notebooks/CNN_Model_Development_and_Training.ipynb)

Contains the historical model development, training,
quantization and hardware parameter export workflow.

Dataset preparation and historical path configuration
are required before repeating training.

### Experimental Data

- [Clean Image Results](results/FPGA_Clean_Test.npz)
- [Mild Noise Results](results/FPGA_Mild_Noise_Test.npz)

These files contain saved results from actual FPGA
experiments.

## 21. Reproducibility and Limitations

- Physical FPGA implementation was successfully tested.
- Golden test cases achieved 100% pixel agreement.
- Full-size CPU-FPGA pixel agreement reached 99.9992%.
- RTL co-simulation remains incomplete.
- Updated notebooks require further end-to-end testing.
- Complete Vivado project regeneration is not yet automated.
- Real-time inference has not been demonstrated.
- Image quality improvement depends on the input image.

---
