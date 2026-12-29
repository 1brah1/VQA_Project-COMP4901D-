Jetson Environment Profile: VQA Project
System Core

    Architecture: aarch64 (ARM64)

    JetPack/L4T Version: R35.5.0 (Linux for Tegra)

    Python Version: 3.8.10

Critical AI Stack

    PyTorch: 2.0.0+nv23.05 when this profile was written; later runs used 2.1.0a0+nv23.06 (CUDA Enabled: Yes)

    Torchvision: [Manual Source Build v0.16.1 detected in user logs]

    Transformers: 4.46.3

    BitsAndBytes: 0.42.0 (Source Compiled: No - Standard pip wheel missing ARM64 CUDA binaries)

Hardware Constraints

    Device: Jetson Orin NX 16 GB (L4T reports the board family as t186ref)

    CUDA Capability: 8.7

    Shared Memory: Integrated CPU/GPU VRAM (Unified Memory Architecture)

Known Compatibility Issues

    AWQ Kernels: Standard autoawq is incompatible with Python 3.8/Torch 2.0.0 on this architecture. An early loader read the packed 4-bit weights as FP16 and produced gibberish (0% accuracy). It was replaced by a fallback to the original FP16 model, and the current loader stops with an error on aarch64. INT4 never ran on this board.

    Protocols: Requiring manual pathing for LD_LIBRARY_PATH to locate libcudart.so (currently found in /usr/local/cuda/lib64/).

    Binary Mismatch: bitsandbytes requires manual compilation from source for CUDA 11.4 to function on this board.
