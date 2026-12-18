// CPU emulation of tm_cuda.cu: the same code with every GPU kernel run as a plain loop.
// Lets you test the CUDA version's host logic (and its checksum) on a machine without a GPU.
#define TM_EMULATE_GPU
#include "tm_cuda.cu"
