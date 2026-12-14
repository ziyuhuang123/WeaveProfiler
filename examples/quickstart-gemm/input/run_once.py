"""Minimal standalone launcher for the quickstart tiled GEMM kernel (no PyTorch required)."""

import ctypes

import weaveprof.runonce as wp

M = N = 2048
K = 4096


class _DeviceFloat32:
    """Minimal __cuda_array_interface__ wrapper around a cudaMalloc float32 buffer."""

    def __init__(self, ptr: int, shape: tuple[int, ...]) -> None:
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": "<f4",
            "data": (ptr, False),
            "version": 3,
        }


lib = ctypes.CDLL("./libgemm.so")
lib.gemm_alloc_pattern.argtypes = [ctypes.c_int, ctypes.c_int]
lib.gemm_alloc_pattern.restype = ctypes.c_uint64
lib.gemm_alloc_zero.argtypes = [ctypes.c_int]
lib.gemm_alloc_zero.restype = ctypes.c_uint64
lib.gemm_free.argtypes = [ctypes.c_uint64]
lib.gemm_free.restype = None
lib.gemm_launch.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
]
lib.gemm_launch.restype = None

a_ptr = lib.gemm_alloc_pattern(M * K, 7)
b_ptr = lib.gemm_alloc_pattern(K * N, 13)
c_ptr = lib.gemm_alloc_zero(M * N)
if not (a_ptr and b_ptr and c_ptr):
    raise RuntimeError("CUDA memory allocation failed in quickstart-gemm")

try:
    out_c = _DeviceFloat32(c_ptr, (M, N))
    wp.run(lambda: lib.gemm_launch(a_ptr, b_ptr, c_ptr, M, N, K), outputs={"C": out_c})
finally:
    lib.gemm_free(a_ptr)
    lib.gemm_free(b_ptr)
    lib.gemm_free(c_ptr)
