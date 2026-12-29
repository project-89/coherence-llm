"""JIT-Compiled Native CUDA C++ & C++17 CPU Loaders for True Bit-Packed ``PackedTQLinear`` (``v1.1``).

Compiles and caches two zero-dependency native shared libraries via ``ctypes``:
  1. **CUDA C++ (``_native/packed_tq_cuda.cu`` via ``nvcc``):**
     Single-launch fused warp-shuffle (``__shfl_xor_sync``) Walsh-Hadamard + vectorized coalesced
     ``W3/W4/W6/W8`` register-LUT GEMV (``M <= 4``, ``< 2 us`` Python dispatch, 100% CUDA-Graph
     compatible) and fused RHT + tile unpack + cuBLAS TensorCore GEMM (``M > 4``).
  2. **C++17 CPU (``_native/packed_tq_cpu.cpp`` via ``clang++``/``g++``):**
     Multi-threaded fused butterfly WHT + vectorized ``W3/W4/W6/W8`` GEMV for pure-CPU hosts.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import torch

_CUDA_LIB: ctypes.CDLL | None = None
_CUDA_TRIED: bool = False

_CPU_LIB: ctypes.CDLL | None = None
_CPU_TRIED: bool = False

_DTYPE_CODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def _find_nvcc() -> str | None:
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for cand in ("/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"):
        if Path(cand).exists():
            return cand
    return None


def load_native_tq_cuda_lib() -> ctypes.CDLL | None:
    """JIT-compile and load the native CUDA warp-shuffle packed TQ kernel library (cached)."""
    global _CUDA_LIB, _CUDA_TRIED
    if os.environ.get("COHERENCE_DISABLE_NATIVE_TQ_CUDA", "0") == "1":
        return None
    if _CUDA_TRIED:
        return _CUDA_LIB
    _CUDA_TRIED = True
    if not torch.cuda.is_available():
        return None

    src_path = Path(__file__).resolve().parent / "_native" / "packed_tq_cuda.cu"
    if not src_path.exists():
        return None
    nvcc = _find_nvcc()
    if nvcc is None:
        return None

    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    digest = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "coherence_llm_native"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f"libpacked_tq_cuda_{arch}_{digest}.so"

    if not lib_path.exists():
        tmp_out = cache_dir / f"libpacked_tq_cuda_{arch}_{digest}_{os.getpid()}.so"
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            f"-arch={arch}",
            "--use_fast_math",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(src_path),
            "-o",
            str(tmp_out),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
            os.replace(tmp_out, lib_path)
        except subprocess.CalledProcessError as exc:
            err_txt = (exc.stderr or b"").decode("utf-8", errors="replace")[-1200:]
            warnings.warn(f"Native CUDA TQ compile failed (falling back to Triton): {err_txt}", RuntimeWarning)
            try:
                tmp_out.unlink(missing_ok=True)
            except Exception:
                pass
            return None
        except Exception as exc:
            warnings.warn(f"Native CUDA TQ compile failed (falling back to Triton): {exc}", RuntimeWarning)
            try:
                tmp_out.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.launch_packed_tq_gemv.argtypes = [
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # w_packed
            ctypes.c_void_p,  # scales
            ctypes.c_void_p,  # signs
            ctypes.c_void_p,  # bias
            ctypes.c_void_p,  # out
            ctypes.c_int,     # M
            ctypes.c_int,     # N
            ctypes.c_int,     # in_f
            ctypes.c_int,     # N_blk
            ctypes.c_int,     # block_k
            ctypes.c_int,     # n_bits
            ctypes.c_int,     # use_lut
            ctypes.c_int,     # do_rht
            ctypes.c_int,     # has_bias
            ctypes.c_int,     # dtype_code
            ctypes.c_void_p,  # stream
        ]
        lib.launch_packed_tq_gemv.restype = ctypes.c_int

        lib.launch_packed_tq_rht.argtypes = [
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # signs
            ctypes.c_void_p,  # x_rot
            ctypes.c_int,     # M
            ctypes.c_int,     # in_f
            ctypes.c_int,     # N_blk
            ctypes.c_int,     # block_k
            ctypes.c_int,     # dtype_code
            ctypes.c_void_p,  # stream
        ]
        lib.launch_packed_tq_rht.restype = ctypes.c_int

        lib.launch_packed_tq_unpack_tile.argtypes = [
            ctypes.c_void_p,  # w_packed
            ctypes.c_void_p,  # scales
            ctypes.c_void_p,  # out_tile
            ctypes.c_int,     # N_tile
            ctypes.c_int,     # N_blk
            ctypes.c_int,     # block_k
            ctypes.c_int,     # n_bits
            ctypes.c_int,     # use_lut
            ctypes.c_int,     # dtype_code
            ctypes.c_void_p,  # stream
        ]
        lib.launch_packed_tq_unpack_tile.restype = ctypes.c_int
        _CUDA_LIB = lib
    except Exception:
        _CUDA_LIB = None
    return _CUDA_LIB


def load_native_tq_cpu_lib() -> ctypes.CDLL | None:
    """JIT-compile and load the native multi-threaded C++17 CPU packed TQ library (cached)."""
    global _CPU_LIB, _CPU_TRIED
    if os.environ.get("COHERENCE_DISABLE_NATIVE_TQ_CPU", "0") == "1":
        return None
    if _CPU_TRIED:
        return _CPU_LIB
    _CPU_TRIED = True

    src_path = Path(__file__).resolve().parent / "_native" / "packed_tq_cpu.cpp"
    if not src_path.exists():
        return None
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None

    digest = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    cache_dir = Path(tempfile.gettempdir()) / "coherence_llm_native"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f"libpacked_tq_cpu_{digest}{ext}"

    if not lib_path.exists():
        tmp_out = cache_dir / f"libpacked_tq_cpu_{digest}_{os.getpid()}{ext}"
        cmd = [cxx, "-O3", "-std=c++17", "-pthread", "-shared", "-fPIC", str(src_path), "-o", str(tmp_out)]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
            os.replace(tmp_out, lib_path)
        except Exception:
            try:
                tmp_out.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.packed_tq_cpu_linear_f32.argtypes = [
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # w_packed
            ctypes.c_void_p,  # scales
            ctypes.c_void_p,  # signs
            ctypes.c_void_p,  # bias
            ctypes.c_void_p,  # out
            ctypes.c_int64,   # M
            ctypes.c_int64,   # N
            ctypes.c_int64,   # in_f
            ctypes.c_int64,   # n_blk
            ctypes.c_int64,   # block_k
            ctypes.c_int64,   # n_bits
            ctypes.c_int64,   # use_lut
            ctypes.c_int64,   # do_rht
        ]
        lib.packed_tq_cpu_linear_f32.restype = None
        _CPU_LIB = lib
    except Exception:
        _CPU_LIB = None
    return _CPU_LIB


def can_use_native_tq_cuda(device: torch.device, dtype: torch.dtype, n_bits: int, block_size: int) -> bool:
    if device.type != "cuda":
        return False
    if dtype not in _DTYPE_CODE:
        return False
    if n_bits not in (3, 4, 6, 8):
        return False
    if block_size not in (32, 64, 128, 256):
        return False
    return load_native_tq_cuda_lib() is not None


def native_tq_cuda_linear(
    x_2d: torch.Tensor,
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    n_bits: int,
    block_size: int,
    use_lut: bool,
    do_rht: bool,
    signs_i8: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    tile_n: int = 2048,
) -> tuple[torch.Tensor, str] | None:
    """Run native compiled CUDA fused RHT+GEMV (``M <= 4``) or fused RHT+tile unpack+cuBLAS GEMM (``M > 4``)."""
    dev = x_2d.device
    dt = x_2d.dtype
    if not can_use_native_tq_cuda(dev, dt, n_bits, block_size):
        return None
    if do_rht and signs_i8 is None:
        return None
    lib = load_native_tq_cuda_lib()
    if lib is None:
        return None

    M, in_f = int(x_2d.shape[0]), int(x_2d.shape[1])
    N = int(q_packed.shape[0])
    if M == 0 or N == 0:
        return torch.empty((M, N), device=dev, dtype=dt), ("cuda_native_gemv" if M <= 4 else "cuda_native_tile")
    N_blk = int(scales.shape[1])
    K_pad = N_blk * block_size
    dt_code = _DTYPE_CODE[dt]

    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    w_c = q_packed if q_packed.is_contiguous() else q_packed.contiguous()
    s_c = scales if (scales.dtype == torch.float16 and scales.is_contiguous()) else scales.to(dtype=torch.float16).contiguous()
    sg_c = (signs_i8 if signs_i8.is_contiguous() else signs_i8.contiguous()) if (do_rht and signs_i8 is not None) else None
    sg_ptr = int(sg_c.data_ptr()) if sg_c is not None else 0
    has_bias = 1 if bias is not None else 0
    b_c = (
        (bias if (bias.device == dev and bias.dtype == dt and bias.is_contiguous()) else bias.to(device=dev, dtype=dt).contiguous())
        if bias is not None
        else None
    )
    b_ptr = int(b_c.data_ptr()) if b_c is not None else 0
    with torch.cuda.device(dev):
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)

        if M <= 4:
            out = torch.empty((M, N), device=dev, dtype=dt)
            rc = lib.launch_packed_tq_gemv(
                int(x_c.data_ptr()),
                int(w_c.data_ptr()),
                int(s_c.data_ptr()),
                sg_ptr,
                b_ptr,
                int(out.data_ptr()),
                M,
                N,
                in_f,
                N_blk,
                block_size,
                n_bits,
                1 if use_lut else 0,
                1 if do_rht else 0,
                has_bias,
                dt_code,
                stream_ptr,
            )
            if rc != 0:
                return None
            return out, "cuda_native_gemv"

        # Prefill path (M > 4): fused CUDA warp-shuffle RHT + vectorized tile unpack + cuBLAS TensorCore GEMM
        if do_rht:
            x_rot = torch.empty((M, K_pad), device=dev, dtype=dt)
            rc = lib.launch_packed_tq_rht(
                int(x_c.data_ptr()),
                sg_ptr,
                int(x_rot.data_ptr()),
                M,
                in_f,
                N_blk,
                block_size,
                dt_code,
                stream_ptr,
            )
            if rc != 0:
                return None
        elif K_pad > in_f:
            x_rot = torch.cat([x_c, torch.zeros((M, K_pad - in_f), device=dev, dtype=dt)], dim=1)
        else:
            x_rot = x_c

        out = torch.empty((M, N), device=dev, dtype=dt)
        step = max(64, int(tile_n))
        w_tile = torch.empty((min(step, N), K_pad), device=dev, dtype=dt)
        row_w_bytes = int(w_c.stride(0) * w_c.element_size())
        row_s_bytes = int(s_c.stride(0) * s_c.element_size())
        w_base_ptr = int(w_c.data_ptr())
        s_base_ptr = int(s_c.data_ptr())
        for n0 in range(0, N, step):
            n1 = min(N, n0 + step)
            nt = n1 - n0
            wt = w_tile[:nt]
            rc = lib.launch_packed_tq_unpack_tile(
                w_base_ptr + n0 * row_w_bytes,
                s_base_ptr + n0 * row_s_bytes,
                int(wt.data_ptr()),
                nt,
                N_blk,
                block_size,
                n_bits,
                1 if use_lut else 0,
                dt_code,
                stream_ptr,
            )
            if rc != 0:
                return None
            if n0 == 0 and n1 == N:
                torch.matmul(x_rot, wt.t(), out=out)
            else:
                out[:, n0:n1].copy_(torch.matmul(x_rot, wt.t()))
        if b_c is not None:
            out.add_(b_c)
        return out, "cuda_native_tile"


def native_tq_cpu_linear(
    x_2d: torch.Tensor,
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    n_bits: int,
    block_size: int,
    use_lut: bool,
    do_rht: bool,
    signs_i8: torch.Tensor | None,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, str] | None:
    """Run native compiled multi-threaded C++17 fused RHT + packed linear on CPU."""
    if x_2d.device.type != "cpu":
        return None
    if n_bits not in (3, 4, 6, 8) or block_size not in (32, 64, 128, 256):
        return None
    if do_rht and signs_i8 is None:
        return None
    lib = load_native_tq_cpu_lib()
    if lib is None:
        return None

    orig_dtype = x_2d.dtype
    M, in_f = int(x_2d.shape[0]), int(x_2d.shape[1])
    N = int(q_packed.shape[0])
    if M == 0 or N == 0:
        return torch.empty((M, N), device=x_2d.device, dtype=orig_dtype), "cpu_native_gemv"
    N_blk = int(scales.shape[1])

    x_f32 = x_2d if (x_2d.dtype == torch.float32 and x_2d.is_contiguous()) else x_2d.float().contiguous()
    w_c = q_packed if q_packed.is_contiguous() else q_packed.contiguous()
    s_c = scales if (scales.dtype == torch.float16 and scales.is_contiguous()) else scales.to(dtype=torch.float16).contiguous()
    sg_c = (signs_i8 if signs_i8.is_contiguous() else signs_i8.contiguous()) if (do_rht and signs_i8 is not None) else None
    sg_ptr = int(sg_c.data_ptr()) if sg_c is not None else 0
    b_f32 = (bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()) if bias is not None else None
    b_ptr = int(b_f32.data_ptr()) if b_f32 is not None else 0
    out_f32 = torch.empty((M, N), device=x_2d.device, dtype=torch.float32)

    lib.packed_tq_cpu_linear_f32(
        int(x_f32.data_ptr()),
        int(w_c.data_ptr()),
        int(s_c.data_ptr()),
        sg_ptr,
        b_ptr,
        int(out_f32.data_ptr()),
        M,
        N,
        in_f,
        N_blk,
        block_size,
        n_bits,
        1 if use_lut else 0,
        1 if do_rht else 0,
    )
    return out_f32.to(dtype=orig_dtype), "cpu_native_gemv"
