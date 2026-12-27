"""Optional JIT-compiled C++17 native 3-bit KIVI arena unpack loader.

Compiles ``_native/fold_kivi_kernel.cpp`` once per content hash using the host C++17
compiler (clang++/g++) and caches the shared library in the system temp directory.
Falls back cleanly to vectorized PyTorch when no C++ compiler is available.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_TRIED: bool = False


def load_native_kivi_lib() -> ctypes.CDLL | None:
    """JIT-compile and load the C++17 bit-packed 3-bit KIVI unpack library (cached)."""
    global _NATIVE_LIB, _NATIVE_TRIED
    if _NATIVE_TRIED:
        return _NATIVE_LIB
    _NATIVE_TRIED = True
    if os.environ.get("COHERENCE_DISABLE_NATIVE_KIVI", "0") == "1":
        return None

    src_path = Path(__file__).resolve().parent / "_native" / "fold_kivi_kernel.cpp"
    if not src_path.exists():
        return None

    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None

    digest = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    cache_dir = Path(tempfile.gettempdir()) / "coherence_llm_native"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f"libfold_kivi_{digest}{ext}"

    if not lib_path.exists():
        tmp_out = cache_dir / f"libfold_kivi_{digest}_{os.getpid()}{ext}"
        cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", str(src_path), "-o", str(tmp_out)]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
            os.replace(tmp_out, lib_path)
        except Exception:
            try:
                tmp_out.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.unpack_kivi3_arena_f32
        fn.argtypes = [
            ctypes.c_void_p,  # k_packed
            ctypes.c_void_p,  # k_min_u16
            ctypes.c_void_p,  # k_scale_u16
            ctypes.c_void_p,  # v_packed
            ctypes.c_void_p,  # v_min_u16
            ctypes.c_void_p,  # v_scale_u16
            ctypes.c_void_p,  # uniq_ids
            ctypes.c_int64,   # U_uniq
            ctypes.c_int64,   # B_batch
            ctypes.c_int64,   # n_kv
            ctypes.c_int64,   # n_g
            ctypes.c_int64,   # g_eff
            ctypes.c_int64,   # n_tok
            ctypes.c_int64,   # d_h
            ctypes.c_int64,   # d_packed
            ctypes.c_void_p,  # k_out
            ctypes.c_void_p,  # v_out
        ]
        fn.restype = None
        _NATIVE_LIB = lib
    except Exception:
        _NATIVE_LIB = None
    return _NATIVE_LIB


def unpack_kivi3_arena_cpu_native(
    k_packed: torch.Tensor,
    k_min: torch.Tensor,
    k_scale: torch.Tensor,
    v_packed: torch.Tensor,
    v_min: torch.Tensor,
    v_scale: torch.Tensor,
    uniq_ids: torch.Tensor,
    *,
    n_tok: int,
    d_h: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Invoke the C++17 native 3-bit KIVI unpack kernel on contiguous CPU arena tensors.

    Returns ``(k_out, v_out)`` of shape ``[B, n_kv, U_uniq, n_tok, d_h]`` (float32, CPU),
    or ``None`` if the native kernel is unavailable.
    """
    lib = load_native_kivi_lib()
    if lib is None:
        return None
    if k_packed.device.type != "cpu" or v_packed.device.type != "cpu":
        return None

    kp = k_packed.contiguous()
    km = k_min.contiguous()
    ks = k_scale.contiguous()
    vp = v_packed.contiguous()
    vm = v_min.contiguous()
    vs = v_scale.contiguous()
    uid = uniq_ids.to(device="cpu", dtype=torch.int64).contiguous()

    _, B_batch, n_kv, n_g, g_eff, d_packed = kp.shape
    # Fail closed if V packed width or K scale width does not match symmetric K layout (prevents C++ over-read).
    if int(vp.shape[-1]) != int(d_packed) or int(km.shape[-1]) != int(d_h):
        return None
    if int(vp.shape[0]) != int(kp.shape[0]) or int(vp.shape[1]) != int(B_batch) or int(vp.shape[2]) != int(n_kv):
        return None
    if int(vp.shape[3]) != int(n_tok):
        return None
    U_uniq = int(uid.numel())
    k_out = torch.empty((B_batch, n_kv, U_uniq, n_tok, d_h), dtype=torch.float32, device="cpu")
    v_out = torch.empty((B_batch, n_kv, U_uniq, n_tok, d_h), dtype=torch.float32, device="cpu")

    lib.unpack_kivi3_arena_f32(
        kp.data_ptr(),
        km.data_ptr(),
        ks.data_ptr(),
        vp.data_ptr(),
        vm.data_ptr(),
        vs.data_ptr(),
        uid.data_ptr(),
        int(U_uniq),
        int(B_batch),
        int(n_kv),
        int(n_g),
        int(g_eff),
        int(n_tok),
        int(d_h),
        int(d_packed),
        k_out.data_ptr(),
        v_out.data_ptr(),
    )
    return k_out, v_out
