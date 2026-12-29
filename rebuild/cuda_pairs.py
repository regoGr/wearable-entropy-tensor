"""Optional CUDA driver interface. Compiles only the bundled pairwise kernel."""
import ctypes as c
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import numpy as np


def check(value):
    if value:
        raise RuntimeError(f"CUDA API returned error {value}")


def compiler():
    override = os.environ.get("ENTROPY_NVRTC")
    if override:
        return c.CDLL(override)
    if sys.platform != "win32":
        return c.CDLL("libnvrtc.so")
    candidates = []
    if os.environ.get("CUDA_PATH"):
        candidates += list((Path(os.environ["CUDA_PATH"])/"bin").glob("nvrtc64_*0_0.dll"))
    torch = find_spec("torch")
    if torch:
        candidates += list((Path(torch.origin).parent/"lib").glob("nvrtc64_*0_0.dll"))
    for lib in candidates:
        dll = c.CDLL(str(lib))
        dll.dll_folder = os.add_dll_directory(str(lib.parent))
        dll.builtins = c.CDLL(str(next(lib.parent.glob("nvrtc-builtins64_*.dll"))))
        return dll
    raise FileNotFoundError("Set ENTROPY_NVRTC to the installed NVRTC library")


def compile_kernel():
    nv = compiler()
    code = Path(__file__).with_name("pairwise.cu").read_bytes()
    prog = c.c_void_p()
    check(nv.nvrtcCreateProgram(c.byref(prog), code, b"pairwise.cu", 0, None, None))
    flags = (c.c_char_p * 3)(b"--gpu-architecture=compute_80", b"--std=c++17", b"--fmad=false")
    try:
        result = nv.nvrtcCompileProgram(prog, len(flags), flags)
        n = c.c_size_t()
        if result:
            check(nv.nvrtcGetProgramLogSize(prog, c.byref(n)))
            buf = c.create_string_buffer(n.value)
            check(nv.nvrtcGetProgramLog(prog, buf))
            raise RuntimeError(buf.value.decode())
        check(nv.nvrtcGetPTXSize(prog, c.byref(n)))
        buf = c.create_string_buffer(n.value)
        check(nv.nvrtcGetPTX(prog, buf))
        return buf
    finally:
        nv.nvrtcDestroyProgram(c.byref(prog))


class Device:
    def __init__(self):
        lib = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")
        self.lib = lib
        check(lib.cuInit(0))
        self.context = c.c_void_p()
        check(lib.cuDevicePrimaryCtxRetain(c.byref(self.context), 0))
        check(lib.cuCtxSetCurrent(self.context))
        self.module = c.c_void_p()
        self.function = c.c_void_p()
        check(lib.cuModuleLoadData(c.byref(self.module), compile_kernel()))
        check(lib.cuModuleGetFunction(c.byref(self.function), self.module, b"compare_templates"))
        self.buffers = {}

    def close(self):
        if self.context:
            check(self.lib.cuCtxSetCurrent(self.context))
            for _, ptr in self.buffers.values():
                check(self.lib.cuMemFree_v2(ptr))
            self.buffers.clear()
            check(self.lib.cuModuleUnload(self.module))
            check(self.lib.cuDevicePrimaryCtxRelease(0))
            self.context = None

    def memory(self, name, size):
        if name in self.buffers:
            size0, ptr = self.buffers[name]
            if size0 >= size:
                return ptr
            check(self.lib.cuMemFree_v2(ptr))
        ptr = c.c_uint64()
        check(self.lib.cuMemAlloc_v2(c.byref(ptr), c.c_size_t(max(8, size))))
        self.buffers[name] = (size, ptr)
        return ptr

    def compute(self, templates, starts, radii, fuzzy=True):
        dev = self.lib
        check(dev.cuCtxSetCurrent(self.context))
        vectors = (np.ascontiguousarray(templates, np.float64),
                   np.ascontiguousarray(starts, np.int32), np.ascontiguousarray(radii, np.float64))
        n = len(radii)
        if (not 0 < n <= 65535 or starts[0] != 0 or len(starts) != n+1 or
                np.any(np.diff(starts) < 0) or 3*starts[-1] != vectors[0].size):
            raise ValueError("Check batch offsets and data shapes")
        out = np.empty((n, 4))
        args = []
        for i, a in enumerate(vectors):
            ptr = self.memory(i, a.nbytes)
            if a.nbytes:
                check(dev.cuMemcpyHtoD_v2(ptr, c.c_void_p(a.ctypes.data), c.c_size_t(a.nbytes)))
            args.append(ptr)
        result = self.memory(3, out.nbytes)
        check(dev.cuMemsetD8_v2(result, 0, c.c_size_t(out.nbytes)))
        args.extend([result, c.c_int(int(fuzzy))])
        params = (c.c_void_p*len(args))(*(c.addressof(a) for a in args))
        groups = max(1, min(64, int(np.max(np.diff(starts)))//32))
        check(dev.cuLaunchKernel(self.function, n, groups, 1, 256, 1, 1, 0, None, params, None))
        check(dev.cuMemcpyDtoH_v2(c.c_void_p(out.ctypes.data), result, c.c_size_t(out.nbytes)))
        return out
