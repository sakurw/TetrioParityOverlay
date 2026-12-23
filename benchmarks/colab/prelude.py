"""First import of every job in a bundle (Linux, any GPU): what the scripts of the PC take for granted. The scripts themselves are copied unchanged, except gpu_movegen/movegen.py."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
os.chdir(os.path.join(ROOT, "benchmarks"))
import torch  # noqa: E402

_limit = torch.cuda.set_per_process_memory_fraction
torch.cuda.set_per_process_memory_fraction = lambda *a, **k: None   # the scripts limit themselves to a share of 16 GB; here the limit is BUNDLE_GB (none: the whole GPU)
if os.environ.get("BUNDLE_GB") and torch.cuda.is_available():
    _limit(min(1.0, float(os.environ["BUNDLE_GB"]) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))


def nvrtc_library():
    """The run-time compiler: inside torch, in the nvidia packages next to it, already loaded, or of an installed CUDA toolkit."""
    import ctypes
    import ctypes.util
    import glob
    lib = os.path.dirname(torch.__file__)
    site = os.path.dirname(lib)
    hits = []
    for p in (f"{lib}/lib/libnvrtc*.so*", f"{site}/nvidia/**/libnvrtc*.so*", f"{site}/nvidia_cuda_nvrtc*/**/libnvrtc*.so*", "/usr/local/cuda*/lib64/libnvrtc*.so*", "/usr/lib*/**/libnvrtc.so*"):
        hits += sorted(x for x in glob.glob(p, recursive=True) if "builtins" not in os.path.basename(x))
    want = "." + (torch.version.cuda or "").split(".")[0]           # the compiler of torch's own CUDA version first
    hits.sort(key=lambda x: want not in os.path.basename(x))
    name = ctypes.util.find_library("nvrtc")
    for x in [*hits, *([name] if name else [])]:
        try:
            return ctypes.CDLL(x)
        except OSError:
            pass
    raise RuntimeError("no NVRTC library found: pip install nvidia-cuda-nvrtc of torch's CUDA version, or install a CUDA toolkit")
