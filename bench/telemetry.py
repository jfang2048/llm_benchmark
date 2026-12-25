"""NVML + PyTorch CUDA hardware telemetry sampler for NVIDIA A100 GPUs."""
import threading
import time

try:
    import pynvml
    _HAS_NVML = True
except Exception:
    pynvml = None
    _HAS_NVML = False

try:
    import torch
except Exception:
    torch = None


def gpu_static_info(device_index=0):
    """Capture static GPU hardware, driver, and software provenance."""
    info = {
        "gpu_name": "Unknown GPU",
        "vram_total_mib": 0,
        "driver_version": "unknown",
        "cuda_version": getattr(torch.version, "cuda", "unknown") if torch else "unknown",
        "torch_version": getattr(torch, "__version__", "unknown") if torch else "unknown",
    }
    if _HAS_NVML:
        try:
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            drv = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(drv, bytes):
                drv = drv.decode("utf-8", errors="replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            info["gpu_name"] = name
            info["vram_total_mib"] = round(mem.total / (1024 * 1024), 1)
            info["driver_version"] = drv
        except Exception:
            pass
    elif torch and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device_index)
        info["gpu_name"] = props.name
        info["vram_total_mib"] = round(props.total_memory / (1024 * 1024), 1)
    return info


def current_nvml_vram_mib(device_index=0):
    if _HAS_NVML:
        try:
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            return round(pynvml.nvmlDeviceGetMemoryInfo(h).used / (1024 * 1024), 2)
        except Exception:
            pass
    if torch and torch.cuda.is_available():
        return round(torch.cuda.memory_reserved(device_index) / (1024 * 1024), 2)
    return 0.0


class GpuTelemetrySampler:
    """Background 10 Hz NVML sampler integrating GPU energy (J), power (W), util (%), temp (C), and VRAM."""

    def __init__(self, interval_sec=0.1, device_index=0):
        self.interval_sec = interval_sec
        self.device_index = device_index
        self._stop = threading.Event()
        self._thread = None
        self._samples = []
        self._handle = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def start(self):
        self._samples = []
        self._stop.clear()
        if _HAS_NVML:
            try:
                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            except Exception:
                self._handle = None
        if torch and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device_index)
        self._record_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _record_once(self):
        ts = time.perf_counter()
        if self._handle is not None:
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                mem_mib = pynvml.nvmlDeviceGetMemoryInfo(self._handle).used / (1024 * 1024)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                temp_c = pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU)
                self._samples.append((ts, power_w, mem_mib, float(util), float(temp_c)))
            except Exception:
                pass

    def _loop(self):
        while not self._stop.wait(self.interval_sec):
            self._record_once()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._record_once()

    def summary(self):
        torch_peak_alloc = 0.0
        torch_peak_reserved = 0.0
        if torch and torch.cuda.is_available():
            torch_peak_alloc = torch.cuda.max_memory_allocated(self.device_index) / (1024 * 1024)
            torch_peak_reserved = torch.cuda.max_memory_reserved(self.device_index) / (1024 * 1024)

        if not self._samples:
            return {
                "peak_vram_mib": round(torch_peak_reserved or torch_peak_alloc, 2),
                "torch_peak_alloc_mib": round(torch_peak_alloc, 2),
                "torch_peak_reserved_mib": round(torch_peak_reserved, 2),
                "avg_power_w": 0.0,
                "peak_power_w": 0.0,
                "avg_gpu_util_pct": 0.0,
                "peak_temp_c": 0.0,
                "gpu_energy_j": 0.0,
                "samples": 0,
            }

        powers = [s[1] for s in self._samples]
        mems = [s[2] for s in self._samples]
        utils = [s[3] for s in self._samples]
        temps = [s[4] for s in self._samples]

        # Trapezoidal integration of GPU power over elapsed time -> Joules
        energy_j = 0.0
        for i in range(1, len(self._samples)):
            dt = self._samples[i][0] - self._samples[i - 1][0]
            if dt > 0:
                energy_j += 0.5 * (self._samples[i][1] + self._samples[i - 1][1]) * dt

        return {
            "peak_vram_mib": round(max(max(mems), torch_peak_alloc), 2),
            "torch_peak_alloc_mib": round(torch_peak_alloc, 2),
            "torch_peak_reserved_mib": round(torch_peak_reserved, 2),
            "avg_power_w": round(sum(powers) / len(powers), 2),
            "peak_power_w": round(max(powers), 2),
            "avg_gpu_util_pct": round(sum(utils) / len(utils), 2),
            "peak_temp_c": round(max(temps), 1),
            "gpu_energy_j": round(energy_j, 2),
            "samples": len(self._samples),
        }
