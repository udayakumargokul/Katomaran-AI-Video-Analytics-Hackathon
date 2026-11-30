"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""

import os
from pathlib import Path

import cv2
import onnxruntime as ort
import psutil

from .detector import Detector
from .recognition import Embedder


def _quota_limits():
    """Read CPU bandwidth limits from the current cgroup and its ancestors on Linux."""
    try:
        memberships = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return

    for membership in memberships:
        _, controllers, group = membership.split(":", 2)
        if controllers and "cpu" not in controllers.split(","):
            continue
        root = Path("/sys/fs/cgroup")
        if controllers:
            root = next((root / name for name in (controllers, "cpu", "cpu,cpuacct")
                         if (root / name).is_dir()), root / "cpu")
        relative_group = Path(group.lstrip("/"))
        for parent in (relative_group, *relative_group.parents):
            path = root / parent
            try:
                if controllers:
                    quota = (path / "cpu.cfs_quota_us").read_text()
                    period = (path / "cpu.cfs_period_us").read_text()
                else:
                    quota, period = (path / "cpu.max").read_text().split()
                if quota != "max" and int(quota) > 0 and int(period) > 0:
                    yield max(1, int(quota) // int(period))
            except (OSError, ValueError):
                continue


def get_optimal_threads(num_threads):
    """Resolve a CPU budget from the allowed physical cores and CPU bandwidth."""
    if num_threads > 0:
        return num_threads
    try:
        affinity = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        affinity = None
    cores = set()
    for cpu in affinity or ():
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        try:
            cores.add(path.read_text().strip())
        except OSError:
            cores.clear()
            break
    physical = len(cores) or psutil.cpu_count(logical=False) or os.cpu_count() or 1
    if affinity:
        physical = min(physical, len(affinity))
    return min((physical, *_quota_limits()))


def set_threads(num_threads, max_auto_threads=None):
    n = get_optimal_threads(num_threads)
    if num_threads <= 0 and max_auto_threads is not None:
        n = min(n, max(1, int(max_auto_threads)))
    cv2.setNumThreads(min(4, n))
    return n


def _session(path, num_threads, spin_duration_us=None):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if spin_duration_us is not None:
        so.add_session_config_entry("session.intra_op.spin_duration_us", str(spin_duration_us))
        if spin_duration_us > 0:
            so.add_session_config_entry("session.intra_op.spin_backoff_max", "8")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg.get("num_threads", 0), cfg.get("max_auto_threads"))
    spin_duration = cfg.get("ort_spin_duration_us")
    det_session = _session(cfg["models"]["detector"], n, spin_duration)
    rec_threads = max(1, min(n, int(cfg.get("recognizer_threads", n))))
    rec_session = _session(cfg["models"]["recognizer"], rec_threads,
                           cfg.get("recognizer_spin_duration_us", spin_duration))
    detector = Detector(cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"], session=det_session)
    return detector, Embedder(rec_session)
