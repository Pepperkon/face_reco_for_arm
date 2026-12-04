"""Benchmark: face_recognition (dlib) vs OpenCV YuNet+SFace vs our C engine.

Every backend gets the same JPEG/PNG bytes and does the whole pipeline
(decode -> detect -> align -> 128D embedding), so the numbers are end to end.
Run each backend as a separate process (the `run` command does one backend),
so the peak RSS of one backend does not pollute another.

  python benchmark/bench.py run --backend engine --images dataset/people --out benchmark/results/engine.json
  python benchmark/bench.py run --backend opencv --images dataset/people --out benchmark/results/opencv.json
  python benchmark/bench.py run --backend face_recognition --images dataset/people --out benchmark/results/fr.json
  python benchmark/bench.py report "benchmark/results/*.json"

Dataset layout:
  dataset/people/<person>/*.jpg   -> latency + accuracy (same-person / different-person pairs)
  any flat folder of images       -> latency only
"""
import argparse
import ctypes
import glob
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# ----------------------------------------------------------------------------- backends
# A backend has: load(), process(img_bytes) -> list of (box_area, embedding), score_kind, default_threshold.
# score_kind "cosine": higher = same person. "distance": lower = same person.


class EngineBackend:
    """Our C engine through the shared library (face_engine.c)."""
    name = "engine"
    score_kind = "cosine"
    default_threshold = 0.363

    def __init__(self, args):
        self.args = args

    def load(self):
        lib_path = os.path.abspath(self.args.lib or os.path.join(
            ROOT, "libfacereco.dll" if os.name == "nt" else "libfacereco.so"))
        # on Windows the dll may need its directory to find the OpenMP runtime
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(lib_path))
        lib = ctypes.CDLL(lib_path)

        class CDetectedFace(ctypes.Structure):
            _fields_ = [("top", ctypes.c_int), ("right", ctypes.c_int), ("bottom", ctypes.c_int),
                        ("left", ctypes.c_int), ("confidence", ctypes.c_float),
                        ("embedding", ctypes.c_float * 128)]

        class CInferenceResult(ctypes.Structure):
            _fields_ = [("count", ctypes.c_int), ("error_code", ctypes.c_int),
                        ("faces", ctypes.POINTER(CDetectedFace))]

        lib.init_engine.argtypes = [ctypes.c_char_p] * 4 + [ctypes.c_int]
        lib.init_engine.restype = ctypes.c_int
        lib.process_image_memory.argtypes = [ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,
                                             ctypes.c_float, ctypes.c_float]
        lib.process_image_memory.restype = CInferenceResult
        lib.free_inference_result.argtypes = [ctypes.POINTER(CInferenceResult)]
        lib.free_inference_result.restype = None
        self.lib = lib

        m = os.path.join(ROOT, "models")
        ret = lib.init_engine(os.path.join(m, "yunet.cfg").encode(), os.path.join(m, "yunet_weights").encode(),
                              os.path.join(m, "sface.cfg").encode(), os.path.join(m, "sface_weights").encode(),
                              self.args.threads)
        if ret != 0:
            raise RuntimeError("init_engine failed")

    def process(self, img_bytes):
        buf = (ctypes.c_ubyte * len(img_bytes)).from_buffer_copy(img_bytes)
        res = self.lib.process_image_memory(buf, len(img_bytes), self.args.score, self.args.nms)
        try:
            if res.error_code != 0:
                return []
            out = []
            for i in range(res.count):
                f = res.faces[i]
                emb = np.ctypeslib.as_array(f.embedding).copy()
                out.append(((f.bottom - f.top) * (f.right - f.left), emb))
            return out
        finally:
            self.lib.free_inference_result(ctypes.byref(res))


class OpenCVBackend:
    """OpenCV FaceDetectorYN + FaceRecognizerSF with the same ONNX models our engine was built from."""
    name = "opencv"
    score_kind = "cosine"
    default_threshold = 0.363

    def __init__(self, args):
        self.args = args

    def load(self):
        import cv2
        self.cv2 = cv2
        cv2.setNumThreads(self.args.threads)
        m = os.path.join(ROOT, "models")
        self.detector = cv2.FaceDetectorYN.create(
            os.path.join(m, "face_detection_yunet_2023mar.onnx"), "", (640, 640), self.args.score, self.args.nms)
        self.recognizer = cv2.FaceRecognizerSF.create(os.path.join(m, "face_recognition_sface_2021dec.onnx"), "")

    def process(self, img_bytes):
        cv2 = self.cv2
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return []
        h, w = img.shape[:2]
        scale = self.args.max_side / max(h, w) if self.args.max_side > 0 else 1.0
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
            h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        out = []
        for face in faces if faces is not None else []:
            emb = self.recognizer.feature(self.recognizer.alignCrop(img, face)).flatten()
            emb = emb / (np.linalg.norm(emb) + 1e-12)
            out.append((float(face[2] * face[3]), emb))
        return out


class FaceRecognitionBackend:
    """`face_recognition` package (dlib HOG detector + ResNet 128D encoder)."""
    name = "face_recognition"
    score_kind = "distance"
    default_threshold = 0.6

    def __init__(self, args):
        self.args = args

    def load(self):
        import face_recognition
        from PIL import Image
        self.fr = face_recognition
        self.Image = Image

    def process(self, img_bytes):
        img = self.Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = img.size
        scale = self.args.max_side / max(h, w) if self.args.max_side > 0 else 1.0
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)))
        arr = np.asarray(img)
        locations = self.fr.face_locations(arr, model="hog")
        encodings = self.fr.face_encodings(arr, known_face_locations=locations)
        return [((b - t) * (r - l), np.asarray(e)) for (t, r, b, l), e in zip(locations, encodings)]


BACKENDS = {c.name: c for c in (EngineBackend, OpenCVBackend, FaceRecognitionBackend)}


# ----------------------------------------------------------------------------- helpers
def collect_images(root):
    """Returns [(path, person or None)]. Person = parent folder name when images are in subfolders."""
    items = []
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                person = None if os.path.abspath(dirpath) == os.path.abspath(root) else os.path.basename(dirpath)
                items.append((os.path.join(dirpath, f), person))
    return sorted(items)


def peak_rss_mb():
    try:
        import resource  # Linux / RPi
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except ImportError:
        pass
    try:
        import psutil
        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / 1048576.0
    except ImportError:
        return None


def current_rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1048576.0
    except ImportError:
        return None


def pi_throttle_state():
    """Raspberry Pi only: anything other than 0x0 means undervoltage/throttling, which invalidates timings."""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return out.strip() or None
    except Exception:
        return None


def _read_sysfs(path, scale=1.0):
    try:
        with open(path) as f:
            raw = f.read().strip()
        return float(raw) / scale if scale != 1.0 else raw
    except (OSError, ValueError):
        return None


def sample_thermal():
    """Cheap sysfs reads (no subprocess), safe to call between timed runs. None on non-Linux."""
    return {"temp_c": _read_sysfs("/sys/class/thermal/thermal_zone0/temp", 1000.0),
            "cpu_mhz": _read_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1000.0)}


def cpu_governor():
    return _read_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")


class ThermalMonitor:
    """Tracks the max temperature and min CPU clock seen during the timed loop."""

    def __init__(self):
        self.start = sample_thermal()
        self.max_temp = self.start["temp_c"]
        self.min_mhz = self.start["cpu_mhz"]

    def tick(self):
        s = sample_thermal()
        if s["temp_c"] is not None:
            self.max_temp = s["temp_c"] if self.max_temp is None else max(self.max_temp, s["temp_c"])
        if s["cpu_mhz"] is not None:
            self.min_mhz = s["cpu_mhz"] if self.min_mhz is None else min(self.min_mhz, s["cpu_mhz"])

    def summary(self):
        end = sample_thermal()
        return {"governor": cpu_governor(), "temp_start_c": self.start["temp_c"], "temp_end_c": end["temp_c"],
                "temp_max_c": self.max_temp, "cpu_mhz_start": self.start["cpu_mhz"],
                "cpu_mhz_end": end["cpu_mhz"], "cpu_mhz_min": self.min_mhz}


def machine_info():
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith(("Model", "model name", "Hardware")):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return info


def roc_auc(genuine, impostor):
    """P(same-person pair scores higher than a different-person pair); higher score = more similar."""
    if not genuine or not impostor:
        return None
    g, i = np.asarray(genuine), np.asarray(impostor)
    wins = (g[:, None] > i[None, :]).sum() + 0.5 * (g[:, None] == i[None, :]).sum()
    return float(wins / (len(g) * len(i)))


def accuracy_report(backend, embeddings):
    """embeddings: [(person, vector)] - the largest face of each image."""
    genuine, impostor = [], []
    for a in range(len(embeddings)):
        for b in range(a + 1, len(embeddings)):
            pa, ea = embeddings[a]
            pb, eb = embeddings[b]
            if backend.score_kind == "cosine":
                s = float(np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12))
            else:
                s = -float(np.linalg.norm(ea - eb))  # negative distance: higher = more similar for both kinds
            (genuine if pa == pb else impostor).append(s)
    if not genuine or not impostor:
        return None
    thr = backend.default_threshold if backend.score_kind == "cosine" else -backend.default_threshold
    tp = sum(s >= thr for s in genuine)
    fp = sum(s >= thr for s in impostor)
    return {
        "genuine_pairs": len(genuine), "impostor_pairs": len(impostor),
        "tpr_at_default_threshold": tp / len(genuine), "fpr_at_default_threshold": fp / len(impostor),
        "accuracy_at_default_threshold": (tp + len(impostor) - fp) / (len(genuine) + len(impostor)),
        "auc": roc_auc(genuine, impostor),
    }


# ----------------------------------------------------------------------------- commands
def run(args):
    images = collect_images(args.images)
    if not images:
        sys.exit(f"no images found in {args.images}")
    backend = BACKENDS[args.backend](args)

    rss_before = current_rss_mb()
    t0 = time.perf_counter()
    backend.load()
    load_s = time.perf_counter() - t0
    rss_loaded = current_rss_mb()

    data = []
    for path, person in images:
        with open(path, "rb") as f:
            data.append((path, person, f.read()))

    for _ in range(args.warmup):  # first runs allocate arenas, fill caches, spin up threads
        for _, _, b in data[:3]:
            backend.process(b)

    throttled_before = pi_throttle_state()
    monitor = ThermalMonitor()
    per_image = []
    times_ms = []
    embeddings = []
    no_face = 0
    for path, person, b in data:
        t = []
        faces = []
        for _ in range(args.repeat):
            s = time.perf_counter()
            faces = backend.process(b)
            t.append((time.perf_counter() - s) * 1000.0)
        monitor.tick()
        times_ms.extend(t)
        per_image.append({"image": os.path.relpath(path, args.images), "faces": len(faces),
                          "median_ms": statistics.median(t)})
        if not faces:
            no_face += 1
        elif person is not None:
            embeddings.append((person, max(faces, key=lambda x: x[0])[1]))

    ts = sorted(times_ms)
    result = {
        "backend": backend.name, "threads": args.threads, "images": len(data), "repeat": args.repeat,
        "images_without_face": no_face, "machine": machine_info(), "model_load_s": load_s,
        "rss_before_load_mb": rss_before, "rss_after_load_mb": rss_loaded, "peak_rss_mb": peak_rss_mb(),
        "latency_ms": {"mean": statistics.fmean(ts), "median": statistics.median(ts),
                       "p95": ts[min(len(ts) - 1, int(0.95 * len(ts)))], "min": ts[0], "max": ts[-1]},
        "fps": 1000.0 / statistics.fmean(ts),
        "accuracy": accuracy_report(backend, embeddings) if embeddings else None,
        "pi_throttled_before": throttled_before,
        "pi_throttled": pi_throttle_state(),
        "thermal": monitor.summary(),
        "per_image": per_image,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    lat = result["latency_ms"]
    print(f"[{backend.name}] {len(data)} images x{args.repeat}: mean {lat['mean']:.1f} ms, "
          f"median {lat['median']:.1f} ms, p95 {lat['p95']:.1f} ms ({result['fps']:.2f} FPS), "
          f"peak RSS {fmt(result['peak_rss_mb'], '.0f')} MB")
    th = result["thermal"]
    if th["temp_max_c"] is not None or th["cpu_mhz_min"] is not None:
        print(f"    governor {th['governor']}, temp {fmt(th['temp_start_c'], '.1f')} -> {fmt(th['temp_end_c'], '.1f')} C "
              f"(max {fmt(th['temp_max_c'], '.1f')}), clock min {fmt(th['cpu_mhz_min'], '.0f')} MHz, "
              f"throttled {result['pi_throttled']}")
        if th["governor"] not in (None, "performance"):
            print(f"WARNING: governor is '{th['governor']}', not 'performance' - clock may vary")
        if th["temp_max_c"] is not None and th["temp_max_c"] >= 75:
            print(f"WARNING: temperature reached {th['temp_max_c']:.1f} C - throttling starts around 80 C")


def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def report(args):
    paths = [p for pattern in args.results for p in glob.glob(pattern)]
    rows = []
    for p in sorted(paths):
        with open(p) as f:
            rows.append(json.load(f))
    if not rows:
        sys.exit("no result files")
    print("| backend | threads | mean ms | median ms | p95 ms | FPS | load s | peak RSS MB | no face | TPR | FPR | acc | AUC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lat, acc = r["latency_ms"], r["accuracy"] or {}
        print(f"| {r['backend']} | {r['threads']} | {lat['mean']:.1f} | {lat['median']:.1f} | {lat['p95']:.1f} | "
              f"{r['fps']:.2f} | {r['model_load_s']:.2f} | {fmt(r['peak_rss_mb'], '.0f')} | "
              f"{r['images_without_face']}/{r['images']} | {fmt(acc.get('tpr_at_default_threshold'), '.3f')} | "
              f"{fmt(acc.get('fpr_at_default_threshold'), '.3f')} | "
              f"{fmt(acc.get('accuracy_at_default_threshold'), '.3f')} | {fmt(acc.get('auc'), '.4f')} |")
    if any(r.get("thermal", {}).get("temp_max_c") is not None for r in rows):
        print("\n| backend | threads | governor | temp start C | temp max C | clock min MHz | throttled |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            th = r.get("thermal", {})
            print(f"| {r['backend']} | {r['threads']} | {th.get('governor') or '-'} | "
                  f"{fmt(th.get('temp_start_c'), '.1f')} | {fmt(th.get('temp_max_c'), '.1f')} | "
                  f"{fmt(th.get('cpu_mhz_min'), '.0f')} | {r.get('pi_throttled') or '-'} |")
    print("\nTPR/FPR/acc use each backend's own default threshold (cosine 0.363 for SFace, distance 0.6 for dlib); "
          "AUC does not depend on a threshold.")
    for r in rows:
        if r.get("pi_throttled") and r["pi_throttled"] != "throttled=0x0":
            print(f"WARNING: {r['backend']} ran with {r['pi_throttled']} - timings may be affected by throttling")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="benchmark one backend")
    r.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    r.add_argument("--images", required=True, help="folder with images (subfolders = people)")
    r.add_argument("--out", help="result json")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--repeat", type=int, default=5, help="timed runs per image")
    r.add_argument("--warmup", type=int, default=2, help="warm-up passes over the first 3 images")
    r.add_argument("--score", type=float, default=0.6, help="detection score threshold")
    r.add_argument("--nms", type=float, default=0.3)
    r.add_argument("--max-side", type=int, default=640, help="resize for opencv/face_recognition backends; "
                   "0 = original resolution (the engine always gets the original image)")
    r.add_argument("--lib", help="path to libfacereco (engine backend)")
    r.set_defaults(func=run)
    p = sub.add_parser("report", help="markdown table from result files")
    p.add_argument("results", nargs="+")
    p.set_defaults(func=report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
