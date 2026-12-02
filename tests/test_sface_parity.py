"""Compares SFace embeddings from libfacereco with the OpenCV reference implementation.

Catches preprocessing bugs (wrong channel order, broken alignment, wrong weights) that still
"kind of work" but silently lower recognition quality.

Requirements: pip install numpy opencv-python, ONNX models (cd src && python download_model.py),
compiled libfacereco.so / libfacereco.dll in repo root.

Run from repo root:
    python tests/test_sface_parity.py dataset/raw/roberto.jpg [more images...]
"""
import ctypes
import os
import sys

import cv2
import numpy as np

YUNET_ONNX = "models/face_detection_yunet_2023mar.onnx"
SFACE_ONNX = "models/face_recognition_sface_2021dec.onnx"
# C engine stretches the image to 640x640 for YuNet while OpenCV detects on the original size,
# so landmarks differ slightly - embeddings will not be identical, but must be very close
MIN_COSINE = 0.9


class CDetectedFace(ctypes.Structure):
    _fields_ = [
        ("top", ctypes.c_int),
        ("right", ctypes.c_int),
        ("bottom", ctypes.c_int),
        ("left", ctypes.c_int),
        ("confidence", ctypes.c_float),
        ("embedding", ctypes.c_float * 128),
    ]


class CInferenceResult(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_int),
        ("error_code", ctypes.c_int),
        ("faces", ctypes.POINTER(CDetectedFace)),
    ]


def load_lib():
    lib = ctypes.CDLL("./libfacereco.dll" if os.name == "nt" else "./libfacereco.so")
    lib.init_engine.argtypes = [ctypes.c_char_p] * 4 + [ctypes.c_int]
    lib.init_engine.restype = ctypes.c_int
    lib.process_image_memory.argtypes = [ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.process_image_memory.restype = CInferenceResult
    lib.free_inference_result.argtypes = [ctypes.POINTER(CInferenceResult)]
    lib.free_inference_result.restype = None
    ret = lib.init_engine(b"models/yunet.cfg", b"models/yunet_weights", b"models/sface.cfg", b"models/sface_weights", 0)
    assert ret == 0, "init_engine failed"
    return lib


def c_engine_embedding(lib, image_path):
    """Returns (embedding, [left, top, right, bottom]) of the most confident face."""
    with open(image_path, "rb") as f:
        data = f.read()
    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    res = lib.process_image_memory(buf, len(data), 0.6, 0.3)
    try:
        if res.error_code != 0 or res.count == 0:
            return None, None
        best = max((res.faces[i] for i in range(res.count)), key=lambda f: f.confidence)
        emb = np.array(best.embedding, dtype=np.float32)
        return emb / np.linalg.norm(emb), [best.left, best.top, best.right, best.bottom]
    finally:
        lib.free_inference_result(ctypes.byref(res))


def opencv_embeddings(detector, recognizer, image_path):
    """Returns (correct embedding, embedding with swapped R/B on SFace input) of the most confident face."""
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    if faces is None or len(faces) == 0:
        return None, None
    face = max(faces, key=lambda f: f[-1])
    aligned = recognizer.alignCrop(img, face)
    correct = recognizer.feature(aligned).flatten()
    # simulates feeding BGR instead of RGB into SFace (the old bug)
    swapped = recognizer.feature(np.ascontiguousarray(aligned[:, :, ::-1])).flatten()
    return correct / np.linalg.norm(correct), swapped / np.linalg.norm(swapped)


def main():
    images = sys.argv[1:] or ["dataset/raw/roberto.jpg"]
    lib = load_lib()
    detector = cv2.FaceDetectorYN.create(YUNET_ONNX, "", (320, 320), 0.6, 0.3)
    recognizer = cv2.FaceRecognizerSF.create(SFACE_ONNX, "")

    failed = 0
    for path in images:
        c_emb, box = c_engine_embedding(lib, path)
        cv_emb, cv_swapped = opencv_embeddings(detector, recognizer, path)
        if c_emb is None or cv_emb is None:
            print(f"[SKIP] {path}: no face detected (C engine: {c_emb is not None}, OpenCV: {cv_emb is not None})")
            failed += 1
            continue

        cos_ok = float(np.dot(c_emb, cv_emb))
        cos_swapped = float(np.dot(c_emb, cv_swapped))
        passed = cos_ok >= MIN_COSINE and cos_ok > cos_swapped
        failed += not passed
        print(f"[{'PASS' if passed else 'FAIL'}] {path}: cos(C, OpenCV) = {cos_ok:.4f}, "
              f"cos(C, OpenCV with swapped R/B) = {cos_swapped:.4f}, box = {box}")

    print(f"[{'-' if failed else '+'}] {failed} image(s) failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
