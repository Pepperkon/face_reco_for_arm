"""Compare the memory API with OpenCV YuNet and SFace on supplied face images."""
import argparse
import ctypes
import os
from pathlib import Path
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORE = 0.6
NMS = 0.3


class CDetectedFace(ctypes.Structure):
    _fields_ = [
        ("top", ctypes.c_int), ("right", ctypes.c_int),
        ("bottom", ctypes.c_int), ("left", ctypes.c_int),
        ("confidence", ctypes.c_float), ("embedding", ctypes.c_float * 128),
    ]


class CInferenceResult(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_int), ("error_code", ctypes.c_int),
        ("faces", ctypes.POINTER(CDetectedFace)),
    ]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0


class OpenCVParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll_directory = os.add_dll_directory(str(args.dll_dir.resolve())) if args.dll_dir else None
        cls.lib = ctypes.CDLL(str(args.library.resolve()))
        cls.lib.init_engine.argtypes = [ctypes.c_char_p] * 4 + [ctypes.c_int]
        cls.lib.init_engine.restype = ctypes.c_int
        cls.lib.process_image_memory.argtypes = [
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ]
        cls.lib.process_image_memory.restype = CInferenceResult
        cls.lib.free_inference_result.argtypes = [ctypes.POINTER(CInferenceResult)]
        cls.lib.free_inference_result.restype = None
        cls.lib.cleanup_engine.argtypes = []
        cls.lib.cleanup_engine.restype = None
        paths = [ROOT / "models" / p for p in ("yunet.cfg", "yunet_weights", "sface.cfg", "sface_weights")]
        if cls.lib.init_engine(*(os.fsencode(p) for p in paths), 1) != 0:
            raise RuntimeError("init_engine failed")
        cls.detector = cv2.FaceDetectorYN.create(
            str(ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "",
            (640, 640), SCORE, NMS,
        )
        cls.recognizer = cv2.FaceRecognizerSF.create(
            str(ROOT / "models" / "face_recognition_sface_2021dec.onnx"), "",
        )

    @classmethod
    def tearDownClass(cls):
        cls.lib.cleanup_engine()
        if cls.dll_directory:
            cls.dll_directory.close()

    def infer(self, data):
        buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        result = self.lib.process_image_memory(buf, len(data), SCORE, NMS)
        try:
            self.assertEqual(result.error_code, 0)
            return [
                (np.array([f.left, f.top, f.right, f.bottom], dtype=float),
                 float(f.confidence), np.array(f.embedding, dtype=np.float32))
                for f in (result.faces[i] for i in range(result.count))
            ]
        finally:
            self.lib.free_inference_result(ctypes.byref(result))

    def test_invalid_and_empty_image(self):
        result = self.lib.process_image_memory(None, 0, SCORE, NMS)
        self.assertEqual(result.error_code, -2)
        self.lib.free_inference_result(ctypes.byref(result))
        ok, data = cv2.imencode(".png", np.zeros((128, 160, 3), dtype=np.uint8))
        self.assertTrue(ok)
        self.assertEqual(self.infer(data.tobytes()), [])

    def test_images(self):
        for path in args.images:
            with self.subTest(image=str(path)):
                data = path.read_bytes()
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(image, f"Could not decode {path}")
                height, width = image.shape[:2]
                resized = cv2.resize(image, (640, 640), interpolation=cv2.INTER_NEAREST)
                _, reference = self.detector.detect(resized)
                self.assertIsNotNone(reference, f"OpenCV detected no faces in {path}")
                self.assertGreater(len(reference), 0, f"OpenCV detected no faces in {path}")
                actual = self.infer(data)
                self.assertEqual(len(actual), len(reference), "different numbers of faces")
                remaining = list(actual)
                for detected in reference:
                    face = detected.copy()
                    face[[0, 2, 4, 6, 8, 10, 12]] *= width / 640.0
                    face[[1, 3, 5, 7, 9, 11, 13]] *= height / 640.0
                    box = np.array([face[0], face[1], face[0] + face[2], face[1] + face[3]])
                    box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
                    box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
                    index = max(range(len(remaining)), key=lambda i: iou(box, remaining[i][0]))
                    actual_box, confidence, embedding = remaining.pop(index)
                    overlap = iou(box, actual_box)
                    self.assertGreater(overlap, 0.90, f"box IoU {overlap:.5f}")
                    self.assertAlmostEqual(confidence, float(face[14]), delta=0.03)
                    crop = self.recognizer.alignCrop(image, face)
                    expected = self.recognizer.feature(crop).flatten()
                    self.assertTrue(np.all(np.isfinite(embedding)))
                    self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, delta=1e-4)
                    cosine = float(np.dot(embedding, expected) / np.linalg.norm(expected))
                    print(f"{path}: IoU={overlap:.5f}, confidence={confidence:.5f}/{face[14]:.5f}, cosine={cosine:.5f}")
                    self.assertGreater(cosine, 0.90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Path to libfacereco shared library")
    parser.add_argument("--dll-dir", type=Path, help="Windows directory containing library dependencies")
    parser.add_argument("images", type=Path, nargs="+", help="Images where OpenCV must detect at least one face")
    args = parser.parse_args()
    unittest.main(argv=[__file__], verbosity=2)