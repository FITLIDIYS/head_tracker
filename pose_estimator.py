"""
PoseEstimator: mengambil frame webcam, deteksi landmark wajah lewat
MediaPipe Face Landmarker (Tasks API), lalu hitung orientasi kepala
(yaw/pitch/roll) pakai cv2.solvePnP terhadap model wajah 3D generik.

CATATAN VERSI:
  mediapipe >= 0.10.x sudah MENGHAPUS API lama `mp.solutions.face_mesh`.
  Sekarang pakai MediaPipe Tasks API (`mp.tasks.vision.FaceLandmarker`),
  yang butuh file model terpisah (face_landmarker.task) -- tidak
  dibundel di pip package, jadi kita auto-download sekali di run pertama.
"""

import math
import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

import config

# URL resmi model Face Landmarker dari Google (dipublikasikan di
# dokumentasi MediaPipe Tasks: Face Landmarker).
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_FILENAME = "face_landmarker.task"


def _ensure_model_downloaded():
    """
    Pastikan file model .task ada di folder yang sama dengan script ini.
    Kalau belum ada, download sekali dari URL resmi Google.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, _MODEL_FILENAME)

    if os.path.isfile(model_path) and os.path.getsize(model_path) > 0:
        return model_path

    print("Model Face Landmarker belum ada, mengunduh dari:")
    print("  " + _MODEL_URL)
    print("(sekali saja, disimpan di: {})".format(model_path))

    try:
        urllib.request.urlretrieve(_MODEL_URL, model_path)
    except Exception as exc:
        raise RuntimeError(
            "Gagal download model Face Landmarker otomatis: {}\n"
            "Silakan download manual dari URL di atas, simpan sebagai "
            "'{}' di folder yang sama dengan pose_estimator.py.".format(
                exc, _MODEL_FILENAME
            )
        )

    print("Download model selesai.")
    return model_path


class PoseResult:
    """Hasil satu kali estimasi pose."""

    def __init__(self, yaw, pitch, roll, landmark_points_2d, nose_tip_2d,
                 rotation_vector, translation_vector):
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.landmark_points_2d = landmark_points_2d
        self.nose_tip_2d = nose_tip_2d
        self.rotation_vector = rotation_vector
        self.translation_vector = translation_vector


class PoseEstimator:
    def __init__(self, frame_width, frame_height):
        self._frame_width = frame_width
        self._frame_height = frame_height

        model_path = _ensure_model_downloaded()

        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

        # Kamera intrinsic matrix perkiraan (tidak dikalibrasi per-kamera
        # fisik -- cukup akurat untuk head pose estimation, tidak untuk
        # keperluan computer vision presisi tinggi seperti AR marker).
        focal_length = frame_width
        center = (frame_width / 2.0, frame_height / 2.0)
        self._camera_matrix = np.array([
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Diasumsikan tidak ada distorsi lensa signifikan.
        self._dist_coeffs = np.zeros((4, 1))

    def close(self):
        self._landmarker.close()

    def process(self, bgr_frame):
        """
        Proses satu frame BGR (hasil cv2.VideoCapture.read()).
        Return PoseResult, atau None kalau tidak ada wajah terdeteksi.
        """
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        face_landmarks = result.face_landmarks[0]  # list NormalizedLandmark, wajah pertama

        image_points = []
        for idx in config.LANDMARK_INDICES:
            landmark = face_landmarks[idx]
            x_px = landmark.x * self._frame_width
            y_px = landmark.y * self._frame_height
            image_points.append((x_px, y_px))
        image_points = np.array(image_points, dtype=np.float64)

        success, rotation_vector, translation_vector = cv2.solvePnP(
            config.FACE_MODEL_3D,
            image_points,
            self._camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return None

        yaw, pitch, roll = self._rotation_vector_to_euler_degrees(rotation_vector)

        nose_tip_2d = (int(image_points[0][0]), int(image_points[0][1]))

        return PoseResult(
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            landmark_points_2d=image_points,
            nose_tip_2d=nose_tip_2d,
            rotation_vector=rotation_vector,
            translation_vector=translation_vector,
        )

    def draw_debug_overlay(self, frame, pose_result):
        """
        Gambar titik landmark yang dipakai + sumbu 3D (merah=X, hijau=Y,
        biru=Z) dari ujung hidung, untuk validasi visual bahwa orientasi
        terdeteksi benar.
        """
        for (x, y) in pose_result.landmark_points_2d:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)

        axis_length = 100.0
        axis_points_3d = np.array([
            (axis_length, 0.0, 0.0),
            (0.0, axis_length, 0.0),
            (0.0, 0.0, axis_length),
        ], dtype=np.float64)

        projected_axis_points, _ = cv2.projectPoints(
            axis_points_3d,
            pose_result.rotation_vector,
            pose_result.translation_vector,
            self._camera_matrix,
            self._dist_coeffs,
        )

        origin = pose_result.nose_tip_2d
        x_end = tuple(projected_axis_points[0].ravel().astype(int))
        y_end = tuple(projected_axis_points[1].ravel().astype(int))
        z_end = tuple(projected_axis_points[2].ravel().astype(int))

        cv2.line(frame, origin, x_end, (0, 0, 255), 2)   # X - merah
        cv2.line(frame, origin, y_end, (0, 255, 0), 2)   # Y - hijau
        cv2.line(frame, origin, z_end, (255, 0, 0), 2)   # Z - biru

    @staticmethod
    def _rotation_vector_to_euler_degrees(rotation_vector):
        """
        Konversi rotation vector (hasil solvePnP) ke Euler angles
        (yaw, pitch, roll) dalam derajat.

        CATATAN: konvensi sumbu di sini adalah konvensi umum OpenCV/kamera
        (X ke kanan, Y ke bawah, Z ke depan lensa), BUKAN otomatis sama
        dengan konvensi yaw/pitch/roll VBS4 (RotationalAngles_v3). Mapping
        sumbu & tanda perlu dikalibrasi ulang saat disambungkan ke plugin
        C++ -- lihat catatan kalibrasi di main.py.
        """
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        sy = math.sqrt(
            rotation_matrix[0, 0] * rotation_matrix[0, 0]
            + rotation_matrix[1, 0] * rotation_matrix[1, 0]
        )
        singular = sy < 1e-6

        if not singular:
            pitch = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            yaw = math.atan2(-rotation_matrix[2, 0], sy)
            roll = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            pitch = math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            yaw = math.atan2(-rotation_matrix[2, 0], sy)
            roll = 0.0

        return (
            math.degrees(yaw),
            math.degrees(pitch),
            math.degrees(roll),
        )