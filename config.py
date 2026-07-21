"""
Konfigurasi untuk Head Tracker.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Kamera
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------
# Exponential moving average. Semakin kecil, semakin halus tapi semakin
# "lag" (delay) terhadap gerakan asli. 0.0 - 1.0.
SMOOTHING_ALPHA = 0.15

# Dead-zone (derajat): kalau perubahan sudut dari nilai terakhir yang
# ditampilkan lebih kecil dari ini, dianggap noise dan DIABAIKAN
# (nilai lama dipertahankan). Ini yang menghilangkan "goyang" saat
# kepala benar-benar diam. Naikkan kalau masih jitter, turunkan kalau
# terasa kurang responsif untuk gerakan kecil.
DEADZONE_DEG = 1.0

# ---------------------------------------------------------------------------
# MediaPipe FaceMesh landmark indices yang dipakai untuk solvePnP.
# Ini adalah 6 titik acuan standar (nose tip, chin, sudut mata, sudut mulut)
# yang umum dipakai untuk head pose estimation dari 468-point face mesh.
# ---------------------------------------------------------------------------
LANDMARK_NOSE_TIP = 1
LANDMARK_CHIN = 152
LANDMARK_RIGHT_EYE_OUTER = 33   # sudut luar mata kanan (dari sisi subjek)
LANDMARK_LEFT_EYE_OUTER = 263   # sudut luar mata kiri (dari sisi subjek)
LANDMARK_MOUTH_RIGHT = 61
LANDMARK_MOUTH_LEFT = 291

LANDMARK_INDICES = [
    LANDMARK_NOSE_TIP,
    LANDMARK_CHIN,
    LANDMARK_RIGHT_EYE_OUTER,
    LANDMARK_LEFT_EYE_OUTER,
    LANDMARK_MOUTH_RIGHT,
    LANDMARK_MOUTH_LEFT,
]

# ---------------------------------------------------------------------------
# Model wajah generik 3D (satuan mm, bukan pengukuran orang spesifik --
# ini rata-rata anatomi wajah manusia yang umum dipakai di literatur
# head-pose-estimation). Titik ini HARUS urut sama dengan LANDMARK_INDICES
# di atas.
# ---------------------------------------------------------------------------
FACE_MODEL_3D = np.array([
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),  # Right eye, outer corner
    (225.0, 170.0, -135.0),   # Left eye, outer corner
    (-150.0, -150.0, -125.0), # Mouth, right corner
    (150.0, -150.0, -125.0),  # Mouth, left corner
], dtype=np.float64)

# ---------------------------------------------------------------------------
# Batas sudut (derajat) untuk clamping, mencegah nilai ekstrem/noise
# terkirim sebagai orientasi kamera. Sesuaikan setelah tes langsung.
# ---------------------------------------------------------------------------
YAW_LIMIT_DEG = 90.0
PITCH_LIMIT_DEG = 60.0
ROLL_LIMIT_DEG = 45.0