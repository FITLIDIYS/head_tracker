"""
Head Tracker - tahap validasi lokal.

Tahap ini BELUM terhubung ke VBS4. Tujuannya murni memvalidasi bahwa
deteksi yaw/pitch/roll dari webcam akurat dan stabil, sebelum kita
sambungkan lewat socket ke plugin C++ headtrack.

Kontrol:
  r  - recenter / kalibrasi ulang (posisi kepala saat ini dianggap 0,0,0)
  q  - keluar
"""

import cv2

import config
from pose_estimator import PoseEstimator


class SmoothedAngle:
    """Exponential moving average sederhana untuk satu sudut."""

    def __init__(self, alpha):
        self._alpha = alpha
        self._value = None

    def update(self, new_value):
        if self._value is None:
            self._value = new_value
        else:
            self._value = (self._alpha * new_value) + ((1.0 - self._alpha) * self._value)
        return self._value

    def reset(self):
        self._value = None


def clamp(value, limit):
    return max(-limit, min(limit, value))


def apply_deadzone(new_value, last_displayed_value, deadzone_deg):
    """
    Kalau perubahan dari nilai terakhir yang ditampilkan lebih kecil dari
    deadzone, pertahankan nilai lama (anggap noise). Kalau tidak,
    pakai nilai baru.
    """
    if last_displayed_value is None:
        return new_value
    if abs(new_value - last_displayed_value) < deadzone_deg:
        return last_displayed_value
    return new_value


def main():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print("ERROR: tidak bisa membuka webcam (index={}).".format(config.CAMERA_INDEX))
        return

    estimator = PoseEstimator(config.FRAME_WIDTH, config.FRAME_HEIGHT)

    smoothed_yaw = SmoothedAngle(config.SMOOTHING_ALPHA)
    smoothed_pitch = SmoothedAngle(config.SMOOTHING_ALPHA)
    smoothed_roll = SmoothedAngle(config.SMOOTHING_ALPHA)

    # Offset kalibrasi: dikurangkan dari hasil mentah supaya posisi netral
    # user (biasanya nunduk sedikit menghadap webcam) dianggap (0, 0, 0).
    calibration_offset = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

    # Nilai terakhir yang benar-benar ditampilkan (setelah dead-zone),
    # dipakai supaya perubahan kecil di bawah DEADZONE_DEG diabaikan.
    last_displayed = {"yaw": None, "pitch": None, "roll": None}

    print("Head Tracker jalan. Tekan 'r' untuk kalibrasi ulang, 'q' untuk keluar.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: gagal membaca frame dari webcam.")
                break

            frame = cv2.flip(frame, 1)  # mirror, lebih natural buat user
            pose = estimator.process(frame)

            if pose is not None:
                estimator.draw_debug_overlay(frame, pose)

                raw_yaw = smoothed_yaw.update(pose.yaw)
                raw_pitch = smoothed_pitch.update(pose.pitch)
                raw_roll = smoothed_roll.update(pose.roll)

                final_yaw = clamp(raw_yaw - calibration_offset["yaw"], config.YAW_LIMIT_DEG)
                final_pitch = clamp(raw_pitch - calibration_offset["pitch"], config.PITCH_LIMIT_DEG)
                final_roll = clamp(raw_roll - calibration_offset["roll"], config.ROLL_LIMIT_DEG)

                final_yaw = apply_deadzone(final_yaw, last_displayed["yaw"], config.DEADZONE_DEG)
                final_pitch = apply_deadzone(final_pitch, last_displayed["pitch"], config.DEADZONE_DEG)
                final_roll = apply_deadzone(final_roll, last_displayed["roll"], config.DEADZONE_DEG)

                last_displayed["yaw"] = final_yaw
                last_displayed["pitch"] = final_pitch
                last_displayed["roll"] = final_roll

                overlay_text = "yaw={:+.1f}  pitch={:+.1f}  roll={:+.1f}".format(
                    final_yaw, final_pitch, final_roll
                )
                cv2.putText(
                    frame, overlay_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
            else:
                cv2.putText(
                    frame, "No face detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

            cv2.putText(
                frame, "r=recenter  q=quit", (10, config.FRAME_HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
            )

            cv2.imshow("Head Tracker", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                if pose is not None:
                    calibration_offset["yaw"] = smoothed_yaw.update(pose.yaw)
                    calibration_offset["pitch"] = smoothed_pitch.update(pose.pitch)
                    calibration_offset["roll"] = smoothed_roll.update(pose.roll)
                    print("Kalibrasi ulang: offset yaw={:.1f} pitch={:.1f} roll={:.1f}".format(
                        calibration_offset["yaw"], calibration_offset["pitch"], calibration_offset["roll"]
                    ))
    finally:
        estimator.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()