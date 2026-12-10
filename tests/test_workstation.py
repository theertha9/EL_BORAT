import csv
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

from borat_workstation.acquisition import (
    check_calibration,
    live_repeat,
    resistance_to_c,
    sample_repeat,
    sweep,
)
from borat_workstation.analysis import import_trace, load_trace
from borat_workstation.settings import Settings


class FakeLiveDevice:
    def __init__(self):
        self.connected = True
        self.version = "fake-device"
        self.pv1 = 0.0
        self.closed = False

    def set_pv1(self, value):
        self.pv1 = float(value)

    def get_voltage(self, channel):
        if channel == "A1":
            return -self.pv1
        return 0.0

    def get_resistance(self):
        return 10000.0

    def close(self):
        self.closed = True


class WorkstationTests(unittest.TestCase):
    def test_sweep(self):
        settings = Settings(v_start=-0.2, v_vertex=0.6, v_end=-0.2, step_v=0.1)
        rows = sweep(settings)
        self.assertGreater(len(rows), 0)
        self.assertEqual(rows[0][3], -0.2)
        self.assertIn(0.6, [row[3] for row in rows])
        self.assertEqual(rows[-1][3], -0.2)

    def test_ntc(self):
        settings = Settings()
        self.assertAlmostEqual(resistance_to_c(10000.0, settings), 25.0, places=6)

    def test_sample_and_import(self):
        settings = Settings(n_repeats=1, sample_area_cm2=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sample"
            raw, metadata = sample_repeat(settings, folder, 0)
            self.assertTrue(raw.is_file())
            self.assertTrue(metadata["complete"])

            import_path = Path(tmp) / "import.csv"
            with import_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["v_meas_v", "current_a"])
                writer.writerow([0.1, 0.00001])
                writer.writerow([0.2, 0.00002])
                writer.writerow([0.3, 0.00003])
            imported_path, imported_meta = import_trace(
                import_path, Path(tmp) / "imported"
            )
            self.assertEqual(imported_path.read_bytes(), import_path.read_bytes())
            self.assertEqual(imported_meta["source"], "imported_unverified")
            self.assertEqual(len(load_trace(imported_path)), 3)

    def test_live_timing_reject(self):
        settings = Settings(
            step_v=0.01,
            scan_rate_v_per_s=0.02,
            settle_s=0.4,
        )
        with self.assertRaises(ValueError):
            settings.validate(live=True)

    def test_fake_live_and_stop(self):
        settings = Settings(
            v_start=-0.2,
            v_vertex=0.2,
            v_end=-0.2,
            step_v=0.1,
            scan_rate_v_per_s=0.02,
        )
        calibration = {
            "passed": True,
            "hardware": settings.hardware_key(),
            "version": "fake-device",
            "offset_v": 0.0,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        stop = threading.Event()
        stop.set()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "live"
            raw, metadata = live_repeat(
                settings,
                calibration,
                folder,
                stop,
                factory=FakeLiveDevice,
            )
        self.assertFalse(metadata["complete"])
        self.assertTrue(metadata["error"])

    def test_unverified_calibration(self):
        settings = Settings()
        with self.assertRaises(ValueError):
            check_calibration(settings, {"passed": False})


if __name__ == "__main__":
    unittest.main()
