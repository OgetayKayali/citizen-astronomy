"""Regression cases for honest session, campaign and science feedback."""
from types import SimpleNamespace
import unittest

from photometry_app.ui.research_language import local_result
from photometry_app.ui.research_progress import CampaignPace, completed_batches, duration, session_estimate


class TestProgress(unittest.TestCase):
    def test_network_uses_distinct_completed_counts_and_current_queue(self):
        pace = CampaignPace()
        row = dict(id="campaign", units=30, completed=10, verified=5, runs=60, accepted=12, state="open")
        pace.update([row], now=0)
        self.assertEqual(row["estimate"], "Estimating…")
        row.update(verified=9, accepted=18)
        pace.update([row], now=120)
        self.assertEqual(row["estimate"], "Estimating…")
        row.update(completed=15)
        pace.update([row], now=300)
        self.assertEqual(row["estimate"], "~15 min")
        row.update(units=35)
        pace.update([row], now=300)
        self.assertEqual(row["estimate"], "~20 min")
        row.update(completed=12)
        pace.update([row], now=350)
        self.assertEqual(row["estimate"], "Estimating…")
        row.update(completed=34)
        pace.update([row], now=90000)
        self.assertEqual(row["estimate"], "Estimating…")
        row.update(completed=35, my_remaining=0)
        pace.update([row], now=91000)
        self.assertEqual(row["estimate"], "Finished")
        row.update(state="paused")
        pace.update([row], now=91001)
        self.assertEqual(row["estimate"], "Paused")
        self.assertEqual(duration(86400), "1 day")
        self.assertEqual(duration(86500), "1 day")
        self.assertEqual(duration(129600), "2 days")

    def test_completed_does_not_double_count_verification_or_hide_independent_work(self):
        pace = CampaignPace()
        c = dict(id="test", state="open", units=8, copies=2, completed=8, verified=3, my_reports=6,
                 my_remaining=0, available=3, accepted=6, pending=7)
        pace.update([c])
        self.assertEqual((completed_batches(c), c["estimate"]), (8, "Finished"))
        c.update(my_remaining=1, my_reports=8)  # includes an old or rejected report
        pace.update([c])
        self.assertEqual(c["estimate"], "Verification open")
        c.update(available=0, leased=3)
        pace.update([c])
        self.assertEqual(c["estimate"], "All assigned")
        c.update(units=9, my_remaining=2, available=2)
        pace.update([c])
        self.assertEqual(c["estimate"], "Estimating…")
        c.update(units=0, completed=0, verified=0, my_remaining=0)
        pace.update([c])
        self.assertEqual(c["estimate"], "—")

    def test_existing_catalog_completed_before_verification(self):
        pace = CampaignPace()
        for total, verified in ((8, 0), (500, 0), (43, 28)):
            c = dict(id="test", state="open", units=total, copies=2, verified=verified,
                     my_reports=total, available=total-verified, accepted=verified*2, pending=total-verified)
            pace.update([c])
            self.assertEqual((completed_batches(c), c["estimate"]), (total, "Finished"))
        c.update(units=44)
        pace.update([c])
        self.assertEqual(completed_batches(c), 43)
        self.assertEqual(c["estimate"], "Estimating…")

    def test_estimate_uses_comparable_durations_and_excludes_pauses(self):
        run = SimpleNamespace(reason="", pausing=False, waiting=False, deadline=float("inf"),
                              pending="", limit=10, completed=6, finish_after_batch=False,
                              batch_kind="tess", batch="tess_s0055", job=True, percent=78,
                              durations={"tess": [240, 239, 241, 2000, 240]}, batch_started=100,
                              paused_seconds=50, due=9000)
        self.assertEqual(session_estimate(run, 270)[0], "~14 min left")
        run.percent = 99
        self.assertEqual(session_estimate(run, 270)[0], "~14 min left")
        run.limit = 0
        self.assertEqual(session_estimate(run, 270)[0], "No set end")
        run.finish_after_batch = True
        self.assertEqual(session_estimate(run, 270)[0], "~2 min left")
        run.batch_kind = "tessfup"
        self.assertEqual(session_estimate(run, 270)[0], "Estimating…")
        run.completed = 0
        self.assertEqual(session_estimate(run, 270)[0], "Timing first batch")
        run.durations["tessfup"] = [90]
        self.assertEqual(session_estimate(run, 270)[0], "Still working")
        run.deadline = 330
        self.assertEqual(session_estimate(run, 270)[0], "1 min to limit")
        run.pausing = run.held = True
        self.assertEqual(session_estimate(run, 270)[0], "Paused")

    def test_local_feedback_requires_vetting_and_good_controls(self):
        c = dict(quality=False, tic_id=42)
        report = dict(coverage=66, science=dict(version=3, sector=55, candidates=[c]),
                      unmatched=0, tracks=1, shuffled=0)
        def text():
            return local_result(report, "tess_s0055_c4_d1_x0500_y0636")
        self.assertNotIn("exoplanet", text())
        c["quality"] = True
        report["unmatched"] = 1
        self.assertIn("Possible exoplanet transit", text())
        self.assertIn("TIC 42", text())
        report["shuffled"] = 5
        self.assertNotIn("exoplanet", text())
        self.assertIn("control checks", text())
        report.update(shuffled=0, followup=dict(supported=False))
        self.assertNotIn("Possible", text())
        del report["followup"]
        report["science"]["version"] = 4
        self.assertNotIn("binary", text())
        c["shortlist"] = True
        self.assertIn("Possible eclipsing binary", text())

    def test_moving_object_screening(self):
        key = "ztf_20190209_000570_zr_c07_q3"
        track = dict(status="unmatched", quality=False)
        reg = dict(common_valid_frac=.9, max_holdout_median_px=.4)
        report = dict(coverage=1, unmatched=1, shuffled=0,
                      science=dict(version=2, registration=reg, tracks=[track]))
        self.assertNotIn("candidate", local_result(report, key))
        track["quality"] = True
        self.assertIn("Possible asteroid candidate", local_result(report, key))
        for status in ("known", "unverified", "possible"):
            track.update(status=status)
            self.assertNotIn("candidate", local_result(report, key))
        track["status"] = "unmatched"
        report["coverage"] = 0
        self.assertNotIn("candidate", local_result(report, key))
