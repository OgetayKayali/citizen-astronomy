"""Volunteer estimates use observed throughput, never a lease expiry or a stage percentage."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from statistics import median
from time import time


def duration(seconds):
    if seconds < 60:
        return "<1 min"
    minutes = math.ceil(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, remainder = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {remainder:02d}m" if remainder else f"{hours}h"
    days = (minutes + 720) // 1440
    return f"{days} day" if days == 1 else f"{days} days"


def session_estimate(run, now):
    """Return the headline and its basis. Only time limits are hard stop times."""
    if run.reason:
        return "Stopping…", "Waiting for the worker"
    if run.pausing:
        return ("Paused" if run.held else "Pausing…"), "Resume to update the estimate"
    if run.waiting:
        return ("Caught up" if run.caught_up else "Waiting for work"), "No batch in progress"
    cap = run.deadline - now
    if run.finish_after_batch and run.pending == "submit":
        return "Finishing…", "Waiting for the server"
    remaining = 1 if run.finish_after_batch else run.limit - run.completed
    if run.limit or run.finish_after_batch:
        samples = run.durations.get(run.batch_kind, ())
        if samples and run.batch:
            typical = median(samples)
            current = typical - max(0, now - run.batch_started - run.paused_seconds)
            # A slow batch can overrun the median. Don't pin the display at zero.
            if current > 0 or run.pending == "submit":
                estimate = typical * max(0, remaining - 1) + max(0, current)
                if estimate < cap:
                    end = datetime.now() + timedelta(seconds=estimate)
                    return f"~{duration(estimate)} left" if estimate >= 60 else "<1 min left", (
                        f"Estimated session end at {end:%H:%M} · based on recent batches")
        if not math.isfinite(cap):
            if run.pending == "submit":
                return "Submitting…", "Waiting for the server"
            if samples and run.batch:
                return "Still working", "This batch is taking longer than usual"
            if run.batch and not run.completed:
                return "Timing first batch", "Estimates start after one batch of this type"
            return "Estimating…", "Waiting for comparable batch times"
    if math.isfinite(cap):
        return duration(max(cap, 0)) + " to limit", "Session time limit"
    samples = run.durations.get(run.batch_kind, ())
    if samples and run.job:
        left = median(samples) - (now - run.batch_started - run.paused_seconds)
        if left > 0:
            return "No set end", f"Continuous session · {duration(left)} left in this batch"
    return "No set end", "Continuous session · Stop anytime"


def percent(done, total):
    if not total:
        return "—"
    return f"{min(100, 100 * done // total)}%"


def completed_batches(c):
    """One completed batch per distinct search with a live report, including those still under review."""
    total = c["units"]
    verified = c.get("verified", 0)
    if "completed" in c:
        return max(verified, min(total, c["completed"]))
    # Older catalogs count runs, not distinct batches. Independent copies can
    # overlap, so never add personal reports to the network verification count.
    reported = c.get("accepted", 0) + c.get("pending", 0)
    copies = max(1, c.get("copies", c.get("runs", 0) // total if total else 1))
    personal = c.get("my_reports", 0)
    if "pending" in c and "accepted" in c:
        personal = min(personal, reported)
    return min(total, max(verified, personal, math.ceil(reported / copies)))


def campaign_finished(c):
    """Every current batch is covered for this account. New follow-ups can reopen it."""
    total = c.get("units", 0)
    if not total or c.get("state") != "open":
        return False
    if "my_remaining" in c:
        return c["my_remaining"] == 0
    all_runs_submitted = c.get("available") == 0 and not c.get("leased")
    return (c.get("verified") == total or
            (completed_batches(c) == total and (c.get("my_reports", 0) >= total or all_runs_submitted)))


def campaign_for_display(c, run):
    # A claim can empty the local queue before the next catalog refresh. Keep
    # the network counts intact while reflecting the more recent worker state.
    if run.checking_for_work and run.campaign == c.get("id") and not campaign_finished(c):
        return dict(c, estimate="Caught up" if run.caught_up else "No work now")
    return c


class CampaignPace:
    """Keep a bounded, anonymous history of completed batch counts on this PC."""

    def __init__(self, store=None):
        self.store = store
        self.samples = {}
        if store is not None:
            try:
                rows = json.loads(store.value("completion_history", "{}"))
                if isinstance(rows, dict):
                    self.samples = {k: v for k, v in rows.items() if isinstance(v, list) and v
                                    and all(isinstance(p, list) and len(p) == 2 and
                                            all(type(n) is int and n >= 0 for n in p) for p in v)}
            except (ValueError, TypeError):
                pass

    def update(self, campaigns, now=None):
        now = int(time() if now is None else now)
        old = self.samples
        self.samples = {}
        for c in campaigns:
            cid, total, verified = c["id"], c["units"], c.get("verified")
            if verified is None or not total:
                c["estimate"] = "—"
                continue
            if not 0 <= verified <= total:
                c["estimate"] = "—"
                continue
            if c["state"] != "open":
                c["estimate"] = "Paused"
                continue
            done = completed_batches(c)
            history = [p for p in old.get(cid, []) if now - 86400 <= p[0] <= now]
            if history and done < history[-1][1]:
                history = []
            if not history or now - history[-1][0] >= 300:
                history.append([now, done])
            self.samples[cid] = history[-289:]
            elapsed = now - history[0][0]
            gained = done - history[0][1]
            if campaign_finished(c):
                c["estimate"] = "Caught up" if c.get("permanent") else "Finished"
            elif c.get("available") == 0 and c.get("leased"):
                c["estimate"] = "All assigned"
            elif done == total:
                c["estimate"] = "Verification open"
            elif gained >= 3 and elapsed >= 120:
                seconds = elapsed * (total - done) / gained
                c["estimate"] = ("~" if seconds >= 60 else "") + duration(seconds)
            else:
                c["estimate"] = "Estimating…"
        if self.store is not None and old != self.samples:
            self.store.setValue("completion_history", json.dumps(self.samples, separators=(",", ":")))


PACE_HINT = ("Time until every batch has a report at the network’s recent pace. "
             "Estimates need at least two minutes and three newly completed batches. "
             "New follow-ups can change the estimate.")


def pace_hint(c):
    if campaign_finished(c):
        return "No batches left for you. Other volunteers may still need to verify reports. New follow-ups can appear."
    if c.get("estimate") in ("No work now", "Caught up"):
        return "The worker found no new batches for this computer."
    if c.get("estimate") == "Verification open":
        return "Every batch has a report. Independent runs are still needed."
    if c.get("estimate") == "All assigned":
        return "The remaining runs are assigned to other computers."
    return PACE_HINT
