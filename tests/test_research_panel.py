from __future__ import annotations

import os
import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, Signal, QTimer
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QLineEdit, QMessageBox, QPushButton

from photometry_app.ui.launcher_navigation import launcher_content_width
from photometry_app.ui.research_connection import ResearchConnection
from photometry_app.ui.research_panel import ResearchNetworkPanel


class ConnectionStub(QObject):
    response = Signal(str, dict)
    disconnected = Signal(str)

    def __init__(self):
        super().__init__()
        self.calls = []
        self.closed = False

    def request(self, action, **data):
        self.calls.append((action, data))

    def shutdown(self):
        self.closed = True


def campaign(title, *, joined=False, state="open"):
    return dict(title=title, units=12, state=state, joined=joined, id=str(uuid4()))


class TestResearchPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.connection = ConnectionStub()
        self.panel = ResearchNetworkPanel(connection=self.connection)
        self.panel.show()
        self.addCleanup(self.panel.close)
        self.app.processEvents()

    def login(self, *rows):
        self.panel.email.setText(" test@example.org ")
        self.panel.password.setText("test member password")
        self.panel.submit.click()
        self.assertFalse(self.panel.password.text())
        self.assertFalse(self.panel.submit.isEnabled())
        self.assertEqual(self.connection.calls[-1][0], "login")
        self.connection.response.emit("login", {"name":"<b>Observer</b>", "email":"test@example.org"})
        self.assertEqual(self.connection.calls[-1], ("catalog", {}))
        self.connection.response.emit("catalog", {"campaigns":list(rows)})
        self.app.processEvents()

    def visible_cards(self):
        self.app.processEvents()
        return [c for c in self.panel.results.findChildren(QFrame, "campaign") if c.isVisible()]

    def with_vault(self, email=""):
        self.panel.close()
        vault = Mock()
        vault.email.return_value = email
        vault.password.return_value = "saved test password"
        self.connection = ConnectionStub()
        self.panel = ResearchNetworkPanel(connection=self.connection, vault=vault)
        self.addCleanup(self.panel.close)
        self.panel.show()
        self.app.processEvents()
        return vault

    def test_opt_in_saved_only_after_success_and_removed_on_logout(self):
        vault = self.with_vault()
        p = self.panel
        self.assertFalse(p.remember.isChecked())
        p.remember.click()
        p.email.setText("test@example.org")
        p.password.setText("test member password")
        p.submit.click()
        vault.save.assert_not_called()
        self.connection.response.emit("login", {"name":"Sky","email":"test@example.org"})
        vault.save.assert_called_once_with("test@example.org","test member password")
        self.assertIsNone(p._save_after_login)
        self.connection.response.emit("catalog", {"campaigns":[]})
        p.logout.click()
        vault.forget.assert_called_once_with("test@example.org")
        self.connection.response.emit("logout", {"signed_out":True})
        self.assertFalse(p.password.text())

    def test_saved_login_requires_explicit_click_and_survives_close(self):
        vault = self.with_vault("test@example.org")
        p = self.panel
        self.assertEqual(p.email.text(),"test@example.org")
        self.assertTrue(p.remember.isChecked())
        self.assertEqual(p.submit.text(), "Sign in with saved password")
        self.assertFalse(p.password.isVisible())
        self.assertFalse(p.password.text())
        self.assertFalse(self.connection.calls)
        vault.password.assert_not_called()
        p.submit.click()
        vault.password.assert_called_once_with("test@example.org")
        self.assertEqual(self.connection.calls[-1][1]["body"]["password"],"saved test password")
        self.connection.response.emit("login", {"name":"Sky","email":"test@example.org"})
        self.connection.response.emit("catalog", {"campaigns":[]})
        p.close()
        vault.forget.assert_not_called()
        vault.save.assert_not_called()
        p.show()
        self.app.processEvents()
        self.assertTrue(p.remember.isChecked())
        p.remember.click()
        vault.forget.assert_called_once_with("test@example.org")
        self.assertFalse(p.remember.isChecked())
        self.assertTrue(p.password.isVisible())
        self.assertEqual(p.submit.text(), "Sign in")

    def test_expired_session_offers_saved_account_without_automatic_login(self):
        vault = self.with_vault("test@example.org")
        p = self.panel
        p.submit.click()
        self.connection.response.emit("login", {"name": "Sky", "email": "test@example.org"})
        self.connection.response.emit("catalog", {"campaigns": []})
        self.connection.disconnected.emit("expired")
        self.assertEqual(p.email.text(), "test@example.org")
        self.assertTrue(p.remember.isChecked())
        self.assertFalse(p.password.isVisible())
        self.assertEqual(p.submit.text(), "Sign in with saved password")
        vault.forget.assert_not_called()
        vault.password.assert_called_once_with("test@example.org")
        p.submit.click()
        self.assertEqual(vault.password.call_count, 2)
        self.assertEqual(self.connection.calls[-1][1]["body"]["password"], "saved test password")

    def test_unavailable_saved_password_shows_manual_entry(self):
        vault = self.with_vault("test@example.org")
        vault.password.side_effect = OSError()
        p = self.panel
        p.submit.click()
        self.assertFalse(self.connection.calls)
        self.assertTrue(p.password.isVisible())
        self.assertFalse(p.remember.isChecked())
        self.assertEqual(p.submit.text(), "Sign in")
        self.login()

    def test_no_credential_reuse_for_other_accounts_or_recovery(self):
        vault = self.with_vault("test@example.org")
        p = self.panel
        p.email.setText("other@example.org")
        p.submit.click()
        self.assertFalse(self.connection.calls)
        self.assertFalse(p.remember.isChecked())
        p.email.setText("test@example.org")
        p.forgot.click()
        self.assertFalse(p.remember.isVisible())
        p.have_code.click()
        p.code.setText("x"*43)
        p.password.setText("new password for test")
        p.confirm.setText(p.password.text())
        p.submit.click()
        self.connection.response.emit("reset",{"sign_in_required":True})
        vault.forget.assert_called_once_with("test@example.org")
        vault.save.assert_not_called()
        vault.password.assert_not_called()

    def test_bad_saved_login_is_not_retried(self):
        vault = self.with_vault("test@example.org")
        self.panel.submit.click()
        self.connection.response.emit("login", {"error":"credentials"})
        vault.forget.assert_called_once()
        self.panel.submit.click()
        self.assertEqual(len(self.connection.calls),1)
        self.assertFalse(self.panel.remember.isChecked())

    def test_vault_failure_does_not_block_membership(self):
        vault = self.with_vault()
        vault.save.side_effect = OSError("test member password")
        self.panel.remember.click()
        self.login()
        self.assertIn("could not save", self.panel.notice.text())
        self.assertNotIn("test member password", self.panel.notice.text())

    def test_no_saving_on_disconnect_or_wrong_password(self):
        vault = self.with_vault()
        p = self.panel
        p.remember.click()
        p.email.setText("test@example.org")
        for error in ("credentials","lost"):
            p.password.setText("incorrect member password")
            p.submit.click()
            if error == "credentials":
                self.connection.response.emit("login", {"error":error})
            else:
                self.connection.disconnected.emit(error)
            self.assertIsNone(p._save_after_login)
        vault.save.assert_not_called()

    def test_recovery(self):
        p = self.panel
        p.email.setText("test@example.org")
        p.password.setText("forgotten")
        p.forgot.click()
        self.assertIn("email address", p.hint.text())
        self.assertFalse(p.password.isVisible() or p.password.text())
        p.submit.click()
        self.assertEqual(self.connection.calls, [("request_reset", {"body":{"email":"test@example.org"}})])
        self.connection.response.emit("request_reset", {"received": True})
        self.assertIn("If the account is eligible", p.notice.text())
        self.assertIn("inbox", p.notice.text())
        self.assertIn("15 minutes", p.hint.text())
        self.assertIn("email", p.code.placeholderText())
        self.assertEqual(p.code.echoMode(), QLineEdit.EchoMode.Password)
        for ok in (False, True):
            p.code.setText("x"*43)
            p.password.setText("new test password")
            p.confirm.setText(p.password.text())
            p.submit.click()
            self.assertEqual(self.connection.calls[-1][0], "reset")
            self.assertFalse(any(edit.text() for edit in (p.password, p.confirm, p.code)))
            if not ok:
                self.connection.response.emit("reset", {"error":"reset_code"})
                self.assertIn("expired", p.notice.text())
                p.login_tab.click()
                p.forgot.click()
                p.have_code.click()
                self.assertTrue(p.code.isVisible())
        self.connection.response.emit("reset", {"sign_in_required":True})
        self.assertTrue(p.forgot.isVisible())
        self.assertFalse(p.code.isVisible())
        self.assertEqual(p.submit.text(), "Sign in")

    def test_optional_nickname_and_required_name(self):
        p = self.panel
        p.register_tab.click()
        self.assertIn("discovery credit", p.hint.text())
        p.email.setText("test@example.org")
        p.password.setText("new test password")
        p.confirm.setText(p.password.text())
        p.submit.click()
        self.assertFalse(self.connection.calls)
        p.full_name.setText("Dewi")
        p.submit.click()
        self.assertFalse(self.connection.calls)
        p.single_name.setChecked(True)
        p.submit.click()
        body = self.connection.calls[-1][1]["body"]
        self.assertNotIn("display_name", body)
        self.assertTrue(body["single_name"])
        self.connection.response.emit("register", {"received": True})
        self.assertFalse(p.full_name.text())

    def test_legacy_attribution(self):
        self.login()
        p = self.panel
        self.assertEqual(p.attribution.text(), "Add full name")
        def enter():
            p._name_dialog.findChild(QLineEdit).setText("Private Observer")
            p._name_dialog.accept()
        QTimer.singleShot(0, enter)
        p.attribution.click()
        self.assertEqual(self.connection.calls[-1], ("attribution", {"body":{
            "full_name":"Private Observer", "single_name":False}}))
        self.connection.response.emit("attribution", {"full_name":"Private Observer"})
        self.assertEqual(p.attribution.text(), "Discovery credit")
        self.assertNotIn("Private Observer", p.display_name.text())
        p.shutdown()
        self.assertFalse(p._private_name)
        self.assertFalse(p.community.data)

    def test_register_then_sign_in(self):
        p = self.panel
        self.assertFalse(self.connection.calls)
        p.register_tab.click()
        self.assertFalse(any("code" in edit.accessibleName().lower() for edit in p.findChildren(QLineEdit) if edit.isVisible()))
        self.assertEqual(p.submit.text(), "Submit application")
        for edit in (p.password, p.confirm):
            self.assertEqual(edit.echoMode(), QLineEdit.EchoMode.Password)
        p.full_name.setText("Private Person")
        p.name.setText("  Observer ")
        p.email.setText(" test@example.org ")
        p.password.setText("too short")
        p.submit.click()
        self.assertIn("15",p.notice.text())
        p.password.setText("test member password")
        p.submit.click()
        self.assertIn("match", p.notice.text())
        self.assertFalse(self.connection.calls)
        p.confirm.setText(p.password.text())
        p.submit.click()
        self.assertEqual(self.connection.calls, [
            ("register", {"body": {"display_name":"Observer","email":"test@example.org","ranking_alias":True,
                                   "full_name":"Private Person","single_name":False,
                                   "password":"test member password"}})])
        self.assertFalse(any(edit.text() for edit in [p.password,p.confirm]))
        self.connection.response.emit("register", {"received":True})
        self.assertTrue(p.login_tab.isChecked())
        self.assertEqual(p.email.text(), "test@example.org")
        self.assertIn("approved automatically",p.notice.text())
        self.login()
        self.assertTrue(p.refresh.isVisible())
        self.assertIn("No campaigns",p.results.findChild(QLabel).text())

    def test_four_permanent_campaigns_are_directly_actionable(self):
        p = self.panel
        p.enable_navigation()
        names = ["Asteroid", "Comet", "Exoplanet", "Variable Star"]
        types = ["ztf-deep", "solar-survey", "tess-diff", "tess-eb"]
        rows = [dict(campaign(name, joined=i==0), engine_version=f"cast-{types[i]}-v1",
                     permanent=True, members=4, finished=2, devices=1, holders=1, awarded=100,
                     available=10, leased=1, pending=1, accepted=4, runs=24, verified=2, followups=0,
                     verified_followups=0, my_reports=2, my_rc=100, my_pending=0, survey_rc=100,
                     ztf_rc=75, decam_rc=250, pairs=0, fitted=0, refined=0, copies=2,
                     archive_mode="off", objective="Search for signals.")
                for i,name in enumerate(names)]
        self.login(*rows)
        p._browse_campaigns("")
        self.assertEqual(p.overview.cards.count(), 4)
        self.assertEqual(p.joined_only.text(), "Joined (1)")
        self.assertFalse(p.results.findChildren(QFrame,"campaignGroup"))
        cards=self.visible_cards()
        self.assertEqual([c.findChild(QLabel,"campaignTitle").text() for c in cards],names)
        self.assertTrue(all(any(b.text()=="Details" for b in c.findChildren(QPushButton)) for c in cards))
        self.assertTrue(any(b.text()=="Start" for b in cards[0].findChildren(QPushButton)))
        self.assertEqual(p.worker.campaign.count(),1)
        p._browse_campaigns("Exoplanet")
        card,=self.visible_cards()
        next(b for b in card.findChildren(QPushButton) if b.text().startswith("Join")).click()
        self.assertEqual(self.connection.calls[-1],("join",{"id":rows[2]["id"]}))

    def test_binary_survey_offers_cpu_worker(self):
        self.login(dict(campaign("Binary Star Survey"), engine_version="cast-tess-eb-v1"))
        card, = self.visible_cards()
        description = " ".join(label.text() for label in card.findChildren(QLabel))
        self.assertIn("binary stars", description)
        self.assertIn("1.71 GB", description)
        self.assertNotIn("asteroids", description)
        self.assertNotIn("exoplanets", description)
        self.assertTrue(any("start" in b.text().lower() and b.isEnabled() for b in card.findChildren(QPushButton)))

    def test_campaigns_show_image_sizes_and_point_to_worker_before_joining(self):
        self.login(dict(campaign("ZTF"), archive_mode="both"),
                   dict(campaign("TESS"), engine_version="cast-tess-diff-v1"),
                   dict(campaign("NEA"), engine_version="cast-nea-track-v1", archive_mode="both"))
        ztf, tess, nea = [" ".join(label.text() for label in card.findChildren(QLabel))
                          for card in self.visible_cards()]
        self.assertIn("1.92 GB per batch", ztf)
        self.assertIn("6.2 GB", ztf)
        self.assertIn("1.71 GB per batch", tess)
        self.assertIn("1.92 GB per batch", nea)
        self.assertNotIn("6.2 GB", nea)
        self.assertIn("download folder", self.panel.campaign_hint.text())
        self.panel.policy_hint.click()
        self.assertTrue(self.panel.worker.load.browse_folder.isVisible())

    def test_overview_matches_home_and_preserves_banner_aspect_without_widening_controls(self):
        p = self.panel
        p.enable_navigation()
        p.resize(2556, 1316)
        self.login(campaign("Survey A"), campaign("Survey B"))
        for height in (1316, 850):
            p.resize(2556, height)
            self.app.processEvents()
            self.assertAlmostEqual(p.overview.width(), launcher_content_width(p.width()), delta=20)
            hero = p.overview.hero
            source = hero.source_rect(hero.rect())
            self.assertAlmostEqual(source.width() / source.height(), hero.width() / hero.height())
            self.assertAlmostEqual(hero.width(), p.overview.width(), delta=10)
            self.assertLessEqual(p.overview.copy.width(), 740)
            self.assertGreater(hero.width(), p.overview.copy.width())
            self.assertTrue(hero.rect().contains(p.overview.copy.geometry()))
        p.tabs.setCurrentWidget(p.browse_page)
        first, second = self.visible_cards()
        self.assertAlmostEqual(first.width() + second.width(), p.browse_page.width(), delta=40)
        self.assertEqual(first.y(), second.y())
        p.show_worker()
        self.app.processEvents()
        self.assertLess(p.worker.start.width(), 250)
        p.resize(890, 750)
        self.app.processEvents()
        self.assertGreater(p.worker.sidebar.y(), p.worker.main.geometry().bottom())

    def test_spotlight_uses_campaign_art_and_opens_the_matching_campaign(self):
        from photometry_app.ui.research_art import CampaignArt, campaign_kind, _picture
        p = self.panel
        p.enable_navigation()
        rows = [dict(campaign(name, joined=name == "binary"), engine_version=engine)
                for name, engine in (("asteroid", "cast-ztf-deep-v1"), ("exoplanet", "cast-tess-diff-v1"),
                                     ("solar", "cast-solar-survey-v1"), ("binary", "cast-tess-eb-v1"))]
        self.login(*rows)
        overview = p.overview
        self.assertEqual(overview.hero.kind, "binary")
        self.assertEqual(p.worker.sky.kind, "binary")
        self.assertIn("eclipse", overview.name.text())
        self.assertTrue(overview.live.isHidden())
        self.assertEqual(campaign_kind(dict(title="TESS Binary Star Survey")), "binary")
        self.assertEqual(campaign_kind(dict(title="A future project")), "observatory")
        kinds = {r["title"] for r in rows}
        self.assertEqual({a.kind for a in overview.shelf.findChildren(CampaignArt) if a.isVisible()},
                         {"asteroid", "exoplanet", "binary", "solar"})
        for kind in kinds | {"observatory", "near_earth"}:
            self.assertFalse(_picture(kind).isNull(), kind)
        overview.primary.click()
        self.assertIs(p.tabs.currentWidget(), p.browse_page)
        self.assertEqual(p.search.text(), "binary")
        self.assertEqual(self.visible_cards()[0].findChild(CampaignArt).kind, "binary")
        self.assertEqual(len(self.connection.calls), 2)

    def test_whole_overview_cards_handle_pointer_and_keyboard(self):
        from photometry_app.ui.research_art import CampaignArt
        p = self.panel
        p.enable_navigation()
        p.resize(1210, 900)
        self.login(campaign("ZTF"), campaign("TESS"))
        o = p.overview
        self.assertEqual([b.text() for b in o.shelf.findChildren(QPushButton, "link")], ["Browse campaigns  →"])
        card = o.cards.itemAtPosition(0, 1).widget()
        art = card.findChild(CampaignArt)
        self.assertEqual(card.cursor().shape(), Qt.CursorShape.PointingHandCursor)
        self.assertEqual(card.accessibleName(), "View campaign TESS")
        self.assertIs(o.childAt(art.mapTo(o, art.rect().center())), card)
        spy = QSignalSpy(o.browse)
        QTest.mousePress(card, Qt.MouseButton.LeftButton)
        QTest.mouseRelease(card, Qt.MouseButton.LeftButton, pos=QPoint(-8, 20))
        self.assertEqual(spy.count(), 0)
        QTest.mouseClick(card, Qt.MouseButton.LeftButton, pos=art.mapTo(card, art.rect().center()))
        self.assertEqual(spy.count(), 1)
        self.assertEqual(p.search.text(), "TESS")
        p.tabs.setCurrentIndex(0)
        QTest.keyClick(o.network_card, Qt.Key.Key_Return)
        self.assertEqual(spy.count(), 2)
        self.assertEqual(p.search.text(), "")
        p.tabs.setCurrentIndex(0)
        QTest.keyClick(o.highlight_card, Qt.Key.Key_Space)
        self.assertIs(p.tabs.currentWidget(), p.history_page)
        self.assertTrue(p.journal.empty.isVisible())
        self.assertTrue(p.journal_button.isChecked())

    def test_journal_follows_review_groups_days_and_clears_on_logout(self):
        self.login()
        p = self.panel
        p.tabs.setCurrentWidget(p.history_page)
        journal = p.journal
        self.assertTrue(journal.isVisible())
        self.assertFalse(p.history.isVisible())
        row = dict(id=str(uuid4()), title="Night survey", batch_key="ztf_20190209_000519_zr_c10_q2",
                   received_at="2026-12-20T12:00:00Z", label="Desktop", verdict="pending",
                   analysis="single", earned=100, run_rc=100, tracks=1, unmatched=1)
        other = dict(row, id=str(uuid4()), label="Laptop", received_at="2026-12-20T01:00:00Z")
        lead = dict(row, id=str(uuid4()), title="TESS survey", finding="transit",
                    engine_version="cast-tess-diff-v1", batch_key="tess_s0055_c4_d1_x0500_y0636",
                    received_at="2026-12-20T00:30:00+02:00")
        p._history([row, other, lead])
        self.assertEqual(len(journal.entries), 2)
        self.assertEqual(journal.entries[0].title, "2 reports submitted")
        self.assertIn("2 under review", journal.note.text())
        self.assertEqual(journal.status.text(), "+200 RC")
        self.assertIn("2 campaigns", journal.totals.text())
        journal.cards[1][0].click()
        self.assertIn("possible transit", journal.heading.text())
        self.assertTrue(journal.example.isVisible())
        selected = journal.selection
        updated = dict(lead, finding="transit_repeat", verdict="accepted", analysis="reproduced")
        p._history([row, other, updated])
        self.assertEqual(journal.selection, selected)
        self.assertEqual(journal.status.text(), "Report accepted")
        self.assertIn("Two volunteers", journal.note.text())
        self.assertIn("more than one", journal.description.text())
        journal.view.click()
        self.app.processEvents()
        self.assertTrue(p.history.isVisible())
        self.assertTrue(p._report_cards[lead["id"]].hasFocus())
        p.journal_button.click()
        p._history([row, dict(updated, verdict="rejected")])
        self.assertFalse(any(e.key[0] == "lead" for e in journal.entries))
        self.assertFalse(journal.example.isVisible())
        p.shutdown()
        self.assertFalse(journal.entries)
        self.assertFalse(p._report_cards)
        self.assertIsNone(journal.selection)
        self.assertFalse(any("TESS" in label.text() for label in journal.findChildren(QLabel)))

    def test_archive_shows_full_days_closed_campaign_and_exact_older_report(self):
        self.login()
        p = self.panel
        p.tabs.setCurrentWidget(p.history_page)
        journal = p.journal
        cursor = str(uuid4())
        row = dict(id=str(uuid4()), title="Night survey", batch_key="ztf_20190209_000519_zr_c10_q2",
                   received_at="2026-12-20T12:00:00Z", label="Desktop", verdict="pending",
                   analysis="single", earned=100, run_rc=100, tracks=1, unmatched=1,
                   campaign_id=str(uuid4()), campaign_state="open", campaign_reports=500, campaign_rank=1,
                   day_rank=1, day_reports=330, day_accepted=320, day_pending=10, day_earned=33000,
                   day_reproduced=20)
        p.refresh.click()
        data = dict(campaigns=[], history=[row, dict(row, id=str(uuid4()), day_rank=2)],
                    journal=dict(older=[], before=cursor))
        self.connection.response.emit("catalog", data)
        self.assertEqual(len(journal.entries), 1)
        self.assertIn("500 reports", journal.heading.text())
        self.assertIn("330 reports", journal.source.text())
        self.assertEqual(journal.status.text(), "+33,000 RC")
        old = dict(row, id=str(uuid4()), campaign_id=str(uuid4()), campaign_state="closed",
                   title="Past survey", received_at="2025-12-20T12:00:00Z")
        journal.older.click()
        self.assertEqual(self.connection.calls[-1], ("catalog", {"id": cursor}))
        self.connection.response.emit("catalog", {"error": "limited"})
        self.assertFalse(p._journal_pages)
        self.assertFalse(p._requested_pages)
        self.assertEqual(journal.campaign.text(), "Night survey")
        journal.older.click()
        self.connection.response.emit("catalog", dict(data, journal=dict(older=[old], before=None)))
        self.assertEqual(journal.entries[0].title, "Campaign closed")
        self.assertFalse(journal.older.isVisible())
        journal.view.click()
        self.app.processEvents()
        self.assertEqual(p._pinned_key, old["id"])
        self.assertTrue(p.pinned.itemAt(1).widget().isVisible())
        self.assertEqual(p.pinned.itemAt(1).widget().findChild(QLabel, "campaignTitle").text(), "Past survey")
        p.journal_button.click()
        journal.previous.click()
        self.assertEqual(self.connection.calls[-1], ("catalog", {}))
        self.connection.response.emit("catalog", data)
        self.assertEqual(journal.campaign.text(), "Night survey")
        self.assertIsNone(p._pinned_key)
        p.shutdown()
        self.assertFalse(p._journal_pages)

    def test_report_distinguishes_third_checks_from_personal_matches(self):
        item = dict(title="Survey", batch_key="tile", received_at="2026-12-20T00:00:00Z",
                    label="Desktop", verdict="pending", run_rc=100, earned=100,
                    tracks=0, unmatched=0, engine_version="cast-ztf-deep-v1")
        for state, stage, message in [
            ("disputed", "third_check", "third independent check"),
            ("disputed", "three_returned", "Three reports are in"),
            ("held", "outside_pair", "Your result differed"),
            ("reproduced", None, "Two volunteers found matching results"),
            ("disputed", None, "comparison needs further review"),
        ]:
            with self.subTest(stage=stage, state=state):
                card = self.panel._report_card(dict(item, analysis=state, review_stage=stage))
                text = " ".join(label.text() for label in card.findChildren(QLabel))
                self.assertIn(message, text)
                self.assertIn("100 RC earned", text)
                if stage:
                    self.assertNotIn("Two volunteers found matching results", text)
                card.deleteLater()

    def test_spotlight_only_shows_checked_leads_and_links_to_the_report(self):
        self.panel.enable_navigation()
        self.login()
        p = self.panel
        overview = p.overview
        self.assertEqual(overview.hero.kind, "observatory")
        self.assertTrue(overview.network_bar.isHidden())
        item = dict(title="TESS survey", engine_version="cast-tess-diff-v1",
                    batch_key="tess_s0055_c4_d1_x0500_y0636", received_at="2026-12-20T00:00:00Z",
                    label="Desktop", verdict="pending", analysis="single", earned=50, run_rc=50,
                    tracks=1, unmatched=1, coverage=69, finding="transit")
        held = dict(item, analysis="held")
        p._history([held])
        self.assertIn("50 RC", overview.highlight_title.text())
        self.assertTrue(overview.example.isHidden())
        p._history([held] * 12 + [item])
        self.app.processEvents()
        self.assertIn("dip", overview.highlight_title.text())
        self.assertTrue(overview.example.isVisible())
        self.assertEqual(overview.verdict.text(), "Under review")
        overview.highlight_card.click()
        self.app.processEvents()
        self.assertIs(p.tabs.currentWidget(), p.history_page)
        self.assertGreater(p.reports_area.verticalScrollBar().value(), 0)
        p._history([dict(item, verdict="rejected")])
        self.assertTrue(overview.example.isHidden())
        self.assertTrue(overview.totals.isVisibleTo(overview))
        p.shutdown()
        self.assertIsNone(p._highlight_card)
        self.assertFalse(overview.featured)

    def test_wide_layout_bounds_reading_width_and_reflows_without_replacing_cards(self):
        p = self.panel
        p.resize(2556, 1316)
        self.login(campaign("Survey A"), campaign("Survey B"))
        first, second = self.visible_cards()
        self.assertAlmostEqual(p.browse_page.contentsRect().width(), launcher_content_width(p.width()), delta=20)
        self.assertAlmostEqual(p._pages.mapTo(p, p._pages.rect().center()).x(), p.width() / 2, delta=2)
        self.assertEqual(first.y(), second.y())
        self.assertLess(first.geometry().right(), second.x())
        self.assertAlmostEqual(first.width(), second.width(), delta=2)
        p.show_worker()
        self.app.processEvents()
        self.assertGreater(p.worker.sidebar.x(), p.worker.main.geometry().right())
        self.assertLess(p.worker.start.width(), 250)
        p.resize(890, 750)
        self.app.processEvents()
        self.assertGreater(p.worker.sidebar.y(), p.worker.main.geometry().bottom())
        p.tabs.setCurrentWidget(p.browse_page)
        self.app.processEvents()
        self.assertEqual(self.visible_cards(), [first, second])
        self.assertLess(first.geometry().bottom(), second.y())
        self.assertEqual(first.x(), second.x())

    def test_wide_tabs_share_worker_width_and_keep_selections_on_resize(self):
        from photometry_app.ui.research_community import ResearchColumns

        p = self.panel
        p.enable_navigation()
        p.resize(2556, 1280)
        c = dict(campaign("TESS CVZ Exoplanet Differential Photometry (Wave 1)", joined=True),
                 engine_version="cast-tess-diff-v1", members=2, holders=1, finished=1, copies=2,
                 devices=1, available=3, pending=2, accepted=8, runs=24, verified=4, followups=3,
                 completed=6, completed_followups=2, my_remaining=6,
                 verified_followups=1, my_reports=2, my_rc=100, my_pending=75, survey_rc=100, archive_mode="off")
        self.login(c)
        people = [dict(name=f"Star {i}", mine=i == 0, weekly=i, earned=100 + i) for i in range(40)]
        team = dict(id=str(uuid4()), name="Observing club", members=3, mine=False,
                    founded=False, weekly=10, earned=200)
        community = dict(totals=dict(reports=20, credited=20, earned=100, pending=0, followups=0),
                         people=people, teams=[team])
        reports = [dict(id=str(uuid4()), title=c["title"], batch_key="tess_s0055_c4_d1_x0500_y0636",
                        received_at=f"2026-12-{i:02d}T12:00:00Z", label="Desktop", verdict="accepted",
                        analysis="single", earned=100, run_rc=100, tracks=1, unmatched=1) for i in range(20, 0, -1)]
        p.refresh.click()
        self.connection.response.emit("catalog", dict(campaigns=[c], history=reports, community=community))

        def settle():
            for _ in range(10):
                self.app.processEvents()

        p.show_worker()
        settle()
        width = p.worker_page.width()
        self.assertGreater(width, 2000)
        p.tabs.setCurrentWidget(p.browse_page)
        settle()
        self.assertAlmostEqual(self.visible_cards()[0].width(), width, delta=20)
        p._show_details(c["id"])
        settle()
        self.assertIs(p.tabs.currentWidget(), p.worker_page)
        detail = p.detail_body.findChild(ResearchColumns)
        self.assertIsNotNone(detail)
        self.assertFalse(any(b.text().startswith("Science,") for b in detail.findChildren(QPushButton)))
        self.assertTrue(any("Initial search" in label.text() and label.isVisible()
                            for label in detail.findChildren(QLabel)))
        p.community.period.setCurrentIndex(1)
        for page, content in ((p.worker_page, detail), (p.history_page, p.history),
                              (p.community.team_page, p.community.team_view)):
            p.tabs.setCurrentWidget(page)
            if page is p.history_page:
                p.journal.cards[1][0].click()
                selection = p.journal.selection
                settle()
                self.assertAlmostEqual(p.journal.cover.width(), width, delta=20)
                self.assertGreater(p.journal.reader.x(), 0)
                p.reports_button.click()
            settle()
            self.assertAlmostEqual(page.contentsRect().width(), width, delta=5)
            left, right = content.summary.parentWidget(), content.rows.parentWidget()
            self.assertLess(left.geometry().right(), right.x())
            self.assertGreater(left.width(), 600)
            if content is p.history:
                bar = p.reports_area.verticalScrollBar()
                bar.setValue(bar.maximum())
                settle()
                self.assertGreater(bar.value(), 0)
                self.assertEqual(left.mapTo(p.reports_area.viewport(), QPoint()).y(), 0)
                pos = bar.value()
                p._history(reports)
                settle()
                self.assertEqual(bar.value(), pos)
                self.assertEqual(p.journal.selection, selection)
            p.resize(640, 740)
            settle()
            self.assertLess(left.geometry().bottom(), right.y())
            self.assertLessEqual(right.geometry().right(), content.width())
            p.resize(2556, 1280)
            settle()
            self.assertLess(left.geometry().right(), right.x())
        p.tabs.setCurrentWidget(p.community.board)
        for size in ((2556, 1280), (510, 740)):
            p.resize(*size)
            settle()
            banner = p.community.ranks.itemAt(0).widget()
            first = p.community.ranks.itemAt(2).widget()
            self.assertLess(banner.geometry().bottom(), first.y())
            self.assertEqual(banner.width(), first.width())
            self.assertAlmostEqual(banner.width(), p.community.board.width(), delta=30)
        self.assertEqual(p.community.period.currentIndex(), 1)
        self.assertIsNone(p._detail_id)

    def test_registration_errors_and_pending_sign_in_are_recoverable(self):
        p = self.panel
        p.register_tab.click()
        p.full_name.setText("Private Person")
        p.name.setText("Observer")
        p.email.setText("test@example.org")
        p.password.setText("test member password")
        p.confirm.setText(p.password.text())
        p.submit.click()
        self.connection.response.emit("register",{"error":"fields"})
        self.assertTrue(p.register_tab.isChecked())
        self.assertIn("email",p.notice.text())
        self.assertTrue(p.submit.isEnabled())
        p.login_tab.click()
        p.password.setText("test member password")
        p.submit.click()
        self.connection.response.emit("login",{"error":"pending"})
        self.assertIn("awaiting approval",p.notice.text())
        self.assertFalse(p.password.text())
        self.assertEqual(self.connection.calls[-1][0], "login")
        self.assertFalse(p.logout.isVisible())
        p.password.setText("test member password")
        p.submit.click()
        self.connection.response.emit("login",{"error":"credentials"})
        self.assertTrue(p.login_tab.isChecked())
        self.assertFalse(p.password.text())
        self.assertFalse(p.logout.isVisible())

    def test_search_join_refresh_and_leave(self):
        p = self.panel
        row = campaign("ZTF <b>field</b>")
        paused = campaign("October",joined=True,state="paused")
        self.login(row,paused)
        self.assertEqual(len(self.visible_cards()),2)
        p.search.setText("zTf")
        self.app.processEvents()
        self.assertEqual(len(self.visible_cards()),1)
        card = self.visible_cards()[0]
        self.assertEqual(card.findChild(QLabel,"campaignTitle").text(),row["title"])
        self.assertEqual(card.findChild(QLabel,"campaignTitle").textFormat().name,"PlainText")
        card.findChild(QPushButton).click()
        self.assertEqual(self.connection.calls[-1],("join",{"id":row["id"]}))
        self.assertFalse(p.refresh.isEnabled())
        self.connection.response.emit("join",dict(id=row["id"],joined=True))
        p.search.clear()
        p.joined_only.click()
        self.assertEqual(len(self.visible_cards()),2)
        p.refresh.click()
        self.connection.response.emit("catalog",{"campaigns":[dict(row,joined=True),paused]})
        for choice in [QMessageBox.StandardButton.Cancel,QMessageBox.StandardButton.Yes]:
            with patch.object(QMessageBox,"exec",return_value=choice):
                self.visible_cards()[1].findChild(QPushButton).click()
            if choice==QMessageBox.StandardButton.Cancel:
                self.assertEqual(self.connection.calls[-1],("catalog",{}))
        self.assertEqual(self.connection.calls[-1],("leave",{"id":paused["id"]}))
        self.connection.response.emit("leave",dict(id=paused["id"],joined=False))
        self.assertEqual(len(self.visible_cards()),1)
        self.assertFalse(any(op in ("devices","claim","submit") for op,_ in self.connection.calls))

    def test_research_highlight_and_credit_are_independent(self):
        self.login()
        p = self.panel
        p.tabs.setCurrentWidget(p.history_page)
        p.reports_button.click()
        run = dict(title="Night survey", batch_key="ztf_20190209_000519_zr_c10_q2",
                   received_at="2026-12-20T00:00:00Z", label="Desktop", verdict="pending",
                   analysis="single", earned=100, run_rc=100, tracks=1, unmatched=1)

        def render(rows):
            p._history(rows)
            self.app.processEvents()
            self.app.processEvents()  # Let the scroll area resize to the new cards.
            return "\n".join(w.text() for w in p.history.findChildren(QLabel) if w.isVisible())

        text = render([run] * 10 + [dict(run, finding="asteroid")])
        self.assertIn("asteroid candidate", text)
        self.assertIn("+100 RC earned", text)
        self.assertIn("Under review", text)
        view = next(b for b in p.history.findChildren(QPushButton) if b.text() == "View report")
        view.click()
        self.assertGreater(p.reports_area.verticalScrollBar().value(), 0)
        for change in ({}, {"analysis": "held", "finding": "asteroid"},
                       {"analysis": "provisional", "finding": "asteroid"},
                       {"verdict": "rejected", "finding": "asteroid"}):
            text = render([dict(run, **change)])
            self.assertNotIn("asteroid candidate", text)
            self.assertIn("+100 RC earned", text)
        text = render([dict(run, tracks=0, unmatched=0)])
        self.assertIn("No moving paths", text)
        self.assertIn("same credit", text)
        text = render([dict(run, finding="motion")])
        self.assertIn("possible moving object", text)
        self.assertNotIn("asteroid candidate", text)
        text = render([dict(run, engine_version="cast-tess-v1", coverage=65,
                            finding="transit_repeat", analysis="reproduced")])
        self.assertIn("65 stars", text)
        self.assertIn("dips in starlight", text)
        self.assertNotIn("moving", text)
        self.assertNotIn("planet", text)
        self.assertNotIn("HIGHLIGHT", render([]))

    def test_credit_refresh_on_tab_activation_and_timer(self):
        self.login()
        p=self.panel
        def receive(points):
            totals=dict(reports=2,credited=points//100,earned=points,pending=200-points,followups=0)
            data=dict(totals=totals,people=[dict(name="You",earned=points,weekly=points,mine=True)],teams=[])
            self.connection.response.emit("catalog",dict(campaigns=[],community=data))
        with patch.object(p,"isActiveWindow",return_value=True):
            p._updated_at -= 10
            p.tabs.setCurrentIndex(2)
            self.assertEqual(p._pending,"catalog")
            self.assertEqual(p._refresh_timer.interval(),15000)
            receive(100)
            self.assertIn("100 RC pending",p.stamp.text())
            p.tabs.setCurrentIndex(3)
            self.assertFalse(p._pending)
            p._updated_at -= 15
            p._refresh_timer.timeout.emit()
            self.assertEqual(p._pending,"catalog")
            receive(200)
            self.assertIn("200 RC earned",p.stamp.text())
            self.assertIn("0 RC pending",p.stamp.text())
            self.assertEqual(p.community.data["people"][0]["earned"],200)
            p.tabs.setCurrentIndex(1)
            self.assertEqual(p._refresh_timer.interval(),60000)
            p.hide()
            p._updated_at -= 60
            p._refresh_counts()
            self.assertFalse(p._pending)
            p.showNormal()
            self.app.sendEvent(p, QEvent(QEvent.Type.ActivationChange))
            self.app.processEvents()
            self.assertEqual(p._pending,"catalog")
            receive(200)
            self.assertEqual(p.tabs.currentIndex(),1)

    def test_community_progress_and_worker_compatibility(self):
        p=self.panel
        self.login()
        data=dict(totals=dict(reports=155,credited=150,earned=15250,pending=350,followups=4),
                  people=[dict(name="Orion",earned=15250,weekly=750,mine=True),
                          dict(name="Sirius",earned=21000,weekly=750,mine=False)],
                  teams=[dict(id=str(uuid4()),members=12,name="Field club",earned=36500,weekly=1200,
                              mine=False,founded=False)])
        first=dict(campaign("Field 570",joined=True),hardware=["CPU"],members=27,holders=6,finished=15,
                   devices=7,available=6,leased=7,pending=1,accepted=10,runs=24,verified=4,followups=3,
                   verified_followups=1,my_reports=2,my_rc=100,my_pending=75,survey_rc=100,decam_rc=250,
                   ztf_rc=75,copies=2,archive_mode="both",objective="Find moving objects.")
        gpu=dict(first,id=str(uuid4()),title="Stacking",hardware=["CPU+GPU"])
        def receive():
            self.connection.response.emit("catalog",dict(campaigns=[first,gpu],community=data))
            self.app.processEvents()
        def click(parent,text):
            next(b for b in parent.findChildren(QPushButton) if b.isVisible() and b.text()==text).click()
            self.app.processEvents()
        def labels(parent):
            return [w.text() for w in parent.findChildren(QLabel) if w.isVisible()]
        p.refresh.click()
        receive()
        self.assertEqual(p.worker.campaign.count(),1)
        self.assertEqual(len(self.visible_cards()),2)
        p.compatible_only.click()
        self.assertEqual(len(self.visible_cards()),1)
        click(p.results,"Details")
        self.assertIs(p.tabs.currentWidget(), p.worker_page)
        self.assertIn("Find moving objects.", labels(p.detail_body))
        self.assertIn("4", labels(p.detail_body))
        self.assertEqual(p.detail_campaign.count(), 2)
        p.detail_campaign.setCurrentIndex(p.detail_campaign.findData(gpu["id"]))
        self.assertEqual(p.worker.campaign.currentData(), first["id"])
        self.assertEqual(p._detail_id, gpu["id"])
        p.tabs.setCurrentWidget(p.browse_page)
        self.assertEqual(len(self.visible_cards()), 2)
        self.assertFalse(p.compatible_only.isChecked())
        self.assertTrue(p.filters.isVisible())
        p.tabs.setCurrentIndex(2)
        p.reports_button.click()
        self.assertIn("15,250 RC",labels(p.history))
        self.assertIn("Night Owl   ·   100 credited runs",labels(p.history))
        p.tabs.setCurrentIndex(3)
        self.assertIn("#2   ·   You",labels(p.community.board))
        p.community.period.setCurrentIndex(1)
        self.app.processEvents()
        self.assertIn("#1   ·   You",labels(p.community.board))
        p._set_attribution("Private Person")
        self.assertFalse({"Change nickname", "Use anonymous handle"} &
                         {b.text() for b in p.community.board.findChildren(QPushButton)})
        self.assertNotIn("Your ranking name", labels(p.community.board))
        self.assertEqual(p.display_name.text(), "Orion")
        self.assertEqual(p._private_name, "Private Person")
        p.tabs.setCurrentIndex(4)
        click(p.community.team_page,"Join")
        self.assertEqual(self.connection.calls[-1],("community",dict(body=dict(operation="join",team=data["teams"][0]["id"]))))
        p.shutdown()
        self.assertFalse(p.community.data)
        self.assertFalse(p._refresh_timer.isActive())

    def test_first_catalog_error_after_login_can_be_refreshed(self):
        self.panel.email.setText("test@example.org")
        self.panel.password.setText("test member password")
        self.panel.submit.click()
        self.connection.response.emit("login", {"name": "Sky", "email": "test@example.org"})
        self.connection.response.emit("catalog", {"error": "service"})
        self.assertIn("Refresh", self.panel.notice.text())
        self.assertTrue(self.panel.refresh.isEnabled())
        self.panel.refresh.click()
        self.assertEqual([action for action, _ in self.connection.calls], ["login", "catalog", "catalog"])
        self.connection.response.emit("catalog", {"campaigns": [campaign("Asteroid")]})
        self.assertTrue(self.panel._loaded)
        self.assertFalse(self.panel.notice.text())

    def test_catalog_service_error_preserves_session_and_retries_only_the_read(self):
        self.login(campaign("Asteroid", joined=True))
        self.panel.refresh.click()
        self.connection.response.emit("catalog", {"error": "service"})
        self.assertIn("Refresh", self.panel.notice.text())
        self.assertNotIn("account", self.panel.notice.text())
        self.assertFalse(self.connection.closed)
        self.assertEqual(len(self.visible_cards()), 1)
        self.panel.refresh.click()
        self.assertEqual(self.connection.calls[-1], ("catalog", {}))
        self.connection.response.emit("catalog", {"campaigns": []})
        self.assertFalse(self.panel.notice.text())
        self.assertFalse(self.visible_cards())

    def test_failed_join_is_not_shown_as_success(self):
        self.login(campaign("Example"))
        self.visible_cards()[0].findChild(QPushButton).click()
        self.connection.response.emit("join",{"error":"unavailable"})
        self.assertIn("Refresh",self.panel.notice.text())
        self.assertEqual(self.visible_cards()[0].findChild(QPushButton).text(),"Join && start")
        self.panel.refresh.click()
        self.connection.response.emit("catalog",{"campaigns":[]})
        self.assertFalse(self.visible_cards())

    def test_logout_and_expired_session_clear_member_details(self):
        for reason in ("logout","expired","lost"):
            with self.subTest(reason=reason):
                self.login(campaign("February"))
                if reason=="logout":
                    self.panel.logout.click()
                    self.assertEqual(self.connection.calls[-1],("logout",{}))
                    self.connection.response.emit("logout",{"signed_out":True})
                elif reason=="expired":
                    self.panel.refresh.click()
                    self.connection.response.emit("catalog",{"error":reason})
                else:
                    self.connection.disconnected.emit(reason)
                self.assertTrue(self.connection.closed)
                self.assertTrue(self.panel.login_tab.isVisible())
                self.assertFalse(self.panel.email.text())
                self.assertFalse(self.panel.display_name.text())
                self.assertFalse(self.visible_cards())

    def test_close_during_sign_in(self):
        self.panel.email.setText("test@example.org")
        self.panel.password.setText("test member password")
        self.panel.submit.click()
        self.panel.close()
        self.connection.response.emit("login",{"name":"Test","email":"test@example.org"})
        self.assertTrue(self.connection.closed)
        self.assertEqual(len(self.connection.calls),1)
        self.assertFalse(self.panel.email.text())
        self.assertFalse(self.panel.password.text())

    def test_https_member_session_and_manual_approval(self):
        from PySide6.QtNetwork import QNetworkReply, QNetworkRequest
        conn = ResearchConnection()
        conn._network = Mock()
        reply = conn._network.sendCustomRequest.return_value
        reply.bytesAvailable.return_value = 128
        reply.error.return_value = QNetworkReply.NetworkError.NoError
        received = QSignalSpy(conn.response)

        def respond(status, data):
            reply.attribute.return_value = status
            reply.readAll.return_value = json.dumps(data).encode()
            reply.finished.connect.call_args.args[0]()

        def sent(path, method=b"POST", signed=False):
            req, verb, data = conn._network.sendCustomRequest.call_args.args
            self.assertEqual(req.url().toString(), "https://research.ogetay.com/api/v1/" + path)
            self.assertEqual(verb, method)
            self.assertEqual(req.attribute(QNetworkRequest.Attribute.RedirectPolicyAttribute),
                             QNetworkRequest.RedirectPolicy.ManualRedirectPolicy)
            self.assertEqual(bytes(req.rawHeader("Authorization")), (b"Bearer " + b"x"*43) if signed else b"")
            return data

        conn.request("register", body={"password":"test-only"})
        self.assertIn(b"test-only", sent("accounts/register"))
        respond(202, {"received": True})
        conn.request("login", body={})
        respond(403, {"detail": "Application pending"})
        self.assertEqual(received.at(1), ["login", {"error": "pending"}])
        self.assertFalse(conn._token)
        conn.request("login", body={})
        respond(200, {"access_token": "x"*43})
        sent("accounts/me", b"GET", True)
        respond(200, {"display_name":"Sample", "email":"a@example.com", "full_name":"Sample User"})
        self.assertEqual(received.at(2)[1]["name"], "Sample")
        self.assertNotIn("access_token", received.at(2)[1])
        target = str(uuid4())
        conn.request("join", id=target)
        sent(f"work/campaigns/{target}/join", signed=True)
        respond(200, {"joined":True})
        self.assertEqual(received.at(3), ["join", {"id":target, "joined":True}])
        conn.request("catalog")
        sent("work/catalog", b"GET", True)
        respond(429, {})
        self.assertEqual(received.at(4), ["catalog", {"error": "limited"}])
        conn.request("catalog", id=target)
        sent(f"work/catalog/before/{target}", b"GET", True)
        respond(200, {"journal": {"older": []}})
        conn.request("logout")
        sent("accounts/logout", signed=True)
        respond(200, {"revoked":True})
        self.assertFalse(conn._token)
        conn.shutdown()

    def test_untrusted_redirect_or_bad_assignment_never_replays_credentials(self):
        from PySide6.QtNetwork import QNetworkReply
        conn = ResearchConnection()
        conn._network = Mock()
        failed = QSignalSpy(conn.disconnected)
        conn.request("login",body={"password":"test-only"})
        reply = conn._network.sendCustomRequest.return_value
        reply.error.return_value = QNetworkReply.NetworkError.NoError
        reply.attribute.return_value = 307
        reply.finished.connect.call_args.args[0]()
        self.assertEqual(failed.at(0), ["protocol"])
        self.assertEqual(conn._network.sendCustomRequest.call_count, 1)
        conn._token = b"x"*43
        conn.request("submit", id="../../admin", body={})
        self.assertEqual(failed.at(1), ["fields"])
        self.assertFalse(conn._token)
        self.assertEqual(conn._network.sendCustomRequest.call_args.args[0].url().path(), "/api/v1/accounts/logout")

    def test_member_client_sends_json_over_real_qt_transport(self):
        from PySide6.QtNetwork import QHostAddress, QTcpServer
        server = QTcpServer()
        self.assertTrue(server.listen(QHostAddress.SpecialAddress.LocalHost, 0))
        conn = ResearchConnection()
        received = QSignalSpy(conn.response)
        traffic = bytearray()
        def accept():
            sock = server.nextPendingConnection()
            def respond():
                traffic.extend(bytes(sock.readAll()))
                if not traffic.endswith(b'{"name": "offline"}'):
                    return
                sock.write(b'HTTP/1.1 202 Accepted\r\nContent-Type: application/json\r\n'
                           b'Content-Length: 17\r\nConnection: close\r\n\r\n{"received":true}')
                sock.disconnectFromHost()
            sock.readyRead.connect(respond)
        server.newConnection.connect(accept)
        with patch("photometry_app.ui.research_connection.BASE", f"http://127.0.0.1:{server.serverPort()}/api/v1/"):
            conn.request("register", body={"name": "offline"})
            self.assertTrue(received.wait(5000))
        self.assertEqual(received.at(0), ["register", {"received": True}])
        self.assertTrue(traffic.startswith(b"POST /api/v1/accounts/register HTTP/1.1"))
        self.assertNotIn(b"Authorization:", traffic)
        conn.shutdown()
        server.close()

    def test_campaign_need_meters_render_only_when_provided_and_refresh_cleanly(self):
        from photometry_app.ui.research_visuals import NeedMeter

        exo = dict(
            campaign("Exoplanet", joined=False),
            permanent=True, members=8, verified=3716, available=83, completed=5807, units=5890,
            my_reports=0, pending=0, followups=0, verified_followups=0,
            engine_version="cast-tess-diff-v1", hardware=["CPU"],
            need_level=3, need_label="High need", need_reason="No active volunteers in the last 48h · 2 priority checks ready",
        )
        comet = dict(
            campaign("Comet", joined=True),
            permanent=True, members=12, verified=4105, available=1579, completed=8914, units=10493,
            my_reports=19, pending=0, followups=0, verified_followups=0,
            engine_version="cast-solar-survey-v1", hardware=["CPU_OR_GPU"],
            need_level=1, need_label="Well covered", need_reason="7 active volunteers in the last 48h · running smoothly",
        )
        plain = dict(
            campaign("Legacy Survey", joined=False),
            members=4, verified=10, available=2, completed=10, units=12,
            my_reports=0, pending=0, followups=0, verified_followups=0,
            engine_version="cast-ztf-deep-v1", hardware=["CPU"],
        )
        self.panel.enable_navigation()
        self.panel.resize(1240, 760)
        self.login(exo, comet, plain)
        self.panel._browse_campaigns("")

        # Campaigns tab rows: titles stay exact PlainText, NeedMeter appears only on campaigns with need_level > 0.
        cards = self.visible_cards()
        by_title = {c.findChild(QLabel, "campaignTitle").text(): c for c in cards}
        self.assertEqual(set(by_title), {"Exoplanet", "Comet", "Legacy Survey"})
        exo_meter = by_title["Exoplanet"].findChild(NeedMeter, "needMeter")
        self.assertIsNotNone(exo_meter)
        self.assertEqual(exo_meter.property("needLevel"), 3)
        self.assertEqual(exo_meter.findChild(QLabel, "needLabel").text(), "High need")
        self.assertEqual(exo_meter.findChild(QLabel, "needLabel").textFormat().name, "PlainText")
        self.assertIn("No active volunteers", exo_meter.toolTip())

        comet_meter = by_title["Comet"].findChild(NeedMeter, "needMeter")
        self.assertIsNotNone(comet_meter)
        self.assertEqual(comet_meter.property("needLevel"), 1)
        self.assertEqual(comet_meter.findChild(QLabel, "needLabel").text(), "Well covered")

        self.assertIsNone(by_title["Legacy Survey"].findChild(NeedMeter, "needMeter"))

        # Overview shelf cards also display NeedMeter and refresh cleanly when need changes.
        self.panel.tabs.setCurrentIndex(0)
        self.app.processEvents()
        overview_meters = [m for m in self.panel.overview.shelf.findChildren(NeedMeter, "needMeter") if m.isVisible()]
        self.assertEqual({m.findChild(QLabel, "needLabel").text() for m in overview_meters}, {"High need", "Well covered"})

        exo_updated = dict(exo, need_level=2, need_label="Needs help", need_reason="2 active volunteers in the last 48h")
        self.panel.refresh.click()
        self.connection.response.emit("catalog", {"campaigns": [exo_updated, comet, plain]})
        self.app.processEvents()
        refreshed = [m for m in self.panel.overview.shelf.findChildren(NeedMeter, "needMeter") if m.isVisible()]
        self.assertEqual({m.findChild(QLabel, "needLabel").text() for m in refreshed}, {"Needs help", "Well covered"})

    def test_server_timeout_and_non_json_5xx_keep_session_and_show_honest_messages(self):
        from PySide6.QtNetwork import QNetworkReply
        conn = ResearchConnection()
        conn._network = Mock()
        conn._token = b"x" * 43
        reply = conn._network.sendCustomRequest.return_value
        reply.bytesAvailable.return_value = 64
        reply.error.return_value = QNetworkReply.NetworkError.NoError
        received = QSignalSpy(conn.response)
        failed = QSignalSpy(conn.disconnected)

        def finish(status, body: bytes):
            reply.attribute.return_value = status
            reply.readAll.return_value = body
            reply.finished.connect.call_args.args[0]()

        cid = str(uuid4())
        # Structured 504 JSON timeout -> server_timeout without disconnecting session.
        conn.request("claim", id=cid, body={})
        finish(504, json.dumps({"detail": "Server request timed out"}).encode())
        self.assertEqual(received.at(0), ["claim", {"error": "server_timeout"}])
        self.assertEqual(failed.count(), 0)

        # Plain-text / HTML nginx 504 gateway timeout -> server_timeout, NOT protocol disconnect.
        conn.request("claim", id=cid, body={})
        finish(504, b"<html><body>504 Gateway Time-out</body></html>")
        self.assertEqual(received.at(1), ["claim", {"error": "server_timeout"}])
        self.assertEqual(failed.count(), 0)

        # Plain-text 500 or HTML 503 -> service, NOT protocol disconnect.
        conn.request("catalog")
        finish(503, b"Service Temporarily Unavailable")
        self.assertEqual(received.at(2), ["catalog", {"error": "service"}])
        self.assertEqual(failed.count(), 0)
        conn.shutdown()

        # Catalog server_timeout preserves session and shows Refresh guidance, never blaming the account.
        self.login(campaign("Exoplanet", joined=True))
        self.panel.refresh.click()
        self.connection.response.emit("catalog", {"error": "server_timeout"})
        self.assertIn("Refresh", self.panel.notice.text())
        self.assertNotIn("account", self.panel.notice.text().lower())
        self.assertFalse(self.connection.closed)

    def test_old_results_reconcile_in_background_and_unblock_start(self):
        from photometry_app.core.research_storage import GB
        from photometry_app.ui import research_panel as panel_mod

        aid1, aid2 = str(uuid4()), str(uuid4())
        did = str(uuid4())
        camp = dict(campaign("Variable Star", joined=True), engine_version="cast-tess-eb-v1")
        sizes = [5 * GB + 1000]

        def fake_reconcile(rows):
            if rows:
                sizes[0] = 500_000_000
                return len(rows)
            return 0

        self.panel._persist = True
        with patch.object(panel_mod, "results_size", side_effect=lambda *a, **k: sizes[0]), \
             patch("photometry_app.ui.research_storage.local_result_ids", return_value=[aid1, aid2]), \
             patch("photometry_app.ui.research_storage.reconcile_history", side_effect=fake_reconcile), \
             patch.object(panel_mod, "RECONCILE_CHUNK", 1):
            self.panel.email.setText("test@example.org")
            self.panel.password.setText("test member password")
            self.panel.submit.click()
            self.connection.response.emit("login", {"name": "Observer", "email": "test@example.org"})
            self.connection.response.emit("catalog", {
                "campaigns": [camp],
                "devices": [{"id": did, "label": "My PC"}],
                "engines": ["cast-tess-eb-v1"],
            })
            # Wait for background scan to queue chunk #1 and send reconcile.
            for _ in range(50):
                self.app.processEvents()
                if self.connection.calls and self.connection.calls[-1][0] == "reconcile":
                    break
                QTest.qWait(10)
            self.assertEqual(self.connection.calls[-1], ("reconcile", {"body": {"assignments": [aid1]}}))
            self.assertTrue(self.panel._pages.isEnabled())

            # Clicking Start while still over the 5 GB limit defers start cleanly instead of failing.
            self.panel.worker.device.setCurrentIndex(0)
            self.panel.worker._start()
            self.assertEqual(self.panel._start_after_reconcile, camp["id"])
            self.assertIn("Clearing confirmed old results", self.panel.notice.text())
            self.assertFalse(self.panel.run.active)

            # Server confirms chunk #1 -> cleanup frees space below 5 GB -> Start launches automatically.
            self.connection.response.emit("reconcile", {"confirmed": [{"id": aid1, "engine_version": "cast-tess-eb-v1"}]})
            for _ in range(80):
                self.app.processEvents()
                if self.panel.run.active:
                    break
                QTest.qWait(10)
            self.assertTrue(self.panel.run.active)
            self.assertEqual(self.panel._start_after_reconcile, "")
            self.assertEqual(self.connection.calls[-1][0], "claim")
            self.panel.run.reset()
            self.panel._pending = ""

            # Chunk #2 failing with 404/service degrades silently with zero error banner.
            self.panel._reconcile_timer.stop()
            self.panel._pump_reconcile()
            self.assertEqual(self.connection.calls[-1], ("reconcile", {"body": {"assignments": [aid2]}}))
            self.connection.response.emit("reconcile", {"error": "service"})
            self.app.processEvents()
            self.assertTrue(self.panel._reconcile_done)
            self.assertEqual(self.panel.notice.text(), "")
