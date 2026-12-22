from __future__ import annotations

import os
import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QObject, Signal, QTimer
from PySide6.QtTest import QSignalSpy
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
        self.assertFalse(p.password.isVisible() or p.password.text())
        p.submit.click()
        self.assertEqual(self.connection.calls, [("request_reset", {"body":{"email":"test@example.org"}})])
        self.connection.response.emit("request_reset", {"received": True})
        self.assertIn("administrator", p.notice.text())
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
        self.assertFalse(p.community.nickname)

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
        self.assertIn("approval",p.notice.text())
        self.login()
        self.assertTrue(p.refresh.isVisible())
        self.assertIn("No campaigns",p.results.findChild(QLabel).text())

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

    def test_overview_matches_home_and_preserves_orbit_without_widening_controls(self):
        p = self.panel
        p.enable_navigation()
        p.resize(2556, 1316)
        self.login(campaign("Survey A"), campaign("Survey B"))
        for height in (1316, 850):
            p.resize(2556, height)
            self.app.processEvents()
            self.assertAlmostEqual(p.overview.width(), launcher_content_width(p.width()), delta=20)
            orbit = p.overview.orbit
            target = orbit.drawing_rect()
            self.assertAlmostEqual(target.width() / target.height(), 240 / 170)
            self.assertAlmostEqual(target.center().x(), orbit.width() / 2)
            self.assertAlmostEqual(target.center().y(), orbit.height() / 2)
        p.tabs.setCurrentWidget(p.browse_page)
        first, second = self.visible_cards()
        self.assertLess(first.width(), 700)
        self.assertEqual(first.y(), second.y())
        p.show_worker()
        self.app.processEvents()
        self.assertLess(p.worker.start.width(), 250)
        p.resize(890, 750)
        self.app.processEvents()
        self.assertGreater(p.worker.load.y(), p.worker.config.geometry().bottom())

    def test_wide_layout_bounds_reading_width_and_reflows_without_replacing_cards(self):
        p = self.panel
        p.resize(2556, 1316)
        self.login(campaign("Survey A"), campaign("Survey B"))
        first, second = self.visible_cards()
        self.assertLessEqual(p._pages.width(), 1320)
        self.assertAlmostEqual(p._pages.mapTo(p, p._pages.rect().center()).x(), p.width() / 2, delta=2)
        self.assertEqual(first.y(), second.y())
        self.assertLess(first.geometry().right(), second.x())
        self.assertLess(first.width(), 700)
        p.show_worker()
        self.app.processEvents()
        self.assertGreater(p.worker.load.x(), p.worker.config.geometry().right())
        self.assertLess(p.worker.start.width(), 250)
        p.resize(890, 750)
        self.app.processEvents()
        self.assertGreater(p.worker.load.y(), p.worker.config.geometry().bottom())
        p.tabs.setCurrentWidget(p.browse_page)
        self.app.processEvents()
        self.assertEqual(self.visible_cards(), [first, second])
        self.assertLess(first.geometry().bottom(), second.y())
        self.assertEqual(first.x(), second.x())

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
        self.assertIn("awaiting admin approval",p.notice.text())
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
        self.assertGreater(p.history_page.verticalScrollBar().value(), 0)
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
        self.assertIn("4 / 12",labels(p.results))
        p.tabs.setCurrentIndex(2)
        self.assertIn("15,250 RC",labels(p.history))
        self.assertIn("Night Owl   ·   100 credited runs",labels(p.history))
        p.tabs.setCurrentIndex(3)
        self.assertIn("#2   ·   You",labels(p.community.board))
        p.community.period.setCurrentIndex(1)
        self.app.processEvents()
        self.assertIn("#1   ·   You",labels(p.community.board))
        p._set_attribution("Private Person")
        with patch("photometry_app.ui.research_community.QInputDialog.getText",
                   return_value=("Starwatcher", True)) as prompt:
            click(p.community.board, "Change nickname")
            self.assertEqual(prompt.call_args.kwargs["text"], "Orion")
        self.assertEqual(self.connection.calls[-1],
                         ("community", {"body":{"operation":"publish","name":"Starwatcher"}}))
        self.connection.response.emit("community",dict(saved=True))
        data["people"][0]["name"] = "Starwatcher"
        receive()
        self.assertEqual(p.display_name.text(), "Starwatcher")
        self.assertEqual(p._private_name, "Private Person")
        click(p.community.board,"Use anonymous handle")
        self.assertEqual(self.connection.calls[-1],("community",dict(body=dict(operation="hide"))))
        self.connection.response.emit("community",dict(saved=True))
        self.assertEqual(self.connection.calls[-1],("catalog",{}))
        receive()
        p.tabs.setCurrentIndex(4)
        click(p.community.team_page,"Join")
        self.assertEqual(self.connection.calls[-1],("community",dict(body=dict(operation="join",team=data["teams"][0]["id"]))))
        p.shutdown()
        self.assertFalse(p.community.data)
        self.assertFalse(p._refresh_timer.isActive())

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
