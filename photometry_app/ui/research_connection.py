"""One member session over HTTPS. Never replay an unconfirmed write."""
from __future__ import annotations

import json
import re
from uuid import UUID

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

BASE = "https://research.ogetay.com/api/v1/"
ERRORS = {
    "Invalid or expired code": "reset_code",
    "Sign in again": "expired",
    "Invalid credentials or login unavailable": "credentials",
    "Application pending": "pending",
    "Invalid request fields": "fields",
    "Unknown campaign": "unavailable",
    "Campaign is not accepting members": "unavailable",
    "Please try again later": "limited",
    "Campaign is not distributing work": "unavailable",
    "Join and register a device first": "unavailable",
    "Device limit reached": "device_limit",
    "Device label already registered": "duplicate",
    "Device has work in another campaign": "busy",
    "Lease expired or released": "lease",
    "No active lease": "lease",
    "Unsupported engine": "engine",
    "Invalid result summary": "report",
    "Name unavailable": "name_taken",
    "Invalid community name": "community_name",
    "Refresh team membership": "team_changed",
    "Server request timed out": "server_timeout",
    "Service temporarily unavailable": "service",
    "Database unavailable": "service",
}

_ROUTES = {
    "register": ("POST", "accounts/register"),
    "login": ("POST", "accounts/login"),
    "request_reset": ("POST", "accounts/request-reset"),
    "reset": ("POST", "accounts/reset"),
    "logout": ("POST", "accounts/logout"),
    "me": ("GET", "accounts/me"),
    "attribution": ("PATCH", "accounts/attribution"),
    "catalog": ("GET", "work/catalog"),
    "device": ("POST", "work/devices"),
    "community": ("POST", "work/community"),
    "reconcile": ("POST", "work/reconcile"),
    "join": ("POST", "work/campaigns/{id}/join"),
    "leave": ("POST", "work/campaigns/{id}/leave"),
    "claim": ("POST", "work/claim/{id}"),
    "release": ("POST", "work/assignments/{id}/release"),
    "submit": ("POST", "work/assignments/{id}/submit"),
}
_PUBLIC = {"login", "register", "request_reset", "reset"}


def _request(action, target, token):
    method, path = _ROUTES[action]
    if action == "catalog" and target:
        path += "/before/{id}"
    if "{id}" in path:
        path = path.format(id=UUID(target))
    req = QNetworkRequest(QUrl(BASE + path))
    req.setAttribute(QNetworkRequest.Attribute.RedirectPolicyAttribute,
                     QNetworkRequest.RedirectPolicy.ManualRedirectPolicy)
    req.setRawHeader(b"Content-Type", b"application/json")
    req.setRawHeader(b"Accept", b"application/json")
    if action == "catalog":
        req.setRawHeader(b"X-CAst-Campaigns", b"1")
    if action not in _PUBLIC:
        req.setRawHeader(b"Authorization", b"Bearer " + token)
    return req, method.encode("ascii")


class ResearchConnection(QObject):
    response = Signal(str, dict)
    disconnected = Signal(str)
    _MAX_REPLY = 2 * 1024 * 1024

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._network = QNetworkAccessManager(self)
        self._token = b""
        self._reply = None
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(lambda: self._fail("timeout"))

    def request(self, action: str, **fields) -> None:
        if self._reply is not None:
            raise RuntimeError("A member request is already in progress")
        if action not in _PUBLIC and not self._token:
            self._fail("expired")
            return
        try:
            target = fields.get("id", "")
            req, method = _request(action, target, self._token)
            data = json.dumps(fields["body"], allow_nan=False).encode("ascii") if "body" in fields else b""
            if len(data) > (1048576 if action == "submit" else 16384):
                raise ValueError()
        except (ValueError, KeyError, AttributeError, TypeError):
            self._fail("fields")
            return
        self._timer.start(60_000 if action == "submit" else 24_000)
        reply = self._network.sendCustomRequest(req, method, data)
        self._reply = reply
        reply.setReadBufferSize(self._MAX_REPLY + 1)
        reply.readyRead.connect(self._check_size)
        reply.finished.connect(lambda: self._finish(reply, action, target))

    def _check_size(self):
        if self._reply and self._reply.bytesAvailable() > self._MAX_REPLY:
            self._fail("protocol")

    def _finish(self, reply, action, target):
        reply.deleteLater()
        if reply is not self._reply:
            return
        self._timer.stop()
        self._reply = None
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if not status or (status < 400 and reply.error() != QNetworkReply.NetworkError.NoError):
            self._fail("lost" if self._token else "connect")
            return
        if status == 429:
            if action == "me":
                self.shutdown()
            self.response.emit("login" if action == "me" else action, {"error": "limited"})
            return
        if 300 <= status < 400 or reply.bytesAvailable() > self._MAX_REPLY:
            self._fail("protocol")
            return
        raw = bytes(reply.readAll())
        if status >= 500:
            error = "server_timeout" if status == 504 else "service"
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict) and payload.get("detail") in ERRORS:
                    error = ERRORS[payload["detail"]]
            except (TypeError, ValueError, RecursionError):
                pass
            if action == "me":
                self._fail(error)
                return
            self.response.emit(action, {"error": error})
            return
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError()
            if status >= 400:
                error = ERRORS.get(payload.get("detail"), "service")
                if error == "expired" or action == "me":
                    self._fail("expired" if status == 401 else "service")
                    return
                payload = {"error": error}
            elif action == "login":
                token = payload["access_token"]
                if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
                    raise ValueError()
                self._token = token.encode("ascii")
                self.request("me")
                return
            elif action == "me":
                action = "login"
                payload = dict(name=payload["display_name"], full_name=payload["full_name"], email=payload["email"])
            elif action == "logout":
                self._token = b""
                payload = {"signed_out": True}
            elif action in ("join", "leave"):
                payload = {"id": target, "joined": payload["joined"]}
        except (TypeError, KeyError, ValueError, RecursionError):
            self._fail("protocol")
            return
        self.response.emit(action, payload)

    def _fail(self, reason: str) -> None:
        self.shutdown()
        self.disconnected.emit(reason)

    def shutdown(self) -> None:
        self._timer.stop()
        reply, self._reply = self._reply, None
        if reply is not None:
            reply.abort()
        # Best effort on close. The server also expires abandoned sessions.
        if self._token:
            req, method = _request("logout", "", self._token)
            self._token = b""
            req.setTransferTimeout(3500)
            revoke = self._network.sendCustomRequest(req, method, b"")
            revoke.finished.connect(revoke.deleteLater)
