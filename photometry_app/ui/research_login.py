"""One opt-in member sign-in per Windows profile, scoped to the private service."""
import sys


class MemberVault:
    target = "CAst Research Network/cast-research-01/member"

    def __init__(self):
        from win32ctypes.pywin32 import pywintypes, win32cred

        self.api = win32cred
        self.error = pywintypes.error

    def _read(self):
        try:
            return self.api.CredRead(self.target, self.api.CRED_TYPE_GENERIC)
        except self.error as exc:
            if exc.winerror != 1168:  # No such credential
                raise
        return None

    def email(self):
        entry = self._read()
        return entry["UserName"] if entry else ""

    def password(self, email):
        entry = self._read()
        if entry and entry["UserName"] == email:
            return entry["CredentialBlob"].decode("utf-16-le")
        return ""

    def save(self, email, password):
        self.api.CredWrite(dict(Type=self.api.CRED_TYPE_GENERIC, TargetName=self.target,
                                UserName=email, CredentialBlob=password,
                                Persist=self.api.CRED_PERSIST_LOCAL_MACHINE), 0)

    def forget(self, email):
        if self.email() == email:
            self.api.CredDelete(self.target, self.api.CRED_TYPE_GENERIC)


def member_vault():
    if sys.platform == "win32":
        try:
            return MemberVault()
        except (ImportError, OSError):
            pass
    # Never fall back to a settings file or an unverified keyring.
    return None
