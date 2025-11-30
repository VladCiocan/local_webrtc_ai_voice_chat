import re

_WAKE_RE = re.compile(r"^\s*xenia[\s,.:;!?-]*", re.IGNORECASE)

def apply_wakeword(text: str):
    if not text:
        return False, ""
    m = _WAKE_RE.match(text)
    if not m:
        return False, ""
    return True, text[m.end():].lstrip()
