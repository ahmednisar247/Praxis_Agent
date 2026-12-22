"""Virtual keyboard and pointer (Linux uinput) for desktop control on Wayland.

The pointer is an absolute device, like a USB tablet. Positions are given on a
0-1000 scale across the whole desktop, the same scale the vision model uses.
"""
import re
import time

from evdev import AbsInfo, UInput
from evdev import ecodes as e

ABS_MAX = 32767
KEY_DELAY = 0.02

SETUP_HINT = ("Give your user access to /dev/uinput (see the setup steps), then log out and "
              "back in, or start the agent with: sg uinput -c 'python -m agent.cli'")

_PLAIN = {c: getattr(e, f"KEY_{c.upper()}") for c in "abcdefghijklmnopqrstuvwxyz0123456789"}
_PLAIN.update({
    " ": e.KEY_SPACE, "\n": e.KEY_ENTER, "\t": e.KEY_TAB, "-": e.KEY_MINUS, "=": e.KEY_EQUAL,
    "[": e.KEY_LEFTBRACE, "]": e.KEY_RIGHTBRACE, "\\": e.KEY_BACKSLASH, ";": e.KEY_SEMICOLON,
    "'": e.KEY_APOSTROPHE, "`": e.KEY_GRAVE, ",": e.KEY_COMMA, ".": e.KEY_DOT, "/": e.KEY_SLASH,
})
_SHIFTED = {
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "*": "8", "(": "9",
    ")": "0", "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\", ":": ";", '"': "'", "~": "`",
    "<": ",", ">": ".", "?": "/",
}
_NAMED = {
    "enter": e.KEY_ENTER, "return": e.KEY_ENTER, "esc": e.KEY_ESC, "escape": e.KEY_ESC,
    "tab": e.KEY_TAB, "space": e.KEY_SPACE, "backspace": e.KEY_BACKSPACE,
    "delete": e.KEY_DELETE, "del": e.KEY_DELETE, "insert": e.KEY_INSERT,
    "up": e.KEY_UP, "down": e.KEY_DOWN, "left": e.KEY_LEFT, "right": e.KEY_RIGHT,
    "home": e.KEY_HOME, "end": e.KEY_END, "pageup": e.KEY_PAGEUP, "pagedown": e.KEY_PAGEDOWN,
    **{f"f{i}": getattr(e, f"KEY_F{i}") for i in range(1, 13)},
}
_MODS = {
    "ctrl": e.KEY_LEFTCTRL, "control": e.KEY_LEFTCTRL, "shift": e.KEY_LEFTSHIFT,
    "alt": e.KEY_LEFTALT, "super": e.KEY_LEFTMETA, "win": e.KEY_LEFTMETA, "meta": e.KEY_LEFTMETA,
}
_BUTTONS = {"left": e.BTN_LEFT, "right": e.BTN_RIGHT, "middle": e.BTN_MIDDLE}

_kbd = None
_ptr = None


def _open(caps: dict, name: str) -> UInput:
    try:
        ui = UInput(caps, name=name)
    except OSError as exc:
        raise RuntimeError(f"Cannot open /dev/uinput ({exc}). {SETUP_HINT}") from exc
    time.sleep(1.0)  # let the desktop register the new device before the first event
    return ui


def _keyboard() -> UInput:
    global _kbd
    if _kbd is None:
        keys = sorted(set(_PLAIN.values()) | set(_NAMED.values()) | set(_MODS.values()))
        _kbd = _open({e.EV_KEY: keys}, "praxis-virtual-keyboard")
    return _kbd


def _pointer() -> UInput:
    global _ptr
    if _ptr is None:
        info = AbsInfo(0, 0, ABS_MAX, 0, 0, 0)
        caps = {
            e.EV_KEY: list(_BUTTONS.values()),
            e.EV_ABS: [(e.ABS_X, info), (e.ABS_Y, info)],
            e.EV_REL: [e.REL_WHEEL],
        }
        _ptr = _open(caps, "praxis-virtual-pointer")
    return _ptr


def _tap(kbd: UInput, code: int, mods: tuple = ()) -> None:
    try:
        for m in mods:
            kbd.write(e.EV_KEY, m, 1)
        kbd.syn()
        kbd.write(e.EV_KEY, code, 1)
        kbd.syn()
        kbd.write(e.EV_KEY, code, 0)
        kbd.syn()
    finally:
        for m in reversed(mods):
            kbd.write(e.EV_KEY, m, 0)
        kbd.syn()
    time.sleep(KEY_DELAY)


def _char_keys(ch: str) -> tuple[int, bool]:
    """(keycode, needs_shift) for one character on a US keyboard layout."""
    if ch in _PLAIN:
        return _PLAIN[ch], False
    if ch.isupper() and ch.lower() in _PLAIN:
        return _PLAIN[ch.lower()], True
    if ch in _SHIFTED:
        return _PLAIN[_SHIFTED[ch]], True
    raise ValueError(f"Cannot type {ch!r}: only US-layout ASCII is supported. "
                     "For other text, write it to the clipboard and press ctrl+v.")


def resolve_combo(keys: str) -> tuple[int, tuple]:
    """Parse 'ctrl+shift+t' into (keycode, modifier keycodes)."""
    parts = [p.strip().lower() for p in keys.split("+") if p.strip()]
    if not parts:
        raise ValueError("empty key combination")
    *mod_names, key_name = parts
    mods = []
    for m in mod_names:
        if m not in _MODS:
            raise ValueError(f"unknown modifier '{m}' (use ctrl, shift, alt or super)")
        mods.append(_MODS[m])
    if key_name in _NAMED:
        code = _NAMED[key_name]
    elif len(key_name) == 1 and key_name in _PLAIN:
        code = _PLAIN[key_name]
    elif key_name in _MODS:
        code = _MODS[key_name]
    else:
        raise ValueError(f"unknown key '{key_name}'")
    if "ctrl" in mod_names and "alt" in mod_names and (
            key_name in ("delete", "del", "backspace") or re.fullmatch(r"f\d+", key_name)):
        raise ValueError("blocked key combination")
    return code, tuple(mods)


def type_text(text: str) -> int:
    pairs = [_char_keys(ch) for ch in text]  # validate everything before typing anything
    kbd = _keyboard()
    for code, shift in pairs:
        _tap(kbd, code, (e.KEY_LEFTSHIFT,) if shift else ())
    return len(pairs)


def press_keys(keys: str) -> None:
    code, mods = resolve_combo(keys)
    _tap(_keyboard(), code, mods)


def _abs(v: float) -> int:
    return round(max(0.0, min(1000.0, float(v))) / 1000 * ABS_MAX)


def move_to(x: float, y: float) -> None:
    p = _pointer()
    p.write(e.EV_ABS, e.ABS_X, _abs(x))
    p.write(e.EV_ABS, e.ABS_Y, _abs(y))
    p.syn()
    time.sleep(0.15)


def click(x: float, y: float, button: str = "left", double: bool = False) -> None:
    if button not in _BUTTONS:
        raise ValueError("button must be left, right or middle")
    move_to(x, y)
    p = _pointer()
    for _ in range(2 if double else 1):
        p.write(e.EV_KEY, _BUTTONS[button], 1)
        p.syn()
        time.sleep(0.05)
        p.write(e.EV_KEY, _BUTTONS[button], 0)
        p.syn()
        time.sleep(0.08)


def scroll(direction: str, clicks: int = 3, x: float | None = None, y: float | None = None) -> None:
    if direction not in ("up", "down"):
        raise ValueError("direction must be up or down")
    if x is not None and y is not None:
        move_to(x, y)
    p = _pointer()
    for _ in range(max(1, min(int(clicks), 20))):
        p.write(e.EV_REL, e.REL_WHEEL, 1 if direction == "up" else -1)
        p.syn()
        time.sleep(0.05)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Test the virtual keyboard and pointer")
    ap.add_argument("--delay", type=int, default=0, help="seconds to wait first")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("move")
    m.add_argument("x", type=float)
    m.add_argument("y", type=float)
    c = sub.add_parser("click")
    c.add_argument("x", type=float)
    c.add_argument("y", type=float)
    sub.add_parser("type").add_argument("text")
    sub.add_parser("key").add_argument("keys")
    a = ap.parse_args()
    for i in range(a.delay, 0, -1):
        print(f"acting in {i}...", flush=True)
        time.sleep(1)
    if a.cmd == "move":
        move_to(a.x, a.y)
    elif a.cmd == "click":
        click(a.x, a.y)
    elif a.cmd == "type":
        type_text(a.text)
    else:
        press_keys(a.keys)
    print("done")
