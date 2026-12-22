"""Screen capture and vision-model queries."""
import argparse
import base64
import io
import re
import subprocess
import tempfile
import time
from pathlib import Path

from openai import OpenAI
from PIL import Image, ImageDraw

from config import VISION_API_KEY, VISION_BASE_URL, VISION_MAX_WIDTH, VISION_MODEL

TMP = Path(tempfile.gettempdir())
SCREEN_PATH = TMP / "praxis_screen.png"
MARKED_PATH = TMP / "praxis_locate.png"

_client = OpenAI(base_url=VISION_BASE_URL, api_key=VISION_API_KEY, timeout=120)

DESCRIBE_PROMPT = (
    "{question}\n"
    "Answer concisely and only from what is visible on the screen."
)
LOCATE_PROMPT = (
    'Find this UI element in the screenshot: "{target}".\n'
    'Reply with JSON only, no other text. If it is visible, reply '
    '{{"point_2d": [x, y], "label": "<what you found>"}} where x and y are the center '
    'of the element, as integers on a 0 to 1000 scale relative to the image '
    '(0,0 is the top-left corner, 1000,1000 is the bottom-right). '
    'If it is not visible, reply {{"found": false}}.'
)


def capture_screen() -> Image.Image:
    """Screenshot of the whole desktop (all monitors) via gnome-screenshot."""
    SCREEN_PATH.unlink(missing_ok=True)
    p = subprocess.run(["gnome-screenshot", "-f", str(SCREEN_PATH)],
                       capture_output=True, text=True, timeout=15)
    if p.returncode != 0 or not SCREEN_PATH.exists():
        raise RuntimeError(f"Screenshot failed: {(p.stderr or p.stdout).strip()}")
    return Image.open(SCREEN_PATH).convert("RGB")


def _to_data_uri(img: Image.Image) -> str:
    """Downscale (fewer image tokens, faster) and encode as a PNG data URI."""
    if img.width > VISION_MAX_WIDTH:
        h = round(img.height * VISION_MAX_WIDTH / img.width)
        img = img.resize((VISION_MAX_WIDTH, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(img: Image.Image, prompt: str, max_tokens: int = 300) -> str:
    resp = _client.chat.completions.create(
        model=VISION_MODEL, temperature=0, max_tokens=max_tokens,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _to_data_uri(img)}},
            {"type": "text", "text": prompt},
        ]}],
    )
    return (resp.choices[0].message.content or "").strip()


def _clamp(v: float) -> float:
    return max(0.0, min(1000.0, v))


def parse_point(text: str):
    """Extract (x, y) on the 0-1000 scale from the model's reply, or None."""
    t = re.sub(r"```(?:json)?", "", text)
    if re.search(r'"found"\s*:\s*false', t, re.I):
        return None
    num = r"(-?\d+(?:\.\d+)?)"
    m = re.search(rf'"point_2d"\s*:\s*\[\s*{num}\s*,\s*{num}\s*\]', t)
    if m:
        return _clamp(float(m.group(1))), _clamp(float(m.group(2)))
    m = re.search(rf'"bbox_2d"\s*:\s*\[\s*{num}\s*,\s*{num}\s*,\s*{num}\s*,\s*{num}\s*\]', t)
    if m:
        x1, y1, x2, y2 = (float(g) for g in m.groups())
        return _clamp((x1 + x2) / 2), _clamp((y1 + y2) / 2)
    return None


def annotate(img: Image.Image, x: float, y: float, path: Path = MARKED_PATH) -> Path:
    """Save a copy of the screenshot with a red target marker, for human checking."""
    out = img.copy()
    d = ImageDraw.Draw(out)
    px, py = x / 1000 * out.width, y / 1000 * out.height
    r = max(14, out.width // 80)
    d.ellipse((px - r, py - r, px + r, py + r), outline=(255, 0, 0), width=4)
    d.line((px - 2 * r, py, px + 2 * r, py), fill=(255, 0, 0), width=3)
    d.line((px, py - 2 * r, px, py + 2 * r), fill=(255, 0, 0), width=3)
    out.save(path)
    return path


def describe(question: str = "", img: Image.Image | None = None) -> tuple[str, float]:
    question = question.strip() or (
        "Describe what is on the screen: which windows are open, which one is in front, "
        "and what each shows.")
    t0 = time.time()
    img = img or capture_screen()
    text = ask(img, DESCRIBE_PROMPT.format(question=question), max_tokens=400)
    return text, round(time.time() - t0, 1)


def locate(target: str, img: Image.Image | None = None) -> dict:
    t0 = time.time()
    img = img or capture_screen()
    raw = ask(img, LOCATE_PROMPT.format(target=target), max_tokens=120)
    seconds = round(time.time() - t0, 1)
    point = parse_point(raw)
    if point is None:
        return {"found": False, "raw": raw, "seconds": seconds}
    x, y = point
    label = (re.search(r'"label"\s*:\s*"([^"]*)"', raw) or [None, ""])[1]
    annotate(img, x, y)
    return {"found": True, "x": round(x), "y": round(y), "label": label,
            "raw": raw, "seconds": seconds, "image": str(MARKED_PATH)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test the vision model on a live screenshot")
    ap.add_argument("mode", choices=["describe", "locate"])
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--delay", type=int, default=0, help="seconds to wait before capturing")
    a = ap.parse_args()
    for i in range(a.delay, 0, -1):
        print(f"capturing in {i}...", flush=True)
        time.sleep(1)
    t0 = time.time()
    shot = capture_screen()
    print(f"screenshot {shot.size[0]}x{shot.size[1]} captured in {time.time() - t0:.1f}s")
    if a.mode == "describe":
        out, sec = describe(a.text, shot)
        print(f"\n{out}\n\n(vision took {sec}s)")
    else:
        if not a.text:
            ap.error("locate needs a target, for example: locate 'the 5 button'")
        res = locate(a.text, shot)
        print(res)
        if res["found"]:
            print(f"\nOpen {res['image']} and check that the red marker is on the target.")
