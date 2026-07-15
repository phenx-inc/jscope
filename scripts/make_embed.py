#!/usr/bin/env python3
"""Bake a frozen, model-free copy of J-Scope for embedding (e.g. a blog <iframe>).

The tool normally answers a live model. This driver opens the real UI in a
headless browser, clicks through every preset, performs the mixer's euro->yen
drag, and then reuses the tool's own **Freeze** to write a standalone page whose
answers are inlined on `window.__JSCOPE_FROZEN__` and whose api() never touches
the network. Because the real UI generates the cache keys and the real model
produces the values, the frozen page is byte-for-byte compatible and every number
in it is one the model actually returned.

Usage (two shells):

    HF_HUB_DISABLE_XET=1 .venv/bin/python server.py                 # shell 1
    .venv/bin/pip install playwright && .venv/bin/playwright install chromium
    .venv/bin/python scripts/make_embed.py --out embed/index.html   # shell 2

A frozen page can only replay what is baked here. The mixer sweep lets its slider
snap to the nearest baked point instead of dead-ending; every other control that
would feed the model a *new* input is disabled in the frozen UI and marked "needs
model", so a reader never hits a dead-end. Keep the driven interactions and the
presets in sync with whatever the frozen UI leaves live.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
import time

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sys.exit("playwright not installed. Run:\n"
             "  .venv/bin/pip install playwright && .venv/bin/playwright install chromium")

# Presets as they render in the UI. Index 0 is the default that auto-runs on load.
PRESETS = ["light it up", "shape it", "break it", "remix it", "erase it", "analogy"]

# The "remix it" mixer bakes a *sweep*, not just the two endpoints, so the frozen
# slider feels live: the page snaps any in-between value to the nearest baked point
# (see nearestFrozen() in the UI). MIX_STEPS points along the signature move (Italy
# down, Japan up) plus MIX_STEPS points sweeping each slider alone, so single-slider
# drags snap cleanly too. Its tracked concepts are Italy, Japan, France -> sliders
# 0, 1, 2. Raise MIX_STEPS for a smoother frozen mixer at the cost of more baking.
MIX_STEPS = 16


def session_size(page) -> int:
    return page.evaluate(
        "() => (typeof SESSION !== 'undefined') ? Object.keys(SESSION).length : -1")


def settle(page, label: str, timeout: float = 30.0) -> int:
    """Wait until SESSION stops growing — all debounced fetches have landed."""
    last, stable_for, t0 = -1, 0, time.time()
    while time.time() - t0 < timeout:
        n = session_size(page)
        if n == -1:
            sys.exit("SESSION is not reachable in page scope — is this the J-Scope UI?")
        if n == last:
            stable_for += 1
            if stable_for >= 4:            # ~1.2s unchanged
                return n
        else:
            stable_for, last = 0, n
        page.wait_for_timeout(300)
    print(f"  ! {label}: settle timed out at {last} cached entries", file=sys.stderr)
    return last


def drive_slider(page, index: int, value: float) -> None:
    """Move a React-controlled range input and fire its onInput."""
    page.evaluate(
        """([i, v]) => {
            const s = document.querySelectorAll('input.slider')[i];
            if (!s) throw new Error('slider ' + i + ' not found');
            const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
            set.call(s, String(v));
            s.dispatchEvent(new Event('input', { bubbles: true }));
        }""",
        [index, value],
    )


def read_sliders(page):
    """Current values of every range input on the page, in DOM order."""
    return page.evaluate(
        "() => Array.from(document.querySelectorAll('input.slider')).map(s => Number(s.value))")


def bake_mixer(page) -> None:
    """Bake a sweep of the 'remix it' mixer so the frozen slider snaps smoothly.

    The tool seeds each slider at that concept's current shadow (Italy high, Japan
    ~0). We sweep the signature move -- Italy down to 0 while Japan rises to 1 --
    then sweep each slider alone across its range, so both the headline drag and any
    single-slider drag land on a real, baked point rather than a dead-end. The last
    range input on the page is the injection bench's alpha slider, not a mixer one.
    """
    rest = read_sliders(page)
    mix_n = len(rest) - 1
    if mix_n < 2:
        print("  ! remix mixer: <2 mixer sliders found, skipping sweep", file=sys.stderr)
        return
    r0, r1 = rest[0], rest[1]

    def set_and_settle(vals: dict, label: str) -> None:
        for i, v in vals.items():
            drive_slider(page, i, round(v, 3))
        settle(page, label)

    # signature move: Italy rest->0 while Japan rest->1 (France stays at its rest)
    for i in range(MIX_STEPS + 1):
        t = i / MIX_STEPS
        set_and_settle({0: r0 * (1 - t), 1: r1 + (1 - r1) * t}, f"mix path t={t:.2f}")
    # each slider alone across 0..2.5, the others returned to their rest
    base = {k: rest[k] for k in range(mix_n)}
    for idx in range(mix_n):
        for j in range(MIX_STEPS + 1):
            set_and_settle({**base, idx: 2.5 * j / MIX_STEPS}, f"mix s{idx}={2.5 * j / MIX_STEPS:.2f}")


def verify(page, out_url: str) -> None:
    """Load the frozen page and confirm every preset replays with no model behind it."""
    page.goto(out_url, wait_until="networkidle")
    page.wait_for_timeout(600)
    for name in PRESETS:
        page.get_by_role("button", name=name, exact=True).first.click()
        page.wait_for_timeout(1200)
        miss = page.get_by_text("no model behind it").count()
        if miss:
            sys.exit(f"FROZEN VERIFY FAILED: preset '{name}' hit an un-baked interaction")
        print(f"  ok  {name}")

    # the mixer must snap to a baked point, not dead-end, at an un-baked value
    page.get_by_role("button", name="remix it", exact=True).first.click()
    page.wait_for_timeout(1200)
    drive_slider(page, 0, 0.37)          # an Italy value between baked points
    page.wait_for_timeout(800)
    if page.get_by_text("no model behind it").count():
        sys.exit("FROZEN VERIFY FAILED: mixer drag hit an un-baked interaction")
    print("  ok  mixer drag snaps to nearest baked point")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7801", help="running J-Scope server")
    ap.add_argument("--out", default="embed/index.html")
    ap.add_argument("--name", default="embed")
    ap.add_argument("--headed", action="store_true", help="watch the browser drive it")
    args = ap.parse_args()

    out = pathlib.Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)
        page = browser.new_page(viewport={"width": 1440, "height": 1700})
        print(f"→ opening {args.url}")
        page.goto(args.url, wait_until="networkidle")

        meta = page.evaluate("() => (typeof SESSION !== 'undefined') && SESSION['/api/meta|null']")
        if not meta:
            sys.exit("no /api/meta in the page — is the server up and serving the UI?")
        if meta.get("mock"):
            sys.exit("server is in --mock mode; a frozen embed must bake REAL numbers. "
                     "Restart the server without --mock.")
        print(f"→ engine looks real (model={meta.get('model')}); baking presets")

        settle(page, PRESETS[0])                       # default preset auto-runs on load
        print(f"  baked  {PRESETS[0]}")
        for name in PRESETS[1:]:
            page.get_by_role("button", name=name, exact=True).first.click()
            settle(page, name)
            if name == "remix it":
                bake_mixer(page)
            print(f"  baked  {name}")

        total = session_size(page)
        print(f"→ {total} interactions cached; freezing")

        # Reuse the tool's own freeze: the server grafts SESSION onto a standalone
        # copy of index.html and returns where it wrote it.
        res = page.evaluate(
            """async (name) => {
                const r = await fetch('/api/freeze', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name, entries: SESSION }),
                });
                if (!r.ok) throw new Error('freeze failed: ' + r.status);
                return await r.json();
            }""",
            args.name,
        )
        frozen = pathlib.Path(res["path"])
        shutil.copyfile(frozen, out)
        print(f"→ wrote {out} ({res['entries']} entries, {out.stat().st_size} bytes)")

        print("→ verifying the frozen page replays with no network")
        verify(page, out.as_uri())
        browser.close()

    print(f"\n✓ embed ready: {out}\n  open it directly, or drop it in an <iframe>.")


if __name__ == "__main__":
    main()
