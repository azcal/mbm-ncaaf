"""
Board delivery to Discord.

Rendering notes, because the obvious approach breaks.

**Entries arrive as multi-line strings.** A board row and its live-entry notes are joined
with newlines before they reach here, so `lines` is a list of blocks, not a list of lines.
Anything that wraps an entry in single backticks produces a code span containing newlines,
which Discord cannot render: the backtick shows up literally and the block collapses. Every
entry is split into real lines first.

**Alignment needs monospace, structure needs markdown.** One big code fence keeps the columns
lined up and reads badly on a phone, where it will not wrap. So the price sits in a short
inline code span, the game and the pick are bold, and live-entry notes use subtext. Short
lines, no horizontal scroll.

**Game first, then the instruction.** A row reads as the fixture, then what to do about it.
Leading with the pick puts the team name twice in two lines and reads backwards to anyone who
is not already holding the context.

Anything unrecognised passes through rather than being dropped, so a format change degrades
instead of silently vanishing.

**Mentions only work in `content`.** Discord does not parse pings inside an embed, so an
`@everyone` in the description renders as plain text and notifies nobody. It goes in the
top-level `content` field with an explicit `allowed_mentions`, and only on the first embed of
a board so a long slate does not ping three times.

Set in the workflow:
    DISCORD_WEBHOOK   channel webhook URL
    DISCORD_MENTION   optional. "@everyone", "@here", or "<@&ROLE_ID>" for a role.
                      Unset means no ping.

No webhook means nothing is sent, and the board still runs and grades.
"""
import os, re, requests

VERSION = "2026-08-20"

GREEN = 0x2E8B57      # normal board
GREY = 0x8A8A8A       # calibration window, predictions only
RED = 0xC0392B        # tripwire

DISCORD_LIMIT = 3800  # embed description cap is 4096; leave room

# "2026-07-31  SEA @ ATL   ATL   find 1.32 / -312 or better"
BOARD = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+(.+?)\s{2,}(\S.*?)\s+find\s+(.+?)\s+or better\s*$")
# "2026-09-13  NO @ DET   DET -4.5   win 67.5%"
# "2026-09-13  NYJ @ TEN  NYJ +3.5   cover 57.5%"
# A forecast row: the model's own line and the probability behind it, with no price and no
# instruction. Must be tried BEFORE header, which matches any date followed by two spaces
# and would swallow it. board is tried first and cannot collide, since it requires the
# "find ... or better" trailer this row deliberately does not have.
FORECAST = re.compile(
    r"^(\d{4}-\d{2}-\d{2})\s+(.+?)\s{2,}(\S.*?)\s{2,}(win|cover)\s+([\d.]+%)\s*$")
# "      note: week 1 calibration, forward test until Week 5"
# Without this the tag falls through to the raw handler and renders as an inline code span,
# which reads as though the text were code. Subtext is what it is.
NOTE = re.compile(r"^\s+note:\s*(.+)$")
# "2026-10-22  Anthony Edwards  MIN vs DEN  forecast 33"  and the MMA fight header
HEADER = re.compile(r"^(\d{4}-\d{2}-\d{2})\s{2,}(.+)$")
# indented rows carrying a probability and a price: the props ladder and the MMA markets
#   "    over  29.5   62.6%  find 1.68 / -147 or better"
#   "  both           34.3%  find 3.06 / +206 or better   [indep 3.16, +8%]"
ROW = re.compile(r"^\s+(.+?)\s+([\d.]+%)\s+find\s+(.+?)\s+or better\s*(\[[^\]]*\])?\s*$")
# "      or live 1.69-1.91 (-145 to -110) after Q1 if down 5-9"
LIVE = re.compile(r"^\s+or live\s+([\d.]+)-([\d.]+)\s+\((.+?)\)\s+after\s+(\S+)\s+if\s+(.+)$")
LIVE_ANY = re.compile(r"^\s+or (live .+)$")
# "      changed: price was 1.55"  /  "      new: not on the last board"
# The delta gate emits these on their own line. Appending a marker to the end of a board
# row instead would put a second bracket after "or better", which BOARD and ROW both
# reject, and the row would fall through to the raw handler.
# withdrawn included so a fixture dropping off the card renders as subtext
# alongside the other change notes rather than as a stray code span.
CHANGE = re.compile(r"^\s+(changed|new|withdrawn):\s*(.+)$")


def _flatten(lines):
    """Entries can be multi-line blocks. Split them into real lines."""
    return [ln.rstrip() for raw in lines for ln in str(raw).split("\n")]


import datetime as _dtm

# Every matchup title on Discord says which day the game is on (2026-12-04). The date at the
# start of a board row is not shown in the embed, so without this a Saturday game and a
# Tuesday game looked the same. The weekday comes from that date and is added here, in the
# one place every board passes through, unless the runner already put a day in the title
# (NBA, NHL and NFL tag theirs, and soccer and CS2 tag theirs in local time because their
# row dates are UTC).
_DAY_TAG = re.compile(r"\((Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b[^)]*\)"
                      r"|\b(Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b"
                      r"|\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun) [A-Z][a-z]{2} \d")


def _with_day(date_s, title):
    title = title.strip()
    if _DAY_TAG.search(title):
        return title
    try:
        return f"{title} ({_dtm.date.fromisoformat(date_s.strip()):%a})"
    except (ValueError, AttributeError):
        return title

def _render(lines):
    out, prev_blank = [], True
    for ln in _flatten(lines):
        if not ln.strip():
            if not prev_blank:
                out.append("")
                prev_blank = True
            continue
        prev_blank = False
        m = BOARD.match(ln)
        if m:
            d_, game, pick, price = m.groups()
            if out and out[-1] != "":
                out.append("")
            out.append(f"**{_with_day(d_, game)}**")
            sides = [x.strip() for x in pick.split(" / ")] if " / " in pick else [pick.strip()]
            for j, side in enumerate(sides):
                lead = "Back" if j == 0 else "Or"
                out.append(f"{lead} **{side}** at `{price.strip()}` or better")
            continue
        m = FORECAST.match(ln)
        if m:
            d_, game, pick, verb, pct = m.groups()
            if out and out[-1] != "":
                out.append("")
            out.append(f"**{_with_day(d_, game)}**")
            # Branch on the verb, not on any extra field. "cover" is a rule pick and stands
            # alone; "win" is the model's own line and says so.
            if verb == "cover":
                out.append(f"**{pick.strip()}** covers **{pct}**")
            else:
                out.append(f"Model line **{pick.strip()}** \u00b7 wins outright **{pct}**")
            continue
        m = HEADER.match(ln)
        if m:
            if out and out[-1] != "":
                out.append("")
            out.append(f"**{_with_day(m.group(1), m.group(2))}**")
            continue
        m = ROW.match(ln)
        if m:
            label, pct, price, note = m.groups()
            tail = f"  -# {note}" if note else ""
            out.append(f"{label.strip()}  **{pct}**  ·  `{price}` or better{tail}")
            continue
        m = LIVE.match(ln)
        if m:
            lo, hi, am, cp, cond = m.groups()
            out.append(f"-# If {cond} after {cp}, back live at `{lo}` to `{hi}` ({am})")
            continue
        m = LIVE_ANY.match(ln)
        if m:
            out.append(f"-# or {m.group(1)}")
            continue
        m = NOTE.match(ln)
        if m:
            out.append(f"-# {m.group(1)}")
            continue
        m = CHANGE.match(ln)
        if m:
            out.append(f"-# {m.group(1)}: {m.group(2)}")
            continue
        if ln.strip().startswith("TRIPWIRE"):
            out.append(f"**{ln.strip()}**")
            continue
        out.append(f"`{ln.strip()}`" if ln.startswith(" ") else ln.strip())
    while out and out[-1] == "":
        out.pop()
    return out


def _chunks(lines, limit):
    out, cur, n = [], [], 0
    for ln in lines:
        if n + len(ln) + 1 > limit and cur:
            out.append(cur)
            cur, n = [], 0
        cur.append(ln)
        n += len(ln) + 1
    if cur:
        out.append(cur)
    return out


def _discord(url, title, lines, footer, color):
    body = _render(lines)
    if not body and not footer:
        print("discord: nothing to render after formatting, not posting")
        return
    parts = _chunks(body, DISCORD_LIMIT) or [[]]
    for i, part in enumerate(parts):
        desc = "\n".join(part).strip()
        embed = {"color": color, "description": desc or "\u200b"}
        if title:
            embed["title"] = title if i == 0 else f"{title} (cont.)"
        if footer and i == len(parts) - 1:
            embed["footer"] = {"text": footer}
        payload = {"embeds": [embed]}
        mention = os.environ.get("DISCORD_MENTION", "").strip()
        if mention and i == 0:
            payload["content"] = mention
            payload["allowed_mentions"] = {"parse": ["everyone", "roles", "users"]}
        try:
            r = requests.post(url, json=payload, timeout=20)
        except Exception as ex:
            print(f"discord post error: {type(ex).__name__}: {ex}")
            return
        if r.status_code >= 300:
            print(f"discord post failed: HTTP {r.status_code} {r.text[:200]}")
            print(f"  description was {len(desc)} chars, part {i+1} of {len(parts)}")
            return
    print(f"discord: posted {len(body)} lines in {len(parts)} embed(s)")


def send(title, lines, footer=None, color=GREEN):
    """Deliver a board. `lines` may contain multi-line entries; they get split."""
    if not lines and not footer:
        print("notify: nothing to send")
        return
    url = os.environ.get("DISCORD_WEBHOOK")
    if not url:
        print("no notifier configured, board not sent")
        return
    _discord(url, title, lines, footer, color)
