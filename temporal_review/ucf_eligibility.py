"""Check UCF101 group identity, source defects and exact pixel overlap before scoring.

The input roster and archive inventory must be pinned externally. This module
opens neither the archive nor a model. Never substitute a different clip.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import re
import struct

from . import ucf_engineering as uc
from .ucf_engineering import require

QUOTAS = {"train": 14, "selection": 3, "engineering": 1, "evaluation": 7}
RATES = {"25/1", "30000/1001"}
KEYS = ("avi_sha", "clip_sha", "hist_sha", "tail_sha", "future_sha")


@dataclass(frozen=True)
class Pick:
    action: str
    group: int
    role: str
    member: uc.Member


def join_roster(rows, inventory, limit):
    """Join the locked, one-per-group study CSV to exact RAR member ranges."""
    chosen = {}
    for r in inventory:
        require(r["representative"] in ("True", "False"), "representative flag")
        if r["representative"] == "True":
            require(r["name"] not in chosen and r["directory"] == "False", "duplicate or directory")
            chosen[r["name"]] = r
    seen, counts, picks = set(), defaultdict(Counter), []
    for row in rows:
        action, g, role = row["action"], int(row["group"]), row["role"]
        name = "UCF-101/" + row["representative"]
        require(role in QUOTAS and 1 <= g <= 25 and (action, g) not in seen, "group or role")
        # One official directory/filename pair differs in case. Keep the actual bytes.
        stem = "HandStandPushups" if action == "HandstandPushups" else action
        require(re.fullmatch(r"[a-zA-Z0-9]+", action) and re.fullmatch(
            f"UCF-101/{action}/v_{stem}_g{g:02d}_c[0-9]{{2}}[.]avi", name), "group path")
        require(name in chosen, "missing representative")
        r = chosen.pop(name)
        require((r["action"], r["group"], r["role"]) == (action, str(g), role), "role mismatch")
        m = uc.Member(name, int(r["offset"]), int(r["header_size"]), int(r["packed"]),
                      int(r["unpacked"]), r["stored_crc32"], int(r["method"]))
        m.check(limit)
        picks.append(Pick(action, g, role, m))
        seen.add((action, g))
        counts[action][role] += 1
    require(not chosen and len(counts) == 101 and all(c == QUOTAS for c in counts.values()),
            "incomplete roster")
    picks.sort(key=lambda z: z.member.offset)
    end = 0
    for p in picks:
        require(p.member.offset >= end, "overlap")
        end = p.member.offset + p.member.hsize + p.member.packed
    return picks


def timeline(count, ticks):
    """Only classify missing frames when the full span and all gaps agree."""
    require(type(count) is int and count >= 20 and 0 < len(ticks) <= count, "count")
    require(all(type(t) is int for t in ticks), "time unit")
    gaps = []
    for i, (x, y) in enumerate(zip(ticks, ticks[1:]), 1):
        require(y > x, "nonmonotonic")
        if y > x + 1:
            gaps.append([i, y - x])
    require(ticks[-1] - ticks[0] + 1 == count, "unexplained frame discrepancy")
    require(sum(d-1 for _, d in gaps) == count-len(ticks), "unexplained gaps")
    return gaps


def check_index(avi, n):
    """Verify the AVI video index against chunk boundaries and payloads."""
    blocks = list(uc.riff_chunks(memoryview(avi)[12:]))
    [idx] = [b for k, b in blocks if k == b'idx1']
    [raw] = [b for k, b in blocks if k == b'LIST' and b[:4] == b'movi']
    entries = [(k, off, size) for k, _, off, size in struct.iter_unpack('<4sIII', idx)
               if k in (b'00dc', b'00db')]
    packets = [(k, b) for k, b in uc.riff_chunks(raw[4:]) if k in (b'00dc', b'00db')]
    require(len(entries) == len(packets) == n, "packet counts")
    last = 3
    for (kind, off, size), (k, packet) in zip(entries, packets):
        require(off > last and kind == k and size == len(packet) and raw[off:off+4] == k
                and raw[off+8:off+8+size] == packet, "packet index")
        last = off


def inspect(avi, ffmpeg, deadline):
    """Use native frame timestamps first. Only eligible clips reach the two crop paths."""
    n, codec, start, rate, scale, usec = uc.metadata(avi)
    check_index(avi, n)
    args = [ffmpeg, '-nostdin', '-hide_banner', '-nostats', '-xerror', '-threads', '1',
            '-filter_threads', '1', '-loglevel', 'info', '-protocol_whitelist', 'pipe',
            '-f', 'avi', '-i', 'pipe:0', '-map', '0:v:0', '-an', '-sn', '-dn',
            '-vf', 'showinfo', '-fps_mode', 'passthrough', '-f', 'null', '-']
    _, log = uc.pipe(args, avi, deadline)
    bases = re.findall(r'showinfo[^\]]*\]\s+config in time_base:\s*(\d+)/(\d+)', log)
    require(bases == [(str(scale), str(rate))], "time base")
    decoded = re.findall(r'showinfo[^\]]*\]\s+n:\s*(\d+)\s+pts:\s*(-?\d+).*?fmt:(\S+).*?\bs:(\d+x\d+)', log)
    require(all(int(k) == i and fmt == 'yuv420p' and size == '320x240'
                for i, (k, _, fmt, size) in enumerate(decoded)), "geometry")
    ticks = [int(row[1]) for row in decoded]
    gaps = timeline(n, ticks)
    result = dict(avi_sha=uc.digest(avi), fps=f"{rate}/{scale}", codec=codec, usec=usec,
                  declared=n, decoded=len(ticks), gaps=gaps, tick0=ticks[0], start=start)
    if gaps:
        return dict(result, eligible=False, reason="source_pts_gap")
    history, target, seal = uc.process(avi, ffmpeg, deadline)
    require(seal["frames"] == n and abs(seal["pts0"]-ticks[0]*scale/rate) < 0.0002
            and seal["avi_sha"] == result["avi_sha"], "inconsistent reads")
    require(history.shape == target.shape == (10, 1, 64, 64)
            and uc.digest(history[8:].copy()) == seal["tail_sha"], "history")
    return dict(result, **{k: seal[k] for k in KEYS[1:]}, lo=seal["lo"], eligible=True)


def audit(picks, records):
    """All predeclared groups stay in the denominator, including engineering exclusions."""
    todo = {p.member.name: p for p in picks}
    require(len(todo) == len(picks) and len(picks) > 0, "duplicate pick")
    counts, rates = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    previous, collisions = {}, []
    for row in records:
        name = row["name"]
        require(name in todo, "unexpected or repeated record")
        p = todo.pop(name)
        require(row["crc"] == p.member.crc and row["role"] == p.role, "CRC or role")
        ok = row["eligible"]
        require(type(ok) is bool and row["fps"] in RATES, "invalid outcome")
        n, k, gaps = row["declared"], row["decoded"], row["gaps"]
        require(type(n) is int and type(k) is int and n >= 20 and 0 < k <= n
                and type(gaps) is list, "frame counts")
        if ok:
            require(n == k and not gaps and row["lo"] == (n-20)//2, "invalid window")
        else:
            require(row["reason"] == "source_pts_gap" and gaps
                    and all(type(i) is int and type(d) is int and 0 < i < k and d > 1 for i, d in gaps)
                    and [i for i, _ in gaps] == sorted({i for i, _ in gaps})
                    and sum(d-1 for _, d in gaps) == n-k
                    and all(key not in row for key in KEYS[1:]), "unsupported exclusion")
        for bucket in (counts[p.action, p.role], rates[p.role, row["fps"]]):
            bucket[0] += 1
            bucket[1] += int(ok)
        for key in (KEYS if ok else KEYS[:1]):
            sig = row[key]
            require(type(sig) is str and re.fullmatch("[a-f0-9]{64}", sig), "digest")
            other = previous.setdefault(sig, (name, key))
            if other[0] != name:
                collisions.append([*other, name, key])
    require(not todo, "missing records")
    missing = sorted((a, r) for (a, r), (_, k) in counts.items() if not k and r != "engineering")
    single = sorted(a for (a, r), (_, k) in counts.items() if k == 1 and r == "evaluation")
    status = ("hold_overlap" if collisions else "hold_missing" if missing
              else "descriptive_only" if single else "eligible")
    return dict(status=status, collisions=collisions, missing=missing, single=single,
                counts=[[a, r, *counts[a, r]] for a, r in sorted(counts)],
                rates=[[r, f, *rates[r, f]] for r, f in sorted(rates)])
