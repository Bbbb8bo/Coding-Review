"""Read an explicitly approved RAR4 byte interval and verify one UCF101 clip in RAM.

No extraction to disk, directory traversal by a decompressor, or automatic retries.
This check uses FFmpeg 9 via pipes and a local libarchive library via memory.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import ctypes
import ctypes.util
import shutil
from time import monotonic
import zlib
import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def resolve_archive_library(candidate=None):
    """Resolve and load libarchive without changing the system."""
    if candidate:
        path = Path(candidate)
        require(path.is_file() and not path.is_symlink(), 'libarchive path')
        found = str(path)
    else:
        found = ctypes.util.find_library('archive')
        require(found is not None, 'libarchive unavailable')
    try:
        ctypes.CDLL(found)
    except (OSError, TypeError):
        raise ValueError('libarchive unavailable')
    return found


def resolve_ffmpeg(candidate=None):
    """Resolve an existing ffmpeg executable. Network installation is forbidden."""
    found = str(candidate) if candidate else shutil.which('ffmpeg')
    require(found is not None and Path(found).exists() and not Path(found).is_dir(),
            'ffmpeg unavailable')
    return found


def digest(data):
    return hashlib.sha256(data).hexdigest()


def block(kind, flags, extra):
    data = struct.pack('<BHH', kind, flags, 7 + len(extra)) + extra
    return struct.pack('<H', zlib.crc32(data) & 65535) + data


MAGIC = b'Rar!\x1a\x07\x00'
SINGLE = MAGIC + block(0x73, 0, bytes(6))
END = block(0x7b, 0, b'')


@dataclass(frozen=True)
class Member:
    name: str
    offset: int
    hsize: int
    packed: int
    unpacked: int
    crc: str
    method: int

    def check(self, limit):
        require(re.fullmatch(r'UCF-101/([A-Za-z0-9]+)/v_([A-Za-z0-9]+)_g\d{2}_c\d{2}\.avi', self.name), 'file name')
        require(all(type(t) is int for t in (self.offset, self.hsize, self.packed, self.unpacked, self.method)), 'member type')
        require(self.offset >= 20 and 32 < self.hsize < 1024 and self.method in (48, 51), 'header')
        require(0 < self.packed <= 16*2**20 and 0 < self.unpacked <= 16*2**20, 'declared length')
        require(self.offset + self.hsize + self.packed <= limit, 'member outside archive')
        require(re.fullmatch('[0-9a-f]{8}', self.crc), 'CRC format')


def single_member(stream, item, permitted, limit):
    """Access only one pinned header and its compressed bytes. Stream must be unbuffered."""
    require(isinstance(item, Member) and item in permitted, 'not allowlisted')
    item.check(limit)
    require(stream.seek(item.offset) == item.offset, 'offset')
    h = stream.read(item.hsize)
    require(len(h) == item.hsize, 'truncated header')
    crc, kind, flags, n = struct.unpack_from('<HBHH', h)
    require(kind == 0x74 and n == item.hsize and crc == zlib.crc32(h[2:]) & 65535, 'file header CRC')
    require(flags & 0x8000 and not flags & 0x717 and flags & 0xe0 != 0xe0, 'unsupported RAR flags')
    p, u, host, expected, _, version, method, k, attr = struct.unpack_from('<IIBIIBBHI', h, 7)
    require(host == 2 and version <= 29 and not attr & 0x410 and 0 < k <= n-32, 'member type')
    name = h[32:32+k].decode('ascii').replace('\\', '/')
    require((p, u, method, name, f'{expected:08x}') ==
            (item.packed, item.unpacked, item.method, item.name, item.crc), 'identity')
    body = stream.read(p)
    require(len(body) == p and stream.tell() == item.offset+n+p, 'compressed range')
    return SINGLE + h + body + END


def pipe(args, data, deadline):
    remaining = deadline - monotonic()
    require(remaining > 0, 'deadline')
    res = subprocess.run(list(map(str, args)), input=data, capture_output=True,
                         timeout=min(40, remaining), check=False,
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if res.returncode:
        raise ValueError(f'{Path(args[0]).name} exit {res.returncode}: '
                         + res.stderr.decode('utf8', errors='replace')[-320:])
    require(monotonic() < deadline, 'timeout')
    return res.stdout, res.stderr.decode('utf8', errors='replace')


def unpack_memory(raw, length, library):
    """Use libarchive over seekable memory. Never pass the source archive or any filesystem destination."""
    import ctypes as ct
    ptr, status, size = ct.c_void_p, ct.c_int, ct.c_size_t
    lib = ct.CDLL(str(library))
    def bind(key, result, *args):
        func = getattr(lib, 'archive_' + key)
        func.argtypes, func.restype = list(args), result
        return func
    create = bind('read_new', ptr)
    free = bind('read_free', status, ptr)
    support = bind('read_support_format_rar', status, ptr)
    begin = bind('read_open_memory', status, ptr, ptr, size)
    advance = bind('read_next_header', status, ptr, ct.POINTER(ptr))
    data = bind('read_data', ct.c_ssize_t, ptr, ptr, size)
    message = bind('error_string', ct.c_char_p, ptr)
    reader = create()
    require(reader, 'archive interface')
    def check(ok, field):
        if not ok:
            raise ValueError(field + ' ' + (message(reader) or b'unknown').decode('utf8','replace')[:128])
    try:
        entry = ptr()
        check(support(reader) == 0, 'RAR support')
        check(begin(reader, raw, len(raw)) == 0, 'open memory')
        check(advance(reader, ct.byref(entry)) == 0, 'single header')
        out = ct.create_string_buffer(length+1)
        check(data(reader, out, length+1) == length, 'read size')
        check(advance(reader, ct.byref(entry)) == 1, 'end of archive')
        return out.raw[:length]
    finally:
        free(reader)


def extract(stream, item, permitted, limit, library, deadline):
    raw = single_member(stream, item, permitted, limit)
    require(monotonic()<deadline, 'deadline')
    avi = unpack_memory(raw, item.unpacked, library)
    require(monotonic()<deadline, 'deadline')
    require(len(avi) == item.unpacked and f'{zlib.crc32(avi):08x}' == item.crc, 'payload CRC or length')
    return avi


def riff_chunks(data):
    i = 0
    while i < len(data):
        require(len(data) >= i+8, 'truncated RIFF')
        name, size = struct.unpack_from('<4sI', data, i)
        j = i+8+size
        require(j <= len(data), 'truncated RIFF chunk')
        yield name, data[i+8:j]
        i = j + size % 2


def metadata(avi):
    require(avi[:4] == b'RIFF' and avi[8:12] == b'AVI ', 'not AVI')
    require(struct.unpack_from('<I', avi, 4)[0] + 8 == len(avi), 'incomplete AVI')
    roots = list(riff_chunks(memoryview(avi)[12:]))
    [hd] = [b for t,b in roots if t == b'LIST' and b[:4] == b'hdrl']
    rec = list(riff_chunks(hd[4:]))
    [avih] = [b for t,b in rec if t == b'avih']
    dw = struct.unpack_from('<10I', avih)
    require(dw[8:10] == (320,240), 'AVI dimensions')
    streams = [b for t,b in rec if t == b'LIST' and b[:4] == b'strl']
    [v] = [h for s in streams for t,h in riff_chunks(s[4:]) if t == b'strh' and h[:4] == b'vids']
    scale, rate, start, count = struct.unpack_from('<4I', v, 20)
    require((rate,scale) in {(25,1),(30000,1001)}, 'AVI frame rate')
    require(abs(dw[0]*rate - 1000000*scale) < rate, 'AVI duration mismatch')
    require(20 <= count == dw[4] <= 3000, 'AVI declared frames')
    return count, bytes(v[4:8]).decode('ascii'), start, rate, scale, dw[0]


# `-vsync 0` is the legacy-compatible passthrough spelling accepted by
# the Ubuntu 22.04 FFmpeg package and by newer FFmpeg releases.
PASSTHROUGH_SYNC = ('-vsync', '0')


def process(avi, ffmpeg, deadline):
    n, codec, start, rate, scale, usec = metadata(avi)
    opts = [ffmpeg, '-nostdin', '-hide_banner', '-nostats', '-xerror', '-threads', '1',
            '-filter_threads', '1', '-protocol_whitelist', 'pipe']
    src = ['-f', 'avi', '-i', 'pipe:0', '-map', '0:v:0', '-an', '-sn', '-dn']
    dst = [*PASSTHROUGH_SYNC, '-threads', '1', '-f', 'rawvideo', 'pipe:1']
    crop = 'crop=240:240:40:0,scale=64:64:flags=area,format=gray'
    t = monotonic()
    native, err = pipe(opts+['-loglevel','info']+src+['-vf','showinfo','-pix_fmt','yuv420p']+dst, avi, deadline)
    t1 = monotonic()
    meta = re.findall(r'showinfo[^\]]*\]\s+n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:(\S+).*?fmt:(\S+).*?\bs:(\d+x\d+)', err)
    decoded_frames = len(meta)
    native_frames = len(native) // 115200
    # Some UCF101 AVI headers overstate the stream by one or two frames.
    # The repair gate accepts only a tiny header/output discrepancy when the
    # native bytes and showinfo records agree exactly. The effective decoded
    # count is recorded in the cache seal and drives the central-window index.
    require(native_frames == decoded_frames and decoded_frames >= 20 and abs(n-decoded_frames) <= 2,
            f'frame count header={n} native={native_frames} logged={decoded_frames}')
    n = decoded_frames
    require(all(int(m[0])==i and m[3]=='yuv420p' and m[4]=='320x240' for i,m in enumerate(meta)), 'geometry, pixel format or frame numbers')
    ts = [float(m[2]) for m in meta]
    require(all(abs(t-ts[0]-i*scale/rate)<0.0002 for i,t in enumerate(ts)), 'timestamp sequence')
    lo = (n-20)//2
    central = native[lo*115200:(lo+20)*115200]
    del native
    t2 = monotonic()
    gray, _ = pipe(opts+['-loglevel','error','-f','rawvideo','-video_size','320x240','-pixel_format','yuv420p',
                         '-framerate',f'{rate}/{scale}','-i','pipe:0','-vf',crop]+dst, central, deadline)
    t3 = monotonic()
    trim, _ = pipe(opts+['-loglevel','error']+src+['-vf',f'trim=start_frame={lo}:end_frame={lo+20},'+crop]+dst, avi, deadline)
    t4 = monotonic()
    require(len(gray) == 20*4096 and gray == trim, 'window identity')
    clip = np.frombuffer(gray, dtype=np.uint8).reshape(20,1,64,64)
    history, future = clip[:10].copy(), clip[10:].copy()
    require(history[8:10].tobytes()==trim[8*4096:10*4096] and future.tobytes()==trim[10*4096:], 'suffix or target alignment')
    seal = dict(frames=n,codec=codec,start=start,pts0=ts[0],rate=rate,scale=scale,usec=usec,
                width=320,height=240,lo=lo,stop=lo+20,
                ordered=True,trim_match=True,avi_sha=digest(avi),clip_sha=digest(gray),
                hist_sha=digest(history),tail_sha=digest(history[8:]),future_sha=digest(future),
                decode_s=t1-t,check_s=t2-t1,preprocess_s=t3-t2,independent_trim_s=t4-t3)
    return history, future, seal


def check_flow(history):
    """Only the last pair is passed to the solver. A permuted history is a separate consistency check."""
    from . import baselines as base
    require(history.shape == (10,1,64,64) and history.dtype == np.uint8, 'history only')
    short = history[8:10].copy().astype(np.float32) / np.float32(255)
    t = monotonic()
    u, v = base.estimate_horn_schunck_flow(short[0,0],short[1,0])
    t1 = monotonic()
    require(np.isfinite(u).all() and np.isfinite(v).all(), 'flow')
    prediction = np.stack([base.warp_frame_bilinear(short[1,0],u,v,step=i,border='replicate') for i in range(1,11)])[:,None]
    t2 = monotonic()
    require(prediction.dtype==np.float32 and np.isfinite(prediction).all() and 0<=prediction.min() and prediction.max()<=1, 'output')
    shuffled = history[[6,4,3,1,7,0,2,5,8,9]].copy()
    for x in (history,shuffled):
        pair = x[-2:].astype(np.float32)/np.float32(255)
        require(np.array_equal(pair,short), 'suffix changed')
        other = base.predict_two_frame_horn_schunck(pair[None].copy())[0]
        require(np.array_equal(prediction, other), 'two-frame reference')
    return prediction, dict(flow_s=t1-t, extrapolate_s=t2-t1,reference_s=monotonic()-t2,
                            finite=True,unchanged=True,flow_sha=digest(prediction.astype('<f4')))
