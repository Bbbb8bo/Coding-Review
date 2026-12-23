"""Small procedural scenes for exercising paired motion and leakage checks."""
import numpy as np

from . import baselines as base
from . import moving_mnist as mm
from .speed_geometry import track
from .speed_pairs import Scene, digest

PIXEL_KEYS = ("source_sha256", "protected_tail_sha256", "target_sha256")


def fingerprints(sequence):
    if (sequence.dtype != np.float32 or sequence.shape != (20, 1, 64, 64)
            or not np.isfinite(sequence).all() or sequence.min() < 0 or sequence.max() > 1):
        raise ValueError("invalid rendered video")
    return dict(zip(PIXEL_KEYS, (digest(part.astype("<f4", copy=False).tobytes())
                                 for part in (sequence, sequence[8:10], sequence[10:]))))


class ContentGuard:
    """Use separate namespaces for whole-video, last-two and future hashes."""
    def __init__(self, past):
        self.old = {key: set() for key in PIXEL_KEYS}
        self.owners = {key: {} for key in PIXEL_KEYS}
        self.seen = set()
        for row in past:
            for key in PIXEL_KEYS:
                self.old[key].add(row[key])

    def add(self, group, speed, video):
        if not group or type(speed) is not int or speed not in (1, 2) or (group, speed) in self.seen:
            raise ValueError("duplicate or invalid clip")
        hashes = fingerprints(video)
        for key, h in hashes.items():
            if h in self.old[key] or self.owners[key].get(h, group) != group:
                raise ValueError(f"{key} collision for {group}")
        for key, h in hashes.items():
            self.owners[key][h] = group
        self.seen.add((group, speed))
        return hashes


def render(scene, speed):
    if type(speed) is not int or speed not in (1, 2):
        raise ValueError("speed")
    traces = tuple(track(q, v, speed) for q, v in scene.motions)
    if None in traces or (speed == 1 and scene.tracks != traces):
        raise ValueError("ineligible or inconsistent trajectory")
    canvas = np.zeros((20, 1, 64, 64), dtype=np.float32)
    for source, positions in zip(scene.sources, traces, strict=True):
        if digest(source.pixels) != source.digest or len(source.pixels) != 784:
            raise ValueError("unbound source")
        image = np.frombuffer(source.pixels, np.uint8).reshape(28, 28).astype(np.float32) / 255
        for j, (x, y) in enumerate(positions):
            tile = canvas[j, 0, y:y+28, x:x+28]
            np.maximum(tile, image, out=tile)
    native = mm._render_frames(sources=scene.sources, trajectories=traces)
    if not np.array_equal(canvas.ravel(), np.asarray(native)):
        raise ValueError("native renderer mismatch")
    return canvas


def mock_scene(offset=0, unpaired=False):
    sources = []
    for i in range(2):
        pixels = np.zeros((28, 28), np.uint8)
        pixels[7:22, 8+offset:14+offset] = 121 + i * 87
        pixels[11:14, 3+offset:20+offset] = 200 - i * 50
        image = pixels.tobytes()
        sources.append(mm.SourceImage(digest(image), i, i, (i,), (i,), "dev", image))
    # For the translation test offset shifts both shapes within their tiles
    # while their two tile anchors move in the opposite direction.
    motion = (((72-4*offset, 60), (4 if unpaired else 1, 1)), ((76-4*offset, 64), (-2, 0)))
    traces = tuple(track(q, v) for q, v in motion)
    return Scene("dev", offset, 0, tuple(sources), traces, motion)


def controls(history):
    # The callable gets an owning copy of the visible pixels in ONE arm only.
    if history.base is not None or not history.flags.owndata:
        raise ValueError("history must own its buffer")
    return np.stack([fn(history) for fn in
                     (base.predict_last_frame_copy, base.predict_two_frame_horn_schunck)])


def check_arms():
    scene = mock_scene()
    videos = {s: render(scene, s) for s in (1, 2)}
    if not np.array_equal(videos[2][:10], videos[1][::2]):
        raise ValueError("time indexing")
    guard = ContentGuard([])
    for speed, sequence in videos.items():
        guard.add(scene.group, speed, sequence)
    out = {}
    for order in ((1, 2), (2, 1)):
        for s in order:
            for t in (2, 10):
                video = videos[s].copy()
                if order[0] == 2:
                    video[10:] = 1 - video[10:]
                    video[:10-t] = 0
                pred = controls(video[None, 10-t:10].copy())
                if not np.array_equal(pred[0, 0], np.broadcast_to(video[9], (10, 1, 64, 64))):
                    raise ValueError("suffix mismatch")
                if s in out and not np.array_equal(out[s], pred):
                    raise ValueError("control depends on invisible frames or execution order")
                out[s] = pred
    return dict(changed_pixels=int(np.count_nonzero(videos[1] != videos[2])),
                common_history_indices=list(range(0, 20, 2)), controls_order_invariant=True,
                controls_ignore_hidden_frames=True, trained_models_checked=False)


def translated_collision():
    first, second = (mock_scene(k, unpaired=True) for k in (0, 1))
    if (set(first.hashes) & set(second.hashes) or set(first.tracks) & set(second.tracks)
            or any(None not in s.twice() for s in (first, second))):
        raise ValueError("invalid translation fixture")
    a, b = (render(s, 1) for s in (first, second))
    if not np.array_equal(a, b):
        raise ValueError("translation counterexample failed")
    guard = ContentGuard([])
    guard.add(first.group, 1, a)
    try:
        guard.add(second.group, 1, b)
    except ValueError as exc:
        if "source_sha256 collision" in str(exc):
            return True
        raise
    raise ValueError("A-only collision was missed")


def ring_counterexample():
    # A greedy non-overlapping matching on the 8-cycle. The candidate mean
    # is zero. Each rotated order accepts four gains with a single sign.
    means = []
    for offset in range(8):
        taken, gains = set(), []
        for k in range(8):
            i = (offset + k) % 8
            edge = {i, (i+1) % 8}
            if not (taken & edge):
                taken.update(edge)
                gains.append(1 if i % 2 == 0 else -1)
        if len(gains) != 4 or len(set(gains)) != 1:
            raise ValueError("unexpected matching")
        means.append(sum(gains)/4)
    return dict(candidate_mean=0, roster_means=means,
                resampling_intervals_covering_candidate_mean=sum(x == 0 for x in means))


def fake_index(clips, rows, a, p):
    """Stand-in for the producer-side receipt file, for procedural tests only."""
    from .speed_summary import Bindings, MODELS, SEEDS, score_id
    runs = {(name, seed): digest(f"fake-job-{name}-{seed}".encode())
            for name in MODELS for seed in SEEDS}
    results = {r[:4]: score_id(r[4], r[-1]) for r in rows}
    return Bindings(clips, runs, results, tuple(a), tuple(p))


def toy_records(seed_attack=False):
    """Hand-set scalar MSE for arithmetic tests. These are NOT forecasts."""
    a = [f"toy-{i}" for i in range(512)]
    p = a[:33] + [f"extra-{i}" for i in range(479)]
    keys = [(g, 1) for g in dict.fromkeys(a+p)] + [(g, 2) for g in p]
    bindings = {(g, s): digest(f"toy:{g}:{s}".encode()) for g, s in keys}
    from .speed_summary import row_id
    records = []
    runs = fake_index(bindings, [], a, p).runs
    for j, ((g, s), pin) in enumerate(bindings.items()):
        for model in ("SimVP-Lite", "ConvLSTM"):
            for seed in (2024, 2025, 2026):
                e2, e10 = ((.06, .05) if s == 1 else (.08, .10))
                if model == "ConvLSTM":
                    e10 = e2 + (seed-2025)*.001
                sign = 1 if j % 2 == 0 else -1
                row = [e2, e10 + sign*.0001 + (seed-2025)*.0002, .04, .03]
                values = np.tile(np.array(row, dtype=np.float64), (10, 1))
                if seed_attack and model == "SimVP-Lite":
                    gain = .001 if s == 1 else -.001
                    if g in ("toy-33", "toy-34") and seed != 2026:
                        gain = .3 if seed == 2025 else -.3
                    values[:, 0] = .4
                    values[:, 1] = .4 - gain
                key = row_id(g, s, pin, model, seed, runs[model, seed])
                records.append((g, s, model, seed, key, tuple(range(1, 11)), values))
    return a, p, fake_index(bindings, records, a, p), records
