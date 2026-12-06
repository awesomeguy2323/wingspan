"""Places every sound against the picture, adds space, and masters the film's soundtrack.
    python -m sound.mix            (after python -m sound.score)
Writes audio/wingspan_mix.wav (48 kHz, 24-bit) and audio/mix_report.txt
"""
import os
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from scipy import signal
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from anim import timeline as T
from geo import rig
from geo.common import norm
from sound import sfx as X
from sound.score import at, ROOT, OUT, SR, LEN

N = int(LEN * SR)
PAD = SR * 4


def db(x):
    return 10 ** (x / 20.0)


class Bus:
    def __init__(self):
        self.dry = np.zeros((N + PAD, 2))
        self.forest = np.zeros((N + PAD, 2))
        self.hall = np.zeros((N + PAD, 2))

    def put(self, x, t, gain=0.0, pan=0.0, forest=-99.0, hall=-99.0, peak=True, dry=0.0):
        """x mono or stereo; gain is the target peak in dBFS when peak=True"""
        x = np.asarray(x, float)
        if peak:
            x = x / (np.max(np.abs(x)) + 1e-9)
        x = x * db(gain)
        if x.ndim == 1:
            pan = np.clip(pan, -1, 1) if np.isscalar(pan) else np.clip(pan[:len(x)], -1, 1)
            a = (pan + 1) * np.pi / 4
            x = np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.2
        i = int(round(t * SR))
        if i < 0:
            x, i = x[-i:], 0
        x = x[:N + PAD - i]
        self.dry[i:i + len(x)] += x * db(dry)
        if forest > -90:
            self.forest[i:i + len(x)] += x * db(forest)
        if hall > -90:
            self.hall[i:i + len(x)] += x * db(hall)


def impulse(rt60, pre, lp, seed, early=14, early_span=0.16):
    n = int((rt60 + pre + 0.05) * SR)
    out = np.zeros((n, 2))
    for ch in range(2):
        rng = np.random.default_rng(seed * 7 + ch)
        t = np.arange(n) / SR
        tail = rng.standard_normal(n) * 10 ** (-3 * np.maximum(t - pre, 0) / rt60) * np.clip((t - pre) / 0.05, 0, 1)
        tail = X.filt(tail, 110, lp, 2)
        tail /= np.sqrt(np.sum(tail ** 2))
        er = np.zeros(n)
        for _ in range(early):
            k = int((pre + rng.uniform(0.004, early_span)) * SR)
            er[k] += rng.uniform(-1, 1) * np.exp(-(k / SR - pre) / 0.09)
        er = X.filt(er, 150, lp * 0.8)
        er /= np.sqrt(np.sum(er ** 2)) + 1e-9
        out[:, ch] = tail * 0.86 + er * 0.5
    return out


def reverb(x, ir):
    return np.stack([signal.fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in range(2)], 1)


def keys(pts):
    """a gain curve over the film from [(seconds, linear gain)]"""
    t = np.arange(N + PAD) / SR
    return np.interp(t, [k[0] for k in pts], [k[1] for k in pts])


# ------------------------------------------------------------------ where the hunter is
def bat_at(f):
    """-> (pan, distance) of the bat as the lens sees it at frame f"""
    s = T.evaluate(float(f), int(round(f)))
    b = s.get("bat")
    c = s["cam"]
    if not b:
        return 0.0, 10.0
    pos, tgt = np.array(c["pos"]), np.array(c["target"])
    fw = norm(tgt - pos)
    r = norm(np.cross(fw, (0, 0, 1.0)))
    v = np.array(b["pos"]) - pos
    z = float(v @ fw)
    x = float(v @ r) / max(abs(z), 1.0) / (18.0 / c["lens"])
    return float(np.clip(x * 0.65, -0.92, 0.92)), float(np.linalg.norm(v))


# ------------------------------------------------------------------ music
STEMS = dict(  # name: (gain dB, hall send dB)
    celesta=(4, -3), musicbox=(17, -4), harp=(1, -6), bells=(-4, -7), lowstr=(15, -8), bass=(0, -14), tremolo=(10, -6),
    strings=(-2, -7), spicc=(7, -10), horns=(2, -6), brass=(-1, -9), trombone=(-5, -10), tuba=(-5, -14), choir=(0, -5),
    oohs=(23, -4), timpani=(-1, -10), taiko=(2, -11), perc=(-3, -10))


def music(bus):
    for name, (g, send) in STEMS.items():
        x, sr = sf.read(os.path.join(OUT, name + ".wav"), always_2d=True)
        assert sr == SR
        x = x[:N + PAD]
        # a short ramp at the head of each stem so no sample can click in
        x = X.fade(x, 0.003, 0.2)
        if name in ("lowstr", "oohs", "bass", "tuba"):
            x = np.stack([X.filt(x[:, c], 28, None) for c in range(2)], 1)
        bus.put(x, 0.0, g, hall=send, peak=False)
    # nothing of the chase may ring into the held breath before the snap, or into the fold
    duck = keys([(0, 1), (at(256.4), 1), (at(259), 0.30), (at(266), 0.34), (at(283), 0.55), (at(288.4), 0.20), (at(288.9), 0.0),
                 (at(291), 0.0), (at(294.1), 0.0), (at(294.35), 1.0), (at(315.5), 1.0), (at(319.5), 0.40), (at(324), 0.38),
                 (at(329.3), 0.78), (at(329.7), 1.0), (LEN + 4, 1.0)])[:, None]
    for a in (bus.dry, bus.forest, bus.hall):
        a *= duck


# ------------------------------------------------------------------ ambience
def ambience(bus):
    w = np.stack([X.wind(LEN + 4, 1), X.wind(LEN + 4, 2)], 1)[:N + PAD]
    w /= np.sqrt(np.mean(w ** 2)) + 1e-9
    g = keys([(0, 0), (0.7, 1), (5.2, 0.85), (5.6, 0.45), (8.4, 0.6), (10.6, 0.7), (11.0, 0.22), (11.9, 0.08), (12.2, 0.0),
              (17.9, 0.0), (19.3, 0.5), (20.2, 0.95), (21.5, 0.85), (22.0, 0.0), (26, 0)])
    bus.dry += w * (g * db(-39))[:, None]
    voices = ((4380, 0.63, 3, -0.62, -31, 1), (4860, 0.94, 4, 0.55, -34, 2), (3920, 1.37, 2, 0.12, -37, 3))
    for f, per, k, pan, gain, sd in voices:
        a = X.cricket(5.7, f, per, k, sd)
        a *= np.interp(np.arange(len(a)) / SR, [0, 0.25, 1.1, at(128.6), at(130.2), 5.7], [0, 0.25, 1, 1, 0.0 if sd < 3 else 0.35, 0])
        bus.put(a, 0.0, gain, pan, forest=-9)
        b = X.cricket(2.5, f, per * 1.05, k, sd + 20)
        b *= np.interp(np.arange(len(b)) / SR, [0, 0.4, 1.3, 2.0, 2.5], [0, 0.5, 1, 0.9, 0])
        bus.put(b, 19.55 + 0.28 * (sd - 1), gain - 1, pan, forest=-9)
    k = X.katydid(5.4, 4) * np.interp(np.arange(int(5.4 * SR)) / SR, [0, 1.0, 4.9, 5.3, 5.4], [0, 1, 1, 0, 0])
    bus.put(k, 0.0, -41, 0.8, forest=-10)
    bus.put(X.owl(), 0.92, -31, -0.55, forest=2)
    bus.put(X.drip(1, 880), at(14), -27, -0.42, forest=-4)
    bus.put(X.drip(2, 1040), at(41), -26, 0.34, forest=-4)
    bus.put(X.drip(3, 1230), 3.12, -28, 0.7, forest=-3)
    bus.put(X.drip(4, 920), at(476), -26, -0.22, forest=-4)


# ------------------------------------------------------------------ effects
def effects(bus):
    put = bus.put
    # -------- listening
    for f, g in ((124.5, -22), (145.0, -17)):
        for i, (lag, dg) in enumerate(((0.0, 0), (0.145, -11), (0.27, -17))):
            put(X.filt(X.ping(1, 3 + i), None, 8500 - 1800 * i), at(f) + lag, g + dg, 0.72 - 0.9 * i, forest=-2)
        put(X.rush(0.55, int(f), 500, 2400, 0.6, 1.2), at(f) + 0.12, g - 11, np.linspace(0.8, -0.5, int(0.55 * SR)), forest=-6)
    put(X.rustle(0.16, 31, 130), at(129), -22, 0.05)
    put(X.rustle(0.11, 32, 120), at(148), -23, -0.03)
    put(X.rustle(0.30, 33, 60, 900, 5000), at(151), -29, 0.0)
    n = int(0.85 * SR)
    put(X.rush(0.85, 41, 240, 800, 0.55, 0.9), at(139) - 0.45, -21, np.linspace(0.85, -0.8, n), forest=-8)
    for i, f in enumerate((136.5, 141.5)):
        put(X.wingbeat(50 + i, 0.7), at(f), -24 + 2 * i, 0.4 - 0.7 * i, forest=-5)
    # -------- hunter + dive
    for i, f in enumerate((163.5, 174.4, 182.8, 191.2, 199.4, 208.7, 216.0, 224.0, 243.3, 252.5)):
        pan, d = bat_at(f)
        g = -7.0 - 17.0 * np.log10(max(d, 3.0) / 3.0)
        if f in (224.0, 243.3):
            g -= 7
        w = X.wingbeat(60 + i, 1.0)
        put(w, at(f) - 0.15, g, pan, forest=-9)
    put(X.rush(0.36, 71, 200, 2600, 0.88), at(157) - 0.30, -17, 0.0, forest=-12)
    for i, (f, g) in enumerate(((187.0, -11), (194.8, -8), (200.4, -8))):
        pan, d = bat_at(f)
        put(X.ping(1, 10 + i, 9600, 2700, 0.022), at(f), g, pan, forest=-6)
        put(X.ping(1, 20 + i, 9600, 2700, 0.022), at(f) + 0.115, g - 14, -pan, forest=-3)
        put(X.rush(0.35, 80 + i, 900, 3800, 0.3, 1.6), at(f) + 0.02, g - 10, pan * 0.5)
    put(X.screech(0.34, 91, 2300, 980), at(195.6), -13, 0.12, forest=-8)
    put(X.rush(0.45, 92, 250, 3200, 0.93), at(205) - 0.40, -12, 0.0)
    put(X.rush(at(257) - at(205), 93, 130, 2100, 0.97, 0.75), at(205), -12, 0.0)
    put(X.rush(at(246) - at(219), 94, 900, 3400, 0.6, 2.4), at(219), -19, np.linspace(0.5, -0.5, int((at(246) - at(219)) * SR) + 1))
    for i, f in enumerate((206.0, 214.0, 221.0, 227.0, 232.5, 237.5, 241.8, 245.6, 248.8, 251.6, 254.2, 256.4)):
        pan, d = bat_at(f)
        g = -14 + i * 0.75
        put(X.ping(1, 30 + i, 9400, 2800, 0.018 - i * 0.0006), at(f), g, pan * 0.6, forest=-7)
        if i < 8:
            put(X.ping(1, 40 + i, 9400, 2800, 0.016), at(f) + 0.085, g - 15, -pan, forest=-4)
    put(X.screech(0.22, 95, 3000, 1500), at(247), -15, 0.05, forest=-9)
    # -------- the last instant: the terminal buzz stretches and drops as time dilates
    t, i = at(257.0), 0
    while t < at(268.0):
        u = (t - at(257.0)) / (at(268.0) - at(257.0))
        put(X.ping(1, 100 + i, 8200 - 5200 * u, 2600 - 1700 * u, 0.007 + 0.016 * u), t, -11 - 9 * u, 0.45 - 0.2 * u,
            forest=-12 + 8 * u)
        t += 0.014 + 0.070 * u ** 1.8
        i += 1
    put(X.wingbeat(120, 1.5, 0.36), at(259), -13, 0.5, forest=-7)
    put(X.heartbeat(), at(265.5), -11, 0.0)
    put(X.heartbeat(), at(279.0), -9, 0.0)
    put(X.creak(0.75, 121), at(269), -27, 0.45, forest=-10)
    put(X.rush(0.55, 122, 90, 240, 0.8, 1.0), at(272), -22, 0.4)
    gl = X.glass(at(288.7) - at(269), [1318.5, 1975.5, 2637.0, 3951.0], 0.60, 3.0, 5, 0.35)
    put(gl, at(269), -23, 0.0, hall=-5)
    put(X.rustle(0.14, 123, 90, 3500, 12000), at(276), -29, -0.05)
    put(X.rustle(0.18, 124, 160, 3000, 12000), at(284.5), -24, 0.05)
    # -------- SNAP
    put(X.snap(), at(289.0), -2.0, 0.0, hall=-13)
    put(X.rustle(0.14, 125, 300, 2500, 13000), at(289.4), -11, np.linspace(-0.6, 0.6, int(0.14 * SR)))
    put(X.boom(0.34, 150, 48), at(291.0), -7, 0.0)
    put(X.shing(8), at(293.0), -20, 0.0, hall=-8)
    put(X.rush(0.16, 126, 600, 6000, 0.97), at(294.3) - 0.155, -13, 0.0)
    # -------- THE EYES
    E = at(294.3)
    put(X.boom(2.8, 94, 29), E, -3.0, 0.0, hall=-15)
    put(X.whoom(2.6, 130), E, -8.0, hall=-10)
    put(X.shimmer(3.4, 131, 520, decay=0.75), E + 0.02, -10.0, hall=-6)
    put(X.rush(1.5, 132, 2200, 260, 0.12, 0.7), E + 0.12, -17, 0.0, hall=-8)      # the pool answers
    put(X.rustle(1.1, 133, 150, 500, 3500), E + 0.18, -23, 0.0, forest=-8)
    put(X.screech(0.20, 134, 4800, 3000), at(296.0), -13, 0.45, forest=-8, hall=-12)
    put(X.lid(140), at(318.6), -9, 0.0, hall=-8)
    put(X.lid(141, True), at(322.3), -12, 0.0, hall=-8)
    put(X.shing(9), at(329.8), -11, 0.1, hall=-6)
    put(X.boom(0.9, 110, 40), at(329.8), -9, 0.0)
    for i, f in enumerate((333.5, 336.5, 340.0, 344.0)):
        pan, d = bat_at(f)
        put(X.screech(0.115 + 0.012 * i, 150 + i, 5600 - 250 * i, 2500), at(f), -10 - 1.0 * i, pan * 0.8, forest=-6, hall=-14)
    for i, f in enumerate((343.0, 359.0, 375.0)):
        put(X.boom(1.5, 72, 34, 20 + i), at(f), -7.5, 0.0, hall=-18)
        put(X.whoom(1.1, 160 + i, 6000, 300, 0.26), at(f), -15)
        put(X.shimmer(1.8, 170 + i, 170, decay=0.35), at(f) + 0.01, -14, hall=-7)
    put(X.shimmer(5.0, 180, 340, decay=6.0, attack=1.0), at(305), -23, hall=-6)
    for i, f in enumerate((301.1, 310.2, 317.0, 323.1, 329.2, 335.0, 341.4, 348.0, 354.7, 361.5, 368.3, 375.2, 382.4, 389.2)):
        pan, d = bat_at(f)
        put(X.wingbeat(200 + i, 0.8, 1.15), at(f) - 0.13, -17 if f < 330 else -20, pan, forest=-8)
    # -------- flight
    for i, f in enumerate((395.2, 401.7, 409.9, 416.3, 422.1, 427.8)):      # the picture's downstrokes
        pan, d = bat_at(min(f, 432.0))
        put(X.wingbeat(220 + i, 1.0, 1.25), at(f) - 0.12, -9 - 2.2 * i, pan, forest=-8 + i * 1.2)
    for i, f in enumerate((398.5, 401.0, 403.8, 407.0)):
        pan, d = bat_at(f)
        put(X.filt(X.screech(0.12, 230 + i, 5400 - 300 * i, 2400), None, 9000 - 1500 * i), at(f), -10 - 3.5 * i, pan - 0.15 * i,
            forest=-7 + 3 * i)
    n = int(1.3 * SR)
    put(X.rush(1.3, 240, 600, 2600, 0.35, 1.5), at(402), -17, np.linspace(0.4, -0.85, n), hall=-10)
    put(X.shimmer(1.5, 241, 120, decay=0.8, attack=0.3), at(404), -21, hall=-6)
    # -------- fold: the light is drawn back in
    rv = X.whoom(1.15, 250, 8000, 240, 0.34)[::-1]
    put(rv, at(456.2) - 1.15, -11, hall=-14)
    rs = X.shimmer(1.2, 251, 190, decay=0.28)[::-1]
    put(rs, at(456.2) - 1.2, -15, hall=-10)
    put(X.rustle(0.75, 252, 90, 1200, 8000), at(440), -23, np.linspace(-0.3, 0.3, int(0.75 * SR)))
    put(X.lid(253), at(452.5), -11, 0.0, hall=-9)
    put(X.boom(0.55, 92, 40, 33), at(456.4), -13, 0.0, hall=-12)
    put(X.rustle(0.10, 254, 200, 1500, 9000), at(456.6), -17, 0.0)
    rng = np.random.default_rng(9)
    for i in range(26):
        t = at(457) + rng.exponential(0.55)
        if t < at(492):
            f = 440 * 2 ** ((rng.choice([86, 88, 90, 93, 95, 98]) - 69) / 12)
            put(X.glass(0.22, [f, f * 2.76], 0.002, 0.045, i), t, -31 - 6 * rng.random(), rng.uniform(-0.8, 0.8), hall=-4)
    # -------- small again
    put(X.rustle(0.34, 260, 120, 1800, 9000), at(478), -20, 0.0, forest=-10)
    put(X.rustle(0.09, 261, 110, 3500, 12000), at(486.0), -29, -0.05)
    put(X.rustle(0.09, 262, 110, 3500, 12000), at(509.0), -29, 0.05)
    br = X.bristle(at(511) - at(492), 263)
    put(br, at(492), -27, np.linspace(-0.5, 0.5, len(br)), forest=-14)
    put(X.glass(0.55, [2637.0, 3951.1, 5274.0], 0.05, 0.13, 7, 0.5), at(513.6), -24, 0.0, hall=-5)


# ------------------------------------------------------------------ master
def limiter(x, ceil_db, look=0.004, release=0.09):
    up = signal.resample_poly(x, 4, 1, axis=0)
    pk = np.max(np.abs(up), axis=1)
    pk = pk[:len(x) * 4].reshape(len(x), 4).max(1)
    pk = maximum_filter1d(pk, int(look * SR) * 2 + 1)
    g = np.minimum(1.0, db(ceil_db) / np.maximum(pk, 1e-9))
    # instant attack (covered by the look-ahead), slow release
    k = np.exp(-1.0 / (release * SR))
    out = np.empty_like(g)
    cur = 1.0
    for i, v in enumerate(g):
        cur = v if v < cur else 1 - (1 - cur) * k
        cur = min(cur, v)
        out[i] = cur
    out = uniform_filter1d(out, int(look * SR))
    return x * out[:, None]


def mixdown():
    mus, amb, fx = Bus(), Bus(), Bus()
    music(mus)
    ambience(amb)
    effects(fx)
    forest = impulse(1.5, 0.018, 5200, 1, early=26, early_span=0.22)
    hall = impulse(2.6, 0.028, 7200, 2)
    total = np.zeros((N + PAD, 2))
    stems = {}
    for name, b, level in (("music", mus, -1.5), ("ambience", amb, 0.0), ("effects", fx, 0.0)):
        s = (b.dry + reverb(b.forest, forest) + reverb(b.hall, hall)) * db(level)
        stems[name] = s[:N]
        total += s
    # the room itself holds its breath in the instant before the snap
    hush = keys([(0, 1), (at(287.6), 1), (at(288.7), 0.18), (at(288.97), 0.12), (at(289.0), 1), (LEN + 4, 1)])
    total *= hush[:, None]
    x = total[:N]
    x = np.stack([X.filt(x[:, c], 24, None, 2) for c in range(2)], 1)
    t = np.arange(N) / SR
    x *= (np.clip(t / 0.25, 0, 1) * np.clip((LEN - t) / 0.42, 0, 1) ** 1.2)[:, None]
    meter = pyln.Meter(SR)
    gain = -16.0 - meter.integrated_loudness(x)
    for _ in range(4):
        y = limiter(x * db(gain), -1.8)
        err = -16.0 - meter.integrated_loudness(y)
        if abs(err) < 0.15:
            break
        gain += err
    y[:8] = 0
    y[-8:] = 0
    sf.write(os.path.join(ROOT, "audio", "wingspan_mix.wav"), y, SR, subtype="PCM_24")
    # report
    tp = 20 * np.log10(np.max(np.abs(signal.resample_poly(y, 8, 1, axis=0))) + 1e-12)
    lines = [f"duration {len(y) / SR:.3f} s, {SR} Hz stereo",
             f"integrated loudness {meter.integrated_loudness(y):.2f} LUFS",
             f"true peak {tp:.2f} dBTP", f"sample peak {20 * np.log10(np.abs(y).max()):.2f} dBFS",
             f"clipped samples {int(np.sum(np.abs(y) >= 0.9999))}"]
    for name, a, b in T.SHOTS:
        seg = y[int(at(a) * SR):int(at(b + 1) * SR)]
        lines.append(f"{name:10s} rms {20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12):6.1f} dB  peak {20 * np.log10(np.abs(seg).max() + 1e-12):6.1f} dB")
    for name, s in stems.items():
        lines.append(f"stem {name:9s} peak before master {20 * np.log10(np.abs(s).max() + 1e-12):6.1f} dB")
    rep = "\n".join(lines)
    open(os.path.join(ROOT, "audio", "mix_report.txt"), "w").write(rep + "\n")
    print(rep)


if __name__ == "__main__":
    mixdown()
