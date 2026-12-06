"""Every sound effect in WINGSPAN, synthesised from noise and oscillators. No recordings."""
import numpy as np
from scipy import signal

SR = 48000


def t_(dur):
    return np.arange(int(dur * SR)) / SR


def noise(n, seed):
    return np.random.default_rng(seed).standard_normal(int(n))


def pink(n, seed):
    x = noise(n, seed)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    y = signal.lfilter(b, a, x)
    return y / (np.std(y) + 1e-9)


def filt(x, lo=None, hi=None, order=2):
    if lo and hi:
        sos = signal.butter(order, [lo, hi], "bandpass", fs=SR, output="sos")
    elif lo:
        sos = signal.butter(order, lo, "highpass", fs=SR, output="sos")
    else:
        sos = signal.butter(order, hi, "lowpass", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def env(n, attack, decay, hold=0.0, curve=1.0):
    """attack (s) -> hold -> exponential decay with time constant decay (s); tail forced to zero"""
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1) ** curve
    d = np.exp(-np.maximum(t - attack - hold, 0) / max(decay, 1e-4))
    e = a * d
    k = min(int(0.006 * SR), n)
    e[-k:] *= np.linspace(1, 0, k)
    return e


def fade(x, a=0.004, b=0.01):
    x = x.copy()
    na, nb = min(int(a * SR), len(x)), min(int(b * SR), len(x))
    if na:
        x[:na] *= np.linspace(0, 1, na)[(...,) + (None,) * (x.ndim - 1)]
    if nb:
        x[-nb:] *= np.linspace(1, 0, nb)[(...,) + (None,) * (x.ndim - 1)]
    return x


def sweep_filter(x, fc, q=1.2, block=256):
    """time-varying band-pass: fc is an array the length of x"""
    out = np.zeros_like(x)
    zi = np.zeros((1, 2))
    for i in range(0, len(x), block):
        f = float(np.clip(fc[min(i + block // 2, len(x) - 1)], 30, SR * 0.45))
        bw = f / q
        sos = signal.butter(1, [max(f - bw / 2, 20), min(f + bw / 2, SR * 0.49)], "bandpass", fs=SR, output="sos")
        out[i:i + block], zi = signal.sosfilt(sos, x[i:i + block], zi=zi)
    return out


def chirp(f0, f1, dur, shape="exp"):
    t = t_(dur)
    u = t / dur
    f = f0 * (f1 / f0) ** u if shape == "exp" else f0 + (f1 - f0) * u
    return np.sin(2 * np.pi * np.cumsum(f) / SR), t


# ------------------------------------------------------------------ the night
def wind(dur, seed, lo=90, hi=700):
    n = int(dur * SR)
    x = filt(pink(n, seed), lo, hi)
    t = np.arange(n) / SR
    lfo = 0.65 + 0.25 * np.sin(2 * np.pi * 0.13 * t + seed) + 0.12 * np.sin(2 * np.pi * 0.31 * t + 2 * seed)
    air = filt(noise(n, seed + 50), 2500, 9000) * 0.05 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.19 * t + seed * 3))
    y = x * lfo * 0.22 + air * 0.25
    return y


def cricket(dur, f0, period, pulses, seed, jitter=0.08):
    """a field cricket: trains of a few pure pulses"""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    y = np.zeros(n)
    t = rng.uniform(0, period)
    while t < dur - 0.2:
        amp = rng.uniform(0.75, 1.0)
        for k in range(pulses):
            s = int((t + k * 0.031) * SR)
            tt = t_(0.019)
            f = f0 * (1 + 0.004 * rng.standard_normal())
            g = np.sin(2 * np.pi * f * tt + 0.3 * np.sin(2 * np.pi * 90 * tt)) * np.sin(np.pi * tt / 0.019) ** 1.6
            e = s + len(g)
            if e < n:
                y[s:e] += g * amp * (0.7 + 0.3 * k / max(pulses - 1, 1))
        t += period * (1 + jitter * rng.standard_normal())
    return y


def katydid(dur, seed):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = filt(noise(n, seed), 7200, 9400, 3)
    gate = np.maximum(np.sin(2 * np.pi * 27 * t), 0) ** 3 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.9 * t + seed)) ** 2
    return x * gate


def owl(seed=3):
    """a far owl: two soft round hoots"""
    out = np.zeros(int(1.5 * SR))
    for t0, d, f, a in ((0.0, 0.30, 352.0, 0.7), (0.46, 0.62, 338.0, 1.0)):
        t = t_(d)
        vib = 1 + 0.008 * np.sin(2 * np.pi * 6 * t)
        fall = 1 - 0.045 * (t / d) ** 2
        ph = 2 * np.pi * np.cumsum(f * vib * fall) / SR
        y = np.sin(ph) + 0.16 * np.sin(2 * ph) + 0.04 * np.sin(3 * ph)
        y += filt(noise(len(t), seed + int(t0 * 10)), 250, 520) * 0.35
        e = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 0.8
        s = int(t0 * SR)
        out[s:s + len(t)] += y * e * a
    return filt(out, None, 900)


def drip(seed, f=950.0):
    s, t = chirp(f, f * 2.1, 0.09)
    y = s * env(len(t), 0.002, 0.022)
    sp = filt(noise(int(0.12 * SR), seed), 1800, 6500) * env(int(0.12 * SR), 0.001, 0.016) * 0.20
    out = np.zeros(int(0.5 * SR))
    out[:len(sp)] += sp
    out[int(0.006 * SR):int(0.006 * SR) + len(y)] += y
    s2, t2 = chirp(f * 1.5, f * 2.4, 0.05)
    j = int(0.13 * SR)
    out[j:j + len(s2)] += s2 * env(len(t2), 0.002, 0.012) * 0.28
    return out


def rustle(dur, seed, density=70, lo=2500, hi=11000):
    """tiny scale-and-fur ticks"""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    y = np.zeros(n + 1000)
    for _ in range(int(density * dur) + 1):
        s = int(rng.uniform(0, max(n - 400, 1)))
        L = int(rng.uniform(60, 380))
        y[s:s + L] += noise(L, int(rng.integers(1e9))) * np.exp(-np.arange(L) / (L / 4)) * rng.uniform(0.2, 1.0)
    y = filt(y[:n], lo, hi)
    shape = np.sin(np.pi * np.linspace(0, 1, n)) ** 0.7
    return y * shape


# ------------------------------------------------------------------ the bat
def ping(strength=1.0, seed=1, f0=9200.0, f1=2900.0, dur=0.020):
    """an echolocation call pitched into hearing: a hard FM down-sweep with a second harmonic"""
    s, t = chirp(f0, f1, dur)
    s2, _ = chirp(f0 * 1.52, f1 * 1.52, dur)
    e = env(len(t), 0.0012, dur * 0.42)
    y = (s + 0.35 * s2) * e
    k = filt(noise(int(0.004 * SR), seed), 3000, 12000) * env(int(0.004 * SR), 0.0004, 0.001)
    y[:len(k)] += k * 0.5
    s3, t3 = chirp(f1 * 0.55, f1 * 0.40, dur * 2.2)
    body = s3 * env(len(t3), 0.002, dur * 0.7) * 0.25
    out = np.zeros(int(0.12 * SR))
    out[:len(y)] += y
    out[:len(body)] += body
    return out * strength


def wingbeat(seed, size=1.0, tight=1.0):
    """leathery membrane: a soft low whump of pushed air, then the skin snapping taut"""
    dur = 0.30 / tight
    n = int(dur * SR)
    t = np.arange(n) / SR
    fc = 110 + 380 * np.sin(np.pi * np.clip(t / (dur * 0.75), 0, 1)) ** 1.4
    air = sweep_filter(pink(n, seed), fc, q=0.9) * np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.8
    j = int(dur * 0.50 * SR)
    sl = filt(noise(int(0.07 * SR), seed + 9), 700, 2600) * env(int(0.07 * SR), 0.003, 0.012)
    air[j:j + len(sl)] += sl * 0.55
    th, tt = chirp(95, 48, 0.12)
    air[j:j + len(th)] += th * env(len(tt), 0.006, 0.035) * 0.9 * size
    leather = filt(noise(n, seed + 4), 1600, 5200) * (np.abs(filt(noise(n, seed + 5), None, 42, 2)) * 9) ** 2
    air += leather * np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 3 * 0.10
    return fade(air, 0.01, 0.03)


def screech(dur, seed, f0=5200.0, f1=2300.0):
    """the hunter's cry"""
    rng = np.random.default_rng(seed)
    t = t_(dur)
    u = t / dur
    jit = filt(rng.standard_normal(len(t)), None, 140, 2)
    jit /= np.std(jit) + 1e-9
    f = f0 * (f1 / f0) ** u * (1 + 0.055 * jit + 0.07 * np.sin(2 * np.pi * 47 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.tanh(2.4 * (np.sin(ph) + 0.45 * np.sin(2.01 * ph) + 0.22 * np.sin(3.02 * ph)))
    rasp = sweep_filter(noise(len(t), seed + 1), f * 1.1, q=2.2) * 3.0
    y = (y * 0.6 + rasp) * (0.7 + 0.3 * np.sign(np.sin(2 * np.pi * 63 * t)))
    e = np.sin(np.pi * np.clip(u * 0.93 + 0.035, 0, 1)) ** 0.55
    return fade(filt(y * e, 1200, 9500), 0.006, 0.02)


def rush(dur, seed, f_from=180, f_to=1900, peak=0.8, q=0.8):
    n = int(dur * SR)
    u = np.linspace(0, 1, n)
    fc = f_from * (f_to / f_from) ** u
    y = sweep_filter(pink(n, seed), fc, q=q)
    e = np.where(u < peak, (u / peak) ** 2.2, np.maximum((1 - u) / (1 - peak), 0) ** 1.3)
    return fade(y * e, 0.01, 0.02)


def heartbeat():
    out = np.zeros(int(0.6 * SR))
    for t0, f, a in ((0.0, 62, 1.0), (0.17, 52, 0.7)):
        s, t = chirp(f, f * 0.62, 0.22)
        j = int(t0 * SR)
        out[j:j + len(s)] += s * env(len(t), 0.008, 0.055) * a
    return filt(out, None, 220)


def creak(dur, seed):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    y = np.zeros(n)
    t = 0.0
    while t < dur - 0.05:
        j = int(t * SR)
        L = int(0.012 * SR)
        f = rng.uniform(220, 520)
        tt = np.arange(L) / SR
        y[j:j + L] += np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.0025) * rng.uniform(0.3, 1.0)
        t += rng.uniform(0.012, 0.055) * (1 + 2.5 * t / dur)
    return filt(y, 150, 2400)


# ------------------------------------------------------------------ the light
def glass(dur, freqs, attack, decay, seed=0, trem=0.0):
    t = t_(dur)
    rng = np.random.default_rng(seed)
    y = np.zeros_like(t)
    for i, f in enumerate(freqs):
        a = 1.0 / (1 + 0.5 * i)
        y += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * (1 + trem * np.sin(2 * np.pi * rng.uniform(5, 11) * t))
        y += a * 0.4 * np.sin(2 * np.pi * f * 1.0031 * t + rng.uniform(0, 6))
    return y * env(len(t), attack, decay) / len(freqs)


def snap():
    """the wings: a whip-crack of membrane and scale"""
    out = np.zeros(int(0.7 * SR))
    k = noise(int(0.0035 * SR), 5) * env(int(0.0035 * SR), 0.0002, 0.0009)
    out[:len(k)] += k * 3.2
    c = filt(noise(int(0.25 * SR), 6), 1800, 12000) * env(int(0.25 * SR), 0.0008, 0.032)
    out[:len(c)] += c * 1.5
    s, t = chirp(3400, 160, 0.085)
    out[:len(s)] += s * env(len(t), 0.001, 0.022) * 1.1
    s, t = chirp(190, 62, 0.25)
    out[:len(s)] += s * env(len(t), 0.002, 0.06) * 1.2
    j = int(0.014 * SR)
    c = filt(noise(int(0.12 * SR), 7), 700, 5000) * env(int(0.12 * SR), 0.001, 0.02)
    out[j:j + len(c)] += c * 0.9
    r = rustle(0.30, 8, 380, 3000, 13000)
    out[j:j + len(r)] += r * 0.5
    return fade(out, 0.0004, 0.05)


def boom(dur=2.2, f0=86.0, f1=31.0, seed=11):
    t = t_(dur)
    f = f1 + (f0 - f1) * np.exp(-t / 0.22)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + 0.25 * np.sin(2 * ph) * np.exp(-t / 0.18)
    y = np.tanh(1.7 * y) * env(len(t), 0.004, dur * 0.30)
    th = filt(noise(len(t), seed), None, 190) * env(len(t), 0.002, 0.11) * 2.2
    return fade(y + th, 0.001, 0.2)


def whoom(dur, seed, f_hi=9000.0, f_lo=260.0, decay=0.55):
    """the wave of light leaving the wings"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    fc = f_lo + (f_hi - f_lo) * np.exp(-t / (decay * 0.7))
    L = sweep_filter(pink(n, seed), fc, q=0.65)
    R = sweep_filter(pink(n, seed + 1), fc * 1.07, q=0.65)
    e = env(n, 0.012, decay)
    return fade(np.stack([L * e, R * e], 1), 0.001, 0.1)


def shimmer(dur, seed, n_grains=260, lo=2400, hi=9500, decay=0.9, attack=0.02):
    """sparks: hundreds of tiny struck-glass grains thrown across the stereo field"""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    y = np.zeros((n, 2))
    scale = np.array([0, 2, 4, 7, 9, 11])          # D major, lydian-bright
    for _ in range(n_grains):
        t0 = min(rng.exponential(decay), dur - 0.15)
        midi = 62 + 12 * rng.integers(3, 5) + scale[rng.integers(0, len(scale))]
        f = 440 * 2 ** ((midi - 69) / 12)
        f = float(np.clip(f, lo, hi)) * (1 + rng.normal(0, 0.003))
        d = rng.uniform(0.03, 0.13)
        tt = t_(d)
        g = np.sin(2 * np.pi * f * tt) * env(len(tt), 0.0015, d * 0.28)
        a = rng.uniform(0.15, 1.0) ** 2 * np.exp(-t0 / (decay * 1.6)) * min(t0 / max(attack, 1e-3) + 0.25, 1)
        pan = rng.uniform(-1, 1)
        j = int(t0 * SR)
        y[j:j + len(g), 0] += g * a * np.sqrt(0.5 * (1 - pan))
        y[j:j + len(g), 1] += g * a * np.sqrt(0.5 * (1 + pan))
    return fade(y, 0.001, 0.15)


def shing(seed=4):
    t = t_(0.9)
    y = np.zeros_like(t)
    for f, d, a in ((1175, 0.30, 1.0), (2349, 0.24, 0.8), (2960, 0.20, 0.55), (4186, 0.16, 0.45), (6272, 0.09, 0.3)):
        y += a * np.sin(2 * np.pi * f * t * (1 + 0.004 * np.exp(-t / 0.05))) * np.exp(-t / d)
    y += filt(noise(len(t), seed), 5000, 13000) * np.exp(-t / 0.035) * 1.4
    return fade(y * np.clip(t / 0.003, 0, 1), 0.001, 0.08)


def lid(seed, opening=False):
    """a vast soft eyelid"""
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    fc = 90 + 520 * (t / 0.45 if opening else 1 - t / 0.45)
    y = sweep_filter(pink(n, seed), fc, q=0.8) * np.sin(np.pi * t / 0.45) ** 1.5
    s, tt = chirp(70, 44, 0.3)
    y[:len(s)] += s * env(len(tt), 0.015, 0.09) * 1.3
    return fade(y, 0.01, 0.04)


def bristle(dur, seed):
    """a loaded brush dragged across canvas"""
    n = int(dur * SR)
    rng = np.random.default_rng(seed)
    x = filt(rng.standard_normal(n), 1400, 6800)
    grain = np.abs(filt(rng.standard_normal(n), None, 85, 2))
    grain /= grain.max() + 1e-9
    t = np.arange(n) / SR
    strokes = np.zeros(n)
    k = 8                                   # one stroke per letter
    for i in range(k):
        c = (i + 0.5) / k * dur
        strokes += np.exp(-((t - c) / (dur / k * 0.34)) ** 2) * rng.uniform(0.65, 1.0)
    return fade(x * (0.35 + 0.65 * grain) * strokes, 0.01, 0.05)
