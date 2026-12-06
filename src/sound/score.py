"""The score of WINGSPAN, written note by note against the picture.

A four-note moth motif (rising fourth, rising third, falling step) is first a tiny celesta figure,
returns enormous in horns and choir when the eyes open, and shrinks back to the celesta at the end.
Parts are written as MIDI here and voiced by FluidSynth with the MuseScore General soundfont (MIT);
every stem is mixed in sound/mix.py.
"""
import os, subprocess
import numpy as np
import mido

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SF = os.path.join(ROOT, "audio", "sf", "MuseScore_General.sf3")
OUT = os.path.join(ROOT, "audio", "stems")
SR = 48000
LEN = 22.0
TPB = 480                      # ticks per beat at 120 bpm -> 960 ticks a second


def at(frame):
    return (frame - 1) / 24.0


N = dict(C=0, Db=1, D=2, Eb=3, E=4, F=5, Gb=6, G=7, Ab=8, A=9, Bb=10, B=11)
N.update({"C#": 1, "D#": 3, "F#": 6, "G#": 8, "A#": 10})


def p(s):
    return 12 * (int(s[-1]) + 1) + N[s[:-1]]


class Part:
    def __init__(self, name, program, bank=0, drum=False, seed=1):
        self.name, self.program, self.bank, self.drum = name, program, bank, drum
        self.ev = []
        self.rng = np.random.default_rng(seed)

    def note(self, t, dur, pitch, vel, human=0.006):
        ps = [pitch] if not isinstance(pitch, (list, tuple)) else pitch
        for q in ps:
            q = p(q) if isinstance(q, str) else q
            t0 = max(t + self.rng.uniform(-human, human), 0.0)
            v = int(np.clip(vel + self.rng.integers(-3, 4), 1, 127))
            self.ev.append((t0, 1, "note_on", q, v))
            self.ev.append((max(t0 + dur, t0 + 0.02), 0, "note_off", q, 0))

    def cc(self, t, num, val):
        self.ev.append((max(t, 0.0), 0.5, "control_change", num, int(np.clip(val, 0, 127))))

    def swell(self, t0, t1, a, b, num=11, curve=1.0):
        n = max(int((t1 - t0) * 40), 2)
        for i in range(n + 1):
            u = (i / n) ** curve
            self.cc(t0 + (t1 - t0) * i / n, num, a + (b - a) * u)

    def write(self, path):
        mid = mido.MidiFile(ticks_per_beat=TPB)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        ch = 9 if self.drum else 0
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        if not self.drum:
            tr.append(mido.Message("control_change", channel=ch, control=0, value=self.bank, time=0))
            tr.append(mido.Message("program_change", channel=ch, program=self.program, time=0))
        tr.append(mido.Message("control_change", channel=ch, control=7, value=100, time=0))
        last = 0
        for t, _, kind, a, b in sorted(self.ev, key=lambda e: (e[0], e[1])):
            tick = int(round(t * TPB * 2))
            d = tick - last
            last = tick
            if kind == "control_change":
                tr.append(mido.Message(kind, channel=ch, control=a, value=b, time=d))
            else:
                tr.append(mido.Message(kind, channel=ch, note=a, velocity=b, time=d))
        tr.append(mido.MetaMessage("end_of_track", time=int((LEN + 3.0) * TPB * 2) - last))
        mid.save(path)


def compose():
    parts = {}

    def P(name, prog, **kw):
        parts[name] = Part(name, prog, seed=len(parts) + 3, **kw)
        return parts[name]

    celesta = P("celesta", 8)
    musicbox = P("musicbox", 10)
    harp = P("harp", 46)
    bells = P("bells", 14)
    low = P("lowstr", 49)           # slow strings, the night's floor
    bass = P("bass", 43)
    trem = P("tremolo", 44)
    strings = P("strings", 48)
    spicc = P("spicc", 48)
    horns = P("horns", 60)
    brass = P("brass", 61)
    trom = P("trombone", 57)
    tuba = P("tuba", 58)
    choir = P("choir", 52)
    oohs = P("oohs", 53)
    timp = P("timpani", 47)
    taiko = P("taiko", 116)
    perc = P("perc", 0, drum=True)

    # ---------------------------------------------------------------- 1  alone  (0.0 – 4.0)
    low.cc(0, 11, 8)
    low.note(0.05, 4.25, ["D2", "A2"], 52)
    low.swell(0.05, 2.8, 8, 62)
    low.swell(3.2, 4.2, 62, 20)
    oohs.cc(0, 11, 10)
    oohs.note(1.05, 2.9, ["F4", "A4"], 34)
    oohs.swell(1.05, 2.6, 10, 46)
    oohs.swell(3.0, 3.95, 46, 4)
    # the moth's motif, tiny
    for t, d, n, v in ((2.18, 0.50, "A5", 46), (2.64, 0.50, "D6", 52), (3.08, 0.62, "F6", 46), (3.66, 1.3, "E6", 40)):
        celesta.note(t, d, n, v)
    harp.note(3.66, 1.0, ["A3"], 30)

    # ---------------------------------------------------------------- 2  listening  (4.0 – 6.5)
    bass.cc(0, 11, 30)
    bass.note(4.05, 1.25, "D2", 34)
    bass.swell(4.05, 5.25, 30, 12)
    trem.cc(0, 11, 4)
    trem.note(at(124.5), 1.40, ["D5", "Eb5"], 46)
    trem.swell(at(124.5), at(129), 4, 34)
    trem.swell(at(129.5), at(137), 34, 12)
    trem.note(at(139), 1.25, ["A4", "Bb4", "Eb5"], 58)
    trem.swell(at(139), at(156.6), 10, 100, curve=2.0)
    bass.note(at(139), 0.75, "Eb2", 52)
    bass.swell(at(139), at(143), 20, 70)
    bass.swell(at(143), at(156), 70, 90)
    perc.note(at(145), 0.5, 35, 40)
    harp.note(at(129), 0.4, ["Eb6"], 44)

    # ---------------------------------------------------------------- 3  hunter  (6.5 – 8.5)
    t = at(157)
    taiko.note(t, 0.8, "D2", 112)
    timp.note(t, 0.8, "D2", 102)
    trom.note(t, 0.85, ["D2", "A2"], 92)
    tuba.note(t, 0.9, "D1", 96)
    bass.note(t, 2.0, "D2", 80)
    bass.cc(t, 11, 100)
    horns.cc(0, 11, 80)
    horns.note(at(170), 0.40, ["D3", "Ab3"], 74)
    horns.note(at(180), 0.62, ["Eb3", "A3"], 86)
    for i, f in enumerate(np.arange(157, 205, 4.0)):
        spicc.note(at(f), 0.085, "D3" if i % 4 != 3 else "Eb3", 56 + i * 3)
    for f, v in ((187, 82), (194.8, 100), (200.4, 90)):
        taiko.note(at(f), 0.5, "A1", v)
        brass.note(at(f), 0.20, ["D3", "Eb3", "A3"], v - 18)
    trem.note(at(172), 1.35, ["D5", "Ab5"], 62)
    trem.swell(at(172), at(204), 40, 104)

    # ---------------------------------------------------------------- 4  dive  (8.5 – 10.7)
    pings = (206.0, 214.0, 221.0, 227.0, 232.5, 237.5, 241.8, 245.6, 248.8, 251.6, 254.2, 256.4)
    for i, f in enumerate(pings):
        v = 70 + i * 4
        timp.note(at(f), 0.2, "D2" if i % 2 == 0 else "Eb2", v)
        taiko.note(at(f), 0.25, "D2", v - 6)
    f = 205.0
    i = 0
    cell = ["D3", "D4", "Eb4", "D4", "F4", "D4", "Eb4", "A3"]
    while f < 256.0:
        lift = 0 if f < 232 else (1 if f < 245 else 3)
        spicc.note(at(f), 0.07, p(cell[i % 8]) + lift, 64 + int((f - 205) * 0.95))
        f += 2.6 - 0.9 * (f - 205) / 51
        i += 1
    spicc.swell(at(205), at(256), 70, 127)
    brass.note(at(206), 0.55, ["D3", "A3"], 76)
    brass.note(at(221), 0.65, ["Eb3", "Bb3", "E4"], 88)
    horns.note(at(234), 0.95, ["D4", "Eb4"], 90)
    horns.swell(at(234), at(256), 60, 127)
    brass.note(at(241), 0.66, ["Eb3", "A3", "D4", "Ab4"], 100)
    brass.swell(at(241), at(256.6), 50, 127, curve=1.6)
    trem.note(at(222), 1.43, ["A5", "Bb5", "E6"], 82)
    trem.swell(at(222), at(256.5), 40, 127, curve=1.4)
    trem.cc(at(257.2), 11, 0)
    brass.cc(at(257.2), 11, 0)
    horns.cc(at(257.2), 11, 0)

    # ---------------------------------------------------------------- 5  the last instant  (10.7 – 12.0)
    low.cc(at(258), 11, 40)
    low.note(at(258), 1.0, ["D1", "D2"], 46)
    low.swell(at(262), at(280), 40, 0)
    harp.note(at(279), 0.5, "A6", 34)
    celesta.note(at(284), 0.3, "A6", 30)

    # ---------------------------------------------------------------- 6  the eyes  (12.2 – 16.3)
    E = at(294.3)
    for q, notes, vel in ((brass, ["D3", "A3", "D4", "F#4", "A4"], 118), (strings, ["D3", "A3", "F#4", "D5", "A5", "D6"], 116),
                          (choir, ["D4", "F#4", "A4", "D5", "F#5"], 120), (trom, ["D2", "A2", "D3"], 118),
                          (tuba, ["D1", "D2"], 116)):
        q.cc(E - 0.02, 11, 127)
        q.note(E, 1.90, notes, vel, 0.003)
    bass.cc(E - 0.02, 11, 127)
    bass.note(E, 1.9, ["D1", "D2"], 118)
    taiko.note(E, 1.6, "D2", 127, 0.0)
    taiko.note(E + 0.012, 1.6, "A1", 120, 0.0)
    timp.note(E, 1.6, "D2", 127, 0.0)
    perc.note(E, 2.5, 49, 116)
    perc.note(E, 2.5, 57, 104)
    perc.note(E, 1.0, 35, 127)
    bells.note(E, 2.0, ["D4", "A4", "D5"], 108)
    for i, n in enumerate(["D5", "F#5", "A5", "D6", "E6", "F#6", "A6", "D7"]):
        celesta.note(E + 0.05 + i * 0.045, 1.2, n, 88 - i * 3)
        harp.note(E + 0.02 + i * 0.045, 1.0, p(n) - 12, 92)
    # the motif, now the size of the forest
    for t0, d, n, v in ((at(297), 0.52, "A3", 112), (at(310), 0.64, "D4", 118), (at(329.6), 0.58, "F#4", 124),
                        (at(343), 0.66, "F4", 122), (at(359), 0.66, "G4", 124), (at(375), 0.70, "A4", 127)):
        horns.note(t0, d, n, v)
        horns.note(t0, d, p(n) + 12, v - 14)
    horns.cc(E, 11, 127)
    # the blink: the whole orchestra holds its breath
    for q in (strings, choir, brass, bass, trom, tuba):
        q.swell(at(316), at(321), 127, 62)
        q.swell(at(325), at(329.6), 62, 127, curve=2.0)
    brass.note(at(329.6), 0.55, ["D3", "A3", "D4", "F#4"], 122)
    strings.note(at(329.6), 0.55, ["F#5", "A5", "D6"], 116)
    taiko.note(at(329.6), 0.9, "D2", 118)
    perc.note(at(329.6), 1.2, 35, 110)
    # three pulses of the display: bVI, bVII, I
    for f, chord, top in ((343, ["Bb2", "F3", "Bb3", "D4", "F4"], ["D5", "F5", "Bb5"]),
                          (359, ["C3", "G3", "C4", "E4", "G4"], ["E5", "G5", "C6"]),
                          (375, ["D3", "A3", "D4", "F#4", "A4"], ["F#5", "A5", "D6"])):
        t0 = at(f)
        brass.note(t0, 0.64, chord, 120)
        choir.note(t0, 0.66, [p(n) + 12 for n in chord[1:]], 122)
        strings.note(t0, 0.66, top, 118)
        trom.note(t0, 0.62, p(chord[0]) - 12, 118)
        tuba.note(t0, 0.62, p(chord[0]) - 12, 112)
        bass.note(t0, 0.64, p(chord[0]) - 12, 118)
        taiko.note(t0, 0.7, "D2", 122)
        timp.note(t0, 0.7, p(chord[0]) - 12 if p(chord[0]) - 12 >= 36 else p(chord[0]), 116)
        perc.note(t0, 1.0, 35, 112)
        bells.note(t0, 1.0, top[0], 96)
        for i, n in enumerate(top):
            celesta.note(t0 + 0.06 * i, 0.5, p(n) + 12, 70)
    for f in (369, 371, 373):
        timp.note(at(f), 0.12, "A2", 88 + (f - 369) * 6)

    # ---------------------------------------------------------------- 7  flight  (16.3 – 18.0)
    t0 = at(391)
    strings.note(t0, 1.75, ["D4", "A4", "E5", "F#5"], 104)
    choir.note(t0, 1.75, ["A4", "D5", "F#5", "A5"], 108)
    brass.note(t0, 0.4, ["D3", "A3", "F#4"], 96)
    horns.note(at(394), 0.42, "E4", 104)
    horns.note(at(404), 1.30, "F#4", 108)
    bass.note(t0, 1.8, "D2", 100)
    perc.note(t0, 1.5, 49, 84)
    run = ["D5", "E5", "F#5", "A5", "B5", "D6", "E6", "F#6", "A6", "B6", "D7"]
    for i, n in enumerate(run):
        harp.note(at(398) + i * 0.052, 0.5, n, 74 + i * 2)
    for i, f in enumerate((397, 403, 408, 413, 418)):
        taiko.note(at(f), 0.4, "D2", 96 - i * 11)
    for q in (strings, choir, brass, horns, bass):
        q.swell(at(420), at(433), 127, 96)

    # ---------------------------------------------------------------- 8  fold  (18.0 – 19.5)
    t0 = at(433)
    choir.note(t0, 1.05, ["D4", "F#4", "A4"], 84)
    strings.note(t0, 1.05, ["D3", "A3", "F#4"], 80)
    for q in (choir, strings, bass, horns):
        q.swell(at(434), at(457), 96, 2, curve=0.7)
    fall = ["D7", "A6", "F#6", "D6", "A5", "F#5", "D5", "A4", "F#4", "D4", "A3", "D3"]
    tt = at(434)
    for i, n in enumerate(fall):
        harp.note(tt, 0.35, n, 78 - i * 3)
        tt += 0.050 + i * 0.0048
    low.cc(at(452), 11, 8)
    low.note(at(458), 3.5, ["D2", "A2"], 44)
    low.swell(at(458), at(474), 8, 40)
    low.swell(at(508), at(527), 40, 0)
    bass.cc(at(458), 11, 0)

    # ---------------------------------------------------------------- 9  small again  (19.5 – 22.0)
    for t0, d, n, v in ((at(486), 0.42, "A5", 42), (at(495), 0.42, "D6", 46), (at(503), 0.50, "F#6", 40),
                        (at(514.3), 1.3, "E6", 50)):
        musicbox.note(t0, d, n, v)
        celesta.note(t0, d, n, v - 12)
    harp.note(at(515), 0.9, ["D3", "A3"], 34)
    celesta.note(at(521.5), 0.7, "D6", 28)
    return parts


def render():
    os.makedirs(OUT, exist_ok=True)
    parts = compose()
    for name, part in parts.items():
        mp = os.path.join(OUT, name + ".mid")
        wp = os.path.join(OUT, name + ".wav")
        part.write(mp)
        subprocess.run(["fluidsynth", "-ni", "-q", "-R", "0", "-C", "0", "-g", "0.5", "-r", str(SR), "-O", "float", "-F", wp,
                        SF, mp], check=True, stdout=subprocess.DEVNULL)
    print("rendered", len(parts), "stems")


if __name__ == "__main__":
    render()
