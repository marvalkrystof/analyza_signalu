"""Úloha 4 – Digitální filtrace"""

from pathlib import Path

import numpy as np
from scipy import signal as sg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 1000  # [Hz]: Nyquist 500 Hz > 171 Hz
T_DELKA = 20  # [s]
FREKVENCE = (13, 45, 93, 171)  # [Hz]
SEED = 2026
T_USTALENY = 1  # [s] spektra výstupů až po přechodovém ději (nejdelší FIR odezva 0,6 s)
GPASS, GSTOP = 0.6, 65  # IIR: zvlnění v propustném pásmu, útlum v nepropustném pásmu [dB]
OUT = Path(__file__).resolve().parent / "output"


def uloz(fig, nazev):
    for pripona in ("pdf", "png"):
        (OUT / pripona).mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / pripona / f"{nazev}.{pripona}", dpi=130)
    plt.close(fig)


def spektrum(x):
    """Jednostranné amplitudové spektrum (sinusovka s amplitudou 1 má hodnotu 1)."""
    a = np.abs(np.fft.rfft(x)) * 2 / x.size
    a[0] /= 2
    if x.size % 2 == 0:
        a[-1] /= 2  # Nyquistova složka se nezdvojuje
    return np.fft.rfftfreq(x.size, 1 / FS), a


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


class Filtr:
    def __init__(self, nazev, kind, koef, rad, predikce=""):
        self.nazev, self.kind, self.koef, self.rad, self.predikce = nazev, kind, koef, rad, predikce

    def H(self, f):
        w = 2 * np.pi * np.asarray(f, float) / FS
        return sg.freqz(self.koef, 1, worN=w)[1] if self.kind == "FIR" else sg.sosfreqz(self.koef, worN=w)[1]

    def filt(self, x):
        return sg.lfilter(self.koef, 1, x) if self.kind == "FIR" else sg.sosfilt(self.koef, x)

    def zpozdeni(self, f):
        """Skupinové zpoždění [ms] (numerická derivace fáze)."""
        f, d = np.asarray(f, float), 0.02
        return -np.angle(self.H(f + d) / self.H(f - d)) / (4 * np.pi * d) * 1000


def fir(nazev, typ, rad, mez, okno, predikce=""):
    b = sg.firwin(rad + 1, mez, window=okno, pass_zero=typ in ("lowpass", "bandstop"), fs=FS)  # obdoba fir1
    return Filtr(f"{nazev}, {okno}, řád {rad}", "FIR", b, rad, predikce)


def iir(nazev, typ, wp, ws, predikce="", rodina="ellip"):
    ordf = {"butter": sg.buttord, "cheby1": sg.cheb1ord, "cheby2": sg.cheb2ord, "ellip": sg.ellipord}[rodina]
    n, wn = ordf(wp, ws, GPASS, GSTOP, fs=FS)  # nejnižší řád splňující požadavky
    sos = sg.iirfilter(n, wn, rp=GPASS, rs=GSTOP, btype=typ, ftype=rodina, output="sos", fs=FS)
    rad = 2 * n if typ in ("bandpass", "bandstop") else n
    return Filtr(f"{nazev}, {rodina}, řád {rad}", "IIR", sos, rad, predikce)


def over(flt, prop, zad):
    """Největší pokles v propustném a nejmenší útlum v nepropustném pásmu [dB]."""
    f = np.linspace(0, FS / 2, 200001)
    h = db(flt.H(f))
    maska = lambda pasma: np.any([(f >= lo) & (f <= hi) for lo, hi in pasma], axis=0)
    return -h[maska(prop)].min(), -h[maska(zad)].max()


def zesileni(flt):
    return "/".join(f"{g:.1f}" for g in db(flt.H(FREKVENCE)))


def kresli_filtr(i, flt, t, x1, x2, konec, ymax):
    """konec a ymax jsou společné pro FIR a IIR filtr téhož typu (stejné osy pro porovnání)."""
    fig, osy = plt.subplots(3, 1, figsize=(11.69, 9), layout="constrained")
    fig.suptitle(f"Filtr {i}: {flt.nazev}", fontsize=13)
    f = np.linspace(0, FS / 2, 4001)
    osy[0].plot(f, db(flt.H(f)), "k")
    osy[0].set(title="Amplitudová charakteristika", xlabel="f [Hz]", ylabel="|H| [dB]", ylim=(-120, 5))
    m = t < konec
    u = t >= T_USTALENY
    for x, jm in ((x2, "x₂ (σ = 0,8)"), (x1, "x₁ (σ = 0,2)")):
        y = flt.filt(x)
        osy[1].plot(t[m], y[m], lw=0.9, label=f"výstup z {jm}")
        fr, a = spektrum(y[u])
        osy[2].plot(fr, db(a), lw=0.6, label=f"výstup z {jm}")
    osy[1].set(title=f"Výstup od začátku záznamu (0–{konec:g} s)", xlabel="t [s]", ylabel="amplituda", xlim=(0, konec), ylim=(-ymax, ymax))
    osy[2].set(title=f"Amplitudové spektrum výstupu (t ≥ {T_USTALENY} s)", xlabel="f [Hz]", ylabel="amplituda [dB]", ylim=(-100, 10))
    for a in osy:
        a.grid(alpha=0.3)
        if a is not osy[0]:
            a.legend(fontsize=8, loc="upper right")
    for a in (osy[0], osy[2]):
        a.set_xlim(0, FS / 2)
        for fk in FREKVENCE:
            a.axvline(fk, color="gray", ls=":", lw=0.8)
    uloz(fig, f"filtr{i}")


def main():
    # 1 vstupní signál
    t = np.arange(T_DELKA * FS) / FS
    s = sum(np.sin(2 * np.pi * f * t) for f in FREKVENCE)
    v = np.random.default_rng(SEED).standard_normal(t.size)  # ekvivalent randn
    x1, x2 = s + 0.2 * v, s + 0.8 * v
    print(f"fs = {FS} Hz, FFT N = {t.size}, Δf = {FS / t.size} Hz")

    fig, osy = plt.subplots(3, 3, figsize=(11.69, 9), layout="constrained", width_ratios=(2, 1, 2))
    for r, (jm, x) in enumerate((("s[n]", s), ("x₁ = s + 0,2 v", x1), ("x₂ = s + 0,8 v", x2))):
        osy[r, 0].plot(t, x, lw=0.3)
        osy[r, 0].set(title=f"{jm} – celý záznam", xlabel="t [s]", ylabel="amplituda")
        osy[r, 1].plot(t[t < 0.1], x[t < 0.1], lw=0.9)
        osy[r, 1].set(title="detail 0–0,1 s", xlabel="t [s]", ylabel="amplituda")
        osy[r, 2].plot(*spektrum(x), lw=0.8)
        osy[r, 2].set(title="amplitudové spektrum", xlabel="f [Hz]", ylabel="amplituda", xlim=(0, FS / 2), ylim=(0, 1.1))
    for a in osy.ravel():
        a.grid(alpha=0.3)
    uloz(fig, "vstupni_signaly")

    # 2 osm filtrů; předpověď P/T/S pro 13/45/93/171 Hz zapsaná před filtrací
    filtry = [
        fir("FIR dolní propust 15 Hz", "lowpass", 100, 15, "hamming", "TSSS"),
        iir("IIR dolní propust 15/30 Hz", "lowpass", 15, 30, "PSSS"),
        fir("FIR horní propust 94 Hz", "highpass", 50, 94, "hann", "SSTP"),
        iir("IIR horní propust 94/110 Hz", "highpass", 110, 94, "SSSP"),
        fir("FIR pásmová propust 20–80 Hz", "bandpass", 300, [20, 80], "hamming", "SPSS"),
        iir("IIR pásmová propust 20–80 Hz", "bandpass", [20, 80], [13, 93], "SPSS"),
        fir("FIR pásmová zádrž 40–50 Hz", "bandstop", 600, [40, 50], "hamming", "PSPP"),
        iir("IIR pásmová zádrž 40–50 Hz", "bandstop", [30, 60], [40, 50], "PSPP"),
    ]
    print("\nOvěření IIR (pokles v propustném / útlum v nepropustném pásmu [dB]):")
    pasma = {1: ([(0, 15)], [(30, 500)]), 3: ([(110, 500)], [(0, 94)]),
             5: ([(20, 80)], [(0, 13), (93, 500)]), 7: ([(0, 30), (60, 500)], [(40, 50)])}
    for idx, (prop, zad) in pasma.items():
        print(f"  {filtry[idx].nazev}: " + " / ".join(f"{x:.2f}" for x in over(filtry[idx], prop, zad)))

    # 3 filtrace a vyhodnocení
    print("\nZesílení na 13/45/93/171 Hz [dB], předpověď × výsledek (P ≥ −1 dB, S ≤ −20 dB, jinak T):")
    for i, flt in enumerate(filtry, start=1):
        vysledek = "".join("P" if g >= -1 else "S" if g <= -20 else "T" for g in db(flt.H(FREKVENCE)))
        print(f"  {i}. {flt.nazev:42s} {zesileni(flt):>24s} | {flt.predikce} × {vysledek}")
        # FIR a IIR téhož typu (dvojice 1+2, 3+4, ...) mají stejný časový úsek i osy
        par = filtry[(i - 1) // 2 * 2 : (i - 1) // 2 * 2 + 2]
        konec = max(0.3, par[0].rad / FS + 0.2)  # FIR: přechodový děj trvá rad/FS
        ymax = 1.1 * max(np.abs(f_.filt(x2)[t < konec]).max() for f_ in par)
        kresli_filtr(i, flt, t, x1, x2, konec, ymax)

    # 4a výměna oken
    print("\nVýměna oken (zesílení na 13/45/93/171 Hz [dB]):")
    lp_b, hp_a = fir("FIR dolní propust 15 Hz", "lowpass", 100, 15, "hann"), fir("FIR horní propust 94 Hz", "highpass", 50, 94, "hamming")
    fig, osy = plt.subplots(2, 2, figsize=(11.69, 8), layout="constrained")
    f = np.linspace(0, FS / 2, 8001)
    m = (t >= 10) & (t < 10.3)
    for sl, dvojice in enumerate(((filtry[0], lp_b), (filtry[2], hp_a))):
        for flt in dvojice:
            print(f"  {flt.nazev:42s} {zesileni(flt)}")
            osy[0, sl].plot(f, db(flt.H(f)), label=flt.nazev)
            osy[1, sl].plot(t[m], flt.filt(x2)[m], lw=0.9, label=flt.nazev)
        osy[0, sl].set(title="Amplitudová charakteristika", xlabel="f [Hz]", ylabel="|H| [dB]", ylim=(-110, 5))
        osy[1, sl].set(title="Výstup z x₂", xlabel="t [s]")
    for a in osy.ravel():
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    uloz(fig, "porovnani_oken")

    # 4b FIR × IIR
    print("\nFIR × IIR (zpoždění na 13/45/93/171 Hz [ms]):")
    fig, osy = plt.subplots(2, 2, figsize=(11.69, 8), layout="constrained")
    fb = np.linspace(1, FS / 2 - 1, 4000)
    for r, dvojice in enumerate(((filtry[4], filtry[5]), (filtry[6], filtry[7]))):
        for flt in dvojice:
            print(f"  {flt.nazev:42s} " + "/".join(f"{z:.1f}" for z in flt.zpozdeni(FREKVENCE)))
            osy[r, 0].plot(f, db(flt.H(f)), label=flt.nazev)
            osy[r, 1].plot(fb, np.where(db(flt.H(fb)) > -40, flt.zpozdeni(fb), np.nan), label=flt.nazev)
        osy[r, 0].set(title="Amplitudová charakteristika", xlabel="f [Hz]", ylabel="|H| [dB]", ylim=(-100, 5))
        osy[r, 1].set(title="Skupinové zpoždění (kde |H| > −40 dB)", xlabel="f [Hz]", ylabel="[ms]")
    for a in osy.ravel():
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    uloz(fig, "porovnani_fir_iir")

    # 4c rodiny IIR
    print("\nRodiny IIR dolní propusti 15/30 Hz (pokles / útlum [dB], zpoždění na 15 Hz):")
    fig, osy = plt.subplots(1, 2, figsize=(11.69, 4.5), layout="constrained")
    fz = np.linspace(0.2, 60, 6000)
    for rodina in ("butter", "cheby1", "cheby2", "ellip"):
        flt = iir("LP", "lowpass", 15, 30, rodina=rodina)
        p, u = over(flt, [(0, 15)], [(30, 500)])
        print(f"  {flt.nazev:24s} {p:.2f} / {u:.1f}, {flt.zpozdeni([15])[0]:.0f} ms")
        osy[0].plot(fz, db(flt.H(fz)), label=flt.nazev)
        osy[1].plot(fz, np.degrees(np.unwrap(np.angle(flt.H(fz)))), label=flt.nazev)
    osy[0].set(title="Amplitudová charakteristika", xlabel="f [Hz]", ylabel="|H| [dB]", ylim=(-110, 5))
    osy[1].set(title="Fázová charakteristika", xlabel="f [Hz]", ylabel="fáze [°]")
    for a in osy:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    uloz(fig, "porovnani_rodin_iir")

    # 4d filter × filtfilt (IIR dolní propust)
    flt = filtry[1]
    fig, osy = plt.subplots(1, 3, figsize=(11.69, 4.5), layout="constrained")
    fig.suptitle(f"filter × filtfilt: {flt.nazev}", fontsize=13)
    f = np.linspace(0.5, 100, 4000)
    h = flt.H(f)
    osy[0].plot(f, db(h), label="filter: |H|")
    osy[0].plot(f, db(h**2), "--", label="filtfilt: |H|²")
    osy[0].set(title="Amplitudová charakteristika", xlabel="f [Hz]", ylabel="[dB]", ylim=(-140, 5))
    osy[1].plot(f, np.degrees(np.unwrap(np.angle(h))), label="filter")
    osy[1].plot(f, 0 * f, "--", label="filtfilt")
    osy[1].set(title="Fázová charakteristika", xlabel="f [Hz]", ylabel="[°]")
    osy[2].plot(t[m], np.sin(2 * np.pi * 13 * t[m]), "k--", lw=0.9, label="složka 13 Hz")
    osy[2].plot(t[m], flt.filt(x2)[m], label="filter")
    osy[2].plot(t[m], sg.sosfiltfilt(flt.koef, x2)[m], label="filtfilt")
    osy[2].set(title="Výstup z x₂", xlabel="t [s]")
    for a in osy:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    uloz(fig, "filter_vs_filtfilt")
    g = db(flt.H([13]))[0]
    print(f"\nfilter × filtfilt na 13 Hz: zesílení {g:.2f} / {2 * g:.2f} dB, fáze {np.degrees(np.angle(flt.H([13]))[0]):.0f}° / 0°")


if __name__ == "__main__":
    main()
