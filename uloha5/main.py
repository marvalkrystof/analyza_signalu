"""Úloha 5 – Vlnková transformace: CWT spánkového EEG a DWT signálu EKG."""

from pathlib import Path

import numpy as np
import pywt
from scipy.io import loadmat
from scipy.signal import stft
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "output"

FS_EEG = 256  # [Hz] spánkové EEG, kanál C3
USEK_MIN = 282  # začátek 2min úseku [min]: čistý úsek hlubokého spánku (převaha delta 0,5–4 Hz)
DELKA_S = 120
F_EEG = np.geomspace(0.5, 30, 120)  # frekvence scalogramu [Hz], log. rozestup jako škály
VLNKY_CWT = ("cmor1.5-1.0", "mexh", "gaus4")
VYBRANA_CWT = "cmor1.5-1.0"

FS_EKG = 250  # [Hz]
VLNKY_DWT = ("db4", "sym6", "coif3")
VYBRANA_DWT = "db4"
UROVNE = 8  # A8 = 0–0,49 Hz (dech, drift), D2 = 31–62,5 Hz (síť 50/60 Hz), D1 = 62,5–125 Hz
ODSTRANIT = ("A8", "D1", "D2")


def uloz(fig, nazev):
    for pripona in ("pdf", "png"):
        (OUT / pripona).mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / pripona / f"{nazev}.{pripona}", dpi=130)
    plt.close(fig)


def db(p, q=(0.01, 0.995)):
    """Výkon v dB a meze barevné škály podle kvantilů."""
    p = 10 * np.log10(np.maximum(p, 1e-12))
    return p, *np.quantile(p, q)


def mapa(ax, t, f, p_db, vmin, vmax, nazev, popisek):
    im = ax.pcolormesh(t, f, p_db, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax, rasterized=True)
    ax.set(title=nazev, xlabel="Čas [s]", ylabel="Frekvence [Hz]", yscale="log", ylim=(F_EEG[0], F_EEG[-1]))
    ax.set_yticks([0.5, 1, 2, 4, 8, 13, 30], ["0,5", "1", "2", "4", "8", "13", "30"])
    ax.figure.colorbar(im, ax=ax, pad=0.01, label=popisek)


def scalogram(x, vlnka):
    """CWT (pywt.cwt) na škálách odpovídajících F_EEG; vrací výkon |W|²."""
    skaly = pywt.frequency2scale(vlnka, F_EEG / FS_EEG)
    w, f = pywt.cwt(x, skaly, vlnka, sampling_period=1 / FS_EEG, method="fft")
    return np.abs(w) ** 2, f


def eeg():
    x = loadmat(DATA / "spanek.mat")["x"].squeeze().astype(float)
    x = x[USEK_MIN * 60 * FS_EEG :][: DELKA_S * FS_EEG]
    x -= x.mean()
    t = np.arange(x.size) / FS_EEG

    # 2–3: scalogramy pro tři vlnky
    fig, osy = plt.subplots(3, 1, figsize=(11.69, 10), layout="constrained")
    fig.suptitle(f"Scalogramy CWT – spánkové EEG C3, {USEK_MIN}.–{USEK_MIN + 2}. min", fontsize=13)
    for ax, vlnka in zip(osy, VLNKY_CWT):
        p, f = scalogram(x, vlnka)
        mapa(ax, t, f, *db(p), f"vlnka {vlnka}", "|W|² [dB]")
    uloz(fig, "eeg_scalogramy")

    # 1 + 4: signál, vybraný scalogram a spektrogram STFT pod sebou
    fig, osy = plt.subplots(3, 1, figsize=(11.69, 10), layout="constrained")
    osy[0].plot(t, x, lw=0.4)
    osy[0].set(title=f"Spánkové EEG, kanál C3, fs = {FS_EEG} Hz, {USEK_MIN}.–{USEK_MIN + 2}. min záznamu",
               xlabel="Čas [s]", ylabel="Amplituda [μV]", xlim=(0, DELKA_S))
    osy[0].grid(alpha=0.3)
    fig.get_layout_engine().set(w_pad=0.05)
    fig.colorbar(plt.cm.ScalarMappable(), ax=osy[0], pad=0.01).ax.set_visible(False)  # zarovnání os
    p, f = scalogram(x, VYBRANA_CWT)
    mapa(osy[1], t, f, *db(p), f"Scalogram CWT, vlnka {VYBRANA_CWT}", "|W|² [dB]")
    fs_, ts, z = stft(x, FS_EEG, window="hann", nperseg=2 * FS_EEG, noverlap=2 * FS_EEG - 16, scaling="psd")
    m = (fs_ >= F_EEG[0]) & (fs_ <= F_EEG[-1])
    mapa(osy[2], ts, fs_[m], *db(np.abs(z[m]) ** 2), "Spektrogram STFT, Hannovo okno 2 s, krok 62,5 ms",
         "PSD [dB re 1 μV²/Hz]")
    for ax in osy[1:]:
        ax.set_xlim(0, DELKA_S)
    uloz(fig, "eeg_porovnani")


def slozky(x, vlnka):
    """Mallatův algoritmus (wavedec) a rekonstrukce A1..A8 a D1..D8 do časové oblasti (waverec)."""
    c = pywt.wavedec(x, vlnka, level=UROVNE)  # [cA8, cD8, ..., cD1]

    def rekonstrukce(ponechat):  # ponechat: indexy v seznamu c
        return pywt.waverec([k if i in ponechat else np.zeros_like(k) for i, k in enumerate(c)], vlnka)[: x.size]

    # A_j = A8 + D8 + ... + D(j+1);  D_j je v seznamu c na indexu UROVNE + 1 - j
    A = {j: rekonstrukce(range(UROVNE + 1 - j)) for j in range(1, UROVNE + 1)}
    D = {j: rekonstrukce([UROVNE + 1 - j]) for j in range(1, UROVNE + 1)}
    return c, A, D


def pasmo(j):
    return f"{FS_EKG / 2 ** (j + 1):.3g}–{FS_EKG / 2 ** j:.3g} Hz"


def ekg():
    x = loadmat(DATA / "MIT_BIH_ECG.mat")["ekg"].squeeze().astype(float)
    t = np.arange(x.size) / FS_EKG

    # 5 signál v časové oblasti
    fig, osy = plt.subplots(2, 1, figsize=(11.69, 6), layout="constrained")
    osy[0].plot(t, x, lw=0.4)
    osy[0].set(title=f"EKG MIT-BIH, fs = {FS_EKG} Hz – celý záznam", xlim=(0, t[-1]))
    m = t < 10
    osy[1].plot(t[m], x[m], lw=0.8)
    osy[1].set(title="detail 0–10 s", xlim=(0, 10))
    for ax in osy:
        ax.set(xlabel="Čas [s]", ylabel="Amplituda [AD jednotky]")
        ax.grid(alpha=0.3)
    uloz(fig, "ekg_signal")

    # 6–7 aproximace a detaily pro tři vlnky (sloupce = vlnky, řádky = úrovně)
    rozklady = {v: slozky(x, v) for v in VLNKY_DWT}
    for typ in ("A", "D"):
        fig, osy = plt.subplots(UROVNE, 3, figsize=(11.69, 15), layout="constrained", sharex=True)
        fig.suptitle(("Aproximace" if typ == "A" else "Detaily") + " EKG (DWT, Mallatův algoritmus)", fontsize=13)
        for s, v in enumerate(VLNKY_DWT):
            _, A, D = rozklady[v]
            for j in range(1, UROVNE + 1):
                ax = osy[j - 1, s]
                ax.plot(t, (A if typ == "A" else D)[j], lw=0.4)
                pas = f"0–{FS_EKG / 2 ** (j + 1):.3g} Hz" if typ == "A" else pasmo(j)
                ax.set_title(f"{v}: {typ}{j} ({pas})", fontsize=9)
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.3)
                if s == 0:
                    ax.set_ylabel("ampl.", fontsize=8)
        for ax in osy[-1]:
            ax.set_xlabel("Čas [s]")
        osy[0, 0].set_xlim(0, t[-1])
        uloz(fig, "ekg_aproximace" if typ == "A" else "ekg_detaily")

    # 8 odstranění A8 (dech) a D1, D2 (síť, VF šum) a inverzní DWT
    c, _, _ = rozklady[VYBRANA_DWT]
    vynech = {UROVNE + 1 - int(k[1:]) if k[0] == "D" else 0 for k in ODSTRANIT}
    y = pywt.waverec([np.zeros_like(k) if i in vynech else k for i, k in enumerate(c)], VYBRANA_DWT)[: x.size]

    fig, osy = plt.subplots(2, 1, figsize=(11.69, 7), layout="constrained")
    fig.suptitle(f"Inverzní DWT ({VYBRANA_DWT}) bez složek {', '.join(ODSTRANIT)}", fontsize=13)
    for ax, (a, b) in zip(osy, ((0, t[-1]), (20, 25))):
        m = (t >= a) & (t <= b)
        ax.plot(t[m], x[m], lw=0.6, label="původní")
        ax.plot(t[m], y[m], lw=0.6, label="po odstranění")
        ax.set(xlabel="Čas [s]", ylabel="Amplituda [AD jednotky]", xlim=(a, b),
               title="celý záznam" if a == 0 else f"detail {a}–{b} s")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    uloz(fig, "ekg_filtrace")

    _, A, D = rozklady[VYBRANA_DWT]
    print(f"EKG {x.size / FS_EKG:.1f} s, směrodatná odchylka odstraněných složek ({VYBRANA_DWT}):",
          ", ".join(f"{k} {np.std((A if k[0] == 'A' else D)[int(k[1:])]):.1f}" for k in ODSTRANIT))


if __name__ == "__main__":
    eeg()
    ekg()
