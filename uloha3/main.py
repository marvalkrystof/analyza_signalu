"""Spektrální analýza EEG záznamu OpenBCI pomocí krátkodobé Fourierovy transformace."""

import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import loadmat
from scipy.signal import stft

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "uloha3-matplotlib"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


FS = 250  # vzorkovací frekvence uvedená v zadání [Hz]
DELKA_ZAZNAMU_S = 10 * 60 + 26
OKNO_S = 4
PREKRYV = 0.90
MAX_FREQ_HZ = 40

ADRESAR = Path(__file__).resolve().parent
VSTUP = ADRESAR / "data" / "openbci.mat"
VYSTUP_PDF = ADRESAR / "output" / "pdf" / "eeg_spektralni_analyza.pdf"
VYSTUP_PNG = ADRESAR / "output" / "png" / "eeg_spektralni_analyza.png"


def nacti_signal():
    """Načte EEG kanál C3 z MATLAB souboru a zkontroluje délku záznamu."""
    if not VSTUP.exists():
        raise FileNotFoundError(
            f"Chybí datový soubor {VSTUP}. Stáhněte openbci.mat podle README.md."
        )

    signal = np.asarray(loadmat(VSTUP, variable_names=["x"])["x"], dtype=float).squeeze()
    if signal.ndim != 1 or not np.all(np.isfinite(signal)):
        raise ValueError("Proměnná x musí obsahovat jednorozměrný signál s konečnými hodnotami.")
    if signal.size != FS * DELKA_ZAZNAMU_S:
        raise ValueError(
            f"Neočekávaná délka signálu: {signal.size / FS:.3f} s "
            f"namísto {DELKA_ZAZNAMU_S} s."
        )
    return signal


def spocitej_spektrogram(signal):
    """Vrátí časy, frekvence a výkonovou spektrální hustotu do 40 Hz."""
    n_okno = OKNO_S * FS
    frekvence, cas, z = stft(
        signal,
        fs=FS,
        window="hann",
        nperseg=n_okno,
        noverlap=int(PREKRYV * n_okno),
        nfft=1024,
        detrend="constant",
        boundary="zeros",  # STFT pokryje i začátek a konec záznamu
        padded=True,
        scaling="psd",
    )
    vyber = frekvence <= MAX_FREQ_HZ
    vykon = np.abs(z[vyber, :]) ** 2  # μV²/Hz
    return cas, frekvence[vyber], vykon


def pridej_spektrogram(ax, cas, frekvence, hodnoty, vmin, vmax, popisek_barev):
    """Vykreslí spektrogram s časem v minutách a frekvencí v Hz."""
    obraz = ax.pcolormesh(
        cas / 60,
        frekvence,
        hodnoty,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    ax.set(xlabel="Čas [min]", ylabel="Frekvence [Hz]", xlim=(0, DELKA_ZAZNAMU_S / 60), ylim=(0, MAX_FREQ_HZ))
    ax.figure.colorbar(obraz, ax=ax, pad=0.015, label=popisek_barev)


def vykresli():
    signal = nacti_signal()
    cas_s = np.arange(signal.size) / FS
    cas, frekvence, vykon = spocitej_spektrogram(signal)

    # Metody z části D: převod na decibely a roztážení histogramu podle kvantilů.
    vykon_db = 10 * np.log10(np.maximum(vykon, np.finfo(float).tiny))
    aktivni_pasmo = (frekvence >= 1) & (frekvence <= 30)
    q_min_db, q_max_db = np.quantile(vykon_db[aktivni_pasmo, :], [0.005, 0.995])
    max_vykon = np.quantile(vykon, 0.995)

    fig, osy = plt.subplots(4, 1, figsize=(11.69, 16.54), layout="constrained")
    fig.suptitle("Úloha 3 – Spektrální analýza EEG záznamu OpenBCI", fontsize=17)

    # A: celý signál
    osy[0].plot(cas_s / 60, signal, color="tab:blue", linewidth=0.4)
    osy[0].set(
        title="A) Celý EEG signál, elektroda C3",
        xlabel="Čas [min]",
        ylabel="Amplituda [μV]",
        xlim=(0, DELKA_ZAZNAMU_S / 60),
    )
    osy[0].grid(alpha=0.25)

    # B: výřez mezi 5. a 10. sekundou
    vyber = (cas_s >= 5) & (cas_s <= 10)
    osy[1].plot(cas_s[vyber], signal[vyber], color="tab:blue", linewidth=0.8)
    osy[1].set(
        title="B) Výřez EEG signálu mezi 5. a 10. sekundou",
        xlabel="Čas [s]",
        ylabel="Amplituda [μV]",
        xlim=(5, 10),
    )
    osy[1].grid(alpha=0.25)

    # C: původní spektrogram, horná mez barev je omezená jen pro lepší čitelnost
    osy[2].set_title(
        f"C) Spektrogram STFT – Hannovo okno {OKNO_S} s, překryv {PREKRYV:.0%}"
    )
    pridej_spektrogram(
        osy[2], cas, frekvence, vykon, 0, max_vykon, "Výkonová spektrální hustota [μV²/Hz]"
    )

    # D: upravený spektrogram v decibelech
    osy[3].set_title(
        "D) Spektrogram v dB, kvantily 0,005 a 0,995 z aktivního pásma 1–30 Hz"
    )
    pridej_spektrogram(
        osy[3], cas, frekvence, vykon_db, q_min_db, q_max_db, "Výkon [dB re 1 μV²/Hz]"
    )

    VYSTUP_PDF.parent.mkdir(parents=True, exist_ok=True)
    VYSTUP_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(VYSTUP_PDF, format="pdf")
    fig.savefig(VYSTUP_PNG, format="png", dpi=160)
    plt.close(fig)

    print(f"Načteno {signal.size} vzorků, délka {signal.size / FS:.0f} s (10:26).")
    print(f"STFT: okno {OKNO_S} s, překryv {PREKRYV:.0%}, {cas.size} časových úseků.")
    print(f"PDF uloženo do: {VYSTUP_PDF}")
    print(f"PNG uloženo do: {VYSTUP_PNG}")


if __name__ == "__main__":
    vykresli()
