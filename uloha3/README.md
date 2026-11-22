# Úloha 3 – Spektrální analýza signálu II

Skript načte EEG záznam OpenBCI (elektroda C3, `fs = 250 Hz`, délka 10:26) ze souboru `data/openbci.mat`. Vykreslí celý signál, výřez mezi 5. a 10. sekundou a dva spektrogramy v pásmu 0–40 Hz. STFT používá Hannovo okno dlouhé 4 s s 90% překrytím. Druhý spektrogram je přepočtený do decibelů a má upravený kontrast podle kvantilů.

## Spuštění

Je potřeba Python 3.13 a správce balíčků [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python main.py
```

Výsledek: [PDF s grafy](output/pdf/eeg_spektralni_analyza.pdf) a [PNG náhled](output/png/eeg_spektralni_analyza.png).
