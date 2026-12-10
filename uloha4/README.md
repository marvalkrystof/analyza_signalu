# Úloha 4 – Digitální filtrace

Skript vygeneruje signál ze čtyř sinusovek (13, 45, 93, 171 Hz) se dvěma úrovněmi šumu, navrhne osm FIR/IIR filtrů (dolní, horní, pásmová propust a pásmová zádrž), vyhodnotí je a provede povinná porovnání ze zadání (výměna oken, FIR × IIR, rodiny IIR, `filter` × `filtfilt`). Komentovaný protokol je v **[protokol.pdf](protokol.pdf)**.

## Spuštění

Je potřeba Python 3.13 a správce balíčků [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python main.py
```
