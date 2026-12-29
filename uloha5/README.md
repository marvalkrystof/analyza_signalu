# Úloha 5 – Vlnková transformace

## Spuštění

Je potřeba Python 3.13 a správce balíčků [uv](https://docs.astral.sh/uv/). Data stáhněte do složky `data/`:

```bash
curl -o data/spanek.mat http://asi.biosignaly.cz/eeg-data/spanek.mat
curl -o data/MIT_BIH_ECG.mat http://asi.biosignaly.cz/ekg/MIT_BIH_ECG.mat
uv sync
uv run python main.py
```
