"""Dati dell'edizione corrente: roster, regole, previsioni e albo d'oro letti da data/."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_QUI = Path(__file__).resolve().parent
# nel container Docker data/ sta accanto al backend, nel repository una cartella sopra
DATA = _QUI / "data" if (_QUI / "data").is_dir() else _QUI.parent / "data"


def _leggi(percorso: Path) -> dict[str, Any]:
    return json.loads(percorso.read_text(encoding="utf-8"))


@lru_cache
def roster() -> dict[str, Any]:
    """Roster piu' recente: basta aggiungere data/roster_<anno>.json per cambiare edizione."""
    return _leggi(max(DATA.glob("roster_*.json")))


@lru_cache
def previsioni() -> dict[str, Any]:
    return _leggi(DATA / f"previsioni_{roster()['edizione']}.json")


@lru_cache
def edizioni() -> dict[str, Any]:
    return _leggi(DATA / "edizioni.json")["edizioni"]


@lru_cache
def anagrafica() -> dict[str, Any]:
    return _leggi(DATA / "anagrafica.json")


@lru_cache
def profili() -> dict[str, Any]:
    """Biografie, generi e foto degli artisti in gara, per id."""
    return _leggi(DATA / f"profili_{roster()['edizione']}.json")["artisti"]


@lru_cache
def analisi_tratti() -> dict[str, Any]:
    return _leggi(DATA / "analisi_tratti.json")


def metadati() -> dict[str, Any]:
    """Informazioni sull'edizione mostrate dal frontend."""
    r, p = roster(), previsioni()
    albo = []
    for anno in sorted(edizioni(), reverse=True):
        ed = edizioni()[anno]
        primo = min(ed["artisti"], key=lambda a: a["posizione_fanta"])
        albo.append(
            {
                "anno": int(anno),
                "squadre": ed["squadre"],
                "vincitore": primo["nome"],
                "punteggio": primo["punteggio"],
            }
        )
    return {
        "anno": r["edizione"],
        "festival": r["festival"],
        "numero_artisti": len(r["artisti"]),
        "budget": r["budget"],
        "quotazioni_pubblicate": all(a["quotazione"] is not None for a in r["artisti"]),
        "squadra": r["squadra"],
        "modello": {
            "righe_training": p["righe_training"],
            "variabili": p["variabili"],
            "validazione": p["validazione"],
        },
        "analisi": analisi_tratti(),
        "albo": albo,
    }
