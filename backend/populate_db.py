"""Ricostruisce il database dell'edizione corrente dai file in data/.

Il database e' solo una copia dei JSON: ogni esecuzione cancella le tabelle e le riscrive.
Prima vanno generate le previsioni: uv run python -m backend.ml.modello

Uso: cd backend && uv run python populate_db.py
"""

import re

from database import Base, SessionLocal, engine
from edizione import anagrafica, edizioni, previsioni, profili, roster
from models import Artista, EdizioneFantaSanremo, Predizione


def profilo(info: dict) -> str | None:
    """Etichetta breve per card e filtri, ricavata dalla descrizione di Wikidata."""
    if info.get("tipo") == "gruppo":
        return "Gruppo / duo"
    if re.match(r"rapper", info.get("descrizione") or ""):
        return "Rapper"
    return "Solista" if info.get("tipo") else None


def popola() -> dict[str, int]:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    previsti = {p["id"]: p for p in previsioni()["previsioni"]}
    conteggi = {"artisti": 0, "storico": 0, "predizioni": 0}
    with SessionLocal() as db:
        for voce in roster()["artisti"]:
            membri = voce.get("membri") or [voce["nome"]]
            info = anagrafica().get(membri[0], {})
            scheda = profili()[str(voce["id"])]
            foto = dict(scheda["foto"] or {})
            db.add(
                Artista(
                    id=voce["id"],
                    nome=voce["nome"],
                    brano=voce["brano"],
                    quotazione=voce["quotazione"],
                    profilo=profilo(info),
                    anno_nascita=info.get("anno_nascita"),
                    debuttante=voce["debuttante"],
                    image_url=foto.pop("url", None),
                    genere=scheda["genere"],
                    bio=scheda["bio"],
                    foto=foto or None,
                    spotify=scheda.get("spotify"),
                )
            )
            conteggi["artisti"] += 1
            cercati = set(membri + voce.get("storico_da", []))
            for anno in sorted(edizioni()):
                for passato in edizioni()[anno]["artisti"]:
                    if cercati & set(passato["membri"]):
                        db.add(
                            EdizioneFantaSanremo(
                                artista_id=voce["id"],
                                anno=int(anno),
                                punteggio_finale=passato["punteggio"],
                                posizione=passato["posizione_fanta"],
                                quotazione_baudi=passato["quotazione"],
                            )
                        )
                        conteggi["storico"] += 1
            stima = {k: v for k, v in previsti[voce["id"]].items() if k not in ("id", "nome")}
            db.add(Predizione(artista_id=voce["id"], **stima))
            conteggi["predizioni"] += 1
        db.commit()
    return conteggi


if __name__ == "__main__":
    print(popola())
