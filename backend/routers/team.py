import logging

from database import get_db
from edizione import roster
from fastapi import APIRouter, Depends, HTTPException
from models import Artista, Predizione
from schemas import (
    TeamSimulateRequest,
    TeamSimulateResponse,
    TeamValidateRequest,
    TeamValidateResponse,
)
from sqlalchemy.orm import Session

router = APIRouter()
logger = logging.getLogger(__name__)


def punteggi_previsti(ids: list[int], db: Session) -> dict[int, float]:
    righe = db.query(Predizione).filter(Predizione.artista_id.in_(ids)).all()
    return {p.artista_id: p.punteggio_predetto for p in righe}


@router.post("/validate", response_model=TeamValidateResponse)
def validate_team(request: TeamValidateRequest, db: Session = Depends(get_db)):
    """Controlla ruoli, capitano e budget; stima i punti dei soli titolari.

    Le riserve prendono soltanto i punti extra, che il modello non prevede: contano zero.
    """
    regole, budget = roster()["squadra"], roster()["budget"]
    n_tit, n_ris = regole["titolari"], regole["riserve"]
    ids = request.titolari_ids + request.riserve_ids

    def errore(messaggio: str, totale: int | None = None) -> TeamValidateResponse:
        logger.warning("Team validation failed: %s", messaggio)
        return TeamValidateResponse(
            valid=False,
            message=messaggio,
            budget_totale=totale,
            budget_rimanente=None if totale is None or budget is None else budget - totale,
        )

    if len(request.titolari_ids) != n_tit or len(request.riserve_ids) != n_ris:
        return errore(f"Servono {n_tit} titolari e {n_ris} riserve")
    if len(set(ids)) != len(ids):
        return errore(f"La squadra deve contenere {n_tit + n_ris} artisti unici")
    if request.capitano_id not in request.titolari_ids:
        return errore("Il capitano deve essere uno dei titolari")

    artisti = db.query(Artista).filter(Artista.id.in_(ids)).all()
    if len(artisti) != len(ids):
        return errore("Alcuni artisti non sono stati trovati")

    prezzi = [a.quotazione for a in artisti]
    totale = None if None in prezzi else sum(prezzi)
    if totale is not None and budget is not None and totale > budget:
        return errore(f"Budget superato! Totale: {totale} Baudi (max: {budget})", totale)

    punti = punteggi_previsti(request.titolari_ids, db)
    extra = (regole["moltiplicatore_capitano"] - 1) * punti.get(request.capitano_id, 0)
    return TeamValidateResponse(
        valid=True,
        message="Squadra valida!",
        budget_totale=totale,
        budget_rimanente=None if totale is None or budget is None else budget - totale,
        punteggio_simulato=round(sum(punti.values()) + extra, 2),
    )


@router.post("/simulate", response_model=TeamSimulateResponse)
def simulate_team(request: TeamSimulateRequest, db: Session = Depends(get_db)):
    """Stima il punteggio dei titolari, con il bonus del capitano"""
    if request.capitano_id not in request.artisti_ids:
        raise HTTPException(status_code=400, detail="Il capitano deve essere tra i titolari")

    punti = punteggi_previsti(request.artisti_ids, db)
    if len(punti) != len(request.artisti_ids):
        raise HTTPException(status_code=404, detail="Mancano predizioni per alcuni artisti")

    titolari = sum(punti.values())
    capitano = (roster()["squadra"]["moltiplicatore_capitano"] - 1) * punti[request.capitano_id]
    return TeamSimulateResponse(
        punteggio_totale=round(titolari + capitano, 2),
        punteggio_dettaglio=[
            {"artista_id": i, "punteggio": punti[i], "capitano": i == request.capitano_id}
            for i in request.artisti_ids
        ],
        punteggio_capitano=round(capitano, 2),
        punteggio_titolari=round(titolari, 2),
    )
