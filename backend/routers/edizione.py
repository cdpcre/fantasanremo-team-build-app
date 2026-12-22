from typing import Any

from edizione import metadati
from fastapi import APIRouter

router = APIRouter()


@router.get("")
def get_edizione() -> dict[str, Any]:
    """Anno, date, regole, albo d'oro e qualita' del modello per l'edizione corrente"""
    return metadati()
