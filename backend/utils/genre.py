"""Normalizzazione dei nomi dei generi musicali."""

GENRE_NORMALIZATION = {
    "pop": "Pop",
    "rap": "Rap",
    "hip-hop": "Hip-hop",
    "hip hop": "Hip-hop",
    "rock": "Rock",
    "indie": "Indie",
    "indie pop": "Indie Pop",
    "urban": "Urban",
    "pop rap": "Pop Rap",
    "pop/rock": "Pop/Rock",
    "pop-rock": "Pop/Rock",
    "reggaeton": "Reggaeton",
    "napoletana": "Napoletana",
    "blues": "Blues",
    "dance": "Dance",
    "elettronica": "Elettronica",
}


def normalize_genre(genere: str) -> str:
    """
    Normalizza il nome del genere.

    Args:
        genere: Nome genere grezzo

    Returns:
        Genere normalizzato
    """
    if not genere:
        return "Unknown"

    genere_lower = genere.lower().strip()

    # Check for multi-word genres first
    for key, value in GENRE_NORMALIZATION.items():
        if key.lower() == genere_lower:
            return value

    # Check for partial matches
    if "rap" in genere_lower or "hip" in genere_lower:
        if "pop" in genere_lower:
            return "Pop Rap"
        return "Rap"
    elif "rock" in genere_lower:
        if "pop" in genere_lower:
            return "Pop/Rock"
        if "indie" in genere_lower:
            return "Indie"
        return "Rock"
    elif "indie" in genere_lower or "alt" in genere_lower:
        return "Indie"
    elif "urban" in genere_lower or "trap" in genere_lower:
        return "Urban"
    elif "pop" in genere_lower:
        return "Pop"

    return "Unknown"  # Default for unrecognized genres
