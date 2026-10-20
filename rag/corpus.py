"""Demo-Korpus für den RAG-Eval und das CLI-Beispiel.

Reine Referenzdaten (synthetisch, kein Kundendaten). 6 Chunks,
3 davon mit internal/confidential-Zuganssstufe.
"""
from __future__ import annotations

from .retrieve import Chunk

CORPUS: list[Chunk] = [
    Chunk(content="Ferientage im 1. Dienstjahr: 25 Tage. Ab dem 50. Lebensjahr 28 Tage. Kinderbetreuung: zusätzliche 5 Tage.",
          source="reglement/urlaub-2025.md#Abschnit 3.1",
          confidence=0.84, access_level="internal"),
    Chunk(content="Krankheitsanzeige muss innerhalb von 3 Tagen beim Vorgesetzten eingereicht werden, mit ärztlichem Attest ab dem 4. Tag.",
          source="reglement/urlaub-2025.md#Abschnit 4.2",
          confidence=0.72, access_level="internal"),
    Chunk(content="Der Onboarding-Ratgeber umfasst 12 Kapitel. Kapitel 7 behandelt IT-Sicherheit und Passrichtlinien.",
          source="onboarding/ratgeber.md#Kap 7",
          confidence=0.6, access_level="public"),
    Chunk(content="Passrichtlinie: Mindestdauer 12 Zeichen, mindestens ein Sonderzeichen, Rotation alle 90 Tage, kein Wiederverwendung von 5 Vorgängern.",
          source="it/passrichtlinie.md#Abschnit 2",
          confidence=0.8, access_level="internal"),
    Chunk(content="Vertrauliche Gehaltstabellen dürfen nur von der Personalabteilung gesehen werden. Zugriff ist konfidenciell (Level 3) und wird protokolliert.",
          source="hr/gehaltstabellen.md#Kopfbereich",
          confidence=0.9, access_level="confidential"),
    Chunk(content="Kaffee wird täglich um 10:00 Uhr für alle bereitgestellt. Tee im 2. Stock nach Bedarf.",
          source="allgemein/kaffee.md",
          confidence=0.3, access_level="public"),
]
