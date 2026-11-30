"""
Module d'apprentissage (étape 4 de l'agent).

    - Chaque échange est journalisé dans outputs/interactions.csv (message, intention prédite,
      confiance, sentiment, réponse).
    - L'utilisateur peut donner un retour (👍 / 👎) et, si l'intention était fausse, indiquer la bonne.
    - Les exemples validés sont ajoutés à outputs/exemples_appris.csv puis utilisés pour réentraîner
      le classifieur d'intentions (apprentissage incrémental supervisé par l'humain).
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"


class Memoire:
    def __init__(self, out_dir: Path = OUT_DIR):
        self.out_dir = out_dir
        self.f_interactions = out_dir / "interactions.csv"
        self.f_appris = out_dir / "exemples_appris.csv"
        out_dir.mkdir(parents=True, exist_ok=True)

    def journaliser(self, analyse, reponse: str, actions: list[str]) -> None:
        nouveau = not self.f_interactions.exists()
        with self.f_interactions.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if nouveau:
                w.writerow(["date", "message", "intention", "confiance", "sentiment", "actions", "reponse"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), analyse.texte, analyse.intention,
                        analyse.confiance, analyse.sentiment, "|".join(actions), reponse])

    def enregistrer_retour(self, message: str, intention_correcte: str) -> None:
        """Ajoute un exemple validé par l'utilisateur au jeu d'apprentissage."""
        nouveau = not self.f_appris.exists()
        with self.f_appris.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if nouveau:
                w.writerow(["message", "intention"])
            w.writerow([message, intention_correcte])

    def exemples_appris(self) -> list[tuple[str, str]]:
        if not self.f_appris.exists():
            return []
        with self.f_appris.open(encoding="utf-8") as f:
            return [(r["message"], r["intention"]) for r in csv.DictReader(f)]
