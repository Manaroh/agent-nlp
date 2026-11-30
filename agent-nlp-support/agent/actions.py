"""
Module d'actions (étape 3 de l'agent) : à partir de l'analyse, l'agent répond ET agit.

Actions disponibles :
    - repondre            : réponse textuelle tirée de la base de connaissances (intents.json)
    - consulter_commande  : recherche du statut dans la base des commandes (commandes.json)
    - creer_ticket        : enregistre un ticket (remboursement / réclamation) dans outputs/tickets.csv
    - envoyer_email       : génère un email de confirmation (.eml) dans outputs/outbox/ (envoi simulé)
    - escalader           : transfère la conversation à un conseiller humain (outputs/escalades.csv)
"""
from __future__ import annotations

import csv
import json
import random
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"


def _ecrire_csv(fichier: Path, ligne: dict) -> None:
    fichier.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not fichier.exists()
    with fichier.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ligne.keys()))
        if nouveau:
            w.writeheader()
        w.writerow(ligne)


class Actions:
    def __init__(self, config_intents: dict, out_dir: Path = OUT_DIR):
        self.reponses = {i["tag"]: i["reponses"] for i in config_intents["intents"]}
        self.commandes = json.loads((DATA_DIR / "commandes.json").read_text(encoding="utf-8"))
        self.out_dir = out_dir

    def repondre(self, intention: str) -> str:
        return random.choice(self.reponses.get(intention, ["Pouvez-vous reformuler votre demande ?"]))

    def consulter_commande(self, numero: str) -> str:
        c = self.commandes.get(numero)
        if not c:
            return f"Je ne trouve pas de commande n°{numero}. Pouvez-vous vérifier le numéro ?"
        msg = f"Commande n°{numero} : statut « {c['statut']} » (passée le {c['date']}"
        msg += f", transporteur : {c['transporteur']})." if c["transporteur"] != "-" else ")."
        if c["statut"] == "retardée":
            msg += " Nous sommes désolés pour ce retard ; un conseiller va vous recontacter."
        return msg

    def creer_ticket(self, type_ticket: str, message: str, entites: list[dict], sentiment: str) -> str:
        ticket_id = "TK-" + datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
        num = next((e["valeur"] for e in entites if e["label"] == "NUM_COMMANDE"), "")
        priorite = "haute" if sentiment == "negatif" else "normale"
        _ecrire_csv(self.out_dir / "tickets.csv", {
            "ticket_id": ticket_id, "date": datetime.now().isoformat(timespec="seconds"),
            "type": type_ticket, "commande": num, "priorite": priorite, "message": message,
        })
        return ticket_id

    def envoyer_email(self, destinataire: str, sujet: str, corps: str) -> Path:
        """Envoi simulé : le message est écrit au format .eml (ouvrable dans Outlook/Thunderbird)."""
        msg = EmailMessage()
        msg["From"] = "support@boutique-demo.ma"
        msg["To"] = destinataire
        msg["Subject"] = sujet
        msg.set_content(corps)
        dossier = self.out_dir / "outbox"
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.eml"
        chemin.write_bytes(bytes(msg))
        return chemin

    def escalader(self, message: str, raison: str) -> str:
        _ecrire_csv(self.out_dir / "escalades.csv", {
            "date": datetime.now().isoformat(timespec="seconds"), "raison": raison, "message": message,
        })
        return "Je transmets votre demande à un conseiller humain, qui vous répondra sous 2 heures ouvrées."
