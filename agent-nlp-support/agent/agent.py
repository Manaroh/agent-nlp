"""
Agent IA NLP de support client : orchestre les 4 étapes.

    1. Reçoit une entrée          -> AgentSupport.traiter(message)
    2. Analyse le langage         -> AnalyseurNLP.analyser()
    3. Génère une réponse / agit  -> AgentSupport._decider() + Actions
    4. Apprend des interactions   -> Memoire (journal + retours) + reentrainer()

L'agent garde un petit état de dialogue : s'il lui manque une information (ex. le numéro
de commande), il la demande et la réutilise au message suivant.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .actions import Actions, OUT_DIR
from .learning import Memoire
from .nlp_analyzer import Analyse, AnalyseurNLP

SEUIL_ESCALADE = 0.60  # probabilité "négatif" au-delà de laquelle on passe la main à un humain


@dataclass
class Reponse:
    texte: str
    actions: list[str]
    analyse: Analyse
    infos: dict = field(default_factory=dict)


class AgentSupport:
    def __init__(self, out_dir: Path = OUT_DIR):
        self.memoire = Memoire(out_dir)
        self.nlp = AnalyseurNLP(self.memoire.exemples_appris())
        self.actions = Actions(self.nlp.config, out_dir)
        self.etat: dict = {}  # mémoire de dialogue (information en attente)

    # ---------- étape 4 : apprentissage ----------
    def reentrainer(self) -> int:
        exemples = self.memoire.exemples_appris()
        self.nlp = AnalyseurNLP(exemples)
        return len(exemples)

    def retour_utilisateur(self, message: str, intention_correcte: str, reentrainer: bool = True) -> None:
        self.memoire.enregistrer_retour(message, intention_correcte)
        if reentrainer:
            self.reentrainer()

    # ---------- étapes 1 à 3 ----------
    def traiter(self, message: str) -> Reponse:
        analyse = self.nlp.analyser(message)
        texte, actions, infos = self._decider(analyse)
        self.memoire.journaliser(analyse, texte, actions)
        return Reponse(texte, actions, analyse, infos)

    def _decider(self, a: Analyse) -> tuple[str, list[str], dict]:
        ent = {e["label"]: e["valeur"] for e in a.entites}
        num = ent.get("NUM_COMMANDE")
        email = ent.get("EMAIL")
        actions: list[str] = []
        infos: dict = {}

        # Information attendue depuis le tour précédent (ex. numéro de commande)
        if self.etat.get("attente") == "num_commande" and num:
            self.etat.clear()
            actions.append("consulter_commande")
            return self.actions.consulter_commande(num), actions, infos

        intention = a.intention
        tres_negatif = a.sentiment == "negatif" and a.score_sentiment >= SEUIL_ESCALADE

        if intention == "suivi_commande":
            if not num:
                self.etat["attente"] = "num_commande"
                return "Pouvez-vous me donner votre numéro de commande ?", ["demander_info"], infos
            actions.append("consulter_commande")
            texte = self.actions.consulter_commande(num)

        elif intention in {"remboursement", "reclamation"}:
            ticket = self.actions.creer_ticket(intention, a.texte, a.entites, a.sentiment)
            actions.append("creer_ticket")
            infos["ticket"] = ticket
            texte = f"{self.actions.repondre(intention)} Votre ticket : {ticket}."
            if email:
                self.actions.envoyer_email(email, f"Votre demande {ticket}",
                                           f"Bonjour,\n\nNous avons bien reçu votre demande ({intention}).\n"
                                           f"Référence : {ticket}\n\nLe service client")
                actions.append("envoyer_email")
                texte += f" Une confirmation a été envoyée à {email}."
            else:
                texte += " Indiquez votre email si vous souhaitez recevoir une confirmation."

        elif intention == "parler_humain":
            actions.append("escalader")
            return self.actions.escalader(a.texte, "demande explicite"), actions, infos

        elif intention == "inconnu":
            texte = ("Je ne suis pas sûr d'avoir compris. Je peux vous aider pour : suivi de commande, "
                     "remboursement, réclamation, horaires, ou vous mettre en relation avec un conseiller.")
            actions.append("demander_reformulation")

        else:  # salutation, au_revoir, horaires
            texte = self.actions.repondre(intention)
            actions.append("repondre")

        # Un client très mécontent est toujours transféré à un humain, quelle que soit l'intention
        if tres_negatif and "escalader" not in actions:
            texte += " " + self.actions.escalader(a.texte, f"sentiment négatif ({a.score_sentiment})")
            actions.append("escalader")

        return texte, actions, infos
