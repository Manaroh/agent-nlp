"""
Tests de scénarios de bout en bout.
Lancement : python -m unittest discover tests -v
"""
import tempfile
import unittest
from pathlib import Path

from agent import AgentSupport
from agent.nlp_analyzer import extraire_entites


class TestEntites(unittest.TestCase):
    def test_numero_commande(self):
        e = extraire_entites("où est ma commande 4521 ?")
        self.assertIn({"label": "NUM_COMMANDE", "valeur": "4521"}, e)

    def test_email_et_montant(self):
        labels = {x["label"] for x in extraire_entites("écrivez à imane@mail.com, j'ai payé 350 dh")}
        self.assertTrue({"EMAIL", "MONTANT"} <= labels)

    def test_date_et_telephone(self):
        labels = {x["label"] for x in extraire_entites("commandé le 12 novembre, appelez le 0612345678")}
        self.assertTrue({"DATE", "TELEPHONE"} <= labels)


class TestScenarios(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.agent = AgentSupport(out_dir=self.out)

    def tearDown(self):
        self.tmp.cleanup()

    def test_salutation(self):
        r = self.agent.traiter("Bonjour")
        self.assertEqual(r.analyse.intention, "salutation")

    def test_suivi_commande_avec_numero(self):
        r = self.agent.traiter("Où est ma commande 4521 ?")
        self.assertEqual(r.analyse.intention, "suivi_commande")
        self.assertIn("consulter_commande", r.actions)
        self.assertIn("expédiée", r.texte)

    def test_suivi_commande_dialogue_multi_tours(self):
        r1 = self.agent.traiter("Je veux suivre mon colis")
        self.assertIn("demander_info", r1.actions)
        r2 = self.agent.traiter("c'est la 1234")
        self.assertIn("consulter_commande", r2.actions)
        self.assertIn("livrée", r2.texte)

    def test_remboursement_ticket_et_email(self):
        r = self.agent.traiter("Je veux être remboursé pour la commande 3310, mon email est sara@mail.com")
        self.assertEqual(r.analyse.intention, "remboursement")
        self.assertIn("creer_ticket", r.actions)
        self.assertIn("envoyer_email", r.actions)
        self.assertTrue((self.out / "tickets.csv").exists())
        self.assertEqual(len(list((self.out / "outbox").glob("*.eml"))), 1)

    def test_client_furieux_escalade(self):
        r = self.agent.traiter("C'est INADMISSIBLE, trois semaines sans réponse !!!")
        self.assertEqual(r.analyse.sentiment, "negatif")
        self.assertIn("escalader", r.actions)

    def test_hors_sujet(self):
        r = self.agent.traiter("quelle est la capitale de l'Australie")
        self.assertEqual(r.analyse.intention, "inconnu")

    def test_apprentissage(self):
        phrase = "mon truc n'est toujours pas là"
        self.agent.retour_utilisateur(phrase, "suivi_commande")
        self.assertEqual(self.agent.traiter(phrase).analyse.intention, "suivi_commande")
        self.assertTrue((self.out / "interactions.csv").exists())


if __name__ == "__main__":
    unittest.main()
