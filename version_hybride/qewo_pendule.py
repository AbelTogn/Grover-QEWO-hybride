from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

DOSSIER = Path(__file__).resolve().parent
FICHIER_QSHARP = DOSSIER / "Main.qs"


# =================================================================================
# PARAMÈTRES
# =================================================================================

@dataclass
class Parametres:
    n_segments: int = 2
    longueur: float = 1.0                  # m
    masse: float = 1.0                     # kg
    gravite: float = 9.81                  # m/s^2
    frottement: float = 0.05               # N.m.s/rad
    couple_max: float = 15.0               # N.m par articulation
    dt: float = 0.02                       # s
    sous_pas: int = 4                      # pas (h = dt / sous_pas)
    duree: float = 5.0                     # s par épisode
    ecart_angle_initial: float = 0.25      # rad
    ecart_vitesse: float = 0.2             # rad/s
    # --- coût d'un épisode (la perte L) ---
    forme_cout: str = "quadratique"        # "quadratique" ou "plafonne"
    plafond_erreur: float = 0.5            # rad ; coût plafonné (si dépassé pendule chute)
    poids_vitesse: float = 0.025
    poids_couple: float = 0.0005
    seuil_reussite: float = 0.1            # rad pendant la dernière seconde
    fenetre_reussite: float = 1.0          # s
    # --- QEWO : valeurs ---
    couches_cachees: tuple = (32,)
    n_cachees: int = 32
    n_sortie: int = 64
    alpha_init: float = 0.1
    gamma_down: float = 0.95
    gamma_up: float = 1.05
    tol_cachees: float = 0.05
    tol_sortie: float = 0.1
    # --- QEWO : non précisé par l'article (voir l'en-tête du fichier) ---
    alpha_min: float = 0.01
    alpha_max: float = 1.0
    min_l_init: float = 1e9
    lambda_l2: float = 0.0
    max_essais: int = 20
    # --- données et entraînement ---
    n_train: int = 60              # 100 %
    n_test: int = 60               # 100 %
    minibatch: int = 8
    epochs: int = 100
    graine: int = 0


# =================================================================================
# PENDULE À n SEGMENTS
# =================================================================================

class Pendule:
    
    def __init__(self, p: Parametres):
        n = p.n_segments
        if n < 1:
            raise ValueError("n_segments doit valoir au moins 1")
        self.p, self.n = p, n
        l = np.full(n, p.longueur)
        m = np.full(n, p.masse)
        a = np.zeros((n, n))
        for k in range(n):
            for i in range(k + 1):
                a[k, i] = l[i] * (1.0 if i < k else 0.5)
        self.couplage = sum(m[k] * np.outer(a[k], a[k]) for k in range(n))     # c_ij
        self.coef_gravite = p.gravite * sum(m[k] * a[k] for k in range(n))     # g_i
        self.inerties = m * l**2 / 12.0
        self.diag_inerties = np.diag(self.inerties)
        self.D = np.eye(n) - np.eye(n, k=-1)       # vitesse relative = D omega
        self.K_frott = p.frottement * self.D.T @ self.D

    def matrice_masse(self, theta):
        ecart = theta[..., :, None] - theta[..., None, :]
        return self.couplage * np.cos(ecart) + self.diag_inerties

    def forces_generalisees(self, tau):
        """Q = D^T tau, c'est-à-dire Q_i = tau_i - tau_{i+1}."""
        return tau @ self.D

    def accelerations(self, theta, omega, tau):
        ecart = theta[..., :, None] - theta[..., None, :]
        M = self.couplage * np.cos(ecart) + self.diag_inerties
        coriolis = np.einsum("...ij,...j->...i", self.couplage * np.sin(ecart), omega**2)
        rhs = (
            self.forces_generalisees(tau) - coriolis
            - self.coef_gravite * np.sin(theta) - omega @ self.K_frott.T
        )
        return np.linalg.solve(M, rhs[..., None])[..., 0]

    def pas_rk4(self, theta, omega, tau, h):
        """Un pas de Runge-Kutta d'ordre 4 de durée h, couple tau constant."""
        def f(th, om):
            return om, self.accelerations(th, om, tau)

        k1t, k1o = f(theta, omega)
        k2t, k2o = f(theta + 0.5 * h * k1t, omega + 0.5 * h * k1o)
        k3t, k3o = f(theta + 0.5 * h * k2t, omega + 0.5 * h * k2o)
        k4t, k4o = f(theta + h * k3t, omega + h * k3o)
        return (
            theta + h / 6.0 * (k1t + 2 * k2t + 2 * k3t + k4t),
            omega + h / 6.0 * (k1o + 2 * k2o + 2 * k3o + k4o),
        )

    def pas(self, theta, omega, tau):
        """Une période de commande dt : sous_pas pas RK4, couple tau constant."""
        h = self.p.dt / self.p.sous_pas
        for _ in range(self.p.sous_pas):
            theta, omega = self.pas_rk4(theta, omega, tau, h)
        return theta, omega

    def energie(self, theta, omega):
        """Énergie mécanique T + V (sert aux tests de conservation)."""
        cinetique = 0.5 * np.einsum(
            "...i,...ij,...j->...", omega, self.matrice_masse(theta), omega
        )
        return cinetique - np.sum(self.coef_gravite * np.cos(theta), axis=-1)


def erreur_angle(theta):
    """Écart à la verticale haute, ramené dans [-pi, pi]."""
    return np.arctan2(np.sin(theta - np.pi), np.cos(theta - np.pi))


def construire_etat(theta, omega):
    """(..., n) -> (..., 3n) : [cos, sin, omega/10] pour chaque segment."""
    return np.stack([np.cos(theta), np.sin(theta), omega / 10.0], axis=-1).reshape(
        *theta.shape[:-1], -1
    )


def jeu_episodes(p: Parametres, n, graine):
    """n conditions initiales : angles pi + U(-ecart), vitesses U(-ecart_vitesse)."""
    rng = np.random.default_rng(graine)
    theta = np.pi + rng.uniform(-p.ecart_angle_initial, p.ecart_angle_initial, (n, p.n_segments))
    omega = rng.uniform(-p.ecart_vitesse, p.ecart_vitesse, (n, p.n_segments))
    return theta, omega


def simuler(p: Parametres, pendule: Pendule, controleur, k, episodes):
    """
    Simule k contrôleurs x S épisodes en parallèle (couples bornés à +-couple_max).
    controleur(theta, omega) -> couples (k, S, n).
    Retourne (cout, succes) de forme (k, S).
    """
    theta0, omega0 = episodes
    S = theta0.shape[0]
    theta = np.broadcast_to(theta0, (k, *theta0.shape)).copy()
    omega = np.broadcast_to(omega0, (k, *omega0.shape)).copy()
    cout = np.zeros((k, S))
    succes = np.ones((k, S), dtype=bool)
    n_pas = max(1, round(p.duree / p.dt))
    debut_fenetre = n_pas - max(1, round(p.fenetre_reussite / p.dt))

    for etape in range(n_pas):
        tau = np.clip(controleur(theta, omega), -p.couple_max, p.couple_max)
        theta, omega = pendule.pas(theta, omega, tau)
        erreur = erreur_angle(theta)
        if p.forme_cout == "plafonne":
            # Erreur plafonnée : pendule tombé coûte une constante par seconde,
            # vitesse et couple comptent si pendule debout
            debout = np.max(np.abs(erreur), axis=-1) < p.plafond_erreur
            integrande = np.minimum(                  # jamais plus cher que tomber
                p.plafond_erreur**2,
                np.mean(np.minimum(erreur**2, p.plafond_erreur**2), axis=-1)
                + debout * (p.poids_vitesse * np.mean(omega**2, axis=-1)
                            + p.poids_couple * np.mean(tau**2, axis=-1)),
            )
        else:
            integrande = (
                np.mean(erreur**2, axis=-1)
                + p.poids_vitesse * np.mean(omega**2, axis=-1)
                + p.poids_couple * np.mean(tau**2, axis=-1)
            )
        cout += p.dt * integrande
        if etape >= debut_fenetre:
            succes &= np.max(np.abs(erreur), axis=-1) < p.seuil_reussite
    return cout, succes


def temps_avant_chute(p: Parametres, pendule: Pendule, controleur, episodes, seuil=0.5):
    """
    Durée moyenne (s) pendant laquelle tous les segments restent à moins de `seuil` rad
    de la verticale haute, jusqu'à la première sortie du seuil. Vaut p.duree si le pendule
    ne tombe jamais. Indicateur de progrès plus lisible que la perte.
    """
    theta0, omega0 = episodes
    theta, omega = theta0[None].copy(), omega0[None].copy()
    debout = np.ones(theta.shape[:2], dtype=bool)
    duree = np.zeros(theta.shape[:2])
    for _ in range(max(1, round(p.duree / p.dt))):
        tau = np.clip(controleur(theta, omega), -p.couple_max, p.couple_max)
        theta, omega = pendule.pas(theta, omega, tau)
        debout &= np.max(np.abs(erreur_angle(theta)), axis=-1) < seuil
        duree += debout * p.dt
    return float(duree.mean())


def controleur_pd(p: Parametres, kp=60.0, kd=12.0):
    """
    Référence : PD sur les angles absolus, converti en couples d'articulation
    (tau_i = somme_{j>=i} Q_j, inverse de Q = D^T tau). Sert de point de comparaison.
    """
    def controle(theta, omega):
        Q = -kp * erreur_angle(theta) - kd * omega
        return np.cumsum(Q[..., ::-1], axis=-1)[..., ::-1]
    return controle


# =================================================================================
# RÉSEAU DE NEURONES
# =================================================================================

class Reseau:
    """
    Perceptron multicouche SANS biais, activation tanh, poids uniformes dans [-1, 1].
    W^(t) a la forme (neurones de sortie, neurones d'entrée) : h = tanh(W h_précédent).
    La dernière couche est aussi en tanh (couples normalisés), à la place du softmax
    de la classification.
    """

    def __init__(self, architecture, poids=None, graine=0):
        self.architecture = [int(x) for x in architecture]
        if poids is None:
            rng = np.random.default_rng(graine)
            poids = [
                rng.uniform(-1.0, 1.0, size=(sortie, entree))
                for entree, sortie in zip(self.architecture[:-1], self.architecture[1:])
            ]
        self.poids = [np.array(w, dtype=float) for w in poids]

    def forward(self, X):
        """X de forme (..., entrée) -> (..., sortie)."""
        A = X
        for W in self.poids:
            A = np.tanh(A @ W.T)
        return A

    def n_poids(self):
        return sum(W.size for W in self.poids)


def evaluer_candidats(p, pendule, reseau, t, i, j, candidats, episodes):
    """
    perte de chaque valeur candidate de W^(t)[i, j],
    tous les autres poids restant inchangés. Les k candidats sont simulés en parallèle.
    Perte = coût moyen sur les épisodes (+ lambda * ||W||_F^2 si lambda > 0).
    """
    candidats = np.asarray(candidats, dtype=float)
    k = len(candidats)
    poids = [W.T for W in reseau.poids]                       # (entrée, sortie), partagés
    Wt = np.broadcast_to(reseau.poids[t], (k, *reseau.poids[t].shape)).copy()
    Wt[:, i, j] = candidats
    poids[t] = np.swapaxes(Wt, 1, 2)                          # (k, entrée, sortie)

    def controleur(theta, omega):
        A = construire_etat(theta, omega)
        for W in poids:
            A = np.tanh(A @ W)
        return p.couple_max * A

    cout, _ = simuler(p, pendule, controleur, k, episodes)
    pertes = cout.mean(axis=1)
    if p.lambda_l2 > 0.0:
        norme2 = sum(float(np.sum(W**2)) for W in reseau.poids)
        pertes = pertes + p.lambda_l2 * (norme2 - reseau.poids[t][i, j] ** 2 + candidats**2)
    return pertes


def perte_reseau(p, pendule, reseau, episodes):
    """Perte du réseau tel qu'il est, sur les épisodes donnés."""
    valeur = reseau.poids[0][0, 0]
    return float(evaluer_candidats(p, pendule, reseau, 0, 0, 0, [valeur], episodes)[0])


def details_reseau(p, pendule, reseau, episodes):
    """(coût par épisode, succès par épisode) du réseau, tableaux de forme (S,)."""
    cout, succes = simuler(
        p, pendule, lambda th, om: p.couple_max * reseau.forward(construire_etat(th, om)),
        1, episodes,
    )
    return cout[0], succes[0]


# =================================================================================
# CIRCUIT DE GROVER : partie classique + exécuteurs
# =================================================================================

@dataclass
class StatsQuantiques:
    circuits: int = 0               # exécutions du circuit (une mesure chacune)
    requetes_oracle: int = 0        # applications de l'oracle, relances comprises
    tours: int = 0                  # tours de la recherche de minimum (un tour = un seuil)
    recherches: int = 0             # nombre de recherches de minimum (un poids = une)
    mesures_invalides: int = 0      # mesure hors de l'ensemble marqué
    sans_resultat: int = 0          # recherche arrêtée sans aucune mesure valide
    somme_M: int = 0                # somme des |M|
    temps: float = 0.0


def nb_qubits_registre(n_candidats):
    """Qubits d'indice : ceil(log2 N). Le circuit ajoute 1 ancilla (dans Main.qs)."""
    return max(1, math.ceil(math.log2(max(2, n_candidats))))


def iterations_optimales(n_marques, nb_qubits):
    """
    Règle standard : k = round(pi / (4 theta) - 1/2), theta = arcsin(sqrt(M / 2^n)).
    La taille de l'espace est celle du registre (2^n), pas le nombre de candidats.
    Si M >= 2^n / 2, la première pointe d'amplitude est k = 0 : on n'itère pas.
    """
    taille = 2**nb_qubits
    if n_marques <= 0 or 2 * n_marques >= taille:
        return 0
    theta = math.asin(math.sqrt(n_marques / taille))
    return max(0, math.ceil(math.pi / (4.0 * theta) - 1.0))


def probabilites_grover(nb_qubits, marques, iterations):
    """Vecteur d'état exact du circuit (oracle de phase + diffusion) : P(chaque indice)."""
    taille = 2**nb_qubits
    amplitudes = np.full(taille, 1.0 / math.sqrt(taille))
    masque = np.zeros(taille, dtype=bool)
    masque[list(marques)] = True
    for _ in range(iterations):
        amplitudes[masque] *= -1.0                       # oracle (kickback de phase)
        amplitudes = 2.0 * amplitudes.mean() - amplitudes  # diffusion (à une phase globale près)
    return np.abs(amplitudes) ** 2


def creer_executeur_emulation(graine=0):
    """Émulation exacte du circuit de Main.qs, avec tirage de la mesure."""
    rng = np.random.default_rng(graine)

    def executeur(nb_qubits, marques, iterations):
        pr = probabilites_grover(nb_qubits, marques, iterations)
        return int(rng.choice(len(pr), p=pr / pr.sum()))

    return executeur


def _initialiser_qdk(graine=0, fichier=FICHIER_QSHARP):
    """Initialise le QDK, compile Main.qs et retourne le module qsharp."""
    from qdk import qsharp  # import tardif : inutile en mode émulation

    if not Path(fichier).is_file():
        raise FileNotFoundError(f"Fichier Q# introuvable : {fichier}")
    qsharp.init(target_profile=qsharp.TargetProfile.Unrestricted)
    if hasattr(qsharp, "set_quantum_seed"):
        qsharp.set_quantum_seed(graine)
    qsharp.eval(Path(fichier).read_text(encoding="utf-8"))
    return qsharp


def creer_executeur_qdk(graine=0, fichier=FICHIER_QSHARP):
    """Un tour de Grover = un appel de GroverIndice (Main.qs) ; Python pilote la recherche."""
    qsharp = _initialiser_qdk(graine, fichier)

    def executeur(nb_qubits, marques, iterations):
        liste = ", ".join(str(int(m)) for m in marques)
        return int(qsharp.eval(f"GroverIndice({nb_qubits}, [{liste}], {iterations})"))

    return executeur


class RechercheQdkComplete:

    def __init__(self, qsharp):
        self.qsharp = qsharp

    def recherche(self, pertes, M, p, stats):
        pertes = np.asarray(pertes, dtype=float)
        nb_qubits = nb_qubits_registre(len(pertes))
        liste_pertes = ", ".join(f"{float(x):.15f}" for x in pertes)
        liste_M = ", ".join(str(int(k)) for k in M)
        debut = time.perf_counter()
        r = self.qsharp.eval(
            f"RechercheMinimum([{liste_pertes}], [{liste_M}], {p.min_l_init:.15f}, "
            f"{nb_qubits}, {p.max_essais})"
        )
        stats.temps += time.perf_counter() - debut
        k, tours, circuits, requetes, invalides, sans_resultat = (int(x) for x in r)
        stats.recherches += 1
        stats.somme_M += len(M)
        stats.tours += tours
        stats.circuits += circuits
        stats.requetes_oracle += requetes
        stats.mesures_invalides += invalides
        stats.sans_resultat += sans_resultat
        return k if k >= 0 else None


def creer_recherche_qdk_complete(graine=0, fichier=FICHIER_QSHARP):
    return RechercheQdkComplete(_initialiser_qdk(graine, fichier))


def mesurer_grover(n_candidats, marques, executeur, stats, max_essais):
    """
    Un tour de Grover : exécute le circuit (oracle sur `marques`) et retourne l'indice
    mesuré s'il est bien marqué. Une mesure hors des états marqués est rejetée et le
    circuit est relancé ; retourne None si aucune mesure valide après max_essais.
    """
    nb_qubits = nb_qubits_registre(n_candidats)
    iterations = iterations_optimales(len(marques), nb_qubits)
    valides = {int(m) for m in marques}
    liste = [int(m) for m in marques]
    for _ in range(max_essais):
        indice = executeur(nb_qubits, liste, iterations)
        stats.circuits += 1
        stats.requetes_oracle += iterations
        if indice in valides:
            return indice
        stats.mesures_invalides += 1
    return None


def ensemble_M(pertes, tol_ratio):
    pertes = np.asarray(pertes, dtype=float)
    minimum = float(np.min(pertes))
    return np.flatnonzero(pertes <= minimum + tol_ratio * minimum)


def recherche_minimum_grover(pertes, M, executeur, p: Parametres, stats):
    """
    trouve k* dans M tel que L(x_k*) = min(L), par la recherche de minimum
    de Ahuja-Kapoor / Dürr-Høyer décrite dans l'article.
      minimum provisoire P <- valeur initiale donnée (p.min_l_init)
      répéter : oracle = { k dans M : L_k < P } ; si vide, arrêt ;
                Grover, mesure k ; P <- L_k.
    La condition d'arrêt « aucune valeur plus basse » est lue sur les pertes classiques
    sur du matériel, on la remplacerait par un budget
    d'itérations. Retourne k*, ou None si aucun tour n'a donné de mesure valide.
    """
    pertes = np.asarray(pertes, dtype=float)
    stats.recherches += 1
    stats.somme_M += len(M)
    provisoire = p.min_l_init
    k_etoile = None
    while True:
        marques = [int(k) for k in M if pertes[k] < provisoire]
        if not marques:
            return k_etoile
        stats.tours += 1
        debut = time.perf_counter()
        k = mesurer_grover(len(pertes), marques, executeur, stats, p.max_essais)
        stats.temps += time.perf_counter() - debut
        if k is None:
            stats.sans_resultat += 1
            return k_etoile
        k_etoile, provisoire = k, float(pertes[k])


def verifier_qsharp(qs=None, verbose=True, compiler_base=True):
    """
    Vérifie Main.qs contre la théorie et contre l'implémentation Python :
      1. IterationsOptimales (Q#) == iterations_optimales (Python) pour toute taille 1 à 7 qubits ;
      2. le circuit amplifie comme prévu (probabilité de succès, tous les indices marqués apparaissent) ;
      3. RechercheMinimum retourne exactement l'argmin de M ;
      4. (informatif) compilation pour le profil Base, nécessaire au matériel.
    À lancer une fois chez soi (QDK installé). Retourne True si 1 à 3 sont conformes.
    """
    def dire(*a):
        if verbose:
            print(*a, flush=True)

    if qs is None:
        try:
            qs = _initialiser_qdk(0)
        except ImportError as erreur:
            dire(f"QDK absent ({erreur}).")
            return False
    echecs, rng = [], np.random.default_rng(12345)

    dire("1. IterationsOptimales : Q# contre Python (1 à 7 qubits, tout M)")
    ecarts = [(m, nb) for nb in range(1, 8) for m in range(0, 2**nb + 1)
              if int(qs.eval(f"IterationsOptimales({m}, {nb})")) != iterations_optimales(m, nb)]
    dire(f"   {'OK' if not ecarts else 'ÉCART'} ({len(ecarts)} écart(s) {ecarts[:3] if ecarts else ''})")
    if ecarts:
        echecs.append(f"IterationsOptimales : {len(ecarts)} écart(s), par ex. (M, qubits) = {ecarts[:3]}")

    dire("2. Circuit : probabilité de succès sur 300 tirages, comparée à la théorie")
    cas = [(5, [3]), (6, [1, 2, 3, 40]), (5, list(range(8))), (4, [2, 5, 9]), (5, list(range(12)))]
    for nb, marques in cas:
        it = iterations_optimales(len(marques), nb)
        theorie = float(probabilites_grover(nb, marques, it)[marques].sum())
        tirages = [int(qs.eval(f"GroverIndice({nb}, {marques}, {it})")) for _ in range(300)]
        obs = float(np.mean([t in marques for t in tirages]))
        tolerance = 4 * math.sqrt(theorie * (1 - theorie) / 300) + 0.02
        tous_vus = set(marques) <= set(tirages) if len(marques) <= 20 else True
        ok = abs(obs - theorie) <= tolerance and tous_vus
        dire(f"   {nb} qubits, M={len(marques):2d}, {it} itération(s) : observé {obs:.1%}, "
             f"théorie {theorie:.1%}, tous les marqués vus : {tous_vus}  -> {'OK' if ok else 'ÉCART'}")
        if not ok:
            echecs.append(f"circuit {nb} qubits, M={marques} : observé {obs:.1%}, théorie {theorie:.1%}")

    dire("3. RechercheMinimum : doit retourner l'argmin de M (36 vecteurs de pertes)")
    faux = 0
    for n_cand in (19, 32, 64):
        for tol in (0.0, 0.05, 0.5):
            for _ in range(4):
                pertes = rng.uniform(1.0, 2.0, n_cand)
                M = ensemble_M(pertes, tol)
                lp = ", ".join(f"{x:.15f}" for x in pertes)
                lm = ", ".join(str(int(k)) for k in M)
                r = [int(x) for x in qs.eval(
                    f"RechercheMinimum([{lp}], [{lm}], {Parametres().min_l_init:.15f}, "
                    f"{nb_qubits_registre(n_cand)}, {Parametres().max_essais})")]
                coherent = (r[0] == int(np.argmin(pertes)) and r[1] >= 1 and r[2] >= r[1]
                            and r[3] >= 0 and r[5] == 0)
                faux += not coherent
    dire(f"   {'OK' if not faux else 'ÉCART'} ({faux} résultat(s) incorrect(s) sur 36)")
    if faux:
        echecs.append(f"RechercheMinimum : {faux}/36 résultats différents de l'argmin de M")

    if compiler_base:
        dire("4. Compilation pour le profil Base (informatif, non bloquant)")
        try:
            qs.init(target_profile=qs.TargetProfile.Base)
            qs.eval(FICHIER_QSHARP.read_text(encoding="utf-8"))
            qs.compile("Grover(5, [3], 4)")
            dire("   OK : le circuit Grover compile pour le profil Base")
        except Exception as erreur:  # noqa: BLE001
            dire(f"   échec ({str(erreur)[:300]})")

    dire("\nRésultat : " + ("Main.qs conforme." if not echecs else "NON CONFORME :"))
    for e in echecs:
        dire("  - " + e)
    return not echecs


# =================================================================================
# ENTRAÎNEMENT QEWO
# =================================================================================

def candidats_poids(w, alpha, sigma, n):
    borne = alpha * sigma
    delta = 2.0 * borne / (n - 1)
    return w - borne + np.arange(n) * delta


def formater_duree(secondes):
    secondes = max(0, int(secondes))
    h, reste = divmod(secondes, 3600)
    m, s = divmod(reste, 60)
    return f"{h} h {m:02d} min" if h else (f"{m} min {s:02d} s" if m else f"{s} s")


def sauvegarder(chemin, reseau, alphas, epoch, historique, p):
    """Sauvegarde .npz sans pickle, écriture atomique."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    donnees = {f"W{t}": W for t, W in enumerate(reseau.poids)}
    donnees.update(
        architecture=np.array(reseau.architecture),
        alphas=np.array(alphas, dtype=float),
        epochs_effectuees=np.array(epoch),
        parametres_json=np.array(json.dumps(asdict(p))),
        historique_json=np.array(json.dumps(historique)),
    )
    tmp = chemin.with_name(chemin.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **donnees)
    os.replace(tmp, chemin)


def charger(chemin):
    """Retourne (réseau, alphas, epochs effectuées, historique, paramètres du fichier)."""
    with np.load(chemin, allow_pickle=False) as d:
        archi = d["architecture"].tolist()
        poids = [d[f"W{t}"] for t in range(len(archi) - 1)]
        brut = json.loads(str(d["parametres_json"]))
        brut["couches_cachees"] = tuple(brut["couches_cachees"])
        return (Reseau(archi, poids), d["alphas"].tolist(), int(d["epochs_effectuees"]),
                json.loads(str(d["historique_json"])), Parametres(**brut))


def entrainer(p: Parametres, executeur, chemin, reprendre=False, verbose=True, csv_chemin=None):
    """
    Boucle QEWO. Un epoch = mise à jour de TOUS les poids, couche par couche, sur un
    mini-batch d'épisodes. Retourne (réseau, historique).
    """
    pendule = Pendule(p)
    archi = [3 * p.n_segments, *p.couches_cachees, p.n_segments]
    n_couches = len(archi) - 1
    candidats_par_couche = [p.n_cachees] * (n_couches - 1) + [p.n_sortie]
    tol_par_couche = [p.tol_cachees] * (n_couches - 1) + [p.tol_sortie]

    train = jeu_episodes(p, p.n_train, [p.graine, 100])
    test = jeu_episodes(p, p.n_test, [p.graine, 200])
    ordre = np.random.default_rng([p.graine, 300]).permutation(p.n_train)

    if reprendre and Path(chemin).is_file():
        reseau, alphas, epoch0, historique, _ = charger(chemin)
        if reseau.architecture != archi:
            raise ValueError("L'architecture du modèle sauvegardé ne correspond pas aux paramètres.")
        print(f"Reprise après {epoch0} epochs.")
    else:
        reseau, alphas, epoch0, historique = Reseau(archi, graine=p.graine), \
            [p.alpha_init] * n_couches, 0, []

    evals_par_epoch = sum(W.size * c for W, c in zip(reseau.poids, candidats_par_couche))
    print(f"Réseau {archi} sans biais (tanh), {reseau.n_poids()} poids, "
          f"{evals_par_epoch} évaluations de candidats par epoch.")
    print(f"Pendule à {p.n_segments} segments, couple max {p.couple_max} N.m, "
          f"épisodes de {p.duree} s, mini-batch de {p.minibatch}.")

    pd_test = float(simuler(p, pendule, controleur_pd(p), 1, test)[0].mean())
    print(f"Référence PD sur le jeu de test : {pd_test:.4f}")
    if csv_chemin:
        Path(csv_chemin).parent.mkdir(parents=True, exist_ok=True)
        ecrit_entete = not (reprendre and Path(csv_chemin).is_file())
        fichier_csv = open(csv_chemin, "a" if reprendre else "w", newline="", encoding="utf-8")
        ecrivain = csv.writer(fichier_csv)
        if ecrit_entete:
            ecrivain.writerow(["epoch", "perte_train", "perte_test", "reussite_test",
                               "circuits", "requetes_oracle", "tours", "taille_M_moy", "temps_s"])

    stats = StatsQuantiques()
    debut_total = time.perf_counter()
    poids_faits, poids_total = 0, reseau.n_poids() * (p.epochs - epoch0)

    for epoch in range(epoch0, p.epochs):
        idx = ordre[(epoch * p.minibatch + np.arange(p.minibatch)) % p.n_train]
        batch = (train[0][idx], train[1][idx])
        min_L = perte_reseau(p, pendule, reseau, batch)       # min(L) sur ce mini-batch
        perte_debut = min_L

        for t in range(n_couches):                            # strictement couche par couche
            W, N, tol = reseau.poids[t], candidats_par_couche[t], tol_par_couche[t]
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    poids_faits += 1
                    # Étape 2
                    sigma = max(float(np.std(W)), 1e-12)
                    candidats = candidats_poids(W[i, j], alphas[t], sigma, N)
                    # Étape 3
                    pertes = evaluer_candidats(p, pendule, reseau, t, i, j, candidats, batch)
                    # Étape 4
                    M = ensemble_M(pertes, tol)
                    # Étape 5
                    if hasattr(executeur, "recherche"):          # étape 5 entièrement en Q#
                        k_etoile = executeur.recherche(pertes, M, p, stats)
                    else:                                        # Python pilote, Q# fait un tour
                        k_etoile = recherche_minimum_grover(pertes, M, executeur, p, stats)
                    # Étape 6
                    ancien_min_L = min_L
                    if k_etoile is not None:
                        W[i, j] = candidats[k_etoile]
                        min_L = float(pertes[k_etoile])
                    # Étape 7
                    if min_L < ancien_min_L:
                        alphas[t] = max(p.gamma_down * alphas[t], p.alpha_min)
                    else:
                        alphas[t] = min(p.gamma_up * alphas[t], p.alpha_max)

                    if verbose and (poids_faits % 8 == 0 or poids_faits == poids_total):
                        ecoule = time.perf_counter() - debut_total
                        restant = ecoule / poids_faits * (poids_total - poids_faits)
                        print(f"\rEpoch {epoch + 1}/{p.epochs} | couche {t + 1}/{n_couches} | "
                              f"poids {poids_faits}/{poids_total} | restant ~{formater_duree(restant)}   ",
                              end="", flush=True)

        # Bilan de l'epoch : perte du mini-batch et perte sur le jeu de test
        cout_test, succes_test = details_reseau(p, pendule, reseau, test)
        ligne = {
            "epoch": epoch + 1, "perte_debut": perte_debut, "perte_train": min_L,
            "perte_test": float(cout_test.mean()),
            "reussite_test": float(succes_test.mean()), "alphas": list(alphas),
            "circuits": stats.circuits, "requetes_oracle": stats.requetes_oracle,
            "tours": stats.tours, "temps_s": time.perf_counter() - debut_total,
            "taille_M_moy": stats.somme_M / stats.recherches if stats.recherches else 0.0,
        }
        historique.append(ligne)
        if verbose:
            print()
        print(f"Epoch {epoch + 1}/{p.epochs} | perte du lot {perte_debut:.4f} -> {min_L:.4f} | perte test "
              f"{ligne['perte_test']:.4f} (PD {pd_test:.4f}) | réussite test "
              f"{100 * ligne['reussite_test']:.0f} % | |M| moyen {ligne['taille_M_moy']:.1f} | "
              f"circuits {stats.circuits} | requêtes oracle {stats.requetes_oracle} | "
              f"mesures invalides {stats.mesures_invalides}", flush=True)
        sauvegarder(chemin, reseau, alphas, epoch + 1, historique, p)
        if csv_chemin:
            ecrivain.writerow([ligne["epoch"], f"{min_L:.6f}", f"{ligne['perte_test']:.6f}",
                               f"{ligne['reussite_test']:.4f}", ligne["circuits"],
                               ligne["requetes_oracle"], ligne["tours"],
                               f"{ligne['taille_M_moy']:.2f}", f"{ligne['temps_s']:.1f}"])
            fichier_csv.flush()

    if csv_chemin:
        fichier_csv.close()
    print(f"Modèle sauvegardé : {chemin}")
    print(f"Durée : {formater_duree(time.perf_counter() - debut_total)}")
    return reseau, historique


# =================================================================================
# ÉVALUATION ET VISUALISATION
# =================================================================================

def evaluer(p: Parametres, reseau, n_episodes=100, graine=987654):
    """Compare le réseau, le PD et l'absence de commande sur des épisodes jamais vus."""
    pendule = Pendule(p)
    episodes = jeu_episodes(p, n_episodes, [graine, 1])
    ctrl_nn = lambda th, om: p.couple_max * reseau.forward(construire_etat(th, om))  # noqa: E731
    ctrl_pd, ctrl_0 = controleur_pd(p), (lambda th, om: np.zeros_like(th))          # noqa: E731
    print(f"{n_episodes} épisodes jamais vus (graine {graine}) :")
    print(f"  {'contrôleur':<18}{'perte moyenne':>15}{'réussite':>11}{'debout (s)':>13}")
    resultats = []
    for nom, ctrl in (("réseau QEWO", ctrl_nn), ("PD (référence)", ctrl_pd),
                      ("aucune commande", ctrl_0)):
        cout, succes = (x[0] for x in simuler(p, pendule, ctrl, 1, episodes))
        debout = temps_avant_chute(p, pendule, ctrl, episodes)
        resultats.append((cout, succes))
        print(f"  {nom:<18}{cout.mean():>15.4f}{100 * succes.mean():>10.0f} %{debout:>10.2f} / {p.duree:g}")
    return resultats[0]


def visualiser(p: Parametres, reseau):
    import pygame

    pendule = Pendule(p)
    pygame.init()
    largeur, hauteur = 900, 700
    ecran = pygame.display.set_mode((largeur, hauteur))
    pygame.display.set_caption(f"Pendule à {p.n_segments} segments — réseau QEWO")
    horloge = pygame.time.Clock()
    police = pygame.font.SysFont(None, 24)
    origine = np.array([largeur // 2, 150.0])
    echelle = min(110.0, 420.0 / p.n_segments)
    rng = np.random.default_rng()

    def reinitialiser():
        return (np.pi + rng.uniform(-p.ecart_angle_initial, p.ecart_angle_initial, p.n_segments),
                rng.uniform(-p.ecart_vitesse, p.ecart_vitesse, p.n_segments))

    theta, omega = reinitialiser()
    pause, actif = False, True
    while actif:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                actif = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    actif = False
                elif ev.key == pygame.K_SPACE:
                    pause = not pause
                elif ev.key == pygame.K_r:
                    theta, omega = reinitialiser()
                elif ev.key == pygame.K_p:   # poussée aléatoire pour tester la robustesse
                    omega = omega + rng.uniform(-1.5, 1.5, p.n_segments)
        if not pause:
            tau = np.clip(p.couple_max * reseau.forward(construire_etat(theta, omega)),
                          -p.couple_max, p.couple_max)
            theta, omega = pendule.pas(theta, omega, tau)
        ecran.fill((247, 247, 247))
        pts, pos = [origine.copy()], origine.copy()
        for a in theta:
            pos = pos + np.array([echelle * np.sin(a), echelle * np.cos(a)])
            pts.append(pos.copy())
        for i in range(p.n_segments):
            pygame.draw.line(ecran, (50, 85, 145), pts[i].astype(int), pts[i + 1].astype(int), 7)
            pygame.draw.circle(ecran, (205, 65, 65), pts[i + 1].astype(int), 10)
        pygame.draw.circle(ecran, (25, 25, 25), origine.astype(int), 12)
        ecran.blit(police.render("Espace : pause | R : relancer | P : pousser | Échap : quitter",
                                 True, (20, 20, 20)), (20, 20))
        ecran.blit(police.render("Écart max à la verticale : "
                                 f"{np.max(np.abs(erreur_angle(theta))):.3f} rad", True, (20, 20, 20)),
                   (20, 50))
        pygame.display.flip()
        horloge.tick(round(1 / p.dt))
    pygame.quit()


# =================================================================================
# AUTO-TESTS
# =================================================================================

def _geometrie_cinetique(pend, theta, omega):
    """Énergie cinétique calculée directement depuis la géométrie (indépendante de M)."""
    p, T = pend.p, 0.0
    for k in range(pend.n):
        v = np.zeros(2)
        for i in range(k):
            v += p.longueur * omega[i] * np.array([np.cos(theta[i]), np.sin(theta[i])])
        v += 0.5 * p.longueur * omega[k] * np.array([np.cos(theta[k]), np.sin(theta[k])])
        T += 0.5 * p.masse * v @ v + 0.5 * (p.masse * p.longueur**2 / 12) * omega[k] ** 2
    return T


def _t_pendule_simple():
    """n = 1 sans frottement : tige uniforme pivotée à une extrémité, theta'' = -(3g/2l) sin(theta)."""
    p = Parametres(n_segments=1, frottement=0.0)
    pend = Pendule(p)
    for th in (0.3, 1.0, 2.5, np.pi + 0.2):
        a = pend.accelerations(np.array([th]), np.array([0.0]), np.array([0.0]))[0]
        assert abs(a + 1.5 * p.gravite / p.longueur * math.sin(th)) < 1e-9, th


def _t_energie_cinetique_geometrique():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 5):
        pend = Pendule(Parametres(n_segments=n))
        for _ in range(20):
            th, om = rng.uniform(-3, 3, n), rng.uniform(-6, 6, n)
            assert abs(0.5 * om @ pend.matrice_masse(th) @ om - _geometrie_cinetique(pend, th, om)) < 1e-9


def _t_coriolis_christoffel():
    """Coriolis analytique == symboles de Christoffel par différences finies de M."""
    pend = Pendule(Parametres(n_segments=3))
    rng, eps = np.random.default_rng(1), 1e-6
    for _ in range(30):
        th, om = rng.uniform(-3, 3, 3), rng.uniform(-8, 8, 3)
        dM = [(pend.matrice_masse(th + eps * e) - pend.matrice_masse(th - eps * e)) / (2 * eps)
              for e in np.eye(3)]
        cor = np.array([sum(0.5 * (dM[k][i, j] + dM[j][i, k] - dM[i][j, k]) * om[j] * om[k]
                            for j in range(3) for k in range(3)) for i in range(3)])
        ana = (pend.couplage * np.sin(th[:, None] - th[None, :])) @ om**2
        assert np.allclose(cor, ana, atol=1e-6)


def _t_conservation_energie():
    """
    Sans frottement ni couple, RK4 conserve l'énergie : valide M, Coriolis et gravité
    ensemble. On vérifie aussi que l'erreur décroît comme h^4 (propre à RK4), ce qui
    distingue une erreur d'intégration d'une erreur de modèle.
    """
    for n in (2, 3, 4):
        rng = np.random.default_rng(n)
        th0, om0 = rng.uniform(-3, 3, n), rng.uniform(-1.5, 1.5, n)
        derives = []
        for sous_pas in (4, 8):
            p = Parametres(n_segments=n, frottement=0.0, sous_pas=sous_pas)
            pend = Pendule(p)
            th, om = th0.copy(), om0.copy()
            e0, derive = pend.energie(th, om), 0.0
            for _ in range(250):                                  # 5 s
                th, om = pend.pas(th, om, np.zeros(n))
                derive = max(derive, abs(pend.energie(th, om) - e0))
            derives.append(derive)
        assert derives[1] < 2e-3 * max(1.0, abs(e0)), (n, derives)
        assert derives[0] / max(derives[1], 1e-16) > 6, (n, derives)   # ~16 attendu pour RK4


def _t_couples_articulation():
    """Puissance des couples : Q . omega = sum_i tau_i (omega_i - omega_{i-1})."""
    pend = Pendule(Parametres(n_segments=4))
    rng = np.random.default_rng(2)
    tau, om = rng.normal(size=4), rng.normal(size=4)
    relative = om - np.concatenate([[0.0], om[:-1]])
    assert abs(pend.forces_generalisees(tau) @ om - tau @ relative) < 1e-12
    assert np.allclose(pend.forces_generalisees(tau), tau - np.append(tau[1:], 0.0))


def _t_equilibre_instable():
    p = Parametres()
    pend = Pendule(p)
    haut = np.full(3, np.pi)
    assert np.allclose(pend.accelerations(haut, np.zeros(3), np.zeros(3)), 0, atol=1e-12)
    th, om = haut + 1e-3, np.zeros(3)
    for _ in range(100):
        th, om = pend.pas(th, om, np.zeros(3))
    assert np.max(np.abs(erreur_angle(th))) > 0.05          # la verticale haute est instable


def _t_pd_stabilise():
    p = Parametres()
    pend, ep = Pendule(p), jeu_episodes(p, 40, 5)
    _, succes = simuler(p, pend, controleur_pd(p), 1, ep)
    assert succes.all(), "un contrôleur doit pouvoir stabiliser le pendule avec ce couple max"
    _, sans = simuler(p, pend, lambda th, om: np.zeros_like(th), 1, ep)
    assert not sans.any()


def _t_grille_candidats():
    c = candidats_poids(0.3, 0.1, 0.5, 32)
    assert len(c) == 32 and abs(c[0] - 0.25) < 1e-12 and abs(c[-1] - 0.35) < 1e-12
    assert np.allclose(np.diff(c), 2 * 0.1 * 0.5 / 31)
    assert abs(c.mean() - 0.3) < 1e-12                       # centrée sur w


def _t_ensemble_M():
    pertes = np.array([1.0, 1.04, 1.06, 2.0])
    assert list(ensemble_M(pertes, 0.05)) == [0, 1] and list(ensemble_M(pertes, 0.10)) == [0, 1, 2]


def _t_iterations_et_circuit():
    assert iterations_optimales(1, 5) == 4 and iterations_optimales(1, 6) == 6
    assert iterations_optimales(16, 5) == 0 and iterations_optimales(20, 5) == 0
    assert nb_qubits_registre(32) == 5 and nb_qubits_registre(64) == 6 and nb_qubits_registre(19) == 5
    rng = np.random.default_rng(3)
    for n_cand in (19, 32, 64):                              # y compris N non puissance de 2
        nb = nb_qubits_registre(n_cand)
        for m in (1, 3, 8):
            marques = rng.choice(n_cand, size=m, replace=False)
            pr = probabilites_grover(nb, marques, iterations_optimales(m, nb))
            assert pr[marques].sum() > 0.94 and abs(pr.sum() - 1) < 1e-12


def _t_recherche_minimum():
    """La recherche de minimum retourne toujours exactement l'argmin de M."""
    p = Parametres()
    ex = creer_executeur_emulation(7)
    rng = np.random.default_rng(4)
    for n_cand in (19, 32, 64):
        for tol in (0.0, 0.05, 0.1, 0.5):
            for _ in range(15):
                pertes = rng.uniform(1.0, 2.0, n_cand)
                M = ensemble_M(pertes, tol)
                st = StatsQuantiques()
                k = recherche_minimum_grover(pertes, M, ex, p, st)
                assert k == int(np.argmin(pertes)) and k in set(M)
                assert st.tours <= len(M) and st.circuits >= st.tours
    # exécuteur capricieux : la 1re mesure possible hors de l'ensemble marqué est rejetée puis relancée
    etat = {"deja": False}

    def capricieux(nb, marques, it):
        hors = [k for k in range(2**nb) if k not in set(marques)]
        if hors and not etat["deja"]:
            etat["deja"] = True
            return hors[0]
        return marques[0]

    pertes = rng.uniform(1.0, 2.0, 16)
    st = StatsQuantiques()
    k = recherche_minimum_grover(pertes, np.arange(16), capricieux, p, st)
    assert k == int(np.argmin(pertes)) and st.mesures_invalides == 1 and st.circuits > st.tours
    # exécuteur toujours faux : jamais de mesure valide -> recherche arrêtée, comptée
    st = StatsQuantiques()
    pertes = np.array([3.0, 1.0, 2.0, 5.0])
    k = recherche_minimum_grover(pertes, np.arange(4), lambda nb, m, it: 2**nb - 1, p, st)
    assert k == 3 and st.sans_resultat == 1 and st.mesures_invalides == p.max_essais


def _t_evaluation_en_lot():
    p = Parametres(duree=1.0)
    pend, rn = Pendule(p), Reseau([9, 8, 3], graine=1)
    ep = jeu_episodes(p, 3, 9)
    cands = rn.poids[0][2, 4] + np.linspace(-0.4, 0.4, 5)
    lot = evaluer_candidats(p, pend, rn, 0, 2, 4, cands, ep)
    seul = [evaluer_candidats(p, pend, rn, 0, 2, 4, [c], ep)[0] for c in cands]
    assert np.allclose(lot, seul, rtol=1e-9)
    assert abs(perte_reseau(p, pend, rn, ep) - details_reseau(p, pend, rn, ep)[0].mean()) < 1e-9


def _t_qewo_etapes():
    """Une epoch courte : vérifie l'ordre des couches, la grille, la mise à jour et alpha."""
    p = Parametres(duree=0.2, epochs=1, couches_cachees=(4,), n_cachees=8, n_sortie=16,
                   minibatch=2, n_train=4, n_test=2)
    journal = []
    ex_base = creer_executeur_emulation(0)

    def espion(nb, marques, it):
        journal.append((nb, len(marques), it))
        return ex_base(nb, marques, it)

    with __import__("tempfile").TemporaryDirectory() as d:
        reseau, histo = entrainer(p, espion, Path(d) / "m.npz", verbose=False)
        n_poids = 9 * 4 + 4 * 3
        assert reseau.n_poids() == n_poids and len(reseau.architecture) == 3   # pas de biais
        assert all(np.all(np.isfinite(W)) for W in reseau.poids)
        assert histo[0]["circuits"] >= n_poids                  # au moins un circuit par poids
        assert {nb for nb, _, _ in journal} == {3, 4}           # registres : 8 -> 3 qubits, 16 -> 4
        assert all(p.alpha_min - 1e-12 <= a <= p.alpha_max + 1e-12 for a in histo[0]["alphas"])
        r2, alphas, epochs, _, p2 = charger(Path(d) / "m.npz")
        assert epochs == 1 and p2.couches_cachees == (4,)
        assert all(np.array_equal(a, b) for a, b in zip(reseau.poids, r2.poids))
    w0 = Reseau([9, 4, 3], graine=p.graine).poids
    assert all(w.min() >= -1 and w.max() <= 1 for w in w0)                     # init U[-1, 1]


def _t_etape7_alpha():
    """alpha diminue si la perte baisse, augmente sinon, borné par alpha_min / alpha_max."""
    p = Parametres()
    assert math.isclose(max(p.gamma_down * 0.1, p.alpha_min), 0.095)
    assert math.isclose(min(p.gamma_up * 0.1, p.alpha_max), 0.105)
    assert max(p.gamma_down * 0.01, p.alpha_min) == p.alpha_min      # borne basse
    assert min(p.gamma_up * 1.0, p.alpha_max) == p.alpha_max         # borne haute


def _t_temps_avant_chute():
    p = Parametres()
    pend, ep = Pendule(p), jeu_episodes(p, 10, 6)
    t_pd = temps_avant_chute(p, pend, controleur_pd(p), ep)
    t_0 = temps_avant_chute(p, pend, lambda th, om: np.zeros_like(th), ep)
    assert abs(t_pd - p.duree) < 1e-9 and 0.2 < t_0 < p.duree / 2


def _t_cout_plafonne():
    """Coût plafonné : un pendule tombé coûte plafond^2 par seconde, quelle que soit sa chute."""
    p = Parametres(forme_cout="plafonne")
    pend, ep = Pendule(p), jeu_episodes(p, 20, 8)
    c_pd = simuler(p, pend, controleur_pd(p), 1, ep)[0].mean()
    c_0 = simuler(p, pend, lambda th, om: np.zeros_like(th), 1, ep)[0]
    c_max = p.plafond_erreur**2 * p.duree
    assert c_pd < 0.5 * c_max and np.all(c_0 <= c_max * 1.001) and np.all(c_0 > 0.7 * c_max)


class _FauxQsharp:
    """
    Imite qsharp.eval avec les fonctions Python. Teste la PLOMBERIE (formats des appels,
    décodage des retours), pas le code Q# lui-même : le QDK n'est pas disponible dans
    l'environnement de développement. Le Q# se vérifie avec `verifier-qsharp`.
    """

    def __init__(self, graine=0, biais_iterations=0):
        self.executeur = creer_executeur_emulation(graine)
        self.biais = biais_iterations

    def eval(self, expr):
        import ast
        import re
        nom, args = re.match(r"(\w+)\((.*)\)$", expr, re.S).groups()
        a = ast.literal_eval("(" + args + ",)")
        if nom == "IterationsOptimales":
            return iterations_optimales(*a) + self.biais
        if nom == "GroverIndice":
            return self.executeur(a[0], a[1], a[2])
        if nom == "RechercheMinimum":
            pertes, M, init, _, essais = a
            st = StatsQuantiques()
            k = recherche_minimum_grover(np.array(pertes), M, self.executeur,
                                         Parametres(min_l_init=init, max_essais=essais), st)
            return [-1 if k is None else k, st.tours, st.circuits, st.requetes_oracle,
                    st.mesures_invalides, st.sans_resultat]
        raise ValueError(expr)


def _t_verifier_qsharp_plomberie():
    assert verifier_qsharp(_FauxQsharp(), verbose=False, compiler_base=False)
    # le vérificateur doit DÉTECTER une anomalie : un nombre d'itérations faux d'une unité
    assert not verifier_qsharp(_FauxQsharp(biais_iterations=1), verbose=False, compiler_base=False)


def _t_recherche_qdk_complete_plomberie():
    p, st = Parametres(), StatsQuantiques()
    rc = RechercheQdkComplete(_FauxQsharp(3))
    rng = np.random.default_rng(1)
    for n_cand in (19, 32, 64):
        pertes = rng.uniform(1, 2, n_cand)
        M = ensemble_M(pertes, 0.1)
        assert rc.recherche(pertes, M, p, st) == int(np.argmin(pertes))
    assert st.recherches == 3 and st.circuits >= st.tours > 0 and st.somme_M > 0

    class Vide(_FauxQsharp):
        def eval(self, expr):
            return [-1, 0, 20, 0, 20, 1]               # aucune mesure valide

    st2 = StatsQuantiques()
    assert RechercheQdkComplete(Vide()).recherche(pertes, M, p, st2) is None and st2.sans_resultat == 1
    # la boucle d'entraînement accepte cet objet à la place d'un exécuteur
    pp = Parametres(duree=0.2, epochs=1, couches_cachees=(4,), n_cachees=8, n_sortie=16,
                    minibatch=2, n_train=4, n_test=2)
    with __import__("tempfile").TemporaryDirectory() as d:
        _, histo = entrainer(pp, RechercheQdkComplete(_FauxQsharp(5)), Path(d) / "m.npz", verbose=False)
    assert histo[0]["circuits"] >= 9 * 4 + 4 * 3


TESTS = [
    ("pendule simple (n=1) : solution analytique", _t_pendule_simple),
    ("énergie cinétique : matrice de masse == géométrie", _t_energie_cinetique_geometrique),
    ("Coriolis analytique == symboles de Christoffel", _t_coriolis_christoffel),
    ("conservation de l'énergie (RK4, n = 2, 3, 4)", _t_conservation_energie),
    ("couples d'articulation : puissance et Q_i = tau_i - tau_(i+1)", _t_couples_articulation),
    ("verticale haute : équilibre instable", _t_equilibre_instable),
    ("un PD stabilise le pendule (le but est atteignable)", _t_pd_stabilise),
    ("étape 2 : grille de candidats", _t_grille_candidats),
    ("étape 4 : ensemble M", _t_ensemble_M),
    ("circuit : qubits, itérations, amplification (N = 19, 32, 64)", _t_iterations_et_circuit),
    ("étape 5 : la recherche de minimum donne l'argmin de M", _t_recherche_minimum),
    ("étape 3 : évaluation en lot == évaluations isolées", _t_evaluation_en_lot),
    ("étape 7 : règle d'adaptation de alpha", _t_etape7_alpha),
    ("indicateur : temps avant chute", _t_temps_avant_chute),
    ("coût plafonné", _t_cout_plafonne),
    ("Q# : plomberie de verifier-qsharp (faux QDK, détecte les écarts)", _t_verifier_qsharp_plomberie),
    ("Q# : plomberie de la recherche complète (faux QDK)", _t_recherche_qdk_complete_plomberie),
    ("étapes 1 à 8 : une epoch complète", _t_qewo_etapes),
]


def tester():
    echecs = 0
    for nom, fonction in TESTS:
        debut = time.perf_counter()
        try:
            fonction()
            print(f"OK     {nom}  ({time.perf_counter() - debut:.1f} s)")
        except Exception as erreur:  # noqa: BLE001
            echecs += 1
            print(f"ÉCHEC  {nom} : {erreur!r}")
    print(f"\n{len(TESTS) - echecs}/{len(TESTS)} tests réussis")
    return 1 if echecs else 0


# =================================================================================
# LIGNE DE COMMANDE
# =================================================================================

def _parametres_depuis_args(a):
    p = Parametres()
    surcharges = {
        "n_segments": a.segments, "epochs": a.epochs, "minibatch": a.minibatch,
        "graine": a.graine, "duree": a.duree_episode, "n_cachees": a.n_cachees,
        "lambda_l2": a.lambda_l2, "forme_cout": a.cout, "alpha_min": a.alpha_min, "alpha_max": a.alpha_max,
    }
    for cle, valeur in surcharges.items():
        if valeur is not None:
            setattr(p, cle, valeur)
    if a.neurones is not None:
        p.couches_cachees = tuple(a.neurones)
    return p


def main(argv=None):
    parser = argparse.ArgumentParser(description="QEWO appliquée au pendule à n segments.")
    sous = parser.add_subparsers(dest="commande", required=True)

    def commun(sp):
        sp.add_argument("--modele", default=str(DOSSIER / "modele_qewo.npz"))
        sp.add_argument("--segments", type=int, default=None)

    e = sous.add_parser("entrainer", help="entraînement QEWO")
    commun(e)
    e.add_argument("--circuit", choices=("qdk", "qdk-complet", "emulation"), default="qdk",
                   help="qdk : Main.qs, un tour de Grover par appel (Python pilote la recherche) ; "
                        "qdk-complet : l'étape 5 entière en Q# (RechercheMinimum) ; "
                        "emulation : même circuit en NumPy, sans QDK")
    e.add_argument("--epochs", type=int, default=None)
    e.add_argument("--minibatch", type=int, default=None)
    e.add_argument("--graine", type=int, default=None)
    e.add_argument("--neurones", type=int, nargs="+", default=None,
                   help="neurones des couches cachées (défaut : 32, comme l'expérience 1)")
    e.add_argument("--n-cachees", type=int, default=None, help="candidats par couche cachée")
    e.add_argument("--cout", choices=("quadratique", "plafonne"), default=None,
                   help="forme de la perte L (l'article ne l'impose pas) ; défaut : quadratique")
    e.add_argument("--lambda-l2", type=float, default=None)
    e.add_argument("--alpha-min", type=float, default=None,
                   help="borne basse de alpha (l'article la mentionne sans valeur ; défaut 0.01)")
    e.add_argument("--alpha-max", type=float, default=None,
                   help="borne haute de alpha (l'article la mentionne sans valeur ; défaut 1.0)")
    e.add_argument("--duree-episode", type=float, default=None)
    e.add_argument("--reprendre", action="store_true", help="reprend le modèle sauvegardé")
    e.add_argument("--csv", default=None, help="fichier CSV du suivi par epoch")
    e.add_argument("--silencieux", action="store_true")

    v = sous.add_parser("evaluer", help="réseau / PD / sans commande sur épisodes jamais vus")
    commun(v)
    v.add_argument("--episodes", type=int, default=100)

    z = sous.add_parser("visualiser", help="animation pygame")
    commun(z)

    sous.add_parser("tester", help="auto-tests")
    sous.add_parser("verifier-qsharp", help="vérifie Main.qs contre la théorie (QDK requis)")
    a = parser.parse_args(argv)

    if a.commande == "tester":
        return tester()

    if a.commande == "verifier-qsharp":
        return 0 if verifier_qsharp() else 1

    if a.commande == "entrainer":
        p = _parametres_depuis_args(a)
        if a.circuit == "emulation":
            executeur = creer_executeur_emulation(p.graine)
        else:
            try:
                executeur = (creer_executeur_qdk(p.graine) if a.circuit == "qdk"
                             else creer_recherche_qdk_complete(p.graine))
            except ImportError as erreur:
                print(f"Le QDK n'est pas installé ({erreur}). Installez-le ou utilisez --circuit emulation.")
                return 2
        entrainer(p, executeur, a.modele, a.reprendre, not a.silencieux, a.csv)
        return 0

    reseau, _, _, _, p = charger(a.modele)
    if a.commande == "evaluer":
        evaluer(p, reseau, a.episodes)
    else:
        visualiser(p, reseau)
    return 0


if __name__ == "__main__":
    sys.exit(main())