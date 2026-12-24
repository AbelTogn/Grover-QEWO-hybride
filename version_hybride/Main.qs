import Std.Convert.*;
import Std.Math.*;

// =====================================================================================
// QEWO — étape 5 : Grover sur le registre des indices de candidats
// (Jura & Udrescu, arXiv:2504.14568)
//
// Ressources du circuit : nbQubits qubits d'indice (ceil(log2 N)) + 1 ancilla.
// Le circuit ne calcule AUCUNE perte : les pertes des N candidats sont évaluées
// classiquement (étape 3), l'ensemble M (étape 4) est calculé côté Python.
//
// Deux niveaux, au choix de l'appelant :
//   1. Grover / GroverIndice : UN tour de Grover (oracle sur une liste d'indices marqués).
//      Python pilote la recherche de minimum. Grover ne renvoie que des Result : c'est le
//      point d'entrée à compiler pour du matériel.
//   2. RechercheMinimum : l'étape 5 complète (recherche de minimum de Ahuja-Kapoor /
//      Dürr-Høyer) exécutée en Q#. Elle prend des décisions classiques d'après les
//      mesures (seuil, relances) : simulateur ou profil adaptatif uniquement.
// =====================================================================================

// -------------------------------------------------------------------------------------
// Niveau 1 : le circuit
// -------------------------------------------------------------------------------------

/// Un tour de Grover. Retourne la mesure du registre (poids faible en premier).
operation Grover(nbQubits : Int, marques : Int[], iterations : Int) : Result[] {
    use registre = Qubit[nbQubits];
    use ancilla = Qubit();

    // Superposition uniforme de tous les indices.
    ApplyToEach(H, registre);

    // L'ancilla est préparée une seule fois dans |-> : un contrôle sur l'ancilla
    // produit alors un déphasage (kickback de phase). within/apply la remet à |0>.
    within {
        X(ancilla);
        H(ancilla);
    } apply {
        for _ in 1..iterations {
            Oracle(marques, registre, ancilla);
            Diffuseur(registre);
        }
    }

    return MResetEachZ(registre);
}

/// Même circuit, avec la mesure convertie en entier (simulateur uniquement : la
/// conversion est un calcul classique sur les mesures).
operation GroverIndice(nbQubits : Int, marques : Int[], iterations : Int) : Int {
    return ResultArrayAsInt(Grover(nbQubits, marques, iterations));
}

/// Oracle : inverse la phase des états de base dont l'indice est dans `marques`.
operation Oracle(marques : Int[], registre : Qubit[], ancilla : Qubit) : Unit {
    for indice in marques {
        ApplyControlledOnInt(indice, X, registre, ancilla);
    }
}

/// Opérateur de diffusion : réflexion autour de la superposition uniforme
/// (à une phase globale près).
operation Diffuseur(registre : Qubit[]) : Unit {
    ApplyToEach(H, registre);
    ApplyToEach(X, registre);

    // Après H-X, on inverse la phase de |11...1>.
    let n = Length(registre);
    if n == 1 {
        Z(registre[0]);
    } else {
        Controlled Z(registre[0..(n - 2)], registre[n - 1]);
    }

    ApplyToEach(X, registre);
    ApplyToEach(H, registre);
}

// -------------------------------------------------------------------------------------
// Niveau 2 : l'étape 5 complète
// -------------------------------------------------------------------------------------

/// Nombre d'itérations de Grover : règle standard k = ceil(pi / (4 theta) - 1),
/// theta = arcsin(sqrt(M / 2^n)). La taille de l'espace est celle du registre, 2^n,
/// pas le nombre de candidats. Si M >= 2^n / 2, la première pointe est k = 0.
function IterationsOptimales(nbMarques : Int, nbQubits : Int) : Int {
    let taille = 2^nbQubits;
    if nbMarques <= 0 or 2 * nbMarques >= taille {
        return 0;
    }
    let theta = ArcSin(Sqrt(IntAsDouble(nbMarques) / IntAsDouble(taille)));
    return MaxI(0, Ceiling(PI() / (4.0 * theta) - 1.0));
}

/// Vrai si x apparaît dans la liste.
function EstDans(x : Int, liste : Int[]) : Bool {
    mutable trouve = false;
    for y in liste {
        if y == x {
            set trouve = true;
        }
    }
    return trouve;
}

/// Étape 5 de QEWO : trouve k* dans l'ensemble M tel que pertes[k*] = min(pertes sur M).
///   minimum provisoire <- minInitial (valeur donnée, supérieure à toute perte)
///   répéter : oracle = { k dans M : pertes[k] < minimum provisoire }
///             si vide : arrêt ; sinon Grover, mesure k, minimum provisoire <- pertes[k].
/// Une mesure hors de l'ensemble marqué est rejetée et le circuit relancé (maxEssais fois).
/// Chaque tour retire au moins un candidat de l'ensemble marqué : |M| tours suffisent.
///
/// Retourne [k*, tours, circuits, requêtes à l'oracle, mesures invalides, sans résultat]
/// où k* vaut -1 si aucun tour n'a donné de mesure valide, et « sans résultat » vaut 1
/// si la recherche s'est arrêtée faute de mesure valide.
operation RechercheMinimum(
    pertes : Double[],
    ensembleM : Int[],
    minInitial : Double,
    nbQubits : Int,
    maxEssais : Int
) : Int[] {
    mutable provisoire = minInitial;
    mutable kEtoile = -1;
    mutable termine = false;
    mutable sansResultat = 0;
    mutable tours = 0;
    mutable circuits = 0;
    mutable requetes = 0;
    mutable invalides = 0;

    for _ in 1..Length(ensembleM) {
        if not termine {
            mutable marques : Int[] = [];
            for k in ensembleM {
                if pertes[k] < provisoire {
                    set marques += [k];
                }
            }

            if Length(marques) == 0 {
                set termine = true;
            } else {
                set tours += 1;
                let iterations = IterationsOptimales(Length(marques), nbQubits);
                mutable valide = false;
                mutable mesure = -1;

                for _ in 1..maxEssais {
                    if not valide {
                        let indice = GroverIndice(nbQubits, marques, iterations);
                        set circuits += 1;
                        set requetes += iterations;
                        if EstDans(indice, marques) {
                            set mesure = indice;
                            set valide = true;
                        } else {
                            set invalides += 1;
                        }
                    }
                }

                if valide {
                    set kEtoile = mesure;
                    set provisoire = pertes[mesure];
                } else {
                    set sansResultat = 1;
                    set termine = true;
                }
            }
        }
    }

    return [kEtoile, tours, circuits, requetes, invalides, sansResultat];
}