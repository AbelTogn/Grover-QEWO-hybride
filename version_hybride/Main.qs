import Std.Convert.*;
import Std.Math.*;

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

operation GroverIndice(nbQubits : Int, marques : Int[], iterations : Int) : Int {
    return ResultArrayAsInt(Grover(nbQubits, marques, iterations));
}

operation Oracle(marques : Int[], registre : Qubit[], ancilla : Qubit) : Unit {
    for indice in marques {
        ApplyControlledOnInt(indice, X, registre, ancilla);
    }
}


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

function IterationsOptimales(nbMarques : Int, nbQubits : Int) : Int {
    let taille = 2^nbQubits;
    if nbMarques <= 0 or 2 * nbMarques >= taille {
        return 0;
    }
    let theta = ArcSin(Sqrt(IntAsDouble(nbMarques) / IntAsDouble(taille)));
    return MaxI(0, Ceiling(PI() / (4.0 * theta) - 1.0));
}

function EstDans(x : Int, liste : Int[]) : Bool {
    mutable trouve = false;
    for y in liste {
        if y == x {
            set trouve = true;
        }
    }
    return trouve;
}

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