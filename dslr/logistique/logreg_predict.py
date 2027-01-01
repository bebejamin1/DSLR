
import json
import os

import fire

from dslr.logistique.normaliser import build_matrix, check_columns, is_number
from dslr.maths.logistic import hypothesis
from dslr.parsing.parser import parser
from dslr.parsing.utils import ft_len, ft_max

TEST_PATH = "data/datasets/dataset_test.csv"
WEIGHTS_PATH = "data/weights.json"


# *****************************************************************************
# *                               load_weights()                              *
# *                                                                           *

def check_weights(weights: dict) -> None:
    """Vérifie qu'il y a une normalisation par matière et, pour chaque
    maison, un θ de la bonne taille (biais + une valeur par matière)."""

    scaling = weights["scaling"]
    thetas = weights["thetas"]
    for stats in scaling.values():
        if not is_number(stats["mean"]) or not is_number(stats["std"]):
            raise ValueError("normalisation invalide")
    if not thetas:
        raise ValueError("aucun θ")
    for theta in thetas.values():
        if ft_len(theta) != ft_len(scaling) + 1:
            raise ValueError("θ de mauvaise taille")
        if not all(is_number(value) for value in theta):
            raise ValueError("θ invalide")


def load_weights(path: str) -> tuple[dict, dict]:
    """Recharge la normalisation et les θ produits par logreg_train."""

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} introuvable : lancez logreg_train avant tout !"
        )
    try:
        with open(path) as f:
            weights = json.load(f)
        check_weights(weights)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(
            f"{path} n'est pas un fichier de poids valide : "
            "relancez logreg_train"
        ) from None
    return weights["scaling"], weights["thetas"]


# *****************************************************************************
# *                              logreg_predict()                             *
# *                                                                           *

def predict_house(x: list[float], thetas: dict[str, list[float]]) -> str:
    """La maison prédite est celle dont le classifieur est le plus sûr."""

    return ft_max(thetas, key=lambda house: hypothesis(thetas[house], x))


def logreg_predict(
    students: list[dict], weights_path: str,
    output_path: str = "data/houses.csv"
        ) -> None:
    """Prédit la maison de chaque élève et écrit le fichier houses.csv."""

    scaling, thetas = load_weights(weights_path)
    if not students:
        raise ValueError("Aucun élève dans ce dataset")
    check_columns(students, scaling)

    X = build_matrix(students, scaling)
    with open(output_path, "w") as f:
        f.write("Index,Hogwarts House\n")
        for index, x in enumerate(X):
            f.write(f"{index},{predict_house(x, thetas)}\n")
    print(f"Prédictions écrites dans {output_path}")


# *****************************************************************************
# *                                main()                                     *
# *                                                                           *

def main(dataset: str = TEST_PATH, weights: str = WEIGHTS_PATH) -> None:
    """python3 logreg_predict.py [dataset] [weights]."""

    logreg_predict(parser(str(dataset)), str(weights))


if __name__ == "__main__":
    try:
        fire.Fire(main)
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]")
    except Exception as e:
        print(f"[ERROR]:\n{e}")
