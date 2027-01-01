
import json
from pathlib import Path

import fire
from tqdm import tqdm

from dslr.logistique.logreg_predict import WEIGHTS_PATH, predict_house
from dslr.logistique.gradient_descent import ALGORITHMS
from dslr.parsing.parser import parser
from dslr.parsing.utils import ft_len
from dslr.maths.logistic import cost
from dslr.visual.utils import HOUSES
from dslr.logistique.normaliser import (
    FEATURES,
    build_matrix,
    check_columns,
    compute_scaling,
                                       )

TRAIN_PATH = "data/datasets/dataset_train.csv"


# *****************************************************************************
# *                               save_weights()                              *
# *                                                                           *

def save_weights(path: str, scaling: dict, thetas: dict) -> None:
    """Sauvegarde tout ce qu'il faut pour prédire : normalisation et θ."""

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"scaling": scaling, "thetas": thetas}, f, indent=4)


# *****************************************************************************
# *                               print_report()                              *
# *                                                                           *

def compute_accuracy(
    X: list[list[float]], students: list[dict], thetas: dict
                    ) -> float:
    """Pourcentage d'élèves dont la maison prédite est la bonne."""

    correct = 0
    for x, student in zip(X, students):
        if predict_house(x, thetas) == student["Hogwarts House"]:
            correct += 1
    return 100 * correct / ft_len(students)


def print_report(costs: dict, accuracy: float, weights_path: str) -> None:
    """Affiche le coût final de chaque classifieur et la précision."""

    for house, value in costs.items():
        print("\n" + f"{house:<12} J(θ) = {value:.4f}")
    print("\n" + f"Précision sur le dataset d'entraînement : {accuracy:.2f} %")
    print(f"Poids sauvegardés dans {weights_path}")


# *****************************************************************************
# *                               logreg_train()                              *
# *                                                                           *

def one_vs_all_labels(students: list[dict], house: str) -> list[float]:
    """y = 1 si l'élève est dans la maison, 0 sinon."""

    return [1.0 if s["Hogwarts House"] == house else 0.0 for s in students]


def logreg_train(
    students: list[dict], algorithm: str, weights_path: str
                ) -> None:
    """Entraîne un classifieur par maison (one-vs-all) et sauvegarde les θ."""

    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Algorithme inconnu : {algorithm} ({', '.join(ALGORITHMS)})"
                        )
    students = [s for s in students if s.get("Hogwarts House") in HOUSES]
    if not students:
        raise ValueError("Aucun élève avec une maison dans ce dataset")
    check_columns(students, FEATURES)

    scaling = compute_scaling(students)
    X = build_matrix(students, scaling)

    thetas = {}
    costs = {}
    for house in tqdm(HOUSES, desc=f"{algorithm}_gd()", colour="blue"):
        y = one_vs_all_labels(students, house)
        thetas[house] = ALGORITHMS[algorithm](X, y)
        costs[house] = cost(thetas[house], X, y)

    save_weights(weights_path, scaling, thetas)
    print_report(costs, compute_accuracy(X, students, thetas), weights_path)


# *****************************************************************************
# *                                main()                                     *
# *                                                                           *

def main(
    dataset: str = TRAIN_PATH,
    algo: str = "batch",
    weights: str = WEIGHTS_PATH,
) -> None:
    """python3 logreg_train.py [dataset] [--algo=batch] [--weights=...]."""
    logreg_train(parser(str(dataset)), str(algo), str(weights))


if __name__ == "__main__":
    try:
        fire.Fire(main)
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]")
    except Exception as e:
        print(f"[ERROR]:\n{e}")
