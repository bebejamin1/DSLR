
import math

from dslr.maths.statistics import calculate_mean, calculate_std


# *****************************************************************************
# *                                  Features                                 *
# *                                                                           *

# Écartées : Arithmancy et Care of Magical Creatures (homogènes entre maisons),
# Defense Against the Dark Arts (copie inversée d'Astronomy) et Potions
# (sépare beaucoup moins bien les maisons que les autres).
FEATURES = [
    "Astronomy",
    "Herbology",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Charms",
    "Flying",
]


def is_number(value) -> bool:
    """Vrai pour un nombre fini : ni case vide, ni texte, ni inf."""

    return isinstance(value, (int, float)) and math.isfinite(value)


def check_columns(students: list[dict], features) -> None:
    """Vérifie que le dataset contient toutes les matières utilisées."""

    missing = [feature for feature in features if feature not in students[0]]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")


# *****************************************************************************
# *                             compute_scaling()                             *
# *                                                                           *

def compute_scaling(students: list[dict]) -> dict[str, dict]:
    """Calcule la moyenne et l'écart-type de chaque matière retenue."""

    scaling = {}
    for feature in FEATURES:
        marks = [s[feature] for s in students if is_number(s.get(feature))]
        mean = calculate_mean(marks)
        scaling[feature] = {"mean": mean, "std": calculate_std(marks, mean)}
    return scaling


# *****************************************************************************
# *                               build_matrix()                              *
# *                                                                           *

def standardise_student(student: dict, scaling: dict) -> list[float]:
    """Vecteur x = [1, z1, ..., zn] : le biais puis le Z-score de chaque note.
    Une note manquante est remplacée par la moyenne, donc par 0."""

    x = [1.0]
    for feature, stats in scaling.items():
        mark = student.get(feature)
        if not is_number(mark) or stats["std"] == 0:
            x.append(0.0)
        else:
            x.append((mark - stats["mean"]) / stats["std"])
    return x


def build_matrix(students: list[dict], scaling: dict) -> list[list[float]]:
    """Matrice X : une ligne standardisée par élève."""

    return [standardise_student(student, scaling) for student in students]
