
from dslr.visual.utils import HOUSES


def extract_subjects(students: list[dict]):
    """Regroupe les notes par matière et par maison."""
    subjects_marks = {}
    subjects_house_marks = {}
    for student in students:
        house = student.get('Hogwarts House')
        for subject, mark in student.items():
            if isinstance(mark, (int, float)):
                if subject not in subjects_marks:
                    subjects_marks[subject] = []
                    subjects_house_marks[subject] = {}
                subjects_marks[subject].append(float(mark))
                if house:
                    if house not in subjects_house_marks[subject]:
                        subjects_house_marks[subject][house] = []
                    subjects_house_marks[subject][house].append(float(mark))
    return subjects_marks, subjects_house_marks


def calculate_count(marks: list[float]) -> int:
    """Compte les notes une par une."""
    count = 0
    for _ in marks:
        count += 1
    return count


def calculate_mean(marks: list[float]) -> float:
    """Calcule la note moyenne d'une matière."""
    count = calculate_count(marks)
    if count == 0:
        return 0.0
    total = 0.0
    for mark in marks:
        total += mark
    return total / count


def calculate_std(marks: list[float], mean: float) -> float:
    """Calcule l'écart-type d'échantillon des notes par rapport à la
    moyenne."""
    count = calculate_count(marks)
    if count <= 1:
        return 0.0
    squared_differences = 0.0
    for mark in marks:
        difference = mark - mean
        squared_differences += difference * difference
    variance = squared_differences / (count - 1)
    return variance ** 0.5


def calculate_min(values: list[float]) -> float:
    """Plus petite valeur, trouvée en parcourant la liste."""
    if not values:
        raise ValueError("Aucune note à comparer")
    smallest = values[0]
    for value in values:
        if value < smallest:
            smallest = value
    return smallest


def calculate_max(values: list[float]) -> float:
    """Plus grande valeur, trouvée en parcourant la liste."""
    if not values:
        raise ValueError("Aucune note à comparer")
    biggest = values[0]
    for value in values:
        if value > biggest:
            biggest = value
    return biggest


def calculate_percentile(sorted_marks: list[float], percent: float) -> float:
    """Percentile par interpolation linéaire entre les deux notes voisines
    (même méthode que pandas)."""
    count = calculate_count(sorted_marks)
    if count == 0:
        return 0.0
    position = (count - 1) * percent / 100
    lower = int(position)
    fraction = position - lower
    if fraction == 0:
        return sorted_marks[lower]
    below = sorted_marks[lower]
    above = sorted_marks[lower + 1]
    return below + (above - below) * fraction


def compute_house_statistics(
    houses_data: dict, subject: str
) -> tuple[list[float], list[float]]:
    """Calcule les moyennes et écarts-types de chaque maison pour une
    matière."""
    house_means = []
    house_stds = []
    for house in HOUSES:
        marks = houses_data.get(subject, {}).get(house, [])
        if marks:
            mean = calculate_mean(marks)
            std = calculate_std(marks, mean)
            house_means.append(mean)
            house_stds.append(std)
    return house_means, house_stds


def compute_subject_homogeneity_score(
    marks: list[float], house_means: list[float], house_stds: list[float]
) -> float:
    """Calcule la variabilité inter-maisons normalisée par l'écart-type
    global."""
    overall_mean = calculate_mean(marks)
    overall_std = calculate_std(marks, overall_mean)
    if overall_std == 0:
        return float("inf")
    mean_diff = calculate_max(house_means) - calculate_min(house_means)
    std_diff = calculate_max(house_stds) - calculate_min(house_stds)
    return (mean_diff + std_diff) / overall_std


def compute_statistics(students: list[dict]) -> dict[str, dict]:
    """Calcule les statistiques descriptives complètes pour chaque matière."""
    subjects_marks, subjects_houses = extract_subjects(students)
    if not subjects_marks:
        raise ValueError("Aucune note dans ce dataset")
    subjects_statistics = {}
    for subject, marks in subjects_marks.items():
        house_means = {}
        for house, h_marks in subjects_houses.get(subject, {}).items():
            house_means[house] = calculate_mean(h_marks)
        marks.sort()
        mean = calculate_mean(marks)
        stats = {
            "count": calculate_count(marks),
            "mean": mean,
            "std": calculate_std(marks, mean),
            "min": calculate_min(marks),
            "25%": calculate_percentile(marks, 25),
            "50%": calculate_percentile(marks, 50),
            "75%": calculate_percentile(marks, 75),
            "max": calculate_max(marks),
        }
        for house in house_means:
            stats[house] = house_means[house]
        subjects_statistics[subject] = stats
    return subjects_statistics
