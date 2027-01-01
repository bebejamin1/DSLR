
# *****************************************************************************
# *                                  ft_len()                                 *
# *                                                                           *

def ft_len(values) -> int:
    """Compte les éléments un par un."""

    count = 0
    for _ in values:
        count += 1
    return count


# *****************************************************************************
# *                                  ft_sum()                                 *
# *                                                                           *

def ft_sum(values) -> float:
    """Additionne les éléments un par un."""

    total = 0
    for value in values:
        total += value
    return total


# *****************************************************************************
# *                                  ft_max()                                 *
# *                                                                           *

def ft_max(values, key=None):
    """Plus grand élément ; avec key, celui pour lequel key(élément) est le
    plus grand."""

    if key is None:
        def key(value):
            return value
    best = None
    for value in values:
        if best is None or key(value) > key(best):
            best = value
    if best is None:
        raise ValueError("ft_max() sur une liste vide")
    return best
