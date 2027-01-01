
import random

from dslr.maths.logistic import gradient
from dslr.parsing.utils import ft_len


# *****************************************************************************
# *                                 Constants                                 *
# *                                                                           *

LEARNING_RATE = 0.5
STOCHASTIC_LEARNING_RATE = 0.05

BATCH_EPOCHS = 1000
STOCHASTIC_EPOCHS = 10
MINI_BATCH_EPOCHS = 30
MINI_BATCH_SIZE = 32


# *****************************************************************************
# *                                   step()                                  *
# *                                                                           *

def step(
    theta: list[float],
    X: list[list[float]],
    y: list[float],
    learning_rate: float,
        ) -> list[float]:
    """Un pas de descente : θj := θj - α * ∂J/∂θj."""

    grad = gradient(theta, X, y)
    return [t - learning_rate * g for t, g in zip(theta, grad)]


def shuffled_pass(
    theta: list[float],
    X: list[list[float]],
    y: list[float],
    batch_size: int,
    learning_rate: float,
                 ) -> list[float]:
    """Parcourt les élèves dans le désordre, un pas par paquet."""

    m = ft_len(X)
    order = list(range(m))
    random.shuffle(order)
    for start in range(0, m, batch_size):
        batch = order[start:start + batch_size]
        theta = step(
            theta,
            [X[i] for i in batch],
            [y[i] for i in batch],
            learning_rate,
                    )
    return theta


# *****************************************************************************
# *                                 batch_gd()                                *
# *                                                                           *

def batch_gd(X: list[list[float]], y: list[float]) -> list[float]:
    """Batch GD : un pas après avoir regardé tous les élèves."""

    theta = [0.0] * ft_len(X[0])
    for _ in range(BATCH_EPOCHS):
        theta = step(theta, X, y, LEARNING_RATE)
    return theta


# *****************************************************************************
# *                              stochastic_gd()                              *
# *                                                                           *

def stochastic_gd(X: list[list[float]], y: list[float]) -> list[float]:
    """Stochastic GD : un pas après chaque élève."""

    theta = [0.0] * ft_len(X[0])
    for _ in range(STOCHASTIC_EPOCHS):
        theta = shuffled_pass(theta, X, y, 1, STOCHASTIC_LEARNING_RATE)
    return theta


# *****************************************************************************
# *                              mini_batch_gd()                              *
# *                                                                           *

def mini_batch_gd(X: list[list[float]], y: list[float]) -> list[float]:
    """Mini-batch GD : un pas après chaque petit groupe d'élèves."""

    theta = [0.0] * ft_len(X[0])
    for _ in range(MINI_BATCH_EPOCHS):
        theta = shuffled_pass(theta, X, y, MINI_BATCH_SIZE, LEARNING_RATE)
    return theta


ALGORITHMS = {
    "batch": batch_gd,
    "stochastic": stochastic_gd,
    "mini_batch": mini_batch_gd,
             }
