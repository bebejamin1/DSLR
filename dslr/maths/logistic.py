
import math

from dslr.parsing.utils import ft_len, ft_sum

EPSILON = 1e-15


# *****************************************************************************
# *                                hypothesis()                               *
# *                                                                           *

def dot(a: list[float], b: list[float]) -> float:
    """Produit scalaire : a0*b0 + a1*b1 + ... + an*bn."""

    return ft_sum(ai * bi for ai, bi in zip(a, b))


def sigmoid(z: float) -> float:
    """g(z) = 1 / (1 + e^-z) : ramène n'importe quel réel entre 0 et 1."""

    if z < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def hypothesis(theta: list[float], x: list[float]) -> float:
    """h(x) = g(θᵀx) : probabilité que l'élève x soit dans la maison."""

    return sigmoid(dot(theta, x))


# *****************************************************************************
# *                                   cost()                                  *
# *                                                                           *

def clamp(h: float) -> float:
    """Garde h dans [ε, 1 - ε] pour que log(h) et log(1 - h) existent."""

    if h < EPSILON:
        return EPSILON
    if h > 1 - EPSILON:
        return 1 - EPSILON
    return h


def cost(theta: list[float], X: list[list[float]], y: list[float]) -> float:
    """J(θ) = -1/m * Σ [y*log(h(x)) + (1-y)*log(1-h(x))]."""

    total = 0.0
    for x, target in zip(X, y):
        h = clamp(hypothesis(theta, x))
        total += target * math.log(h) + (1 - target) * math.log(1 - h)
    return -total / ft_len(X)


# *****************************************************************************
# *                                 gradient()                                *
# *                                                                           *

def gradient(
    theta: list[float], X: list[list[float]], y: list[float]
            ) -> list[float]:
    """∂J/∂θj = 1/m * Σ (h(x) - y) * xj, pour chaque θj."""

    grad = [0.0] * ft_len(theta)
    for x, target in zip(X, y):
        error = hypothesis(theta, x) - target
        for j, xj in enumerate(x):
            grad[j] += error * xj
    m = ft_len(X)
    return [g / m for g in grad]
