"""Integer characteristic polynomial for the hydrogen-suppressed Ipc graph."""

import math

from rdkit import Chem


IPC_EXACT_VERSION = "exact_v1"
IPC_LEGACY_VERSION = "rdkit_legacy"
IPC_NAMES = frozenset({"Ipc", "AvgIpc"})
# Work units count adjacency additions plus matrix entries visited by
# Faddeev-LeVerrier. The bound limits work, including for unusually dense graphs.
IPC_MAX_WORK = 40_000_000


def _coefficients(neighbors):
    n = len(neighbors)
    previous = [[int(i == j) for j in range(n)] for i in range(n)]
    coefficients = [1]
    for step in range(1, n + 1):
        product = []
        for adjacent in neighbors:
            row = [0] * n
            for index in adjacent:
                row = [left + right for left, right in zip(row, previous[index])]
            product.append(row)
        coefficient, remainder = divmod(-sum(row[i] for i, row in enumerate(product)), step)
        if remainder:
            raise ArithmeticError("Characteristic polynomial recurrence was not integral.")
        coefficients.append(coefficient)
        for i, row in enumerate(product):
            row[i] += coefficient
        previous = product
    if any(value for row in previous for value in row):
        raise ArithmeticError("Characteristic polynomial did not annihilate the adjacency matrix.")
    return coefficients


def calculate_exact_ipc(mol, *, max_work=IPC_MAX_WORK):
    """Return Ipc, AvgIpc and per-descriptor errors, without falling back to floats."""
    graph = Chem.RemoveHs(mol)
    neighbors = [tuple(atom.GetIdx() for atom in a.GetNeighbors()) for a in graph.GetAtoms()]
    n = len(neighbors)
    work = n * n * (n + sum(map(len, neighbors)))
    if work > max_work:
        return math.nan, math.nan, dict.fromkeys(IPC_NAMES, "ipc_work_budget_exceeded")

    weights = [abs(value) for value in _coefficients(neighbors) if value]
    total = sum(weights)
    contributions = []
    for weight in weights:
        probability = weight / total
        if probability == 0:
            continue
        if weight > total // 2:
            # Use the complement to avoid rounding the dominant probability to one.
            log_probability = math.log1p(-(total - weight) / total) / math.log(2)
        else:
            log_probability = math.log2(probability)
        contributions.append(-probability * log_probability)
    average = math.fsum(contributions)
    if average == 0.0:
        return 0.0, 0.0, {}

    # Scale the integer before converting it so total need not fit in a float.
    shift = max(0, total.bit_length() - 53)
    try:
        information = math.ldexp(float(total >> shift) * average, shift)
    except OverflowError:
        return math.nan, average, {"Ipc": "ipc_result_overflow"}
    return information, average, {}
