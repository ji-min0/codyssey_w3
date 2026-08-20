import time

EPSILON = 1e-9


def mac_operation(pattern, kernel):
    score = 0.0
    for row in range(len(pattern)):
        for col in range(len(pattern[row])):
            score += pattern[row][col] * kernel[row][col]
    return score


def flatten(grid):
    return [value for row in grid for value in row]


def mac_operation_flat(pattern_flat, kernel_flat):
    score = 0.0
    for i in range(len(pattern_flat)):
        score += pattern_flat[i] * kernel_flat[i]
    return score


def compare_with_epsilon(score1, score2, epsilon=EPSILON):
    if abs(score1 - score2) < epsilon:
        return 0
    return 1 if score1 > score2 else -1


def judge(score1, score2, label1, label2, epsilon=EPSILON):
    outcome = compare_with_epsilon(score1, score2, epsilon)
    if outcome == 0:
        return "UNDECIDED"
    return label1 if outcome == 1 else label2


def measure_avg_time_ms(func, repeat=10):
    start = time.perf_counter()
    for _ in range(repeat):
        func()
    elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms / repeat
