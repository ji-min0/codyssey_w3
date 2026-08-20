def generate_cross_pattern(n):
    mid = n // 2
    return [[1.0 if (row == mid or col == mid) else 0.0 for col in range(n)] for row in range(n)]


def generate_x_pattern(n):
    return [[1.0 if (row == col or row + col == n - 1) else 0.0 for col in range(n)] for row in range(n)]