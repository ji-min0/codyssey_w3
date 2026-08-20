import json
import os
import sys
import time
from functools import partial

EPSILON = 1e-9
DATA_JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")
SIZES = (3, 5, 13, 25)
REPEAT = 10


# --- MAC 연산 계층 ---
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


def measure_avg_time_ms(func, repeat=REPEAT):
    start = time.perf_counter()
    for _ in range(repeat):
        func()
    elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms / repeat


# --- 라벨 정규화 ---
STANDARD_LABELS = {"cross": "Cross", "+": "Cross", "x": "X"}


def normalize_label(raw_label):
    key = str(raw_label).strip().lower()
    if key not in STANDARD_LABELS:
        raise ValueError(f"알 수 없는 라벨: {raw_label!r}")
    return STANDARD_LABELS[key]


# --- 패턴 생성기 ---
def generate_cross_pattern(n):
    mid = n // 2
    return [[1.0 if (row == mid or col == mid) else 0.0 for col in range(n)] for row in range(n)]


def generate_x_pattern(n):
    return [[1.0 if (row == col or row + col == n - 1) else 0.0 for col in range(n)] for row in range(n)]


# --- 데이터 계층 ---
def load_json_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_square(grid, size):
    return isinstance(grid, list) and len(grid) == size and all(
        isinstance(row, list) and len(row) == size for row in grid
    )


def extract_size_from_pattern_key(pattern_key):
    return int(pattern_key.split("_")[1])


def load_filters(data):
    filters_by_size = {}
    warnings = []
    for size_key, filter_set in data.get("filters", {}).items():
        try:
            size = int(size_key.split("_")[1])
        except (IndexError, ValueError):
            warnings.append(f"필터 키 형식 오류: '{size_key}'에서 크기를 추출할 수 없음")
            continue
        for raw_label, grid in filter_set.items():
            try:
                label = normalize_label(raw_label)
            except ValueError as e:
                warnings.append(f"{size_key}: {e}")
                continue
            filters_by_size.setdefault(size, {})[label] = grid
    return filters_by_size, warnings


def evaluate_pattern_case(pattern_key, pattern_entry, filters_by_size):
    result = {
        "case": pattern_key,
        "passed": False,
        "scores": None,
        "verdict": None,
        "expected": None,
        "reason": "",
    }

    try:
        size = extract_size_from_pattern_key(pattern_key)
    except (IndexError, ValueError):
        result["reason"] = f"패턴 키 형식 오류: '{pattern_key}'에서 크기를 추출할 수 없음"
        return result

    pattern = pattern_entry.get("input")
    expected_raw = pattern_entry.get("expected")
    if pattern is None or expected_raw is None:
        result["reason"] = "패턴에 input 또는 expected 필드가 없음"
        return result

    filter_set = filters_by_size.get(size)
    if filter_set is None or "Cross" not in filter_set or "X" not in filter_set:
        result["reason"] = f"크기 {size}에 해당하는 필터(size_{size}, Cross/X)가 없음"
        return result

    cross_filter = filter_set["Cross"]
    x_filter = filter_set["X"]
    if not (is_square(pattern, size) and is_square(cross_filter, size) and is_square(x_filter, size)):
        result["reason"] = f"패턴/필터 크기가 {size}×{size}로 일치하지 않음"
        return result

    try:
        expected = normalize_label(expected_raw)
    except ValueError as e:
        result["reason"] = str(e)
        return result

    score_cross = mac_operation(pattern, cross_filter)
    score_x = mac_operation(pattern, x_filter)
    verdict = judge(score_cross, score_x, "Cross", "X")

    result["scores"] = {"Cross": score_cross, "X": score_x}
    result["verdict"] = verdict
    result["expected"] = expected
    result["passed"] = verdict == expected
    if not result["passed"]:
        if verdict == "UNDECIDED":
            result["reason"] = "동점(UNDECIDED) 처리 규칙에 따라 FAIL"
        else:
            result["reason"] = f"판정({verdict})이 expected({expected})와 다름"
    return result


# --- 성능 측정 조립 ---
def pick_sample(size, filters_by_size, patterns):
    filter_set = filters_by_size.get(size) or {}
    sample_filter = filter_set.get("Cross") or generate_cross_pattern(size)

    sample_pattern = None
    for pattern_key, entry in patterns.items():
        try:
            if extract_size_from_pattern_key(pattern_key) == size:
                sample_pattern = entry.get("input")
                break
        except (IndexError, ValueError):
            continue
    if sample_pattern is None:
        sample_pattern = generate_x_pattern(size)

    return sample_pattern, sample_filter


def measure_performance_by_size(filters_by_size, patterns, sizes=SIZES, repeat=REPEAT):
    rows = []
    for size in sizes:
        sample_pattern, sample_filter = pick_sample(size, filters_by_size, patterns)
        avg_ms = measure_avg_time_ms(partial(mac_operation, sample_pattern, sample_filter), repeat)
        rows.append((size, avg_ms, size * size))
    return rows


def measure_performance_comparison(filters_by_size, patterns, sizes=SIZES, repeat=REPEAT):
    rows = []
    for size in sizes:
        sample_pattern, sample_filter = pick_sample(size, filters_by_size, patterns)
        pattern_flat = flatten(sample_pattern)
        filter_flat = flatten(sample_filter)

        avg_2d_ms = measure_avg_time_ms(partial(mac_operation, sample_pattern, sample_filter), repeat)
        avg_1d_ms = measure_avg_time_ms(partial(mac_operation_flat, pattern_flat, filter_flat), repeat)
        rows.append((size, avg_2d_ms, avg_1d_ms))
    return rows


# --- 콘솔 입출력 ---
def read_grid(size, label):
    while True:
        print(f"{label} \n > ({size}줄 입력, 공백 구분 / 'cross' 또는 'x' 입력 시 자동 생성)")
        first_line = input()
        keyword = first_line.strip().lower()
        if keyword == "cross":
            return generate_cross_pattern(size)
        if keyword == "x":
            return generate_x_pattern(size)

        lines = [first_line] + [input() for _ in range(size - 1)]
        grid = []
        invalid = False
        for line in lines:
            tokens = line.split()
            if len(tokens) != size:
                invalid = True
                break
            try:
                grid.append([float(token) for token in tokens])
            except ValueError:
                invalid = True
                break

        if invalid:
            print(f"입력 형식 오류: 각 줄에 {size}개의 숫자를 공백으로 구분해 입력하세요.")
            continue
        return grid


def print_case_result(result):
    print(f"--- {result['case']} ---")
    if result["scores"] is None:
        print(f"FAIL: {result['reason']}")
        return
    pass_fail = "PASS" if result["passed"] else "FAIL"
    print(f"Cross 점수: {result['scores']['Cross']}")
    print(f"X 점수: {result['scores']['X']}")
    print(f"판정: {result['verdict']} | expected: {result['expected']} | {pass_fail}")


def run_mode1():
    print("\n---------------------------------------")
    print("  [1] 필터 입력")
    print("---------------------------------------")
    filter_a = read_grid(3, "\n- 필터 A")
    print("\n [ OK ] 필터 A 저장 완료\n")
    filter_b = read_grid(3, "\n- 필터 B")
    print("\n [ OK ] 필터 B 저장 완료\n")

    print("\n---------------------------------------")
    print("  [2] 패턴 입력")
    print("---------------------------------------")
    pattern = read_grid(3, "\n- 패턴")
    print("\n [ OK ] 패턴 저장 완료\n")

    print("\n---------------------------------------")
    print("  [3] MAC 결과")
    print("---------------------------------------")
    score_a = mac_operation(pattern, filter_a)
    score_b = mac_operation(pattern, filter_b)
    avg_a_ms = measure_avg_time_ms(partial(mac_operation, pattern, filter_a), REPEAT)
    avg_b_ms = measure_avg_time_ms(partial(mac_operation, pattern, filter_b), REPEAT)
    verdict = judge(score_a, score_b, "A", "B")

    print(f"A 점수: {score_a}")
    print(f"B 점수: {score_b}")
    print(f"연산 시간(평균/{REPEAT}회, A): {avg_a_ms:.3f} ms")
    print(f"연산 시간(평균/{REPEAT}회, B): {avg_b_ms:.3f} ms")
    print(f"연산 횟수: {3 * 3}")
    if verdict == "UNDECIDED":
        print(f"판정: 판정 불가 (|A-B| < {EPSILON})")
    else:
        print(f"판정: {verdict}")


def run_mode2(path=None):
    if path is None:
        path = DATA_JSON_PATH

    print("\n---------------------------------------")
    print("  [1] 필터 로드")
    print("---------------------------------------")
    try:
        data = load_json_data(path)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"data.json 로드 실패: {e}")
        return

    filters_by_size, warnings = load_filters(data)
    for warning in warnings:
        print(f"⚠ {warning} (해당 필터는 건너뜀)")
    for size in sorted(filters_by_size):
        labels = ", ".join(sorted(filters_by_size[size]))
        print(f" [ OK ] size_{size:<3}필터 로드 완료 ({labels})")

    print("\n---------------------------------------")
    print("  [2] 패턴 분석 (라벨 정규화 적용)")
    print("---------------------------------------")
    patterns = data.get("patterns", {})
    results = []
    for pattern_key, entry in patterns.items():
        result = evaluate_pattern_case(pattern_key, entry, filters_by_size)
        results.append(result)
        print_case_result(result)

    print("\n---------------------------------------")
    print(f"  [3] 성능 분석 (평균/{REPEAT}회)")
    print("---------------------------------------")
    print(f"{'크기':<10}{'평균 시간(ms)':<16}{'연산 횟수':<10}")
    print("-" * 37)
    for size, avg_ms, op_count in measure_performance_by_size(filters_by_size, patterns):
        print(f"{f'{size}×{size}':<10}{avg_ms:<16.3f}{op_count:<10}")

    print("\n-- 보너스: 최적화 전/후 비교 (2D nested-loop vs 1D flatten) --")
    print(f"{'크기':<10}{'2D 평균(ms)':<14}{'1D 평균(ms)':<14}")
    print("-" * 38)
    for size, avg_2d_ms, avg_1d_ms in measure_performance_comparison(filters_by_size, patterns):
        print(f"{f'{size}×{size}':<10}{avg_2d_ms:<14.3f}{avg_1d_ms:<14.3f}")

    print("\n---------------------------------------")
    print("  [4] 결과 요약")
    print("---------------------------------------")
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    print(f"총 테스트: {total}개")
    print(f"통과: {passed}개")
    print(f"실패: {failed}개")
    if failed:
        print("\n실패 케이스:")
        for r in results:
            if not r["passed"]:
                print(f"- {r['case']}: {r['reason']}")


def main():
    print("\n=== Mini NPU Simulator ===")
    while True:
        print("\n[ 모드 선택 ]\n")
        print("1. 사용자 입력 (3x3)")
        print("2. data.json 분석")
        choice = input("선택: ").strip()
        if choice == "1":
            run_mode1()
            return
        if choice == "2":
            run_mode2()
            return
        print("잘못된 선택입니다. 1 또는 2를 입력하세요.")


if __name__ == "__main__":
    try:
        main()
    except EOFError:
        print()
        print("  입력이 종료되었습니다.")
        sys.exit(0)
    except KeyboardInterrupt:
        print()
        print("  중단되었습니다.")
        sys.exit(130)
