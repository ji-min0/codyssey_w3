import json
import os
from functools import partial

from dataset import (
    evaluate_pattern_case,
    extract_size_from_pattern_key,
    load_filters,
    load_json_data,
)
from mac import EPSILON, flatten, judge, mac_operation, mac_operation_flat, measure_avg_time_ms
from pattern_generator import generate_cross_pattern, generate_x_pattern

DATA_JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")
SIZES = (3, 5, 13, 25)
REPEAT = 10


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


def print_case_result(result):
    print(f"--- {result['case']} ---")
    if result["scores"] is None:
        print(f"FAIL: {result['reason']}")
        return
    pass_fail = "PASS" if result["passed"] else "FAIL"
    print(f"Cross 점수: {result['scores']['Cross']}")
    print(f"X 점수: {result['scores']['X']}")
    print(f"판정: {result['verdict']} | expected: {result['expected']} | {pass_fail}")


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
    failed = total- passed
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
    main()
