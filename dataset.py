import json

from mac import judge, mac_operation

STANDARD_LABELS = {"cross": "Cross", "+": "Cross", "x": "X"}


def normalize_label(raw_label):
    key = str(raw_label).strip().lower()
    if key not in STANDARD_LABELS:
        raise ValueError(f"알 수 없는 라벨: {raw_label!r}")
    return STANDARD_LABELS[key]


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