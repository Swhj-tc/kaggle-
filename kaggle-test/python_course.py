"""Kaggle Learn - Python course practice with self-checks (CPU).
Syntax / Functions / Data types / Loops & comprehensions / Strings & dicts / Libraries."""
import json

results = {}
checks = []

def check(name, got, expected):
    ok = got == expected
    checks.append({"name": name, "ok": ok, "got": str(got)[:80], "expected": str(expected)[:80]})
    return ok

# Lesson 1: syntax, variables, arithmetic
check("arithmetic", 7 * 6 + 2, 44)
check("float_div", 7 / 2, 3.5)
check("floor_div", 7 // 2, 3)
check("modulo", 7 % 2, 1)

# Lesson 2: functions
def square(x):
    return x * x

def greet(name="world"):
    return f"Hello, {name}!"

check("function_square", square(9), 81)
check("function_default_arg", greet(), "Hello, world!")
check("function_kwarg", greet(name="Kaggle"), "Hello, Kaggle!")

# Lesson 3: data types (int, float, bool, str, list, tuple, dict, set)
check("type_int", type(3).__name__, "int")
check("type_bool_is_int_subclass", isinstance(True, int), True)
check("list_index", [10, 20, 30][1], 20)
check("tuple_unpack", (lambda a, b: a + b)(* (3, 4)), 7)
check("set_dedup", len({1, 2, 2, 3}), 3)

# Lesson 4: loops and comprehensions
squares = [x * x for x in range(5)]
check("list_comprehension", squares, [0, 1, 4, 9, 16])
evens = [x for x in range(10) if x % 2 == 0]
check("filtered_comprehension", evens, [0, 2, 4, 6, 8])
total = 0
for i in range(1, 101):
    total += i
check("loop_sum_1_100", total, 5050)

# Lesson 5: strings and dictionaries
text = "data science"
check("string_upper", text.upper(), "DATA SCIENCE")
check("string_split", len(text.split()), 2)
word_count = {}
for w in "a b a c b a".split():
    word_count[w] = word_count.get(w, 0) + 1
check("dict_word_count", word_count, {"a": 3, "b": 2, "c": 1})
check("dict_get_default", word_count.get("z", 0), 0)

# Lesson 6: working with external libraries (math, statistics)
import math, statistics
check("math_sqrt", math.sqrt(144), 12.0)
check("statistics_mean", statistics.mean([1, 2, 3, 4]), 2.5)
check("statistics_median", statistics.median([1, 3, 2]), 2)

passed = sum(1 for c in checks if c["ok"])
results["total_checks"] = len(checks)
results["passed"] = passed
results["all_passed"] = passed == len(checks)
results["checks"] = checks

with open("/kaggle/working/python_course_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps({"total": len(checks), "passed": passed, "all_passed": passed == len(checks)}, ensure_ascii=False))
