import pytest

from llmbench.grader import extract_choice, grade, mc_prompt


@pytest.mark.parametrize("out,expected", [
    ("B", "B"),
    ("B.", "B"),
    (" (C) Water", "C"),
    ("The answer is D", "D"),
    ("Answer: A", "A"),
    ("answer is (b)", "B"),
    ("D. Water droplets disappear", "D"),
    ("I am not sure", None),
    ("", None),
])
def test_extract_choice(out, expected):
    assert extract_choice(out) == expected


def test_grade_marks_correct_and_parse_failures():
    assert grade("C", "C") == {"pred": "C", "answer": "C", "correct": 1, "parsed": True}
    assert grade("B", "C")["correct"] == 0
    g = grade("no idea", "C")
    assert g["correct"] == 0 and not g["parsed"]


def test_mc_prompt_lists_four_options():
    item = {"question": "Q?", "choices": {"A": "a", "B": "b", "C": "c", "D": "d"}}
    p = mc_prompt(item)
    assert "A. a" in p and "D. d" in p and "Answer with the letter" in p
