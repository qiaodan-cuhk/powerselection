"""Unified rule-based verifiers matching GradAlign's reward scoring.

Supports:
- Countdown (exact port of GradAlign's verl/verl/utils/reward_score/countdown_judge.py)
- Math / DAPO / AMC / AIME / GSM8K (boxed answer extraction & equivalence matching
  from GradAlign's verl/verl/utils/reward_score/model_reward.py)
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from typing import Any, Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Countdown verifier (from GradAlign countdown_judge.py)
# ---------------------------------------------------------------------------

def extract_countdown_problem_data(problem_str: str) -> Tuple[Optional[list], Optional[int], Optional[str]]:
    """Extract target number and available numbers list from a Countdown problem."""
    try:
        nums_match = re.search(r"Given the numbers \[(.*?)\],", problem_str)
        if not nums_match:
            nums_match = re.search(r"Given the numbers (.*?), find", problem_str)
        if not nums_match:
            return None, None, "Could not find numbers in problem string"

        nums = [int(n.strip()) for n in nums_match.group(1).split(",")]

        target_match = re.search(r"reach the target (\d+)", problem_str)
        if not target_match:
            return None, None, "Could not find target in problem string"
        target = int(target_match.group(1))
        return nums, target, None
    except Exception as exc:
        return None, None, f"Error parsing problem data: {exc}"


def extract_boxed_content_simple(response_str: str) -> Optional[str]:
    """Extract content inside the last \\boxed{...}."""
    boxed = last_boxed_only_string(response_str)
    if boxed is not None:
        try:
            return remove_boxed(boxed)
        except AssertionError:
            pass
    matches = re.findall(r"\\boxed\{(.*?)\}", response_str)
    if not matches:
        return None
    return matches[-1]


def safe_evaluate_arithmetic(expression: str) -> Tuple[Optional[float], Optional[list], Optional[str]]:
    """Safely evaluate a basic arithmetic expression using AST."""
    try:
        if not re.match(r"^[\d\+\-\*\/\(\)\.\s]+$", expression):
            return None, None, "Expression contains invalid characters"

        tree = ast.parse(expression, mode="eval")
        used_nums = []

        class NumVisitor(ast.NodeVisitor):
            def visit_Constant(self, node):
                if isinstance(node.value, (int, float)):
                    used_nums.append(node.value)
                self.generic_visit(node)

            def visit_Num(self, node):  # Python < 3.8 fallback
                used_nums.append(node.n)
                self.generic_visit(node)

        NumVisitor().visit(tree)
        code = compile(tree, filename="<string>", mode="eval")
        result = eval(code, {"__builtins__": {}}, {})
        return result, used_nums, None
    except Exception as exc:
        return None, None, f"Error evaluating expression: {exc}"


def judge_countdown(problem_str: str, response_str: str) -> Tuple[bool, str]:
    """Judge a Countdown response against the problem statement (or ground_truth)."""
    nums, target, error = extract_countdown_problem_data(problem_str)
    if error:
        return False, error

    boxed_content = extract_boxed_content_simple(response_str)
    if not boxed_content:
        return False, "No \\boxed{} content found"

    if "=" in boxed_content:
        parts = boxed_content.split("=")
        if len(parts) != 2:
            return False, "Boxed content has multiple '=' signs"
        lhs, rhs = parts[0].strip(), parts[1].strip()
        try:
            rhs_val = float(rhs)
            if abs(rhs_val - target) > 1e-6:
                return False, f"Equation result {rhs} does not match target {target}"
            expression = lhs
        except ValueError:
            try:
                lhs_val = float(lhs)
                if abs(lhs_val - target) > 1e-6:
                    return False, f"Equation result {lhs} does not match target {target}"
                expression = rhs
            except ValueError:
                return False, "Neither side of the equation is a valid number matching the target"
    else:
        expression = boxed_content

    result, used_nums, error = safe_evaluate_arithmetic(expression)
    if error:
        return False, error

    if abs(result - target) > 1e-6:
        return False, f"Expression evaluates to {result}, expected {target}"

    cleaned_used_nums = []
    for x in used_nums:
        if abs(x - round(x)) < 1e-6:
            cleaned_used_nums.append(int(round(x)))
        else:
            cleaned_used_nums.append(x)

    nums_counter = Counter(nums)
    used_counter = Counter(cleaned_used_nums)
    if nums_counter != used_counter:
        missing = nums_counter - used_counter
        extra = used_counter - nums_counter
        reason = "Numbers usage mismatch."
        if missing:
            reason += f" Missing: {list(missing.elements())}."
        if extra:
            reason += f" Extra/Unexpected: {list(extra.elements())}."
        return False, reason

    return True, "Correct"


# ---------------------------------------------------------------------------
# Math / DAPO boxed answer verifier (from GradAlign model_reward.py)
# ---------------------------------------------------------------------------

def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return None if right_brace_idx is None else string[idx : right_brace_idx + 1]


def remove_boxed(s: str) -> str:
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]
    left = "\\boxed{"
    assert s[: len(left)] == left
    assert s[-1] == "}"
    return s[len(left) : -1]


def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if substr and substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                post_substr = substr[2:] if len(substr) > 2 else ""
                if b != "{":
                    new_str += "{" + a + "}{" + b + "}" + post_substr
                else:
                    new_str += "{" + a + "}" + b + post_substr
    return new_str


def _fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a_s, b_s = string.split("/")
    try:
        a = int(a_s)
        b = int(b_s)
        if string == f"{a}/{b}":
            return f"\\frac{{{a}}}{{{b}}}"
        return string
    except ValueError:
        return string


def _remove_right_units(string: str) -> str:
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        if len(splits) == 2:
            return splits[0]
    return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def strip_math_string(string: str) -> str:
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace(r"\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def is_math_equiv(str1: Optional[str], str2: Optional[str]) -> bool:
    if str1 is None and str2 is None:
        return True
    if str1 is None or str2 is None:
        return False
    try:
        return strip_math_string(str1) == strip_math_string(str2)
    except Exception:
        return str1 == str2


def verify_response(
    response: str,
    ground_truth: Any,
    data_source: str = "",
    prompt: Optional[str] = None,
    extra_info: Optional[Dict[str, Any]] = None,
) -> float:
    """Compute binary verifier reward (1.0 or 0.0) using GradAlign's verifiers.

    Dispatches automatically:
    - If ``data_source`` contains ``'count'`` (e.g. ``countdown``), calls
      ``judge_countdown``. Note that in GradAlign's Countdown datasets,
      ``ground_truth`` may contain the problem string (with numbers & target),
      or a dict ``{"numbers": [...], "target": ...}``, or we fall back to ``prompt``.
    - Otherwise, uses GradAlign's boxed math equivalence checker.
    """
    ds = (data_source or "").lower()

    if "count" in ds:
        if isinstance(ground_truth, dict) and "numbers" in ground_truth and "target" in ground_truth:
            nums_str = ", ".join(str(x) for x in ground_truth["numbers"])
            problem_str = f"Given the numbers [{nums_str}], find a sequence of operations to reach the target {ground_truth['target']}."
        elif isinstance(ground_truth, str) and "Given the numbers" in ground_truth:
            problem_str = ground_truth
        elif prompt is not None:
            problem_str = prompt
        else:
            problem_str = str(ground_truth)
        is_correct, _ = judge_countdown(problem_str, response)
        return 1.0 if is_correct else 0.0

    # Math / DAPO / AMC / AIME / GSM8K rule-based verification
    gt_str = str(ground_truth).strip() if ground_truth is not None else ""
    if not gt_str:
        return 0.0

    boxed = last_boxed_only_string(response)
    if boxed is not None:
        try:
            pred = remove_boxed(boxed)
            if is_math_equiv(pred, gt_str):
                return 1.0
        except AssertionError:
            pass

    return 0.0
