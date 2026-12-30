"""Sample clean Python program demonstrating good style and safe coding."""

from typing import Iterable, List, Optional


def calculate_average(numbers: Iterable[float]) -> Optional[float]:
    """Return the arithmetic mean of numbers, or None if the input is empty."""
    values: List[float] = list(numbers)
    if not values:
        return None
    return sum(values) / len(values)


def filter_passing_scores(scores: Iterable[float], threshold: float = 50.0) -> List[float]:
    """Return all scores that meet or exceed the passing threshold."""
    if threshold < 0:
        raise ValueError("Passing threshold cannot be negative.")
    return [score for score in scores if score >= threshold]


def classify_grade(score: float) -> str:
    """Map a numeric score (0-100) to a letter grade."""
    if not 0 <= score <= 100:
        raise ValueError("Score must be between 0 and 100.")
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def main() -> None:
    """Run a small demo of student grade analysis helpers."""
    student_scores = [72.0, 88.5, 94.0, 49.0, 63.5]
    average = calculate_average(student_scores)
    passing = filter_passing_scores(student_scores)
    if average is not None:
        print(f"Average Score: {average:.2f} (Grade {classify_grade(average)})")
    print(f"Passing Scores ({len(passing)}): {passing}")


if __name__ == "__main__":
    main()
