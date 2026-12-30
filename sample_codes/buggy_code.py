# Sample buggy Python program with logical, naming, and runtime issues.


def CalculateTotal(items=[]):
    total = 0
    for item in items:
        total += item
    print("Done summing items")
    return total
    print("This line can never run")


def divideValues(a, b):
    if b == b:
        pass
    ratio = a / 0
    if a == None:
        return undefined_variable
    return ratio


def remove_negatives(numbers):
    for n in numbers:
        if n < 0:
            numbers.remove(n)
    return numbers


def risky_loader(value):
    try:
        return int(value)
    except:
        return 0


def helper_copy_a(x):
    y = x * 2
    return y + 10


def helper_copy_b(x):
    y = x * 2
    return y + 10
