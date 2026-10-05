"""Hand-written seed corpus: 16 algorithmic families x 4 variants = 64 Python functions.

Variants inside a family solve related problems with related control flow (they are *not* treated
as clones of each other -- only generated Type-1/2/3 transformations of the *same* function are
clones).  Functions across families are the negatives.  Everything is a plain source string; no
network access, no external dataset.  All sources are canonicalised through
``ast.unparse(ast.parse(src))`` in :mod:`qwalk_clones.data` so that the "original" and its clones
live in the same formatting convention and a Type-1 transformation is a pure formatting change.
"""
from __future__ import annotations

FAMILIES: dict[str, list[str]] = {}


def _fam(name: str, *sources: str) -> None:
    FAMILIES[name] = [s.strip("\n") for s in sources]


# ---------------------------------------------------------------- 1. accumulate
_fam(
    "accumulate",
    """
def sum_list(values):
    total = 0
    count = 0
    for value in values:
        total = total + value
        count = count + 1
    if count == 0:
        return 0
    return total
""",
    """
def sum_squares(values):
    total = 0
    scale = 1
    for value in values:
        total = total + value * value * scale
    if total < 0:
        total = -total
    return total
""",
    """
def sum_positive(values):
    total = 0
    for value in values:
        if value > 0:
            total = total + value
    return total
""",
    """
def running_total(values):
    out = []
    total = 0
    for value in values:
        total = total + value
        out.append(total)
    return out
""",
)

# ---------------------------------------------------------------- 2. recursion
_fam(
    "recursion",
    """
def factorial(number):
    if number < 0:
        return 0
    if number <= 1:
        return 1
    smaller = factorial(number - 1)
    return number * smaller
""",
    """
def fibonacci(number):
    if number < 2:
        return number
    return fibonacci(number - 1) + fibonacci(number - 2)
""",
    """
def power_of(base, exponent):
    if exponent == 0:
        return 1
    half = power_of(base, exponent // 2)
    if exponent % 2 == 0:
        return half * half
    return half * half * base
""",
    """
def sum_digits(number):
    if number < 0:
        number = -number
    if number < 10:
        return number
    rest = sum_digits(number // 10)
    return number % 10 + rest
""",
)

# ---------------------------------------------------------------- 3. comprehension
_fam(
    "comprehension",
    """
def squares_of(values):
    result = [value * value for value in values]
    largest = 0
    for value in result:
        if value > largest:
            largest = value
    return (result, largest)
""",
    """
def filter_evens(values):
    result = [value for value in values if value % 2 == 0]
    dropped = len(values) - len(result)
    if dropped > 0:
        result.append(dropped)
    return result
""",
    """
def pair_products(left, right):
    result = [a * b for a in left for b in right]
    total = 0
    for value in result:
        total = total + value
    return (result, total)
""",
    """
def upper_words(words):
    result = [word.upper() for word in words if len(word) > 2]
    joined = ''
    for word in result:
        joined = joined + word
    return (result, joined)
""",
)

# ---------------------------------------------------------------- 4. stringops
_fam(
    "stringops",
    """
def reverse_string(text):
    out = ''
    seen = 0
    for char in text:
        out = char + out
        seen = seen + 1
    if seen == 0:
        return ''
    return out
""",
    """
def is_palindrome(text):
    left = 0
    right = len(text) - 1
    while left < right:
        if text[left] != text[right]:
            return False
        left = left + 1
        right = right - 1
    return True
""",
    """
def count_vowels(text):
    vowels = 'aeiou'
    count = 0
    for char in text:
        if char.lower() in vowels:
            count = count + 1
    return count
""",
    """
def strip_punctuation(text):
    marks = '.,;:!?'
    out = ''
    for char in text:
        if char not in marks:
            out = out + char
    return out
""",
)

# ---------------------------------------------------------------- 5. sorting
_fam(
    "sorting",
    """
def bubble_sort(values):
    data = list(values)
    size = len(data)
    for i in range(size):
        for j in range(size - i - 1):
            if data[j] > data[j + 1]:
                data[j], data[j + 1] = (data[j + 1], data[j])
    return data
""",
    """
def insertion_sort(values):
    data = list(values)
    for i in range(1, len(data)):
        key = data[i]
        j = i - 1
        while j >= 0 and data[j] > key:
            data[j + 1] = data[j]
            j = j - 1
        data[j + 1] = key
    return data
""",
    """
def selection_sort(values):
    data = list(values)
    for i in range(len(data)):
        best = i
        for j in range(i + 1, len(data)):
            if data[j] < data[best]:
                best = j
        data[i], data[best] = (data[best], data[i])
    return data
""",
    """
def merge_sorted(left, right):
    out = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i = i + 1
        else:
            out.append(right[j])
            j = j + 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out
""",
)

# ---------------------------------------------------------------- 6. searching
_fam(
    "searching",
    """
def linear_search(values, target):
    for index in range(len(values)):
        if values[index] == target:
            return index
    return -1
""",
    """
def binary_search(values, target):
    low = 0
    high = len(values) - 1
    while low <= high:
        mid = (low + high) // 2
        if values[mid] == target:
            return mid
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
""",
    """
def first_greater(values, bound):
    for index in range(len(values)):
        if values[index] > bound:
            return index
    return len(values)
""",
    """
def count_occurrences(values, target):
    count = 0
    for value in values:
        if value == target:
            count = count + 1
    return count
""",
)

# ---------------------------------------------------------------- 7. mathhelp
_fam(
    "mathhelp",
    """
def greatest_common_divisor(a, b):
    if a < 0:
        a = -a
    if b < 0:
        b = -b
    while b != 0:
        a, b = (b, a % b)
    return a
""",
    """
def least_common_multiple(a, b):
    x = a
    y = b
    while y != 0:
        x, y = (y, x % y)
    return a * b // x
""",
    """
def is_prime(number):
    if number < 2:
        return False
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            return False
        divisor = divisor + 1
    return True
""",
    """
def digital_root(number):
    while number >= 10:
        total = 0
        while number > 0:
            total = total + number % 10
            number = number // 10
        number = total
    return number
""",
)

# ---------------------------------------------------------------- 8. dictops
_fam(
    "dictops",
    """
def word_count(words):
    counts = {}
    for word in words:
        if word in counts:
            counts[word] = counts[word] + 1
        else:
            counts[word] = 1
    return counts
""",
    """
def invert_mapping(mapping):
    inverted = {}
    collisions = 0
    for key in mapping:
        value = mapping[key]
        if value in inverted:
            collisions = collisions + 1
        inverted[value] = key
    return (inverted, collisions)
""",
    """
def merge_mappings(first, second):
    merged = {}
    for key in first:
        merged[key] = first[key]
    for key in second:
        merged[key] = second[key]
    return merged
""",
    """
def group_by_length(words):
    groups = {}
    for word in words:
        size = len(word)
        if size not in groups:
            groups[size] = []
        groups[size].append(word)
    return groups
""",
)

# ---------------------------------------------------------------- 9. extremes
_fam(
    "extremes",
    """
def find_maximum(values):
    best = values[0]
    ties = 0
    for value in values:
        if value > best:
            best = value
            ties = 0
        elif value == best:
            ties = ties + 1
    return (best, ties)
""",
    """
def find_minimum(values):
    best = values[0]
    position = 0
    for index in range(len(values)):
        if values[index] < best:
            best = values[index]
            position = index
    return (best, position)
""",
    """
def second_largest(values):
    best = values[0]
    runner = values[0]
    for value in values:
        if value > best:
            runner = best
            best = value
        elif value > runner and value != best:
            runner = value
    return runner
""",
    """
def argmax_index(values):
    best = 0
    for index in range(len(values)):
        if values[index] > values[best]:
            best = index
    return best
""",
)

# ---------------------------------------------------------------- 10. matrix
_fam(
    "matrix",
    """
def transpose(matrix):
    rows = len(matrix)
    cols = len(matrix[0])
    out = []
    for j in range(cols):
        row = []
        for i in range(rows):
            row.append(matrix[i][j])
        out.append(row)
    return out
""",
    """
def matrix_multiply(left, right):
    out = []
    for i in range(len(left)):
        row = []
        for j in range(len(right[0])):
            total = 0
            for k in range(len(right)):
                total = total + left[i][k] * right[k][j]
            row.append(total)
        out.append(row)
    return out
""",
    """
def row_sums(matrix):
    out = []
    for row in matrix:
        total = 0
        for value in row:
            total = total + value
        out.append(total)
    return out
""",
    """
def identity_like(matrix):
    size = len(matrix)
    out = []
    for i in range(size):
        row = []
        for j in range(size):
            if i == j:
                row.append(1)
            else:
                row.append(0)
        out.append(row)
    return out
""",
)

# ---------------------------------------------------------------- 11. tokenize
_fam(
    "tokenize",
    """
def split_and_join(text, glue):
    parts = text.split(' ')
    out = ''
    for part in parts:
        if out == '':
            out = part
        else:
            out = out + glue + part
    return out
""",
    """
def csv_fields(line):
    fields = []
    current = ''
    for char in line:
        if char == ',':
            fields.append(current)
            current = ''
        else:
            current = current + char
    fields.append(current)
    return fields
""",
    """
def normalize_tokens(tokens):
    out = []
    for token in tokens:
        cleaned = token.strip().lower()
        if cleaned != '':
            out.append(cleaned)
    return out
""",
    """
def ngram_list(tokens, size):
    out = []
    for index in range(len(tokens) - size + 1):
        window = tokens[index:index + size]
        out.append(tuple(window))
    return out
""",
)

# ---------------------------------------------------------------- 12. setops
_fam(
    "setops",
    """
def dedupe(values):
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out
""",
    """
def intersect(left, right):
    other = set(right)
    out = []
    for value in left:
        if value in other:
            out.append(value)
    return out
""",
    """
def symmetric_difference(left, right):
    a = set(left)
    b = set(right)
    out = []
    for value in a:
        if value not in b:
            out.append(value)
    for value in b:
        if value not in a:
            out.append(value)
    return out
""",
    """
def unique_sorted(values):
    seen = set()
    for value in values:
        seen.add(value)
    out = list(seen)
    out.sort()
    return out
""",
)

# ---------------------------------------------------------------- 13. stackqueue
_fam(
    "stackqueue",
    """
def balanced_parentheses(text):
    stack = []
    for char in text:
        if char == '(':
            stack.append(char)
        elif char == ')':
            if len(stack) == 0:
                return False
            stack.pop()
    return len(stack) == 0
""",
    """
def evaluate_rpn(tokens):
    stack = []
    for token in tokens:
        if token == '+':
            b = stack.pop()
            a = stack.pop()
            stack.append(a + b)
        elif token == '*':
            b = stack.pop()
            a = stack.pop()
            stack.append(a * b)
        else:
            stack.append(int(token))
    return stack.pop()
""",
    """
def rotate_queue(items, steps):
    queue = list(items)
    for _ in range(steps):
        if len(queue) > 0:
            head = queue.pop(0)
            queue.append(head)
    return queue
""",
    """
def apply_undo(actions):
    history = []
    for action in actions:
        if action == 'undo':
            if len(history) > 0:
                history.pop()
        else:
            history.append(action)
    return history
""",
)

# ---------------------------------------------------------------- 14. stats
_fam(
    "stats",
    """
def mean_of(values):
    total = 0
    count = 0
    for value in values:
        total = total + value
        count = count + 1
    if count == 0:
        return 0.0
    return total / count
""",
    """
def variance_of(values):
    total = 0
    for value in values:
        total = total + value
    average = total / len(values)
    squared = 0
    for value in values:
        squared = squared + (value - average) * (value - average)
    return squared / len(values)
""",
    """
def median_of(values):
    data = sorted(values)
    size = len(data)
    middle = size // 2
    if size % 2 == 1:
        return data[middle]
    return (data[middle - 1] + data[middle]) / 2
""",
    """
def moving_average(values, window):
    out = []
    for index in range(len(values) - window + 1):
        total = 0
        for offset in range(window):
            total = total + values[index + offset]
        out.append(total / window)
    return out
""",
)

# ---------------------------------------------------------------- 15. sieve
_fam(
    "sieve",
    """
def primes_upto(limit):
    flags = [True] * (limit + 1)
    out = []
    for number in range(2, limit + 1):
        if flags[number]:
            out.append(number)
            for multiple in range(number * number, limit + 1, number):
                flags[multiple] = False
    return out
""",
    """
def divisors_of(number):
    out = []
    candidate = 1
    while candidate * candidate <= number:
        if number % candidate == 0:
            out.append(candidate)
            if candidate != number // candidate:
                out.append(number // candidate)
        candidate = candidate + 1
    return sorted(out)
""",
    """
def factorize(number):
    factors = []
    divisor = 2
    while divisor * divisor <= number:
        while number % divisor == 0:
            factors.append(divisor)
            number = number // divisor
        divisor = divisor + 1
    if number > 1:
        factors.append(number)
    return factors
""",
    """
def euler_totient(number):
    result = number
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            while number % divisor == 0:
                number = number // divisor
            result = result - result // divisor
        divisor = divisor + 1
    if number > 1:
        result = result - result // number
    return result
""",
)

# ---------------------------------------------------------------- 16. nested
_fam(
    "nested",
    """
def flatten(items):
    out = []
    for item in items:
        if isinstance(item, list):
            for inner in flatten(item):
                out.append(inner)
        else:
            out.append(item)
    return out
""",
    """
def deep_count(items):
    count = 0
    for item in items:
        if isinstance(item, list):
            count = count + deep_count(item)
        else:
            count = count + 1
    return count
""",
    """
def max_depth(items):
    best = 1
    for item in items:
        if isinstance(item, list):
            depth = 1 + max_depth(item)
            if depth > best:
                best = depth
    return best
""",
    """
def tree_sum(items):
    total = 0
    for item in items:
        if isinstance(item, list):
            total = total + tree_sum(item)
        else:
            total = total + item
    return total
""",
)

FAMILY_NAMES: list[str] = sorted(FAMILIES)
