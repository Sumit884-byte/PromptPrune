"""Builds the replay workload: 200 unique, gradeable tasks + repeats and paraphrases.

The workload imitates a student/hackathon app hitting an LLM API: short facts,
arithmetic, JSON extraction, small coding tasks and explanations, with some
prompts re-sent verbatim (retries, page reloads, re-run test suites) and some
re-asked in other words. The repeat share is a property of THIS workload and is
reported next to every result; the cache saving scales with it.

Output: bench/workload.jsonl
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).with_name("workload.jsonl")
rng = random.Random(42)

# ----------------------------------------------------------------------------- facts
CAPITALS = [("France", "Paris"), ("Japan", "Tokyo"), ("Austria", "Vienna"), ("Australia", "Canberra"),
            ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"), ("Niger", "Niamey"), ("Nigeria", "Abuja"),
            ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Sweden", "Stockholm"), ("Switzerland", "Bern"),
            ("Canada", "Ottawa"), ("Brazil", "Brasilia"), ("Kenya", "Nairobi"), ("Egypt", "Cairo"),
            ("Norway", "Oslo"), ("Portugal", "Lisbon"), ("Argentina", "Buenos Aires"), ("Thailand", "Bangkok"),
            ("Vietnam", "Hanoi"), ("Poland", "Warsaw"), ("Turkey", "Ankara"), ("Peru", "Lima"), ("Chile", "Santiago")]
ELEMENTS = [("gold", "Au"), ("silver", "Ag"), ("iron", "Fe"), ("sodium", "Na"), ("potassium", "K"),
            ("lead", "Pb"), ("copper", "Cu"), ("tin", "Sn"), ("mercury", "Hg"), ("tungsten", "W")]
AUTHORS = [("Pride and Prejudice", "Austen"), ("1984", "Orwell"), ("Hamlet", "Shakespeare"),
           ("War and Peace", "Tolstoy"), ("The Origin of Species", "Darwin"), ("Don Quixote", "Cervantes"),
           ("Crime and Punishment", "Dostoevsky"), ("The Old Man and the Sea", "Hemingway"),
           ("Gitanjali", "Tagore"), ("Frankenstein", "Shelley")]
MISC = [("How many planets are in the Solar System?", "Name the number of planets in our Solar System.", ["8", "eight"]),
        ("What is the largest planet in the Solar System?", "Which planet in the Solar System is the biggest?", ["jupiter"]),
        ("What gas do plants absorb from the air for photosynthesis?", "Which gas do plants take in from the air to photosynthesize?", ["carbon dioxide", "co2"]),
        ("What is the boiling point of water at sea level in Celsius?", "At sea level, at what Celsius temperature does water boil?", ["100"]),
        ("What is the chemical formula of water?", "Give the chemical formula for water.", ["h2o"])]


def facts():
    out = []
    for c, cap in CAPITALS:
        out.append(dict(cat="fact", prompt=f"What is the capital of {c}? Answer in one short sentence.",
                        para=f"Which city is the capital of {c}? Answer in one short sentence.",
                        truth=[cap.lower(), cap.lower().replace("brasilia", "brasília")]))
    for e, sym in ELEMENTS:
        out.append(dict(cat="fact", prompt=f"What is the chemical symbol for {e}? Answer with just the symbol.",
                        para=f"Give the periodic-table symbol of {e}. Answer with just the symbol.",
                        truth_exact=sym))
    for book, a in AUTHORS:
        out.append(dict(cat="fact", prompt=f"Who wrote '{book}'? Answer in one short sentence.",
                        para=f"Who is the author of '{book}'? Answer in one short sentence.", truth=[a.lower()]))
    for q, p, t in MISC:
        out.append(dict(cat="fact", prompt=q + " Answer in one short sentence.", para=p + " Answer in one short sentence.",
                        truth=t))
    return out


# ----------------------------------------------------------------------------- math
def math_items():
    out = []
    T = [
        (lambda a, b: (f"A shop sells notebooks at {a} rupees each. How much do {b} notebooks cost in rupees?",
                       f"If one notebook costs {a} rupees, what is the price of {b} notebooks in rupees?", a * b)),
        (lambda a, b: (f"A train travels at {a} km per hour for {b} hours. How many kilometres does it travel?",
                       f"How far, in km, does a train go in {b} hours at a steady {a} km/h?", a * b)),
        (lambda a, b: (f"There are {a * b + 7} apples shared equally among {b} children, with 7 left over. How many apples does each child get?",
                       f"{a * b + 7} apples are split evenly between {b} kids and 7 are left. How many apples does each kid get?", a)),
        (lambda a, b: (f"A class has {a + b + 20} students. {a} walk to school, {b} cycle and the rest take the bus. How many take the bus?",
                       f"Of {a + b + 20} students, {a} walk and {b} cycle to school. The others ride the bus. How many ride the bus?", 20)),
        (lambda a, b: (f"What is {a} multiplied by {b}?", f"Calculate the product of {a} and {b}.", a * b)),
    ]
    for i in range(40):
        a, b = rng.randint(3, 49), rng.randint(2, 12)
        q, p, ans = T[i % len(T)](a, b)
        tail = " Show brief working, then give the final answer as 'Answer: <number>'."
        out.append(dict(cat="math", prompt=q + tail, para=p + tail, truth_num=ans))
    return out


# ----------------------------------------------------------------------------- json
FIRST = ["Priya", "Arjun", "Mei", "Lucas", "Amara", "Tomas", "Aisha", "Kenji", "Sofia", "Ravi", "Elena", "Omar",
         "Hannah", "Diego", "Zara", "Ivan", "Nia", "Felix", "Leila", "Mateo"]
LAST = ["Sharma", "Patel", "Chen", "Silva", "Okafor", "Novak", "Khan", "Sato", "Rossi", "Iyer", "Petrova", "Haddad",
        "Muller", "Garcia", "Ahmed", "Ivanov", "Mensah", "Weber", "Farah", "Lopez"]
CITIES = ["Pune", "Lagos", "Osaka", "Lisbon", "Nairobi", "Prague", "Lahore", "Kyoto", "Milan", "Chennai", "Sofia",
          "Beirut", "Hamburg", "Seville", "Dhaka", "Kazan", "Accra", "Zurich", "Tunis", "Bogota"]
SENT = ["{n} is {a} years old and lives in {c}.", "Meet {n}, a {a}-year-old student from {c}.",
        "Our new member, {n} ({a}), recently moved to {c}.", "{n} from {c} turned {a} this year."]


def json_items():
    out = []
    for i in range(40):
        n = f"{FIRST[i % 20]} {LAST[(i * 7) % 20]}"
        a = rng.randint(18, 64)
        c = CITIES[(i * 3) % 20]
        s = SENT[i % 4].format(n=n, a=a, c=c)
        out.append(dict(cat="json", prompt=f"Extract the person's full name, age and city from this text as JSON with keys name, age, city. Text: \"{s}\"",
                        para=f"Return JSON with keys name, age and city for the person described here: \"{s}\"",
                        truth_json={"name": n, "age": a, "city": c}, json_keys="name,age,city"))
    return out


# ----------------------------------------------------------------------------- code
CODE = [
    ("is_palindrome(s)", "returns True if the string s is a palindrome, ignoring case and non-alphanumeric characters",
     "assert is_palindrome('Racecar')",
     ["assert is_palindrome('A man, a plan, a canal: Panama')", "assert not is_palindrome('hello')", "assert is_palindrome('')"]),
    ("fizzbuzz(n)", "returns a list of strings for 1..n where multiples of 3 are 'Fizz', of 5 'Buzz', of both 'FizzBuzz', else the number as a string",
     "assert fizzbuzz(3) == ['1', '2', 'Fizz']",
     ["assert fizzbuzz(15)[-1] == 'FizzBuzz'", "assert fizzbuzz(5)[4] == 'Buzz'", "assert len(fizzbuzz(10)) == 10"]),
    ("factorial(n)", "returns n! for a non-negative integer n", "assert factorial(5) == 120",
     ["assert factorial(0) == 1", "assert factorial(1) == 1", "assert factorial(10) == 3628800"]),
    ("fib(n)", "returns the n-th Fibonacci number with fib(0) == 0 and fib(1) == 1", "assert fib(10) == 55",
     ["assert fib(0) == 0", "assert fib(1) == 1", "assert fib(20) == 6765"]),
    ("reverse_words(s)", "returns the words of s in reverse order, separated by single spaces",
     "assert reverse_words('hello world') == 'world hello'",
     ["assert reverse_words('a b c') == 'c b a'", "assert reverse_words('one') == 'one'"]),
    ("count_vowels(s)", "returns the number of vowels (a, e, i, o, u, case-insensitive) in s", "assert count_vowels('hello') == 2",
     ["assert count_vowels('AEIOU') == 5", "assert count_vowels('xyz') == 0", "assert count_vowels('') == 0"]),
    ("flatten(lst)", "flattens an arbitrarily nested list of lists into a flat list", "assert flatten([1, [2, 3]]) == [1, 2, 3]",
     ["assert flatten([[1, [2, [3]]], 4]) == [1, 2, 3, 4]", "assert flatten([]) == []"]),
    ("is_prime(n)", "returns True if the integer n is prime", "assert is_prime(7)",
     ["assert not is_prime(1)", "assert not is_prime(9)", "assert is_prime(97)", "assert not is_prime(0)"]),
    ("gcd(a, b)", "returns the greatest common divisor of two positive integers", "assert gcd(12, 18) == 6",
     ["assert gcd(17, 5) == 1", "assert gcd(100, 75) == 25"]),
    ("celsius_to_fahrenheit(c)", "converts a temperature from Celsius to Fahrenheit", "assert celsius_to_fahrenheit(100) == 212",
     ["assert celsius_to_fahrenheit(0) == 32", "assert abs(celsius_to_fahrenheit(-40) + 40) < 1e-9"]),
    ("unique_sorted(lst)", "returns the unique elements of lst in ascending order", "assert unique_sorted([3, 1, 3, 2]) == [1, 2, 3]",
     ["assert unique_sorted([]) == []", "assert unique_sorted([5, 5, 5]) == [5]"]),
    ("word_count(s)", "returns a dict mapping each lowercase word in s (split on whitespace) to its count",
     "assert word_count('a b a') == {'a': 2, 'b': 1}",
     ["assert word_count('Hi hi') == {'hi': 2}", "assert word_count('') == {}"]),
    ("second_largest(lst)", "returns the second largest distinct value in lst", "assert second_largest([1, 5, 3]) == 3",
     ["assert second_largest([4, 4, 2]) == 2", "assert second_largest([10, 9, 10, 8]) == 9"]),
    ("is_anagram(a, b)", "returns True if strings a and b are anagrams of each other, ignoring case and spaces",
     "assert is_anagram('listen', 'silent')",
     ["assert is_anagram('Dormitory', 'dirty room')", "assert not is_anagram('abc', 'abd')"]),
    ("chunk(lst, n)", "splits lst into consecutive sublists of length n (the last may be shorter)",
     "assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
     ["assert chunk([], 3) == []", "assert chunk([1, 2, 3], 3) == [[1, 2, 3]]"]),
    ("running_sum(lst)", "returns the list of cumulative sums of lst", "assert running_sum([1, 2, 3]) == [1, 3, 6]",
     ["assert running_sum([]) == []", "assert running_sum([5, -5]) == [5, 0]"]),
    ("capitalize_words(s)", "returns s with the first letter of every space-separated word in upper case and the rest unchanged",
     "assert capitalize_words('hello world') == 'Hello World'",
     ["assert capitalize_words('a') == 'A'", "assert capitalize_words('') == ''"]),
    ("binary_search(lst, x)", "returns the index of x in the sorted list lst, or -1 if absent",
     "assert binary_search([1, 3, 5, 7], 5) == 2",
     ["assert binary_search([1, 3, 5, 7], 4) == -1", "assert binary_search([], 1) == -1", "assert binary_search([2], 2) == 0"]),
    ("merge_sorted(a, b)", "merges two sorted lists into one sorted list", "assert merge_sorted([1, 4], [2, 3]) == [1, 2, 3, 4]",
     ["assert merge_sorted([], [1]) == [1]", "assert merge_sorted([1, 1], [1]) == [1, 1, 1]"]),
    ("remove_duplicates(lst)", "removes duplicates from lst, keeping the first occurrence and the original order",
     "assert remove_duplicates([3, 1, 3, 2, 1]) == [3, 1, 2]",
     ["assert remove_duplicates([]) == []", "assert remove_duplicates(['a', 'a']) == ['a']"]),
    ("max_subarray(lst)", "returns the largest sum of a non-empty contiguous subarray of lst",
     "assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6",
     ["assert max_subarray([-3, -1, -2]) == -1", "assert max_subarray([5]) == 5"]),
    ("roman_to_int(s)", "converts a Roman numeral string to an integer", "assert roman_to_int('XIV') == 14",
     ["assert roman_to_int('MCMXCIV') == 1994", "assert roman_to_int('III') == 3"]),
    ("transpose(m)", "returns the transpose of a matrix given as a list of equal-length lists",
     "assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]",
     ["assert transpose([[1, 2, 3]]) == [[1], [2], [3]]"]),
    ("digit_sum(n)", "returns the sum of the decimal digits of the non-negative integer n", "assert digit_sum(123) == 6",
     ["assert digit_sum(0) == 0", "assert digit_sum(9999) == 36"]),
    ("most_common_char(s)", "returns the most frequent character in the non-empty string s; on ties, the one that appears first",
     "assert most_common_char('abracadabra') == 'a'",
     ["assert most_common_char('xyz') == 'x'", "assert most_common_char('bbaa') == 'b'"]),
]


def code_items():
    out = []
    for sig, desc, check, grade in CODE:
        out.append(dict(cat="code",
                        prompt=f"Write a Python function `{sig}` that {desc}. Reply with only the code in a ```python block.",
                        para=f"Implement `{sig}` in Python: it {desc}. Reply with only the code in a ```python block.",
                        check_test=check, grade_tests=[check] + grade))
    return out


# ----------------------------------------------------------------------------- free text
CONCEPTS = ["recursion", "a hash table", "photosynthesis", "inflation", "machine learning overfitting", "DNS",
            "the greenhouse effect", "supply and demand", "public-key encryption", "Git branching", "vaccines",
            "compound interest", "plate tectonics", "an API", "the water cycle", "big-O notation", "neural networks",
            "carbon offsets", "HTTP cookies", "renewable energy storage", "the immune system", "blockchain",
            "a database index", "ocean acidification", "cache invalidation"]
TIPS = ["preparing for a technical interview", "reducing food waste at home", "writing a clear README",
        "saving electricity in a dorm", "learning a new programming language", "running a productive team meeting",
        "studying for exams", "giving a short presentation", "debugging a program", "staying focused while working",
        "starting to run", "writing a good commit message", "taking notes in lectures", "cutting plastic use",
        "managing a hackathon project", "keeping a budget as a student", "reviewing someone's code",
        "sleeping better", "reading research papers", "making a website accessible"]


def free_items():
    out = []
    for c in CONCEPTS:
        out.append(dict(cat="text", prompt=f"Explain {c} to a beginner in two sentences.",
                        para=f"In two sentences, explain {c} for someone new to it."))
    for t in TIPS:
        out.append(dict(cat="text", prompt=f"Give three short tips for {t}.",
                        para=f"List three brief tips for {t}."))
    return out


def build() -> list[dict]:
    uniq = facts() + math_items() + json_items() + code_items() + free_items()
    assert len(uniq) == 200, len(uniq)
    for i, u in enumerate(uniq):
        u["uid"] = i
        u["kind"] = "original"
    # 30 of the 45 free-text tasks are batch jobs (nightly summaries / study-guide generation): deferrable.
    text_ids = [u["uid"] for u in uniq if u["cat"] == "text"]
    for uid in rng.sample(text_ids, 30):
        uniq[uid]["deferrable"] = True
    order = uniq[:]
    rng.shuffle(order)
    reqs = [dict(u) for u in order]
    # 60 verbatim repeats and 40 paraphrases, each inserted after its original.
    pos = {r["uid"]: i for i, r in enumerate(reqs)}
    picks_rep = rng.sample(range(200), 60)
    picks_par = rng.sample([i for i in range(200)], 40)
    extra = []
    for uid in picks_rep:
        extra.append((pos[uid], dict(uniq[uid], kind="repeat")))
    for uid in picks_par:
        p = dict(uniq[uid], kind="paraphrase")
        p["prompt"] = p["para"]
        extra.append((pos[uid], p))
    for orig_pos, item in extra:
        item["_at"] = rng.randint(orig_pos + 1, len(reqs) + len(extra))
    final = reqs[:]
    for item in sorted(extra, key=lambda x: x[1]["_at"]):
        it = item[1]
        at = min(max(it.pop("_at"), next(i for i, r in enumerate(final) if r["uid"] == it["uid"]) + 1), len(final))
        final.insert(at, it)
    for i, r in enumerate(final):
        r["rid"] = i
        r.pop("para", None)
    return final


if __name__ == "__main__":
    reqs = build()
    with OUT.open("w") as f:
        for r in reqs:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(reqs), "requests", Counter(r["kind"] for r in reqs), Counter(r["cat"] for r in reqs),
          "deferrable:", sum(1 for r in reqs if r.get("deferrable")))
