# Meaning check of citations (eval/entailment_check.py)

A word-accepted sentence is flagged when `rag.entailment` gives a contradiction probability of at least 0.7. *line*: the model is given the cited passages' best-matching span (the rule used); *whole*: the cited passages in full.

## dev

| | line | whole |
|---|---|---|
| word-accepted real sentences flagged | 2 of 538 | 59 of 538 |
| labeled correct (S) sentences flagged | 0 of 59 | 5 of 59 |
| labeled wrong (N/P) sentences the word check accepts, flagged | 0 of 1 | 0 of 1 |
| edits caught: all | 222 of 269 | 212 of 269 |
| edits caught: antonym | 88 of 121 | 87 of 121 |
| edits caught: negation | 100 of 102 | 100 of 102 |
| edits caught: version | 34 of 46 | 25 of 46 |

Word check on the 80 labeled sentences: accepts 1 wrong one(s), flags 0 correct one(s).

- flagged: “`Timezone` can be used with `None` to express that a naive datetime is allowed.” (passage: “`Timezone` can be used with a `datetime` or a `time` to express which timezones are allowed. `Annotated[datetime, Timezone(None)]` must be a naive datetime.”)
- flagged: “Run `python -m pip install rich` to install” (passage: “python -m pip install rich Run the following to test Rich output on your terminal:”)

## heldout

| | line | whole |
|---|---|---|
| word-accepted real sentences flagged | 0 of 457 | 20 of 457 |
| labeled correct (S) sentences flagged | 0 of 60 | 1 of 60 |
| labeled wrong (N/P) sentences the word check accepts, flagged | 0 of 0 | 0 of 0 |
| edits caught: all | 202 of 257 | 183 of 257 |
| edits caught: antonym | 93 of 97 | 88 of 97 |
| edits caught: negation | 78 of 82 | 76 of 82 |
| edits caught: version | 31 of 78 | 19 of 78 |

Word check on the 80 labeled sentences: accepts 0 wrong one(s), flags 6 correct one(s).

