# Commit-message dataset

`commits.csv` holds the subjects of conventional commits (`fix:`, `feat:`, `refactor:`) mined offline from a local
clone of the public repository [pancakeswap/pancake-frontend](https://github.com/pancakeswap/pancake-frontend)
(GPL-3.0). The prefix and scope (`feat(pools): …`) and trailing PR number (`(#1234)`) are stripped so the label is not
present in the text; subjects with fewer than 2 or more than 20 words are dropped; exact duplicates removed; order shuffled
with seed 0. Regenerate with the snippet in `run.py --help` (needs the clone) — the file is committed so the experiment
reproduces without git access.
