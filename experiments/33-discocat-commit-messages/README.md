# Parser-free DisCoCat readers on real commit messages: what one qubit per word buys against TF-IDF, and whether the compositional readers use word order at all

**Abstract.** Quantum natural language processing in the DisCoCat tradition maps words to quantum states and sentences to circuits whose wiring follows grammar; lambeq made this runnable with a CCG parser plus parser-free "readers" (spiders, stairs, cups). The catalog entry (docs/03 #18) asked for a commit-message classifier (bugfix / feature / refactor) built this way. Because the parser and the transformer baseline need downloads, we implement the three parser-free readers as circuits on a numpy statevector kernel validated against qcore (one qubit and three angles per word, a single sentence qubit, class probabilities from its Bloch vector) with exact parameter-shift gradients and Adam, and train them on 900 subjects of conventional commits mined from a public repository (3 053 messages; prefixes and PR numbers stripped), against TF-IDF logistic regression, bag-of-embedding and bigram-embedding MLPs, and a 3-dimensional linear embedding model with exactly the readers' parameter budget. We also mask the label-revealing words and shuffle word order at test time to see which models use syntax. TF-IDF logistic regression reaches 0.749 accuracy / 0.634 macro-F1 on the 610-message test set (majority 0.528) and 0.716 when trained on the same 900 messages the readers see. Of the three readers, only cups learns anything transferable: 0.664 / 0.608 with 1 690 parameters, level with the 3-dimensional linear embedding control (0.659 / 0.580, 1 701 parameters) and above the bag-of-embedding MLP trained on 900 (0.638); spider (0.472) and stairs (0.525) overfit to training losses of 0.5 nats and end at or below the majority rate. The cups reader is the only model in the study whose accuracy collapses when test words are shuffled (0.664 → 0.495, against ≤ 0.013 for every classical model): its pairwise contractions encode adjacency, which on this data is a feature the lexical models do not need. Masking the label-revealing words changes no model by more than 2.4 points. Training costs 37–61 s per reader for 900 six-word messages on a simulator, against 0.1 s for TF-IDF on 2 443.

## 1. Background & gap

DisCoCat (Coecke, Sadrzadeh & Clark 2010) and its implementation lambeq (Kartsaklis et al., arXiv:2110.04236) established the pipeline parse → string diagram → parameterised circuit → SPSA/gradient training; published results are on small synthetic datasets (MC, RP: 100–130 sentences, 2 classes). Recent surveys and benchmarks (arXiv:2607.16765; arXiv:2609.10089) note the absence of realistic text. Commit-message classification is a standard software-engineering task (Mockus & Votta 2000; Levin & Yehudai 2017; conventional-commit prefixes give free labels) with strong lexical baselines. Nobody has put QNLP on software text, and nobody has controlled the comparison for parameter count and word-order use.

## 2. Problem formulation

**Data** (`data/commits.csv`, `data.py`). 3 053 subjects of `fix:` (1 680), `feat:` (1 100) and `refactor:` (273) commits from the public `pancakeswap/pancake-frontend` history (GPL-3.0), mined offline from a local clone: prefix, scope and trailing PR number removed, 2–20 words, exact duplicates dropped, shuffled with seed 0. Tokens: lowercase alphanumerics, first L = 6 words. 80/20 split; the readers train on a 900-subject random subset of the training split (with a 300-subject validation subset for early stopping) because each gradient costs 2 circuit evaluations per rotation angle; classical models train on the subset and on the full split. Masked condition: {fix, fixes, fixed, fixing, hotfix, bugfix, feat, feature(s), refactor(ing/ed)} → a single mask token.

**Readers** (`readers.py`). Word state |w⟩ = RZ(c)RY(b)RZ(a)|0⟩; sentence qubit; class probabilities p_c ∝ exp(β⟨σ_c⟩) with σ = (X, Y, Z) and trainable β. Spider: Z-spider multiplication of all word states into one qubit (CNOT + post-selection), commutative, order-invariant. Stairs: CRY(φ_t) + CNOT chain folding word t into the running sentence state; order-sensitive. Cups: word 0 is the sentence, words (1,2), (3,4), … contracted by Bell-basis post-selection (a DisCoCat cup), odd padding with |0⟩. Parameters: 3|V| + 1 (+ L for stairs); |V| = 244 on the 900-subject vocabulary (min frequency 2). Gradients: parameter-shift on numerator and norm of the post-selected Bloch components, one gate occurrence at a time; Adam, batch 32, lr 0.05, 15 epochs, best validation loss kept.

**Baselines** (`baselines.py`, numpy/scipy only). Majority class; TF-IDF (unigram; unigram + bigram) + multinomial logistic regression (L-BFGS); mean-embedding MLP (dim 8, hidden 16) and its ordered-bigram variant; a 3-dimensional mean-embedding linear softmax (the readers' parameter budget, no composition). Word-order test: accuracy on the test set with each subject's tokens shuffled.

## 3. Method

Conditions raw and masked; readers with 2 seeds; embedding models with 2 seeds; TF-IDF deterministic. Metrics: accuracy, macro-F1, test NLL, parameters, training time, shuffled-order accuracy.

## 4. Experimental setup

| item | value |
|---|---|
| data | 3 053 subjects; test 611 (fix 55 %, feat 36 %, refactor 9 %); readers train on 900 |
| readers | spider / stairs / cups, L = 6 qubits, 3 angles per word, Bloch softmax readout, 15 epochs Adam on parameter-shift gradients |
| baselines | TF-IDF + LR (uni, uni+bi; full and 900), embedding MLPs (bag, bigram), 3-d linear embedding (900) |
| seed / backend | 0 / numpy kernel (validated against qcore `numpy`) |
| hardware | Apple Silicon laptop, Python 3.13; `--quick` ≈ 15 s, full run 615 s |

## 5. Results

All numbers from `results/results.json` (seed 0; full run 615 s). Test set 610 subjects (fix 322, feat 226, refactor 62). Readers and embedding models: mean of 2 seeds (per-seed accuracies in the JSON differ by ≤ 0.036).

### 5.1 Classification (raw text)

| model | trained on | parameters | accuracy | macro-F1 | test NLL | accuracy, test words shuffled | train time |
|---|---|---|---|---|---|---|---|
| majority class | — | 0 | 0.528 | — | — | — | — |
| TF-IDF uni+bigram + LR | 2 443 | 6 663 | **0.749** | 0.634 | 0.607 | 0.744 | 0.1 s |
| TF-IDF unigram + LR | 2 443 | 3 378 | 0.748 | **0.641** | 0.601 | 0.748 | 0.0 s |
| TF-IDF uni+bigram + LR | 900 | 2 514 | 0.716 | 0.564 | 0.679 | 0.710 | 0.0 s |
| embedding MLP, bag | 2 443 | 6 603 | 0.672 | 0.588 | — | 0.672 | 4.2 s |
| embedding MLP, ordered bigrams | 2 443 | 22 603 | 0.680 | 0.598 | — | 0.667 | 4.7 s |
| embedding MLP, bag | 900 | 4 699 | 0.638 | 0.573 | — | 0.638 | 1.6 s |
| 3-d linear embedding (readers' budget) | 900 | 1 701 | 0.659 | 0.580 | — | 0.659 | 1.5 s |
| QNLP spider (bag of words) | 900 | 1 690 | 0.472 | 0.330 | 0.942 | 0.484 | 37 s |
| QNLP stairs (sequential) | 900 | 1 696 | 0.525 | 0.379 | 1.047 | 0.512 | 61 s |
| QNLP cups (adjacent contraction) | 900 | 1 690 | 0.664 | 0.608 | 0.860 | **0.495** | 46 s |

Training curves (`results/training_curves.png`): all three readers reach training losses of 0.45–0.56 nats while their best validation losses stay at 0.80 (cups), 0.92 (spider) and 1.04 (stairs) — the spider and stairs readers memorise the 900 training subjects through their per-word angles and generalise worse than the majority rule; the cups reader generalises about as well as a linear model with the same 3 numbers per word.

### 5.2 Masked condition (fix / feat / refactor and their inflections replaced by one token)

| model | accuracy raw → masked | macro-F1 raw → masked |
|---|---|---|
| TF-IDF uni+bigram, full | 0.749 → 0.749 | 0.634 → 0.633 |
| embedding MLP bag, 900 | 0.638 → 0.629 | 0.573 → 0.562 |
| 3-d linear embedding, 900 | 0.659 → 0.664 | 0.580 → 0.595 |
| QNLP spider / stairs / cups | 0.472 → 0.448 / 0.525 → 0.530 / 0.664 → 0.664 | 0.330 → 0.313 / 0.379 → 0.389 / 0.608 → 0.608 |

After prefix stripping the label words are rare inside subjects (6 of 245 vocabulary entries), so masking is nearly a no-op; the task is not a keyword lookup.

### 5.3 Word order

Shuffling the test subjects' words costs the bigram TF-IDF 0.5 points, the ordered-bigram MLP 1.3 points, the bag models nothing by construction — and the cups reader 16.9 points (0.664 → 0.495). The stairs reader, nominally sequential, loses 1.3 points: its trainable combine boxes converged to a nearly order-insensitive fold. The spider reader is order-invariant by construction (its test accuracy moves by 1.2 points because the shuffle changes which six words fall inside the length cap).

Figure: `results/accuracy.png`.

## 6. Discussion & limitations

1. **The readers are small linear-ish models with an expensive composition rule.** With 3 angles per word and a one-qubit sentence space, the best reader matches a 3-dimensional mean-embedding classifier and trails TF-IDF by 5–8 points at equal data and 8–9 at full data. This is the expected outcome of lambeq-style ansätze on realistic text and is the first measurement of it on software-engineering text.
2. **Two of three parser-free readers fail to generalise.** The spider (product of word amplitudes) and stairs readers fit the training set and lose to the majority rule on the test set; the post-selected product state of the spider reader has a norm that shrinks with sentence length, which makes its gradients ill-conditioned and its features length-dependent.
3. **The cups reader does use word order — the one structural claim that survives.** Its accuracy halves its margin over the majority rule when words are shuffled, while no classical model here cares; on commit subjects, adjacency ("remove duplicated constants" vs "constants duplicated remove") carries little label information, so the reader pays for a feature the task does not reward. On text where syntax matters for the label, this is where a DisCoCat reader could differ from a bag model, and this experiment provides the control to show it.
4. **Limitations.** One repository's commit style; three classes with a 9 % minority; the readers see 900 subjects and six words because exact gradients cost two simulations per rotation (SPSA is implemented and was slower to converge in preliminary runs); one qubit per word (lambeq's default IQP ansatz can use more, at 2^L cost); no CCG parser (the Bobcat model needs a download) and no transformer baseline (weights need a download) — the gap to DistilBERT would be larger than the gap to TF-IDF reported here.

## 7. Reproduce

```
cd experiments/33-discocat-commit-messages
uv sync
uv run pytest -q             # 5 tests, ≈ 1 s
uv run python run.py --quick    # 300 subjects, 3 epochs, ≈ 15 s
uv run python run.py            # ≈ 10 min
```

`data/commits.csv` is committed; `data/README.md` documents its provenance (public repository, prefix and PR number stripped).

## References

- Coecke, B., Sadrzadeh, M., Clark, S. "Mathematical foundations for a compositional distributional model of meaning", Linguistic Analysis 36 (2010).
- Kartsaklis, D. et al. "lambeq: an efficient high-level Python library for quantum NLP", arXiv:2110.04236 (spiders, stairs and cups readers; SPSA training).
- Lorenz, R. et al. "QNLP in practice: running compositional models of meaning on a quantum computer", JAIR 76 (2023).
- Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., Killoran, N. "Evaluating analytic gradients on quantum hardware", PRA 99, 032331 (2019) (parameter-shift rule).
- Spall, J. C. "Multivariate stochastic approximation using a simultaneous perturbation gradient approximation", IEEE TAC 37(3), 1992.
- Mockus, A., Votta, L. G. "Identifying reasons for software changes using historic databases", ICSM 2000; Levin, S., Yehudai, A. "Boosting automatic commit classification into maintenance activities by utilizing source code changes", PROMISE 2017.
- arXiv:2607.16765; arXiv:2609.10089 (QNLP surveys and benchmarks).
- pancakeswap/pancake-frontend (GPL-3.0) commit history, mined offline.
