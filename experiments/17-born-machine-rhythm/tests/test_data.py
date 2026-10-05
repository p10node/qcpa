from born_rhythm.data import euclidean_bits, build_corpus, train_test_split, rotate, hamming


def test_euclidean_3_8_is_tresillo():
    # Toussaint (2005): E(3,8) = "x..x..x." (onsets at steps 0, 3, 6)
    assert euclidean_bits(3, 8) == "10010010"


def test_euclidean_edge_cases():
    assert euclidean_bits(0, 8) == "00000000"
    assert euclidean_bits(8, 8) == "11111111"


def test_rotate_roundtrip():
    s = "1001001000101000"
    assert rotate(rotate(s, 5), -5 % len(s)) == s
    assert hamming(s, s) == 0


def test_corpus_has_all_categories_and_roughly_400_rows():
    rows = build_corpus(seed=0)
    cats = {r["category"] for r in rows}
    assert cats == {"genre", "euclidean", "named"}
    assert 300 <= len(rows) <= 500
    train, test = train_test_split(rows, test_frac=0.2, seed=0)
    assert {r["category"] for r in train} == cats
    assert {r["category"] for r in test} == cats
    assert len(train) + len(test) == len(rows)
