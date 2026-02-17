import itertools

def revcomp(seq: str) -> str:
    tbl = str.maketrans("ACGTacgt", "TGCAtgca")
    return seq.translate(tbl)[::-1]

def all_kmers(k: int):
    for tup in itertools.product("ACGT", repeat=k):
        yield "".join(tup)

def build_vocab(k: int):
    vocab = list(all_kmers(k))
    k2i = {km:i for i,km in enumerate(vocab)}
    rc_map = {i: k2i[revcomp(km)] for i,km in enumerate(vocab)}
    return vocab, k2i, rc_map
