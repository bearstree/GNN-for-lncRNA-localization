from .kmer_vocab import build_vocab
from .npmi_rc_gapped import build_npmi_rc_gapped
from .ppmi_window import build_ppmi_window
from .debruijn_rc import build_debruijn_rc
from .posbin_profile import build_posbin_profile

GRAPH_BUILDERS = {
    "npmi_rc_gapped": build_npmi_rc_gapped,
    "ppmi_window": build_ppmi_window,
    "debruijn_rc": build_debruijn_rc,
    "posbin_profile": build_posbin_profile,
}

def get_builder(name: str):
    if name not in GRAPH_BUILDERS:
        raise ValueError(f"Unknown graph_type={name}. Options: {list(GRAPH_BUILDERS)}")
    return GRAPH_BUILDERS[name]

def build_vocab_once(k: int):
    return build_vocab(k)
