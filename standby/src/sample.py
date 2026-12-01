"""Read the fixed observation arrays used by the timing study."""

import numpy as np


MAX_NODES = 34
STEP_MS = 50
UPPER = np.triu_indices(MAX_NODES, 1)


def unpack(packed):
    fields = np.cumsum(packed["field_delta"], axis=1, dtype=np.int32)
    flips = np.unpackbits(
        packed["edge_flip"], axis=2, count=len(UPPER[0]), bitorder="little"
    )
    edges = np.logical_xor.accumulate(flips.astype(bool), axis=1)
    return fields.astype(np.float32) / 1000, edges
