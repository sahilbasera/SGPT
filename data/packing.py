"""Shared token-block and label rules for SGPT training data."""

import numpy as np


BLOCK_SIZE = 2048
IGNORE = -100


def next_token_labels(inputs, doc_ids):
    """Shift targets within each block and mask document boundaries and padding."""
    labels = np.full_like(inputs, IGNORE)
    same_doc = (doc_ids[:, :-1] == doc_ids[:, 1:]) & (doc_ids[:, :-1] >= 0)
    labels[:, :-1] = np.where(same_doc, inputs[:, 1:], IGNORE)
    return labels
