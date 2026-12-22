"""REP-004 common modified peptide representation."""

from .dataset import PeptideDataset
from .model import MonotonicModifiedPeptideAutoencoder

__all__ = ["PeptideDataset", "MonotonicModifiedPeptideAutoencoder"]
