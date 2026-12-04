"""ImSLD: sequential equivalence-class merging with l-diversity."""
from k_anonymization.core import Dataset
from k_anonymization.algorithms.local_recoding.local_recoding_algorithm import (
    LocalRecodingAlgorithm, GroupAnonymizationBuiltIn,
)
from k_anonymization.evaluation.anonymity import get_equivalence_classes
from .repair import LDiversityRepair


class ImSLD(LocalRecodingAlgorithm):
    """Sequentially merge exact-QID groups until k and l are satisfied.

    As in the standalone implementation, an invalid trailing group is
    suppressed. Its original row positions are exposed in suppressed_ids.
    """

    def __init__(self, dataset: Dataset, k: int, l: int = 2,
                 diversity_type: str = "distinct", c: float = 1.0):
        super().__init__(dataset, k, GroupAnonymizationBuiltIn.GENERALIZATION)
        if not isinstance(k, int) or k < 1 or not isinstance(l, int) or l < 1:
            raise ValueError("k and l must be positive integers")
        if diversity_type not in {"distinct", "entropy", "recursive"} or c <= 0:
            raise ValueError("Invalid diversity configuration")
        self.l = l
        self.diversity_type = diversity_type
        self.c = c
        self.suppressed_ids = []

    def do_local_recoding(self):
        # The inherited anonymize() supplies __ID and restores row order.
        qi = self.dataset.qids
        if not qi or self.dataset.target in qi:
            raise ValueError("Require QIDs and a separate sensitive attribute")
        if self.anon_data[qi + [self.dataset.target]].isna().any().any():
            raise ValueError("Missing QID or sensitive values")
        self.groups = []
        privacy = LDiversityRepair(self)
        sa_index = privacy._resolve_sa_index()
        qid_sorted = sorted(qi, key=lambda col: self.anon_data[col].nunique())
        ordered = self.anon_data.sort_values(qid_sorted)
        pending = []
        groups = []
        for _, ec in ordered.groupby(qid_sorted, sort=True):
            pending.extend(ec.itertuples(index=False, name=None))
            if len(pending) >= self.k and privacy._is_diverse(
                pending, self.l, sa_index, self.diversity_type, self.c
            ):
                groups.append(pending)
                pending = []
        self.suppressed_ids = sorted(row[-1] for row in pending)
        self.suppressed_qids = get_equivalence_classes(
            self.org_data.iloc[self.suppressed_ids], self.qids_idx
        )
        return groups
