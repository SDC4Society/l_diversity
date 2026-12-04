"""Systematic clustering, adapted from the supplied Kabir et al. implementation."""
from collections import defaultdict
from k_anonymization.core import Dataset
from k_anonymization.algorithms.local_recoding.local_recoding_algorithm import (
    LocalRecodingAlgorithm, GroupAnonymizationBuiltIn,
)
from k_anonymization.algorithms.local_recoding._utils import get_information_loss
from k_anonymization.evaluation.anonymity import get_equivalence_classes
from .repair import LDiversityRepair


class Systematic(LocalRecodingAlgorithm):
    def __init__(self, dataset: Dataset, k: int, l: int = 2,
                 diversity_type: str = 'distinct', c: float = 3):
        if not isinstance(k, int) or k < 2 or not isinstance(l, int) or l < 1:
            raise ValueError('Require integer k >= 2 and l >= 1')
        if diversity_type not in {'distinct', 'entropy', 'recursive'} or c <= 0:
            raise ValueError('Invalid diversity configuration')
        super().__init__(dataset, k, GroupAnonymizationBuiltIn.GENERALIZATION)
        self.l = l
        self.c = c
        self.diversity_type = diversity_type
        self.suppressed_ids = []
        self.initial_groups = []

    def do_local_recoding(self):
        qi = self.dataset.qids
        if not qi or self.dataset.target in qi:
            raise ValueError('Require QIDs and a separate sensitive attribute')
        if self.anon_data[qi + [self.dataset.target]].isna().any().any():
            raise ValueError('Missing QID or sensitive values')
        self.groups = []
        privacy = LDiversityRepair(self)
        sa_index = privacy._resolve_sa_index()
        # Constant QIDs contribute zero; exclude them from the shared loss
        # routine to avoid division by zero without modifying that routine.
        active = [(idx, cat) for idx, cat in zip(self.qids_idx, self.is_categorical)
                  if self.max_ranges[idx] != 0]
        loss_idx = [idx for idx, _ in active]
        loss_cat = [cat for _, cat in active]
        sort_cols = [self.org_data.columns[idx] for cat in (False, True)
                     for idx, flag in zip(self.qids_idx, self.is_categorical)
                     if flag == cat]
        records = list(self.anon_data.sort_values(sort_cols + ['__ID'])
                       .itertuples(index=False, name=None))
        p = len(records) // self.k
        clusters = [[row] for row in records[:p]]
        # Stage 1: first p seeds, then minimum total candidate loss.
        for row in records[p:] if p else []:
            candidates = [g for g in clusters if len(g) < self.k] or clusters
            best = min(candidates, key=lambda g: get_information_loss(
                row, g, loss_idx, loss_cat, self.max_ranges, self.hierarchies))
            best.append(row)
        self.initial_groups = [g.copy() for g in clusters]
        # Stage 2: dissolve invalid clusters and reassign their records.
        valid, pending = [], []
        for group in clusters:
            if privacy._is_diverse(group, self.l, sa_index, self.diversity_type, self.c):
                valid.append(group)
            else:
                pending.extend(group)
        suppressed = list(records) if not p else []
        for row in pending:
            candidates = [g for g in valid if privacy._is_diverse(
                g + [row], self.l, sa_index, self.diversity_type, self.c)]
            if not candidates:
                suppressed.append(row)
                continue
            best = min(candidates, key=lambda g: get_information_loss(
                row, g, loss_idx, loss_cat, self.max_ranges, self.hierarchies))
            best.append(row)
        # Identical generalized QIDs form one released EC, regardless of
        # internal cluster IDs. Validate that union before releasing it.
        ec_groups = defaultdict(list)
        for group in valid:
            generalized = self.group_anonymization(group, self)[0]
            ec_groups[tuple(generalized[i] for i in self.qids_idx)].append(group)
        result = []
        for groups in ec_groups.values():
            union = [row for group in groups for row in group]
            if privacy._is_diverse(union, self.l, sa_index, self.diversity_type, self.c):
                result.extend(groups)
            else:
                suppressed.extend(union)
        self.suppressed_ids = sorted(row[-1] for row in suppressed)
        self.suppressed_qids = get_equivalence_classes(
            self.org_data.iloc[self.suppressed_ids], self.qids_idx)
        return result
