"""Unit-based k-anonymization with l-diversity."""
from collections import Counter, defaultdict

import pandas as pd

from k_anonymization.core import Algorithm, Dataset
from k_anonymization.evaluation.anonymity import is_k_anonymous, get_equivalence_classes
from k_anonymization.evaluation.data_utility import Discernibility, CAVG
from ._unitanony import (
    build_units, criterion_c, next_schemes, interval_map, merge_units,
    check_condition_1, check_k_anonymity, check_l_diversity,
    compute_ec_ncp, generalize_ec,
)


class UnitAnony(Algorithm):
    """Build units, traverse interval schemes, and retain valid ECs."""

    def __init__(self, dataset: Dataset, k: int, l: int = 2,
                 max_step: int = 1, diversity_type: str = 'distinct', c: float = 4):
        super().__init__(dataset, k)
        if not isinstance(k, int) or k < 1 or not isinstance(l, int) or l < 2:
            raise ValueError('Require integer k >= 1 and l >= 2')
        if not isinstance(max_step, int) or max_step < 1:
            raise ValueError('max_step must be a positive integer')
        if diversity_type not in {'distinct', 'entropy', 'recursive'} or c <= 0:
            raise ValueError('Invalid diversity configuration')
        self.l, self.max_step = l, max_step
        self.diversity_type, self.c = diversity_type, c
        self.qids_idx = dataset.qids_idx
        self.is_categorical = dataset.is_categorical
        self.hierarchies = dataset.hierarchies
        self.groups = []
        self.metadata = {}
        self.suppressed_ids = []

    def anonymize(self):
        qi, sa = self.dataset.qids, self.dataset.target
        if not qi or sa in qi or self.org_data[qi + [sa]].isna().any().any():
            raise ValueError('Require nonmissing QIDs and a separate sensitive attribute')
        records = self.org_data.to_dict('records')
        for i, record in enumerate(records):
            record['_id'] = i
        # Adapt the existing Hierarchy objects to the path representation
        # used by the original interval encoder and scheme criterion.
        paths = {attr: {str(row[0]): [str(v) for v in row]
                        for row in self.hierarchies[attr].hierarchy_df.itertuples(index=False, name=None)}
                 for attr in qi}
        types = dict(zip(qi, ['categorical' if v else 'numeric' for v in self.is_categorical]))
        encoders = {a: {v: i for i, v in enumerate(paths[a])} for a in qi}
        units = build_units(records, qi, sa, debug=False, export_csv=False)
        pending = [tuple(min(1, self.hierarchies[a].height) for a in qi)] if units else []
        visited = set()
        accepted, summaries, ec_metadata = [], [], []
        self.groups = []
        while pending and units:
            pending.sort(key=lambda s: criterion_c(s, qi, paths, records, types))
            scheme = pending.pop(0)
            if scheme in visited:
                continue
            visited.add(scheme)
            partitions = defaultdict(list)
            for unit in units:
                partitions[interval_map(unit, scheme, qi, encoders)].append(unit)
            remaining, losses = [], []
            for key, group in partitions.items():
                ec = merge_units(group)
                if not (check_condition_1(ec) and check_k_anonymity(ec, self.k)
                        and check_l_diversity(ec, self.l, mode=self.diversity_type, c=self.c)):
                    remaining.extend(group)
                    continue
                ncp = compute_ec_ncp(ec['records'], scheme, qi, records, paths, types)
                generalized = generalize_ec(ec, scheme, qi, sa, self.hierarchies)
                ec_id = len(ec_metadata)
                for row in generalized:
                    row.update(_ec_id=ec_id, _scheme=str(scheme), _ec_ncp=ncp)
                accepted.extend(generalized)
                self.groups.append([list(self.org_data.iloc[r['_id']]) for r in ec['records']])
                losses.append((len(generalized), ncp))
                ec_metadata.append(dict(ec_id=ec_id, scheme=scheme, partition_key=key,
                                        record_count=len(generalized), unit_ids=sorted(ec['unit_ids']),
                                        ncp=ncp, sa_distribution=dict(ec['freq'])))
            units = remaining
            summaries.append(dict(scheme=scheme, valid_ec_count=len(losses),
                                  gncp=sum(n*p for n,p in losses)/sum(n for n,p in losses) if losses else None))
            pending.extend(s for s in next_schemes(scheme, qi, paths, self.max_step)
                           if s not in visited and s not in pending)
        self.suppressed_ids = sorted(r['_id'] for u in units for r in u['records'])
        self.suppressed_qids = get_equivalence_classes(self.org_data.iloc[self.suppressed_ids], self.qids_idx)
        self.ec_records = pd.DataFrame(accepted)
        # Preserve the original column order and non-QID attributes.
        output = []
        for row in sorted(accepted, key=lambda r: r['_id']):
            original = records[row['_id']].copy()
            original.update({a: row[a] for a in qi})
            output.append([original[a] for a in self.org_data.columns])
        self._construct_anon_data(output, self.org_data.columns, 'UnitAnony')
        self.metadata = dict(schemes=summaries, all_valid_ecs=ec_metadata,
                             suppressed_ids=self.suppressed_ids, suppressed_records=len(self.suppressed_ids),
                             total_records=len(accepted), total_valid_ecs=len(ec_metadata),
                             global_gncp_all_schemes=(sum(e['record_count']*e['ncp'] for e in ec_metadata)/len(accepted) if accepted else None))
        if len(self.anon_data):
            if not is_k_anonymous(self.anon_data, self.k, self.qids_idx):
                raise RuntimeError('Output violates k-anonymity')
            for _, group in self.anon_data.groupby(qi):
                if not check_l_diversity({'freq': Counter(group[sa])}, self.l, self.diversity_type, self.c):
                    raise RuntimeError('Output violates l-diversity')
        return self.anon_data

    def evaluate(self):
        """Use the framework's utility metrics on the published output."""
        if self.anon_data is None:
            raise RuntimeError('Run anonymize() first')
        return {'DM': Discernibility.calculate(self.anon_data, self.qids_idx, len(self.suppressed_ids)),
                'CAVG': CAVG.calculate(self.anon_data, self.qids_idx, self.k) if len(self.anon_data) else None,
                'GNCP': self.metadata['global_gncp_all_schemes'],
                'suppressed_records': len(self.suppressed_ids)}
