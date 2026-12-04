import math
import random
from collections import Counter
from functools import partial

import torch
from numpy import argmax, argmin, array
from tqdm.auto import tqdm

from k_anonymization.core import Dataset, Parallel

from ._utils import get_distance, get_information_loss
from .local_recoding_algorithm import (
    GroupAnonymization,
    GroupAnonymizationBuiltIn,
    LocalRecodingAlgorithm,
)

try:
    __IPYTHON__  # type: ignore # noqa: F821
    _bar_format = None
except:
    _bar_format = "{l_bar}{bar:20}|{n_fmt}/{total_fmt} [{elapsed}]"


class KMember(LocalRecodingAlgorithm):
    """
    Implementation of the K-Member clustering algorithm.

    K-Member greedily constructs one cluster (group) of records at a time
    until the whole dataset is divided into groups of at least `k` records.
    It initiates the first cluster by randomly selecting an initial record
    (seed), then finds and adds `k-1` other records that minimizes the
    cluster's information loss.
    From the second cluster onward, it picks a new seed which is the furthest
    from the previous seed, and repeats the record selection process until
    there are less than `k` records remaining.
    Finally, each remaining record is added to one of the existing clusters
    that minimizes the cluster's information loss.

    Parameters
    ----------
    dataset : Dataset
        The Dataset object holding the original data and its metadata.
    k : int
        The privacy parameter `k`.
    group_anonymization : GroupAnonymization
        The method to anonymize the resulting clusters after applying
        local recoding.
        It is possible to use an example method in
        ``GroupAnonymizationBuiltIn``, or create a custom method
        ``custom_group_anonymization(group: list, props: Any) -> list``.
        Default: ``GroupAnonymizationBuiltIn.SUMMARIZATION``
    seed : int
        Random seed for the initial record selection to ensure reproducibility.
    device : str
        Computing device, e.g., cpu, cuda, mps.
        Default: ``"cpu"``
    cpu_cores : int
        The number of CPU cores to utilize running on ``device="cpu"``.
        Default: 4

    Attributes
    ----------
    information_loss : float
        The total information loss calculated across all clusters.

    See Also
    --------
    k_anonymization.core.Parallel :
        Utility wrapper for paralellizing tasks across multiple CPU cores.
    """

    def __init__(
        self,
        dataset: Dataset,
        k: int,
        group_anonymization: GroupAnonymization = GroupAnonymizationBuiltIn.SUMMARIZATION,
        seed: int = None,
        device: str = "cpu",
        cpu_cores: int = 4,
    ):
        """
        Initialize the KMember algorithm.

        Parameters
        ----------
        dataset : Dataset
            The Dataset object holding the original data and its metadata.
        k : int
            The privacy parameter 'k'.
        group_anonymization : GroupAnonymization
            The method to anonymize the resulting clusters after applying
            local recoding.
            It is possible to use an example method in
            ``GroupAnonymizationBuiltIn``, or create a custom method
            ``custom_group_anonymization(group: list, props: Any) -> list``.
            Default: ``GroupAnonymizationBuiltIn.SUMMARIZATION``
        seed : int
            Random seed for the initial record selection to ensure reproducibility.
        device : str
            Computing device, e.g., cpu, cuda, mps.
            Default: ``"cpu"``
        cpu_cores : int
            The number of CPU cores to utilize running on ``device="cpu"``.
            Default: 4
        """
        super().__init__(dataset, k, group_anonymization)
        self.seed = seed
        self.cpu_cores = cpu_cores

        _available_devices = ["cpu"]
        if torch.cuda.is_available():
            _available_devices.append("cuda")
        elif torch.mps.is_available():
            _available_devices.append("mps")

        if device in _available_devices:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cpu")
            print(f"This machine only has these devices available: {
                    ', '.join(_available_devices)
                    }")
            print("Fall back to cpu.")

        self._prepare_tensors()
        self._diversity_result = None

    def _prepare_tensors(self):

        data = self.org_data.values
        self.data_size = data.shape[0]

        _qids_idx_num = self.dataset.qids_idx_numerical
        _qids_idx_cat = self.dataset.qids_idx_categorical

        # Build Numerical tensor
        if _qids_idx_num:
            self.tensor_num = torch.tensor(
                data[:, _qids_idx_num].astype(float),
                dtype=torch.float32,
                device=self.device,
            )
            self.tensor_num /= self.tensor_num.amax(dim=0) - self.tensor_num.amin(dim=0)
        else:
            self.tensor_num = torch.empty((len(data), 0), device=self.device)

        # Build Categorical tensor and distance matrices
        self.distance_matrices_cat = []
        if _qids_idx_cat:
            cat_data = []
            for idx in _qids_idx_cat:
                hierarchy = self.hierarchies[idx]
                values = hierarchy.leaves
                height = hierarchy.height

                values_mapping = {v: i for i, v in enumerate(values)}
                cat_data.append([values_mapping[val] for val in data[:, idx].tolist()])
                if height == 1:
                    distance_matrix = None
                else:
                    distance_matrix = torch.zeros(
                        [len(values), len(values)],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    distance_matrix += height
                    hierarchy_df = hierarchy.hierarchy_df.copy()
                    hierarchy_df[0] = hierarchy_df[0].apply(lambda x: values_mapping[x])

                    hierarchy_df = hierarchy_df.groupby(
                        list(range(1, height)), as_index=False
                    )[0].agg(list)

                    for group in hierarchy_df[0]:
                        group = array(group)
                        distance_matrix[group[:, None], group] = 1

                    for level in range(2, height):
                        for v in hierarchy_df[level].unique():
                            children = hierarchy_df[hierarchy_df[level] == v][0]
                            for i, group_i in enumerate(children[:-1]):
                                group_i = array(group_i)[:, None]
                                for group_j in children[i + 1 :]:
                                    distance_matrix[group_i, group_j] = level
                                    distance_matrix[group_j, group_i] = level

                    distance_matrix /= height
                    distance_matrix.fill_diagonal_(0)

                self.distance_matrices_cat.append(distance_matrix)

            self.tensor_cat = torch.tensor(
                cat_data, dtype=torch.int, device=self.device
            ).T
        else:
            self.tensor_cat = torch.empty(
                (len(data), 0), dtype=torch.int, device=self.device
            )

    def find_furthest_record_from_r(
        self, r_idx: int, is_picked: torch.Tensor | None = None
    ):
        """
        Find the most distant record from the given record index `r_idx`.

        This is used to find a "seed" for a new cluster that is far
        away from the previously processed cluster.

        Parameters
        ----------
        r_idx : int
            Index of the given record.
        is_picked : torch.Tensor | None
            1-Dimensional tensor of boolen flags indicating whether the record
            at each index has been picked out from the data (``shape=[len(org.data)]``).
            Default: None, a.k.a., all records have not been picked.

        Returns
        -------
        int
            Index of the furthest record.
        """
        r_num = self.tensor_num[r_idx : r_idx + 1]
        r_cat = self.tensor_cat[r_idx]

        # Compute Numerical Distances (Broadcasted)
        distance_num = torch.sum(torch.abs(self.tensor_num - r_num), dim=1)

        # Compute Categorical Distances via Matrix Lookups (Broadcasted)
        distance_cat = torch.zeros_like(distance_num)
        for i, matrix in enumerate(self.distance_matrices_cat):
            # Fetch distance from all categorical values in column i to r_cat[i]
            if matrix is None:
                distance_cat += (self.tensor_cat[:, i] != r_cat[i]).float()
            else:
                distance_cat += matrix[self.tensor_cat[:, i], r_cat[i]]

        distance = distance_num + distance_cat

        # Ignore records that are already picked
        if is_picked is not None:
            distance[is_picked] = -1.0

        furthest_idx = torch.argmax(distance).item()
        return furthest_idx

    def find_best_record_for_cluster(
        self,
        cluster_r_idxs,
        is_picked: torch.Tensor | None = None,
    ):
        """
        Find the record that minimizes the information loss of the given cluster.

        Iterates through available records and calculates the potential
        increase in information loss if each record were added to the
        given cluster, then pick the one that causes the lowest loss.

        Parameters
        ----------
        cluster_r_idxs : list[int] | torch.Tensor
            The list of indices of the records in the given cluster.
        is_picked : torch.Tensor | None
            1-Dimensional tensor of boolen flags indicating whether the record
            at each index has been picked out from the data (``shape=[len(org.data)]``).
            Default: None, a.k.a., all records have not been picked.

        Returns
        -------
        tuple[int, float]
            (Index of the best record, the resulting information loss).
        """
        cluster_size = len(cluster_r_idxs)

        cluster_num = self.tensor_num[cluster_r_idxs]
        cluster_cat = self.tensor_cat[cluster_r_idxs]

        # --- 1. Vectorized Numerical Loss ---
        if cluster_num.shape[1] > 0:
            # The max/min bounds after adding each record:
            cluster_num_max = torch.maximum(self.tensor_num, cluster_num.amax(dim=0))
            cluster_num_min = torch.minimum(self.tensor_num, cluster_num.amin(dim=0))

            iloss_num = torch.sum(cluster_num_max - cluster_num_min, dim=1)
        else:
            iloss_num = torch.zeros(self.tensor_num.shape[0], device=self.device)

        # --- 2. Vectorized Categorical Loss ---
        iloss_cat = torch.zeros_like(iloss_num)

        for i, matrix in enumerate(self.distance_matrices_cat):
            # Information loss of each categorical attribute in a group is
            # the normalized LCA height of its values, which is equivalent to
            # maximum pairwise distance between any two values in the group.

            # Information loss of the considered attribute from all records
            # to cluster's records
            if matrix is None:
                iloss_all_r_to_cluster = (
                    (self.tensor_cat[:, i] != cluster_cat[:, i].unsqueeze(1))
                    .float()
                    .amax(dim=0)
                )
            else:
                iloss_all_r_to_cluster = matrix[self.tensor_cat[:, i]][
                    :, cluster_cat[:, i]
                ].amax(dim=1)

            if cluster_size > 1:
                # If cluster has more than 1 record, get the maximum between
                # the local information loss incurred by its own records, and
                # information loss incurred by adding each new record.
                if matrix is None:
                    if cluster_cat[:, i].unique(sorted=False).size()[0] > 1:
                        iloss_cat += torch.ones_like(iloss_num)
                    else:
                        iloss_cat += iloss_all_r_to_cluster
                else:
                    iloss_local = matrix[cluster_cat[:, i]][:, cluster_cat[:, i]].max()
                    iloss_cat += torch.maximum(iloss_all_r_to_cluster, iloss_local)
            else:
                iloss_cat += iloss_all_r_to_cluster

        information_loss = (cluster_size + 1) * (iloss_num + iloss_cat)

        # Ignore already clustered records
        if is_picked is not None:
            information_loss[is_picked] = float("inf")

        best_idx = torch.argmin(information_loss).item()
        return (best_idx, information_loss[best_idx].item())

    def find_best_cluster_for_record(
        self, all_clusters_r_idxs: torch.Tensor, r_idx: int, pos: int
    ):
        """
        Assign an orphaned record to the most compatible existing cluster.

        Used at the end of the process to assign any remaining records
        to existing clusters while minimizing added information loss.

        Parameters
        ----------
        all_clusters_r_idxs : torch.Tensor
            List of indices of records in already formed clusters.
        r_idx : int
            Index of the orphaned record to be considered.
        pos : int
            Assumed index of the considered record in the cluster.

        Returns
        -------
        tuple[int, float]
            (index of the best cluster, the resulting information loss).
        """
        all_clusters_r_idxs[:, pos] = r_idx
        clusters_sizes = (
            all_clusters_r_idxs != all_clusters_r_idxs.unsqueeze(-1)[:, 0]
        ).sum(dim=1) + 1

        all_clusters_num = self.tensor_num[all_clusters_r_idxs]
        all_clusters_cat = self.tensor_cat[all_clusters_r_idxs]

        iloss_num = (
            (all_clusters_num.amax(dim=1) - all_clusters_num.amin(dim=1)).sum(dim=1)
            if all_clusters_num.shape[1] > 0
            else torch.zeros(
                self.number_of_clusters, dtype=torch.float32, device=self.device
            )
        )

        iloss_cat = torch.zeros(
            self.number_of_clusters, dtype=torch.float32, device=self.device
        )
        for i, matrix in enumerate(self.distance_matrices_cat):
            this_cat = all_clusters_cat[:, :, i]
            if matrix is None:
                iloss_cat += (
                    (this_cat != this_cat.unsqueeze(-1)[:, 0]).sum(dim=1) > 0
                ).float()
            else:
                iloss_cat += (
                    matrix[this_cat.unsqueeze(-1), this_cat.unsqueeze(1)]
                    .flatten(1)
                    .amax(dim=1)
                )

        information_loss = clusters_sizes * (iloss_num + iloss_cat)
        best_cluster_idx = information_loss.argmin()

        all_clusters_r_idxs[:, pos] = all_clusters_r_idxs[:, 0]
        return (best_cluster_idx, information_loss[best_cluster_idx].item())

    def do_local_recoding(self):
        """
        Perform the K-Member clustering algorithm.

        The workflow consists of:

        1. Pick a seed record (a random record for the 1st iteration,
           the furthest record from the previous seed otherwise).

        2. Build a cluster of size k by greedily adding records that
           minimize information loss.

        3. Repeat 1-3 until fewer than k records remain.

        4. Distribute remaining records to the most suitable existing
           clusters.

        Returns
        -------
        list
            The final list of clusters.
        """
        data = self.anon_data.values.tolist()
        self.number_of_clusters = self.data_size // self.k

        if self.device.type == "cpu":
            torch.set_num_threads(self.cpu_cores)

        all_clusters_r_idxs = torch.zeros(
            (self.number_of_clusters, self.k + self.data_size % self.k),
            dtype=torch.int,
            device=self.device,
        )
        information_losses = []
        r_i_idx = None

        is_picked = torch.zeros(self.data_size, dtype=torch.bool, device=self.device)

        progress_bar = tqdm(
            total=self.data_size,
            desc="   Clustering Progress",
            bar_format=_bar_format,
        )

        for this_cluster_r_idxs in all_clusters_r_idxs:
            if r_i_idx is None:
                random.seed(self.seed)
                r_i_idx = random.randrange(self.data_size)
            else:
                r_i_idx = self.find_furthest_record_from_r(r_i_idx, is_picked)
            is_picked[r_i_idx] = True
            this_cluster_r_idxs[0] = r_i_idx
            this_cluster_r_idxs[self.k :] = r_i_idx

            for i in range(1, self.k):
                r_j_idx, this_information_loss = self.find_best_record_for_cluster(
                    this_cluster_r_idxs[:i], is_picked
                )
                is_picked[r_j_idx] = True
                this_cluster_r_idxs[i] = r_j_idx

            information_losses.append(this_information_loss)
            progress_bar.update(self.k)

        orphaned_idxs = torch.nonzero(~is_picked).flatten(0).tolist()
        for pos, r_idx in enumerate(orphaned_idxs):
            best_cluster_idx, new_information_loss = self.find_best_cluster_for_record(
                all_clusters_r_idxs, r_idx, pos + self.k
            )
            information_losses[best_cluster_idx] = new_information_loss
            all_clusters_r_idxs[best_cluster_idx, pos + self.k] = r_idx
            progress_bar.update(1)

        self.information_loss = sum(information_losses)
        progress_bar.close()

        clusters = []
        for cluster_idxs in all_clusters_r_idxs.tolist():
            clusters.append([data[idx] for idx in sorted(set(cluster_idxs))])

        return clusters

    def diversity(
        self,
        diversity_type="distinct",
        l=2,
        sa_index=None,
        c=4,
        max_donors=10,
        progress_every=5,
    ):
        """Repair k-anonymous groups to satisfy the l-diversity constraint."""
        
        from time import perf_counter

        if self.groups is None:
            raise RuntimeError("Run anonymize() before diversity().")

        if diversity_type not in {"distinct", "entropy", "recursive"}:
            raise ValueError(
                "diversity_type must be 'distinct', 'entropy', or 'recursive'"
            )
        if not isinstance(l, int) or l < 2:
            raise ValueError("l must be an integer >= 2")
        if diversity_type == "recursive" and c <= 0:
            raise ValueError("c must be > 0")
        if max_donors is not None and max_donors < 1:
            raise ValueError("max_donors must be positive or None")
        
        sa_index = [self.dataset.df.columns.get_loc(self.dataset.target)]
        sa_index = self._resolve_sa_index(sa_index)

        if l > self.k:
            raise ValueError(f"Infeasible: l={l} > k={self.k}")

        all_sa_values = {
            self._sa_value(record, sa_index)
            for cluster in self.groups
            for record in cluster
        }
        if l > len(all_sa_values):
            raise ValueError(f"Infeasible: l={l} > |SA|={len(all_sa_values)}")

        print("\n==============================================")
        print("K-Member -> l-Diversity: Swap & Merge strategy")
        print("==============================================")
        print(f"Diversity type : {diversity_type}")
        print(f"l             : {l}")
        print(f"k             : {self.k}")
        print(f"SA index      : {sa_index}")
        print(f"|SA|          : {len(all_sa_values)}")
        print(f"Max donors    : {max_donors}")
        print("==============================================")

        start = perf_counter()
        clusters = [list(cluster) for cluster in self.groups]

        before = self._count_violated(
            clusters, l, sa_index, diversity_type, c
        )
        print(f"Initial violated ECs: {before}")

        clusters = self._phase1_swap(
            clusters,
            l,
            sa_index,
            diversity_type,
            c,
            all_sa_values,
            max_donors=max_donors,
            progress_every=progress_every,
        )
        
        after_swap = self._count_violated(
            clusters, l, sa_index, diversity_type, c
        )
        print(f"Violating ECs after Swap: {after_swap}")

        if after_swap:
            clusters = self._phase2_rebuild(
                clusters, l, sa_index, diversity_type, c
            )

        after_rebuild = self._count_violated(
            clusters, l, sa_index, diversity_type, c
        )
        print(f"Violating ECs after Rebuild: {after_rebuild}")

        if after_rebuild:
            clusters = self._phase3_minimal_cost_merge(
                clusters, l, sa_index, diversity_type, c
            )

        after_merge = self._count_violated(
            clusters, l, sa_index, diversity_type, c
        )

        self.groups = clusters
        self._rebuild_anon_data_from_groups()

        self._diversity_result = {
            "type": diversity_type,
            "l": l,
            "c": c,
            "sa_index": sa_index,
            "violated_before": before,
            "violated_after_swap": after_swap,
            "violated_after_rebuild": after_rebuild,
            "violated_after_merge": after_merge,
            "number_of_clusters": len(clusters),
            "elapsed_seconds": perf_counter() - start,
        }

        print("\n==============================================")
        print("l-Diversity Result")
        print("==============================================")
        print(f"Violated before : {before}")
        print(f"After Swap     : {after_swap}")
        print(f"After Rebuild  : {after_rebuild}")
        print(f"After Merge    : {after_merge}")
        print(f"Final ECs      : {len(clusters)}")
        print(f"Elapsed        : {self._diversity_result['elapsed_seconds']:.2f}s")
        print("==============================================")

        self._print_diversity_stats(
            clusters, sa_index, diversity_type, l, c
        )
        return self.anon_data

    def _resolve_sa_index(self, target=None):
        target = self.dataset.target if target is None else target

        if isinstance(target, str):
            return [self.dataset.df.columns.get_loc(target)]

        if isinstance(target, int):
            return [target]

        if isinstance(target, (list, tuple)):
            return list(target)

        raise ValueError(f"Unsupported sensitive attribute: {target}")

    @staticmethod
    def _sa_value(record, sa_index):
        return tuple(record[i] for i in sa_index)

    def _diversity_counts(self, group, sa_index):
        return Counter(
            self._sa_value(record, sa_index)
            for record in group
        )

    def _entropy(self, group, sa_index):
        counts = self._diversity_counts(group, sa_index)
        n = len(group)
        if n == 0:
            return 0.0
        return -sum(
            (count / n) * math.log2(count / n)
            for count in counts.values()
        )

    def _is_diverse(self, group, l, sa_index, diversity_type, c):
        if not group:
            return False

        counts = self._diversity_counts(group, sa_index)

        if diversity_type == "distinct":
            return len(counts) >= l

        if diversity_type == "entropy":
            return self._entropy(group, sa_index) >= math.log2(l)

        frequencies = sorted(counts.values(), reverse=True)
        if len(frequencies) < l:
            return False

        return frequencies[0] < c * sum(frequencies[l - 1:])

    def _diversity_score(self, group, l, sa_index, diversity_type, c):
        """Return zero for a diverse group and a positive value otherwise."""
        counts = self._diversity_counts(group, sa_index)

        if diversity_type == "distinct":
            return max(0, l - len(counts))

        if diversity_type == "entropy":
            return max(
                0.0,
                math.log2(l) - self._entropy(group, sa_index),
            )

        frequencies = sorted(counts.values(), reverse=True)
        if len(frequencies) < l:
            return float(l - len(frequencies))

        return max(
            0.0,
            frequencies[0] - c * sum(frequencies[l - 1:]),
        )

    def _cluster_information_loss(self, group):
        """Use the same information-loss/NCP function as K-Member."""
        return get_information_loss(
            None,
            group,
            self.qids_idx,
            self.is_categorical,
            self.max_ranges,
            self.hierarchies,
        )

    def _seed_distance(self, group_a, group_b):
        """Distance between the first records, used as EC seeds."""
        if not group_a or not group_b:
            return float("inf")

        return get_distance(
            group_a[0],
            group_b[0],
            self.qids_idx,
            self.is_categorical,
            self.max_ranges,
            self.hierarchies,
        )

    def _count_violated(
        self,
        clusters,
        l,
        sa_index,
        diversity_type,
        c,
    ):
        return sum(
            not self._is_diverse(
                cluster,
                l,
                sa_index,
                diversity_type,
                c,
            )
            for cluster in clusters
        )

    def _candidate_sa_values(
        self,
        cluster,
        all_sa_values,
        sa_index,
        diversity_type,
    ):
        counts = self._diversity_counts(cluster, sa_index)

        if not counts:
            return list(all_sa_values)

        if diversity_type == "distinct":
            present = set(counts)
            return [value for value in all_sa_values if value not in present]

        dominant = max(counts, key=counts.get)
        return [value for value in all_sa_values if value != dominant]

    # =========================================================
    # Algorithm 3 - Phase 1: Swap
    # =========================================================

    def _phase1_swap(
        self,
        clusters,
        l,
        sa_index,
        diversity_type,
        c,
        all_sa_values,
        max_donors=10,
        progress_every=500,
    ):
        from time import perf_counter

        def record_id(record):
            # __ID is stored as the last attribute
            return record[-1]

        def find_record_index(cluster, target_id):
            for i, record in enumerate(cluster):
                if record_id(record) == target_id:
                    return i
            return None

        print("\n[Phase 1] Swap")

        fail_reason = {
            "no_donor": 0,
            "no_candidate": 0,
            "no_donor_record": 0,
            "target_not_diverse": 0,
            "donor_not_diverse": 0,
        }

        start = perf_counter()

        # --------------------------------------------
        # Partition EC
        # --------------------------------------------
        good, bad = self._partition_clusters(
            clusters,
            l,
            sa_index,
            diversity_type,
            c,
        )

        print(f"Good ECs : {len(good)}")
        print(f"Bad ECs  : {len(bad)}")

        if len(bad) == 0:
            print("No violating ECs.")
            return clusters


        # --------------------------------------------
        # Index records from EC_good only
        # --------------------------------------------
        records_by_sa = {}

        for donor in good:
            for record in donor:
                sa_value = self._sa_value(
                    record,
                    sa_index
                )

                records_by_sa.setdefault(
                    sa_value,
                    []
                ).append(
                    (donor, record)
                )


        # Cache NCP
        loss_cache = {
            id(cluster):
            self._cluster_information_loss(cluster)
            for cluster in clusters
        }


        successful = 0
        processed = 0


        # ============================================
        # For every violating EC
        # ============================================
        for target in bad:

            processed += 1


            if self._is_diverse(
                target,
                l,
                sa_index,
                diversity_type,
                c,
            ):
                continue


            # ----------------------------------------
            # Identify dominant SA
            # ----------------------------------------
            target_counts = self._diversity_counts(
                target,
                sa_index,
            )


            if not target_counts:
                continue


            dominant = max(
                target_counts,
                key=target_counts.get
            )


            # ----------------------------------------
            # Candidate SA values
            # ----------------------------------------
            candidates = self._candidate_sa_values(
                target,
                all_sa_values,
                sa_index,
                diversity_type,
            )


            if not candidates:
                fail_reason["no_candidate"] += 1
                continue


            victims = [
                record
                for record in target
                if self._sa_value(record, sa_index)
                == dominant
            ]


            if not victims:
                continue



            # ----------------------------------------
            # Sort EC_good by seed distance
            # ----------------------------------------
            donors = sorted(
                good,
                key=lambda donor:
                self._seed_distance(
                    target,
                    donor
                ),
            )


            if max_donors is not None:
                donors = donors[:max_donors]


            best_swap = None
            best_cost = float("inf")


            target_loss = loss_cache[
                id(target)
            ]



            # ========================================
            # Search candidate swaps
            # ========================================
            for donor in donors:


                donor_counts = self._diversity_counts(
                    donor,
                    sa_index,
                )


                donor_loss = loss_cache[
                    id(donor)
                ]


                donor_records = []


                # Retrieve records with candidate SA
                for sa in candidates:

                    for indexed_donor, record in (
                        records_by_sa.get(sa, [])
                    ):

                        if indexed_donor is donor:
                            donor_records.append(record)



                if not donor_records:

                    fail_reason[
                        "no_donor_record"
                    ] += 1

                    continue



                # ------------------------------------
                # Generate candidate swaps
                # ------------------------------------
                for donor_record in donor_records:


                    donor_id = record_id(
                        donor_record
                    )

                    donor_sa = self._sa_value(
                        donor_record,
                        sa_index,
                    )


                    for victim in victims:


                        victim_id = record_id(
                            victim
                        )


                        victim_sa = self._sa_value(
                            victim,
                            sa_index,
                        )


                        # ----------------------------
                        # Simulate swap
                        # ----------------------------
                        new_target = list(target)
                        new_donor = list(donor)


                        victim_idx = find_record_index(
                            new_target,
                            victim_id,
                        )

                        donor_idx = find_record_index(
                            new_donor,
                            donor_id,
                        )


                        if (
                            victim_idx is None
                            or donor_idx is None
                        ):
                            continue



                        new_target[
                            victim_idx
                        ] = donor_record


                        new_donor[
                            donor_idx
                        ] = victim



                        # ----------------------------
                        # Check l-diversity
                        # ----------------------------
                        if not self._is_diverse(
                            new_target,
                            l,
                            sa_index,
                            diversity_type,
                            c,
                        ):

                            fail_reason[
                                "target_not_diverse"
                            ] += 1

                            continue



                        if not self._is_diverse(
                            new_donor,
                            l,
                            sa_index,
                            diversity_type,
                            c,
                        ):

                            fail_reason[
                                "donor_not_diverse"
                            ] += 1

                            continue



                        # ----------------------------
                        # Compute ΔNCP
                        # ----------------------------
                        delta = (
                            self._cluster_information_loss(
                                new_target
                            )
                            +
                            self._cluster_information_loss(
                                new_donor
                            )
                            -
                            target_loss
                            -
                            donor_loss
                        )


                        if delta < best_cost:

                            best_cost = delta

                            best_swap = (
                                donor,
                                victim_id,
                                donor_id,
                                victim,
                                donor_record,
                            )



            # ========================================
            # Apply best swap
            # ========================================
            if best_swap is not None:


                (
                    donor,
                    victim_id,
                    donor_id,
                    victim,
                    donor_record,
                ) = best_swap



                target_idx = find_record_index(
                    target,
                    victim_id,
                )

                donor_idx = find_record_index(
                    donor,
                    donor_id,
                )


                target[target_idx] = donor_record
                donor[donor_idx] = victim


                loss_cache[
                    id(target)
                ] = self._cluster_information_loss(
                    target
                )

                loss_cache[
                    id(donor)
                ] = self._cluster_information_loss(
                    donor
                )


                successful += 1



            if progress_every and (
                processed % progress_every == 0
                or processed == len(bad)
            ):

                remaining = self._count_violated(
                    clusters,
                    l,
                    sa_index,
                    diversity_type,
                    c,
                )


                print(
                    f"[Swap] "
                    f"{processed}/{len(bad)} | "
                    f"repaired={successful} | "
                    f"remaining={remaining} | "
                    f"time={perf_counter()-start:.1f}s"
                )



        print(
            f"[Swap] Complete | "
            f"successful swaps={successful} | "
            f"time={perf_counter()-start:.1f}s"
        )


        print(
            "Failure reasons:",
            fail_reason
        )


        return clusters
    # =========================================================
    # Algorithm 3 - Phase 2: Rebuild
    # =========================================================

    def _phase2_rebuild(
        self,
        clusters,
        l,
        sa_index,
        diversity_type,
        c,
    ):
        """
        Phase 2 of Algorithm 3.

        Collect all records from unresolved violating ECs and reconstruct
        those ECs using the original K-Member information-loss criterion.
        """
        print("\n[Phase 2] Rebuild")

        good, bad = self._partition_clusters(
            clusters,
            l,
            sa_index,
            diversity_type,
            c,
        )

        if not bad:
            print("  No unresolved ECs.")
            return clusters

        unresolved = []
        for cluster in bad:
            unresolved.extend(cluster)

        rebuilt = []

        # Rebuild complete k-sized ECs.
        while len(unresolved) >= self.k:
            seed = unresolved.pop(0)
            new_cluster = [seed]

            while len(new_cluster) < self.k:
                best_idx = None
                best_loss = float("inf")

                for idx, record in enumerate(unresolved):
                    loss = get_information_loss(
                        record,
                        new_cluster,
                        self.qids_idx,
                        self.is_categorical,
                        self.max_ranges,
                        self.hierarchies,
                    )

                    if loss < best_loss:
                        best_loss = loss
                        best_idx = idx

                if best_idx is None:
                    break

                new_cluster.append(
                    unresolved.pop(best_idx)
                )

            rebuilt.append(new_cluster)

        # Assign leftovers to the minimum-loss rebuilt EC.
        for record in unresolved:
            if not rebuilt:
                rebuilt.append([record])
                continue

            best_idx = min(
                range(len(rebuilt)),
                key=lambda idx: get_information_loss(
                    record,
                    rebuilt[idx],
                    self.qids_idx,
                    self.is_categorical,
                    self.max_ranges,
                    self.hierarchies,
                ),
            )

            rebuilt[best_idx].append(record)

        result = good + rebuilt

        print(
            "  Rebuilt ECs:",
            len(rebuilt),
        )

        return result

    # =========================================================
    # Algorithm 3 - Phase 3: Minimal-cost Merge
    # =========================================================

    def _phase3_minimal_cost_merge(
        self,
        clusters,
        l,
        sa_index,
        diversity_type,
        c,
    ):
        """
        Phase 3 of Algorithm 3.

        Repeatedly select a violating EC and find the merge partner that
        creates a valid l-diverse EC with minimum Delta NCP.
        """
        print("\n[Phase 3] Minimal-cost Merge")

        while True:
            _, bad = self._partition_clusters(
                clusters,
                l,
                sa_index,
                diversity_type,
                c,
            )

            if not bad:
                break

            target = bad[0]
            target_idx = clusters.index(target)

            best_partner_idx = None
            best_delta = float("inf")

            for partner_idx, partner in enumerate(clusters):
                if partner_idx == target_idx:
                    continue

                merged = list(target) + list(partner)

                # The merged EC itself must satisfy l-diversity.
                if not self._is_diverse(
                    merged,
                    l,
                    sa_index,
                    diversity_type,
                    c,
                ):
                    continue

                before_loss = (
                    self._cluster_information_loss(target)
                    + self._cluster_information_loss(partner)
                )

                after_loss = self._cluster_information_loss(
                    merged
                )

                delta = after_loss - before_loss

                if delta < best_delta:
                    best_delta = delta
                    best_partner_idx = partner_idx

            if best_partner_idx is None:
                print(
                    "  No feasible merge partner found. "
                    "Stopping Phase 3."
                )
                break

            partner = clusters[best_partner_idx]

            target.extend(partner)
            del clusters[best_partner_idx]

            print(
                "  merge applied | "
                f"delta NCP={best_delta:.6f} | "
                f"new size={len(target)}"
            )

        return clusters

    def _partition_clusters(
        self,
        clusters,
        l,
        sa_index,
        diversity_type,
        c,
    ):
        good = []
        bad = []

        for cluster in clusters:
            if self._is_diverse(
                cluster,
                l,
                sa_index,
                diversity_type,
                c,
            ):
                good.append(cluster)
            else:
                bad.append(cluster)

        return good, bad

    def _print_diversity_stats(
        self,
        clusters,
        sa_index,
        diversity_type,
        l,
        c,
    ):
        print("\nDiversity Statistics")
        print("----------------------------------------------")

        for i, cluster in enumerate(clusters):
            counts = self._diversity_counts(cluster, sa_index)
            entropy = self._entropy(cluster, sa_index)

            valid = self._is_diverse(
                cluster, l, sa_index, diversity_type, c
            )

            print(
                f"EC {i:4d} | "
                f"size={len(cluster):3d} | "
                f"distinct={len(counts):3d} | "
                f"entropy={entropy:.4f} | "
                f"valid={valid} | "
                f"SA={dict(counts)}"
            )

        print("----------------------------------------------")

    def _rebuild_anon_data_from_groups(self):
        """
        Re-run the configured group anonymization on repaired groups.

        The temporary __ID is already part of every record in self.groups,
        because LocalRecodingAlgorithm.anonymize() adds it before
        do_local_recoding(). It is used here to restore original row order.
        """
        result = []

        for group in self.groups:
            result.extend(
                self.group_anonymization(group, self)
            )

        columns = list(self.org_data) + ["__ID"]

        self._construct_anon_data(
            result,
            columns=columns,
            table_name="Anonymized Data - l-Diversity",
        )

        self.anon_data.sort_values(
            "__ID",
            inplace=True,
            ignore_index=True,
        )

        self.anon_data.pop("__ID")


class KMemberUnOptimized(LocalRecodingAlgorithm):
    """
    Implementation of the K-Member clustering algorithm.

    K-Member greedily constructs one cluster (group) of records at a time
    until the whole dataset is divided into groups of at least `k` records.
    It initiates the first cluster by randomly selecting an initial record
    (seed), then finds and adds `k-1` other records that minimizes the
    cluster's information loss.
    From the second cluster onward, it picks a new seed which is the furthest
    from the previous seed, and repeats the record selection process until
    there are less than `k` records remaining.
    Finally, each remaining record is added to one of the existing clusters
    that minimizes the cluster's information loss.

    Parameters
    ----------
    dataset : Dataset
        The Dataset object holding the original data and its metadata.
    k : int
        The privacy parameter `k`.
    group_anonymization : GroupAnonymization
        The method to anonymize the resulting clusters after applying
        local recoding.
        It is possible to use an example method in
        ``GroupAnonymizationBuiltIn``, or create a custom method
        ``custom_group_anonymization(group: list, props: Any) -> list``.
        Default: ``GroupAnonymizationBuiltIn.SUMMARIZATION``
    seed
        Random seed for the initial record selection to ensure reproducibility.
    parallel
        Boolean flag to enable parallel processing.
    cpu_cores
        The number of CPU cores to utilize when ``parallel`` is True.

    Attributes
    ----------
    is_parallel : bool
        Whether the algorithm is running in parallel mode.
    information_loss : float
        The total information loss calculated across all clusters.

    See Also
    --------
    k_anonymization.core.Parallel :
        Utility wrapper for paralellizing tasks across multiple CPU cores.
    """

    def __init__(
        self,
        dataset: Dataset,
        k: int,
        group_anonymization: GroupAnonymization = GroupAnonymizationBuiltIn.SUMMARIZATION,
        seed: int = None,
        parallel: bool = False,
        cpu_cores: int = Parallel.max_cores - 1,
    ):
        """
        Initialize the KMember algorithm.

        Parameters
        ----------
        dataset : Dataset
            The Dataset object holding the original data and its metadata.
        k : int
            The privacy parameter 'k'.
        group_anonymization : GroupAnonymization
            The method to anonymize the resulting clusters after applying
            local recoding.
            It is possible to use an example method in
            ``GroupAnonymizationBuiltIn``, or create a custom method
            ``custom_group_anonymization(group: list, props: Any) -> list``.
            Default: ``GroupAnonymizationBuiltIn.SUMMARIZATION``
        seed : int
            Random seed for the initial record selection to ensure reproducibility.
        parallel : bool
            Boolean flag to enable parallel processing.
        cpu_cores : int
            The number of CPU cores to utilize when ``parallel`` is True.
        """
        super().__init__(dataset, k, group_anonymization)
        self.seed = seed
        self.cpu_cores = cpu_cores
        self.is_parallel = parallel
        self.__parallel = Parallel(cpu_cores)
        # Sets up partial functions for distance and information loss
        # calculations, which are crucial for parallel processing.
        self.get_distance = partial(
            get_distance,
            qids_idx=self.qids_idx,
            is_categorical=self.is_categorical,
            max_ranges=self.max_ranges,
            hierarchies=self.hierarchies,
        )
        self.get_information_loss = partial(
            get_information_loss,
            qids_idx=self.qids_idx,
            is_categorical=self.is_categorical,
            max_ranges=self.max_ranges,
            hierarchies=self.hierarchies,
        )

    def find_furthest_record_from_r(self, r: list, data: list):
        """
        Find the most distant record from the given record `r`.

        This is used to find a "seed" for a new cluster that is far
        away from the previously processed cluster.

        Parameters
        ----------
        r : list
            The given record.
        data : list[list]
            The list of available records.

        Returns
        -------
        tuple
            (the furthest record, its index).
        """
        f = partial(self.get_distance, record=r)
        distances = (
            self.__parallel.perform(f, data)
            if self.is_parallel
            else [f(record) for record in data]
        )
        furthest_idx = argmax(distances).item()
        return (data[furthest_idx], furthest_idx)

    def find_best_record(self, data, cluster):
        """
        Find the record that minimizes the information loss of the given cluster.

        Iterates through available records and calculates the potential
        increase in information loss if each record were added to the
        given cluster, then pick the one that causes the lowest loss.

        Parameters
        ----------
        data : list[list]
            The list of available records.
        cluster : list[list]
            The given cluster.

        Returns
        -------
        tuple
            (the best record, its index, the resulting information loss).
        """
        f = partial(self.get_information_loss, cluster=cluster)
        information_losses = (
            self.__parallel.perform(f, data)
            if self.is_parallel
            else [f(record) for record in data]
        )
        best_idx = argmin(information_losses).item()
        return (data[best_idx], best_idx, information_losses[best_idx])

    def find_best_cluster(self, clusters: list, r: list):
        """
        Assign an orphaned record to the most compatible existing cluster.

        Used at the end of the process to assign any remaining records
        to existing clusters while minimizing added information loss.

        Parameters
        ----------
        clusters : list[list]
            The list of already formed clusters.
        r : list
            The record to be assigned.

        Returns
        -------
        tuple
            (index of the best cluster, the resulting information loss).
        """
        information_losses = (
            self.__parallel.perform(
                self.get_information_loss, [r] * len(clusters), clusters
            )
            if self.is_parallel
            else [self.get_information_loss(r, cluster) for cluster in clusters]
        )
        best_idx = argmin(information_losses).item()
        return (best_idx, information_losses[best_idx])

    def do_local_recoding(self):
        """
        Perform the K-Member clustering algorithm.

        The workflow consists of:

        1. Pick a seed record (a random record for the 1st iteration,
           the furthest record from the previous seed otherwise).

        2. Build a cluster of size k by greedily adding records that
           minimize information loss.

        3. Repeat 1-3 until fewer than k records remain.

        4. Distribute remaining records to the most suitable existing
           clusters.

        Returns
        -------
        list
            The final list of clusters.
        """
        data = self.anon_data.values.tolist()

        clusters = []
        information_losses = []
        r_i = None

        if self.is_parallel:
            print(f"Parallelize with {self.cpu_cores} core(s).")
            self.__parallel.activate()

        progress_bar = tqdm(
            total=len(data),
            desc="   Clustering Progress",
            bar_format=_bar_format,
        )

        while len(data) >= self.k:
            if r_i is None:
                random.seed(self.seed)
                r_i_idx = random.randrange(len(data))
                r_i = data[r_i_idx]
            else:
                r_i, r_i_idx = self.find_furthest_record_from_r(r_i, data)
            data.pop(r_i_idx)
            this_cluster = [r_i]
            this_information_loss = None

            while len(this_cluster) < self.k:
                r_j, r_j_idx, this_information_loss = self.find_best_record(
                    data, this_cluster
                )
                data.pop(r_j_idx)
                this_cluster.append(r_j)

            information_losses.append(this_information_loss)
            clusters.append(this_cluster)
            progress_bar.update(self.k)

        for r in data:
            cluster_idx, information_loss = self.find_best_cluster(clusters, r)
            information_losses[cluster_idx] = information_loss
            clusters[cluster_idx].append(r)
            progress_bar.update(1)

        self.information_loss = sum(information_losses)
        progress_bar.close()

        if self.is_parallel:
            self.__parallel.deactivate()

        return clusters
