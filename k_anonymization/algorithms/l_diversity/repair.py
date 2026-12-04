"""Shared three-phase l-diversity repair for local-recoding algorithms."""

import math
from collections import Counter
from time import perf_counter

from k_anonymization.algorithms.local_recoding._utils import (
    get_distance,
    get_information_loss,
)


class LDiversityRepair:
    """Apply swap, rebuild, and minimal-cost merge to algorithm clusters."""

    def __init__(self, algorithm):
        self.algorithm = algorithm
        self.groups = [list(group) for group in algorithm.groups]
        self.k = algorithm.k
        self.dataset = algorithm.dataset
        self.org_data = algorithm.org_data
        self.qids_idx = algorithm.qids_idx
        self.is_categorical = algorithm.is_categorical
        self.max_ranges = algorithm.max_ranges
        self.hierarchies = algorithm.hierarchies
        self.anon_data = algorithm.anon_data

    def _rebuild_anon_data_from_groups(self):
        self.algorithm.groups = self.groups
        self.algorithm._rebuild_anon_data_from_groups()
        self.anon_data = self.algorithm.anon_data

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
