"""UnitAnony-specific unit construction, interval mapping and scoring."""
from collections import Counter, defaultdict
import math
import pandas as pd

def criterion_c(
    scheme,
    qi_attrs,
    hierarchies,
    dataset,
    attribute_types
):

    total_cost = 0

    for idx, attr in enumerate(qi_attrs):

        # NUMERIC ATTRIBUTE
        if attribute_types[attr] == "numeric":

            dataset_values = [
                float(r[attr])
                for r in dataset
            ]

            global_min = min(dataset_values)
            global_max = max(dataset_values)

            global_range = (
                global_max - global_min
            )

            # sample hierarchy value
            sample_key = next(
                iter(hierarchies[attr])
            )

            hierarchy_path = (
                hierarchies[attr][sample_key]
            )

            level = scheme[idx]

            if level >= len(hierarchy_path):
                level = len(hierarchy_path) - 1

            generalized_value = hierarchy_path[level]

            # FULL GENERALIZATION
            if generalized_value == "*":

                interval_width = global_range

            # INTERVAL
            elif "~" in generalized_value or "-" in generalized_value[1:]:

                low, high = generalized_value.split("~" if "~" in generalized_value else "-")

                interval_width = (
                    float(high) - float(low)
                )

            # RAW VALUE
            else:

                interval_width = 0

            if global_range == 0:
                normalized = 0
            else:
                normalized = (
                    interval_width
                    / global_range
                )

            total_cost += normalized

        # CATEGORICAL ATTRIBUTE
        else:

            sample_key = next(
                iter(hierarchies[attr])
            )

            hierarchy_path = (
                hierarchies[attr][sample_key]
            )

            level = scheme[idx]

            if level >= len(hierarchy_path):
                level = len(hierarchy_path) - 1

            generalized_value = hierarchy_path[level]

            leaf_count = count_leaves(
                attr,
                generalized_value,
                hierarchies
            )

            total_leaves = len(
                hierarchies[attr]
            )

            if total_leaves <= 1:
                normalized = 0
            else:

                normalized = (
                    (leaf_count - 1)
                    / (total_leaves - 1)
                )

            total_cost += normalized

    return total_cost

def next_schemes(
    current_scheme,
    qi_attrs,
    hierarchies,
    max_step=1
):

    next_candidates = []

    for idx, attr in enumerate(qi_attrs):

        sample_key = next(iter(hierarchies[attr]))

        max_level = len(
            hierarchies[attr][sample_key]
        ) - 1

        for step in range(1, max_step + 1):

            new_level = current_scheme[idx] + step

            if new_level <= max_level:

                new_scheme = list(current_scheme)

                new_scheme[idx] = new_level

                next_candidates.append(
                    tuple(new_scheme)
                )

    return next_candidates

def build_units(
    dataset,
    qi_attrs,
    sa_attr,
    debug=False,
    export_csv=True
):
    """
    Algorithm 1:
    Build Unit Table.

    Records with identical QI values
    are grouped into one unit.
    """

    groups = defaultdict(list)

    # GROUP RECORDS BY RAW QI
    for row in dataset:

        key = tuple(
            row[q]
            for q in qi_attrs
        )

        groups[key].append(row)

    units = []

    debug_rows = []

    # BUILD UNIT TABLE
    for uid, (qi_values, records) in enumerate(groups.items()):

        # SA frequency distribution
        freq = Counter(
            r[sa_attr]
            for r in records
        )

        unit = {
            "unit_id": uid,
            "qi": qi_values,
            "records": records,
            "freq": freq
        }

        units.append(unit)

        # DEBUG ROW
        debug_row = {
            "unit_id": uid,
            "record_count": len(records),
            "distinct_sa": len(freq),
            "sa_distribution": dict(freq)
        }

        # Add QI attributes
        for idx, attr in enumerate(qi_attrs):

            debug_row[attr] = qi_values[idx]

        debug_rows.append(debug_row)

    # DEBUG OUTPUT
    if debug:

        print("\n===================================")
        print("ALGORITHM 1 OUTPUT — UNIT TABLE")
        print("===================================")

        #for row in debug_rows:

            #print(row)

    # EXPORT CSV
    if export_csv:
        qi_name = "_".join(QI_ATTRS)
        
        debug_df = pd.DataFrame(debug_rows)

        debug_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                f"algo1_k{args.k}_l{args.l}_QI{qi_name}_SA{sa_attr}.csv"
            ),
            index=False
        )

        print(
            f"\nSaved Algorithm 1 output to:"
        )

        print(f"algo1_QI{qi_name}_SA{sa_attr}.csv")

    # SUMMARY
    print("\n===================================")
    print("ALGORITHM 1 SUMMARY")
    print("===================================")

    print(f"Total records : {len(dataset)}")
    print(f"Total units   : {len(units)}")

    return units

def interval_map(
    unit,
    scheme,
    qi_attrs,
    encoders
):

    mapped = []

    for idx, attr in enumerate(qi_attrs):

        raw_value = str(unit["qi"][idx])

        # INTEGER ENCODING
        encoded_value = encoders[attr][raw_value]

        # DEBUG
        """print(
            f"{attr}: "
            f"{raw_value} -> {encoded_value}"
        )"""

        interval = scheme[idx]

        # avoid division by zero
        if interval <= 0:
            bucket = encoded_value
        else:
            bucket = int(encoded_value) // int(interval)

        mapped.append(str(bucket))

    return "|".join(mapped)

def merge_units(unit_list):

    merged_records = []

    merged_freq = Counter()

    unit_ids = set()

    for u in unit_list:

        merged_records.extend(u["records"])

        merged_freq.update(u["freq"])

        unit_ids.add(u["unit_id"])

    return {
        "records": merged_records,
        "freq": merged_freq,
        "unit_ids": unit_ids
    }

def check_condition_1(merged_unit):

    return len(merged_unit["unit_ids"]) > 1

def check_k_anonymity(merged_unit, k):

    return len(merged_unit["records"]) >= k

def check_l_diversity(
    merged_unit,
    l,
    mode="distinct",
    c=4
):

    if mode == "distinct":

        return len(
            merged_unit["freq"]
        ) >= l

    elif mode == "entropy":

        return check_entropy_l_diversity(
            merged_unit,
            l
        )

    elif mode == "recursive":

        return check_recursive_l_diversity(
            merged_unit,
            l,
            c
        )

    else:

        raise ValueError(
            f"Unknown mode: {mode}"
        )

def check_entropy_l_diversity(
    merged_unit,
    l
):
    """
    Entropy l-diversity

    H(EC) >= log2(l)
    """

    freq = merged_unit["freq"]

    total = sum(freq.values())

    entropy = 0.0

    for count in freq.values():

        p = count / total

        entropy -= p * math.log2(p)

    return entropy >= math.log2(l)

def check_recursive_l_diversity(
    merged_unit,
    l,
    c=4
):
    """
    Recursive (c,l)-diversity

    r1 < c * (rl + ... + rm)
    """

    freq = sorted(
        merged_unit["freq"].values(),
        reverse=True
    )

    if len(freq) < l:
        return False

    r1 = freq[0]

    tail_sum = sum(freq[l-1:])

    return r1 < c * tail_sum

def numerical_ncp(ec_records, attr, dataset):#riil numeric

    ec_values = [float(r[attr]) for r in ec_records]

    dataset_values = [float(r[attr]) for r in dataset]

    ec_min = min(ec_values)
    ec_max = max(ec_values)

    global_min = min(dataset_values)
    global_max = max(dataset_values)

    denominator = global_max - global_min

    if denominator == 0:
        return 0

    return (ec_max - ec_min) / denominator

def categorical_ncp(
    ec_records,
    attr,
    hierarchies
):

    raw_values = [
        str(r[attr])
        for r in ec_records
    ]

    # all identical -> no loss
    if len(set(raw_values)) == 1:
        return 0.0

    # find common generalized ancestor
    first_levels = hierarchies[attr][raw_values[0]]

    for level_idx in range(len(first_levels)):

        candidate = first_levels[level_idx]

        valid = True

        for v in raw_values:

            if hierarchies[attr][v][level_idx] != candidate:
                valid = False
                break

        if valid:

            leaf_count = count_leaves(
                attr,
                candidate,
                hierarchies
            )

            total_leaves = len(hierarchies[attr])

            return (
                (leaf_count - 1)
                / (total_leaves - 1)
            )

    return 1.0

def compute_ec_ncp(
    ec_records,
    scheme,
    qi_attrs,
    dataset,
    hierarchies,
    attribute_types
):

    total_ncp = 0

    for idx, attr in enumerate(qi_attrs):

        if attribute_types[attr] == "numeric":
            attr_ncp = numerical_ncp(
                ec_records,
                attr,
                dataset
            )
            
            
        else:

            attr_ncp = categorical_ncp(
                ec_records,
                attr,
                hierarchies
            )

        total_ncp += attr_ncp

    return total_ncp / len(qi_attrs)

def compute_gncp(
    valid_ecs,
    scheme,
    qi_attrs,
    dataset,
    hierarchies,
    attribute_types
):

    total_ncp = 0

    total_records = 0

    for ec in valid_ecs:

        ec_records = ec["records"]

        ec_ncp = compute_ec_ncp(
            ec_records,
            scheme,
            qi_attrs,
            dataset,
            hierarchies,
            attribute_types
        )

        total_ncp += ec_ncp * len(ec_records)

        total_records += len(ec_records)

    if total_records == 0:
        return float("inf")

    return total_ncp / total_records

def generalize_ec(merged_unit, scheme, qi_attrs, sa_attr, hierarchies):
    """Generalize QIDs using the framework's Hierarchy LCA operation."""
    records = merged_unit["records"]
    generalized = {}
    for attr in qi_attrs:
        values = list(dict.fromkeys(r[attr] for r in records))
        generalized[attr] = str(values[0] if len(values) == 1 else
                                hierarchies[attr].get_lowest_common_ancestor(values))
    return [dict(generalized, **{sa_attr: r[sa_attr], "_id": r["_id"]})
            for r in records]

def find_common_generalization(
    ec_records,
    attr,
    hierarchies
):
    """
    Find lowest common generalized value
    shared by all records in EC.
    """

    raw_values = [
        str(r[attr])
        for r in ec_records
    ]

    # hierarchy levels of first value
    first_levels = hierarchies[attr][raw_values[0]]

    # traverse hierarchy level-by-level
    for level_idx in range(len(first_levels)):

        candidate = first_levels[level_idx]

        valid = True

        for value in raw_values:

            levels = hierarchies[attr][value]

            if level_idx >= len(levels):

                valid = False
                break

            if levels[level_idx] != candidate:

                valid = False
                break

        if valid:
            return candidate

    return "*"

def count_leaves(attr, generalized_value, hierarchies):

    return sum(
        1
        for levels in hierarchies[attr].values()
        if generalized_value in levels
    )

