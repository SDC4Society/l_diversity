from utils.types import AnonMethod
import os
import argparse
import numpy as np
import pandas as pd
from metrics import NCP, DM, CAVG

from algorithms import (
        k_anonymize,
        read_tree)
from datasets import get_dataset_params
from utils.data import read_raw, write_anon, write_comparison_anon, numberize_categories, plot_l_histogram, analyze_l_diversity

parser = argparse.ArgumentParser('K-Anonymize')
parser.add_argument('--method', type=str, default='mondrian',
                    help="K-Anonymity Method")
parser.add_argument('--k', type=int, default=2,
                    help="K-Anonymity or L-Diversity")
parser.add_argument('--dataset', type=str, default='adult',
                    help="Dataset to anonymize")
parser.add_argument(
    "--l",
    type=lambda s: [int(x) for x in s.split(",")],
    default=[2],
    help="Comma-separated l values. Example: --l 1,2,3,4"
)
parser.add_argument(
    "--type",
    type=str,
    default="distinct",
    choices=["distinct", "recursive", "entropy"],
    help="Type of l-diversity model."
)
parser.add_argument(
    '--qi',
    type=str,
    required=True,
    help='Comma-separated QI column indices. Example: 0,1,2'
)

parser.add_argument(
    '--sa',
    type=str,
    required=True,
    help='Comma-separated SA column indices. Example: 3 or 3,4'
)

parser.add_argument(
    '--size',
    type=int,
    required=True,
    default=100,
    help='Comma-separated SA column indices. Example: 3 or 3,4'
)
class Anonymizer:
    def __init__(self, args):
        self.size = args.size
        self.method = args.method
        assert self.method in [
            "mondrian",
            "topdown",
            "cluster",
            "l_distinct",
            "l_recursive",
            "l_entropy",
            "lcluster",
            "mondrian_ldiv",
            "classic_mondrian",
            "datafly"
        ]
        self.k = args.k
        self.l = args.current_l

        self.qi_index = [int(x) for x in args.qi.split(',')]
        self.sa_index = [int(x) for x in args.sa.split(',')]

        self.data_name = args.dataset
        self.csv_path = args.dataset+'.csv'

        # Data path
        self.path = os.path.join('data', args.dataset)  # trailing /

        # Dataset path
        self.data_path = os.path.join(self.path, self.csv_path)

        # Generalization hierarchies path
        self.gen_path = os.path.join(
            self.path,
            'hierarchies')  # trailing /

        # folder for all results
        res_folder = os.path.join(
            'results', 
            args.dataset, 
            self.method)

        # path for anonymized datasets
        self.anon_folder = res_folder  # trailing /
        
        os.makedirs(self.anon_folder, exist_ok=True)

    @staticmethod
    def detect_is_categorical(dataframe, qi_index, threshold=20):

        is_cat = []

        for idx in qi_index:

            col = dataframe.iloc[:, idx]

            if col.dtype == 'object':
                is_cat.append(True)

            elif col.nunique() <= threshold:
                is_cat.append(True)

            else:
                is_cat.append(False)

        return is_cat

    def anonymize(self):
        data = pd.read_csv(
            self.data_path,
            delimiter=';'
        ).head(self.size)
        ATT_NAMES = list(data.columns)
        
        QI_INDEX = self.qi_index
        SA_INDEX = self.sa_index
        #print(data.dtypes)
        #IS_CAT2 = self.detect_is_categorical(data, QI_INDEX)
        IS_CAT = {
            "age": False,
            "workclass": True,
            "marital-status": True,
            "occupation": True,
            "relationship": True,
            "race": True,
            "sex": True,
            "native-country": True,
            "education": True,
            "longitude": True,
            "latitude": True,
            "housing_median_age": False,
            "median_income": False,
            "median_house_value": False
        }
        IS_CAT = [
            IS_CAT[ATT_NAMES[qid]]
            for qid in QI_INDEX
        ]

        QI_NAMES = list(np.array(ATT_NAMES)[QI_INDEX])

        # IMPORTANT
        #IS_CAT = IS_CAT2
        print(IS_CAT)

        SA_var = [ATT_NAMES[i] for i in SA_INDEX]

        ATT_TREES = read_tree(
            self.gen_path,
            self.data_name,
            ATT_NAMES,
            QI_INDEX,
            IS_CAT,
            data
        )
        
        print("QI_INDEX:", QI_INDEX)
        print("IS_CAT:", IS_CAT)
        print("DATA_SIZE:", len(data))
        print("ATT_TREES length:", len(ATT_TREES))
        
        raw_data, header = read_raw(
            self.path,
            self.data_name,
            QI_INDEX,
            IS_CAT,
            data_size=self.size
        )

        print("\n=== QI Attributes ===")

        for pos, idx in enumerate(QI_INDEX):

            print(
                f"QI[{pos}] -> "
                f"Column {idx}: "
                f"{header[idx]} "
                f"(Categorical={IS_CAT[pos]})"
            )

        print("\n=== Attribute Trees ===")

        for pos, idx in enumerate(QI_INDEX):

            print(
                f"{header[idx]} "
                f"=> "
                f"{type(ATT_TREES[pos]).__name__}"
            )

        print("\nData Size:", len(data))

        anon_params = {
            "name" :self.method,
            "att_trees" :ATT_TREES,
            "value" :self.k,
            "qi_index" :QI_INDEX, 
            "sa_index" :SA_INDEX,
            "l": self.l
        }
        

        if self.method == AnonMethod.CLASSIC_MONDRIAN:
            mapping_dict,raw_data = numberize_categories(raw_data, QI_INDEX, SA_INDEX, IS_CAT2)
            anon_params.update({'mapping_dict': mapping_dict})
            anon_params.update({'is_cat': IS_CAT2})

        if self.method == AnonMethod.DATAFLY:
            anon_params.update({
                'qi_names': QI_NAMES,
                'csv_path': self.data_path,
                'data_name': self.data_name,
                'dgh_folder': self.gen_path,
                'res_folder': self.anon_folder})

        anon_params.update({'data': raw_data})

        print(f"Anonymize with {self.method}")
        anon_data, runtime = k_anonymize(anon_params)

        # Write anonymized table
        if anon_data is not None:
            nodes_count = write_anon(
                self.anon_folder, 
                anon_data, 
                header, 
                self.k, 
                self.data_name,';',self.l)
            
            nodes_count_comaprison = write_comparison_anon(
                path=self.anon_folder,
                raw_data=raw_data,
                anon_data=anon_data,
                header=header,
                qi_index=QI_INDEX,
                sa_index=SA_INDEX,
                k=self.k,
                dataset=self.data_name,
                delimiter=';',
                l=self.l
            )
            plot_l_histogram(
                anon_data,
                QI_INDEX,
                SA_INDEX,
                output_path=os.path.join(
                    self.anon_folder,
                    f"histogram_METHOD{self.method}_L{self.l}_K{self.k}.png"
                ),
                k=self.k,
                l=self.l
            )

            analyze_l_diversity(
                anon_data,
                QI_INDEX,
                SA_INDEX,
                output_csv=os.path.join(
                    self.anon_folder,
                    f"l_diversity_analysis_METHOD{self.method}_L{self.l}_K{self.k}.csv"
                ),
                output_violation_csv=os.path.join(
                    self.anon_folder,
                    f"l_diversity_violations_METHOD{self.method}_L{self.l}_K{self.k}.csv"
                )
            )
            

        if self.method == AnonMethod.CLASSIC_MONDRIAN:
            ncp_score, runtime = runtime
        else:
            # Normalized Certainty Penalty
            ncp = NCP(anon_data, QI_INDEX, ATT_TREES)
            ncp_score = ncp.compute_score()

        # Discernibility Metric

        raw_dm = DM(raw_data, QI_INDEX, self.k)
        raw_dm_score = raw_dm.compute_score()

        anon_dm = DM(anon_data, QI_INDEX, self.k)
        anon_dm_score = anon_dm.compute_score()

        # Average Equivalence Class

        raw_cavg = CAVG(raw_data, QI_INDEX, self.k)
        raw_cavg_score = raw_cavg.compute_score()

        anon_cavg = CAVG(anon_data, QI_INDEX, self.k)
        anon_cavg_score = anon_cavg.compute_score()

        print(f"NCP score (lower is better): {ncp_score:.3f}")
        print(f"CAVG score (near 1 is better): BEFORE: {raw_cavg_score:.3f} || AFTER: {anon_cavg_score:.3f}")
        print(f"DM score (lower is better): BEFORE: {raw_dm_score} || AFTER: {anon_dm_score}")
        print(f"Time execution: {runtime:.3f}s")

        return ncp_score, raw_cavg_score, anon_cavg_score, raw_dm_score, anon_dm_score,runtime

def main(args):

    summary = []

    for l_value in args.l:

        print("\n" + "=" * 70)
        print(f"Running experiment: l = {l_value}")
        print("=" * 70)

        args.current_l = l_value

        anonymizer = Anonymizer(args)

        (
            ncp,
            raw_cavg,
            anon_cavg,
            raw_dm,
            anon_dm,
            runtime
        ) = anonymizer.anonymize()

        summary.append({
            "Method": args.method,
            "Dataset": args.dataset,
            "Size": args.size,
            "K": args.k,
            "L": l_value,
            "NCP": round(ncp, 6),
            "CAVG": round(anon_cavg, 6),
            "DM": anon_dm,
            "Runtime(s)": round(runtime, 4)
        })

    summary_df = pd.DataFrame(summary)

    print("\n")
    print("=" * 70)
    print("SUMMARY OF ALL L VALUES")
    print("=" * 70)
    print(summary_df.to_string(index=False))

    summary_file = os.path.join(
        "results",
        args.dataset,
        args.method,
        f"summary_k{args.k}_l{args.l}_size{args.size}.csv"
    )

    summary_df.to_csv(summary_file, index=False)

    print(f"\nSummary saved to:\n{summary_file}")

"""def main(args):
    anonymizer = Anonymizer(args)
    anonymizer.anonymize()"""
    

if __name__ == '__main__':
    args = parser.parse_args()
    main(args)

    #python anonymize.py --method=l_recursive --k=10 --dataset=adult --l=2,3,4 --size=325 --qi=1,2,3,4,5,6,7,8 --sa=9
    