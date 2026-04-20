import os
import sys
import time
import argparse
import multiprocessing as mp
import pandas as pd
import numpy as np
from glob import glob
from tqdm import tqdm

import pyarrow as pa
import pyarrow.parquet as pq
from descriptastorus.descriptors import rdNormalizedDescriptors

import warnings
warnings.filterwarnings("ignore")

from source.ML_DL_utils import get_chunk_params,featurize_one,feature_gen_worker

def process_file(file_path, out_path,n_jobs=32):
    # fname = os.path.basename(file_path).replace(".txt", ".parquet")
    # out_path = os.path.join(out_dir, fname)

    # print(f"Processing: {fname}")

    df = pd.read_csv(file_path, sep=" ", names=["smiles","ID"])
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    # getting BATCH_SIZE and CHUNK_SIZE based on n_jobs
    BATCH_SIZE, CHUNK_SIZE = get_chunk_params(n_jobs=n_jobs,total_rows=df.shape[0])
    # print(BATCH_SIZE, CHUNK_SIZE)

    # Build schema once
    dummy_desc = rdNormalizedDescriptors.RDKit2DNormalized()
    desc_cols = [c[0] for c in dummy_desc.columns]

    schema = pa.schema(
        [("ID", pa.string()), ("smiles", pa.string())]
        + [(f"fp_{i}", pa.int8()) for i in range(1024)]
        + [(f"desc_{i}", pa.float32()) for i in range(len(desc_cols))]
    )

    writer = pq.ParquetWriter(out_path, schema, compression="zstd")

    n = len(df)

    with mp.Pool(processes=n_jobs, initializer=feature_gen_worker) as pool:
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            batch_rows = list(zip(df["ID"][start:end], df["smiles"][start:end]))

            results = list(pool.imap_unordered(featurize_one, batch_rows, chunksize=CHUNK_SIZE))
            results = [r for r in results if r is not None]

            if not results:
                continue

            cols = list(zip(*results))
            arrays = [pa.array(col) for col in cols]
            table = pa.Table.from_arrays(arrays, schema=schema)

            writer.write_table(table)

    writer.close()
    print(f"Saved: {out_path}")
    
if __name__ == "__main__":
    
    # getting the input params
    parser = argparse.ArgumentParser(
    description="Generates Morgan fingerprints + Descriptastorus features from SMILES and saves to Parquet")
    
    parser.add_argument("--project", required=True,
    help="A project name under which all outputs will be saved (Always remember)")
    
    parser.add_argument("--in_dir", required=True,
    help="Directory containing input .txt files with: SMILES, ID")
    
    parser.add_argument("--n_jobs", type=int, default=32,
    help="Number of CPU workers to use (default: 32)")
    
    args = parser.parse_args()
    
    # making project name directory inside data folder
    PROJECT_DIR = f"./data/{str(args.project)}/ML_DL_features"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    
    # getting list of files
    files = sorted(glob(f"{args.in_dir}/*.txt"))
    total = len(files)
    print(f"Generating Morgan fingerprints + Descriptastorus features for {total} files")
    
    st = time.time()
    fail = 0
    for n , file in enumerate(files):
        print(f"\nProcessing {n+1}/100 : {file}")
        fst = time.time()
        out_path = f"{PROJECT_DIR}/{os.path.basename(file).replace('.txt','.parquet')}"
        # # print(out_path)
        # # sys.exit()
        # process_file(
        #         file_path= file,
        #         out_path= out_path,
        #         n_jobs= args.n_jobs,
        #     )
        # tt = time.time() - fst
        # t_formated = time.strftime("%H:%M:%S", time.gmtime(tt))
        # print("Process complete in time: ",t_formated)
        # # except:
        # #     print(f"Failed to process: {file}")
        # #     fail += 1
        # #     continue
        # sys.exit()
        try:
            process_file(
                file_path= file,
                out_path= out_path,
                n_jobs= args.n_jobs,
            )
            tt = time.time() - fst
            t_formated = time.strftime("%H:%M:%S", time.gmtime(tt))
            print("Process complete in time: ",t_formated)
        except:
            print(f"Failed to process: {file}")
            fail += 1
            continue
        sys.exit()
    
    et = time.time() - st
    t_formated = time.strftime("%H:%M:%S", time.gmtime(et))
    print(f"\nProcessed {total-fail} files in time: ",t_formated)
    print(f"\nFeatures saved at : ",PROJECT_DIR)
    