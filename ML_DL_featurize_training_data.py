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
#from get_ML_DL_features import process_file

def silent_worker_init():
    """
    Worker initializer that suppresses descriptastorus verbose output.
    This runs once per worker process.
    """
    import logging
    logging.getLogger('descriptastorus').setLevel(logging.CRITICAL)
    
    # Redirect stdout/stderr to devnull to catch any print statements
    sys.stdout = open(os.devnull, 'w')
    sys.stderr = open(os.devnull, 'w')
    
    feature_gen_worker()

def process_file(file_path, out_path,n_jobs=32):
    # fname = os.path.basename(file_path).replace(".txt", ".parquet")
    # out_path = os.path.join(out_dir, fname)

    # print(f"Processing: {fname}")

    df = pd.read_csv(file_path, sep=" ", names=["smiles","ID","docking_score"])
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    print(f"Generating features for {df.shape[0]} molecules")
    # getting BATCH_SIZE and CHUNK_SIZE based on n_jobs
    BATCH_SIZE, CHUNK_SIZE = get_chunk_params(n_jobs=n_jobs,total_rows=df.shape[0])
    # print(BATCH_SIZE, CHUNK_SIZE)

    # Build schema once
    import logging
    logging.getLogger('descriptastorus').setLevel(logging.CRITICAL)
    dummy_desc = rdNormalizedDescriptors.RDKit2DNormalized()
    desc_cols = [c[0] for c in dummy_desc.columns]

    schema = pa.schema(
        [("ID", pa.string()), ("smiles", pa.string()),("docking_score", pa.float32())]
        + [(f"fp_{i}", pa.int8()) for i in range(1024)]
        + [(f"desc_{i}", pa.float32()) for i in range(len(desc_cols))]
    )

    writer = pq.ParquetWriter(out_path, schema, compression="zstd")

    n = len(df)

    with mp.Pool(processes=n_jobs, initializer=silent_worker_init) as pool:
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            chunk_df = df.iloc[start:end]
            batch_rows = list(zip(chunk_df["ID"], chunk_df["smiles"]))

            results = list(pool.imap_unordered(featurize_one, batch_rows, chunksize=CHUNK_SIZE))
            results = [r for r in results if r is not None]

            if not results:
                continue
            
            ## adding docking score before writing
            result_ids = [r[0] for r in results]
            
            chunk_score_map = dict(zip(chunk_df["ID"], chunk_df["docking_score"]))
            docking_scores = np.array(
                [chunk_score_map[i] for i in result_ids],
                dtype=np.float32
                )
            
            # docking_scores = (
            #     chunk_df[["ID", "docking_score"]]
            #     .set_index("ID")
            #     .loc[result_ids]
            #     .values
            #     .astype("float32")
            #     .flatten()
            # )

            cols = list(zip(*results))
            arrays = [
                pa.array(cols[0]),
                pa.array(cols[1]),
                pa.array(docking_scores),
            ] + [pa.array(col) for col in cols[2:]]
            table = pa.Table.from_arrays(arrays, schema=schema)

            writer.write_table(table)

if __name__ == "__main__":
    
    # getting the arguments from the user
    parser = argparse.ArgumentParser(
        description= "this file generates features for the training data and stores it in parquet format under the project directory, Takes training data path as input"
        )
    
    parser.add_argument("--project", required=True,
    help="A project name under which all outputs will be saved (Always remember)")
    
    parser.add_argument("--path", required=True,
    help="path to the training data file in .txt format with: smiles,ID,docking_score")
    
    parser.add_argument("--n_jobs", type=int, default=32,
    help="Number of CPU workers to use (default: 32)")
    
    parser.add_argument("--iteration", type=int, default=1,choices=[1, 2],
    help="Number of iteration for the active learning (must be 1 or 2)")
    
    args = parser.parse_args()
    
    # making project name directory inside data folder
    PROJECT_DIR = f"./data/{str(args.project)}"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    
    try:
        st = time.time()
        SAVE_DIR = f"./{PROJECT_DIR}/iteration_{args.iteration}/training_data/"
        os.makedirs(SAVE_DIR, exist_ok=True)    
        file_name = os.path.basename(args.path).replace('.txt','.parquet')
        out_path = f"{SAVE_DIR}/{file_name}"
        
        process_file(
            file_path= args.path,
            out_path= out_path,
            n_jobs= args.n_jobs,
        )
        tt = time.time() - st
        t_formated = time.strftime("%H:%M:%S", time.gmtime(tt))
        print("Process complete in time: ",t_formated)
        print(f"ML Features saved at: {out_path}")
    except:
        print(f"Failed to process: {args.path}")
    sys.exit()