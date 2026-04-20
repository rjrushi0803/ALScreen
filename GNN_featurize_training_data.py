import pandas as pd 
import numpy as np 
import os
import sys
from tqdm import tqdm 
import time 
import torch
import argparse

from glob import glob
import multiprocessing as mp

import torch.multiprocessing as tmp
tmp.set_sharing_strategy("file_system")

from torch_geometric.data import Data
from torch_geometric.data import InMemoryDataset

# Suppress RDKit deprecation warnings
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from rdkit import Chem
# Disable RDKit deprecation logging
Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from source.graph_features import featurize_smile
from source.ML_DL_utils import get_chunk_params

warnings.filterwarnings("ignore")

## function to process chunks
# def process_smiles_chunk(args):
#     ID_chunk, smiles_chunk, docking_score = args
#     graph_generator = featurize_smile()
#     graphs = []

#     for cid, smi, ds in zip(ID_chunk, smiles_chunk,docking_score):
#         try:
#             g = graph_generator.create_graph(
#                 Comp_ID=cid,
#                 smile=smi,
#                 label=ds
#             )
#             if g is not None:
#                 graphs.append(g)
#         except Exception:
#             continue

#     # if graphs:
#     #     torch.save(graphs, save_path)
    
#     return graphs

def process_smiles_chunk(args):
    ID_chunk, smiles_chunk, docking_score = args
    graph_generator = featurize_smile()
    graphs = []

    for cid, smi, ds in zip(ID_chunk, smiles_chunk, docking_score):
        try:
            g = graph_generator.create_graph(
                Comp_ID=cid,
                smile=smi,
                label=ds
            )
            if g is not None:
                # Force-convert every value to numpy/python before returning
                # This prevents torch mmap serialization across process boundary
                clean_g = {}
                for k, v in g.items():
                    if isinstance(v, torch.Tensor):
                        clean_g[k] = v.detach().cpu().numpy()
                    else:
                        clean_g[k] = v
                graphs.append(clean_g)
        except Exception:
            continue

    return graphs

## Defining dataset class
class GraphInMemoryDataset(InMemoryDataset):
        def __init__(self, data_list):
            super().__init__(".")
            self.data, self.slices = self.collate(data_list)

## main function to get the features
def main(data_path:str,NUM_WORKERS:int,feature_save_dir:str):
    """Function to get the features for the training data

    :params data_path (str): path to the training data in format 
    :params NUM_WORKERS (int): _description_
    :params feature_save_dir (str): _description_
    """
    try:
        print(f"Reading data from: {data_path}")
        df = pd.read_csv(data_path, sep=",", names=["smiles","ID","docking_score"])
        # df = pd.read_csv(data_path, sep=" ", names=["smiles","ID","docking_score"])
        base_n = os.path.splitext(os.path.basename(data_path))[0]
        print(f"✓ Data loaded. Original rows: {len(df)}")
        df.drop_duplicates(inplace=True)
        # df = df[df['fp_0'] != 3]
        df.dropna(subset='docking_score',inplace=True)
        df.reset_index(drop=True, inplace=True)
        print(f"✓ Data cleaned. Final rows: {len(df)}")
        
        IDs = df['ID'].values
        smiles = df['smiles'].values
        docking_socre = df['docking_score'].values
        total_smiles  = len(smiles)
    except Exception as e:
        print(f"ERROR: Failed to read data from {data_path}")
        print(f"Error details: {type(e).__name__}: {str(e)}")
        raise
    
    ## getting the CHUNK_SIZE based on NUM_WORKERS
    BATCH_SIZE, CHUNK_SIZE = get_chunk_params(n_jobs=NUM_WORKERS,total_rows=len(IDs))
    print(f"Processing parameters:")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Chunk size: {CHUNK_SIZE}")
    print(f"   Total SMILES to process: {total_smiles}\n")
    
    # processing chunk_wise
    st = time.time()
    print("Starting feature generation...\n")
    for chunk_idx, start in enumerate(range(0, total_smiles, BATCH_SIZE)):
        # deciding starting and ending index
        end = min(start + BATCH_SIZE, total_smiles)
        print(f"  Processing Chunk {chunk_idx+1}: {start} → {end}")
            
        # making chunks 
        ids_chunk    = IDs[start:end]
        smiles_chunk = smiles[start:end]
        docking_socre_chunk = docking_socre[start:end]
            
        # making even smaller blocks to give it to the workers
        id_blocks     = np.array_split(ids_chunk.tolist(), NUM_WORKERS)
        smiles_blocks = np.array_split(smiles_chunk.tolist(), NUM_WORKERS)
        docking_socre_blocks = np.array_split(docking_socre_chunk.tolist(), NUM_WORKERS)
            
        worker_args = [
            (ids_b, smi_b,ds_b)
            for ids_b, smi_b, ds_b in zip(id_blocks, smiles_blocks,docking_socre_blocks)
            if len(smi_b) > 0
        ]
            
        # parallel graph generation
        raw_graph_list = []
        # with mp.Pool(processes=NUM_WORKERS,maxtasksperchild=1) as pool:
        with mp.Pool(processes=NUM_WORKERS) as pool:
            for sublist in pool.imap_unordered(
                process_smiles_chunk,
                worker_args,
                chunksize=CHUNK_SIZE,
                # chunksize=1,
                ):
                raw_graph_list.extend(sublist)
                
        # # flattening the worker wise results
        # graph_list = [g for sub in results for g in sub]
            
        # # remove unnecessory variables to save space 
        # del results
            
        # making graphs on the go
        graph_list = []
        for raw_output in raw_graph_list:
            # print(raw_output)
            graph_list.append(
                Data(
                    x = torch.from_numpy(raw_output["x"]).float(),
                    y = raw_output["y"],
                    edge_index=torch.from_numpy(raw_output["edge_index"]).long(),
                    edge_attr=torch.from_numpy(raw_output["edge_attr"]).float(),
                    smiles=raw_output["smiles"],
                    Comp_ID=raw_output["Comp_ID"]
                    )
                )
        # create in memory dataset to save further 
        dataset = GraphInMemoryDataset(graph_list)
        
        save_file_name = f"{feature_save_dir}/{base_n}_GNN_features{chunk_idx}.pt"
        # print("path to save: ",save_file_name)
        torch.save(
            (dataset.data, dataset.slices),
            save_file_name
            )
        et = time.time()
        t_formated = time.strftime("%H:%M:%S", time.gmtime(et-st))
        print(f"  ✓ Chunk {chunk_idx+1} complete. Features saved to: {save_file_name}")
        print(f"Elapsed time: {t_formated}\n")
        
if __name__=="__main__":
    
    #getting the input from the user
    parser = argparse.ArgumentParser(
        description= "this file generates features for the training data and stores it as InMemoryDataset in .pt format under the project directory, Takes training data path as input"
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
    
    print(f"\n=== GNN Feature Generation Started ===")
    print(f"Project: {args.project}")
    print(f"Data path: {args.path}")
    print(f"Workers: {args.n_jobs}")
    print(f"Iteration: {args.iteration}")
    print(f"================================================\n")
    
    # making the project dir
    PROJECT_DIR = f"./data/{str(args.project)}"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    
    # making save path
    SAVE_DIR = f"./{PROJECT_DIR}/iteration_{args.iteration}/training_data/"
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    try:
        # input file to read
        main(
            data_path=args.path,
            NUM_WORKERS=args.n_jobs,
            feature_save_dir=SAVE_DIR
        )
        print(f"\n=== GNN Feature Generation Completed Successfully ===")
    except Exception as e:
        print(f"\n=== ERROR: GNN Feature Generation Failed ===")
        print(f"Error: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)