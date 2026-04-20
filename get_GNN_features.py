import pandas as pd 
import numpy as np 
import os
import sys
import pickle
import argparse
import time 
import torch
import gc
import pyarrow.parquet as pq
import pyarrow as pa
import pickle, struct, zstandard as zstd
import lmdb
import pickle
import struct
import zstandard as zstd
from tqdm import tqdm 

from glob import glob
import multiprocessing as mp

import torch.multiprocessing as tmp
tmp.set_sharing_strategy("file_system")

from torch_geometric.data import Data, InMemoryDataset

from rdkit import Chem

import warnings
warnings.filterwarnings("ignore")

from rdkit import RDLogger
RDLogger.DisableLog('rdApp.warning')   # suppress only warnings
# RDLogger.DisableLog('rdApp.error')   # suppress errors too
RDLogger.DisableLog('rdApp.info')    # suppress info

from source.graph_features import featurize_smile
from source.ML_DL_utils import get_chunk_params, predict_GNN
from source.models import GAT_predictor

mp.set_start_method("spawn", force=True)

# sys.exit()
## Chunk parallel processing function for the inference dataset
def process_smiles_chunk(args):
    ID_chunk, smiles_chunk = args
    graph_generator = featurize_smile()
    graphs = []

    for cid, smi in zip(ID_chunk, smiles_chunk):
        try:
            g = graph_generator.create_graph(
                smile=smi,
                Comp_ID=cid
            )
            if g is not None:
                graphs.append(g)
        except Exception:
            continue

    # if graphs:
    #     torch.save(graphs, save_path)
    
    return graphs

def save_chunked_pyg_to_lmdb_raw(
    raw_graph_list,
    env,
    start_idx=0,
    graphs_per_key=128,
    compression_level=5,
):
    compressor = zstd.ZstdCompressor(level=compression_level)

    total = len(raw_graph_list)
    current_idx = start_idx

    with env.begin(write=True) as txn:
        for i in range(0, total, graphs_per_key):
            batch = raw_graph_list[i:i + graphs_per_key]

            serialized = pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
            compressed = compressor.compress(serialized)

            key = f"{current_idx:010d}".encode()
            txn.put(key, compressed)

            current_idx += len(batch)

        txn.put(b"__len__", struct.pack("<Q", current_idx))

class GraphInMemoryDataset(InMemoryDataset):
        def __init__(self, data_list):
            super().__init__(".")
            self.data, self.slices = self.collate(data_list)
            


# Multiprocessing for multiple files with the huge dataset ============================
def make_predictions(file_paths:list,NUM_WORKERS:int,lmdb_path:str):
    """ this function predicts the docking score for the given file path
    :params file_paths: Paths to the files you want to infer on
    :params loaded_model_list: List of the loaded GNN models which are going to be used for the prediction
    :params NUM_WORKERS: Number of CPU workers to be utilized
    :params result_save_dir: Directory to save the results
    """
    
    # schema = pa.schema([
    #     pa.field("file_id", pa.int16()),                 # 1–100
    #     pa.field("compound_id", pa.string()),            # ZINC ID
    #     pa.field("smiles", pa.string()),                 # canonical SMILES
    #     pa.field("predicted_score", pa.float32()),       # model output
    #     pa.field("prediction_deviation", pa.float32()),  # uncertainty / std
    #     ])
    
    # writer = pq.ParquetWriter(
    #     result_save_dir,
    #     schema,
    #     compression="zstd"
    #     )
    
    env = lmdb.open(
        lmdb_path,
        map_size=int(1e12),
        subdir=True,
        readonly=False,
        meminit=False,
        map_async=True,
        writemap=True,
        )
    global_idx = 0
    total_files = len(file_paths)
    st = time.time()
    
    for n, path in enumerate(file_paths):
        print(f"Predicting for {n+1}/{total_files}\tpath:{path}")
        file_name = os.path.basename(path)
        fst = time.time()
        try:
            file = pd.read_csv(path,sep=" ", names=["smiles","ID"])
            file.drop_duplicates(inplace=True)
            file.reset_index(drop=True, inplace=True)
        except:
            print(f"Unable to read file: {path}")
            continue
        
        IDs = file['ID'].values
        smiles = file['smiles'].values
        total_smiles  = len(smiles)
        
        # getting Chunk and Batch size
        BATCH_SIZE,CHUNK_SIZE = get_chunk_params(NUM_WORKERS,total_smiles)
        BATCH_SIZE = min(BATCH_SIZE, 10_000)
        print("BATCH_SIZE:",BATCH_SIZE)
        # print("CHUNK_SIZE:",CHUNK_SIZE)
        # processing chunk_wise
        total_batches = len(range(0, total_smiles, BATCH_SIZE))
        for batch_idx, start in enumerate(range(0, total_smiles, BATCH_SIZE)):
            # decidinf starting and ending index
            end = min(start + BATCH_SIZE, total_smiles)
            print(f"  Chunk {batch_idx+1}: {start} → {end}")
            
            # making chunks 
            ids_chunk    = IDs[start:end]
            smiles_chunk = smiles[start:end]
            
            # making even smaller blocks to give it to the workers
            id_blocks     = np.array_split(ids_chunk.tolist(), NUM_WORKERS)
            smiles_blocks = np.array_split(smiles_chunk.tolist(), NUM_WORKERS)
            
            worker_args = [
                (ids_b, smi_b)
                for ids_b, smi_b in zip(id_blocks, smiles_blocks)
                if len(smi_b) > 0
            ]
            
            # parallel graph generation
            raw_graph_list = []
            with mp.Pool(processes=NUM_WORKERS) as pool:
                for sublist in pool.imap_unordered(
                    process_smiles_chunk,
                    worker_args,
                    chunksize=1,
                    # chunksize=CHUNK_SIZE,
                    ):
                    raw_graph_list.extend(sublist)
                
            
            # making graphs on the go
            # graph_list = []
            # for raw_output in raw_graph_list:
            #     graph_list.append(
            #         Data(
            #             x = torch.from_numpy(raw_output["x"]).float(),
            #             edge_index=torch.from_numpy(raw_output["edge_index"]).long(),
            #             edge_attr=torch.from_numpy(raw_output["edge_attr"]).float(),
            #             smiles=raw_output["smiles"],
            #             Comp_ID=raw_output["Comp_ID"]
            #             )
            #         )
            # # create in memory dataset to save further 
            # dataset = GraphInMemoryDataset(graph_list)
            
            save_chunked_pyg_to_lmdb_raw(
                raw_graph_list,
                env,
                start_idx=global_idx,
                graphs_per_key=128,
                )
            global_idx += len(raw_graph_list)
        
        env.sync()
        env.close()
        break
    
if __name__ == '__main__':
    
    ## hardcoding paths as of now
    lmdb_path = "/Computational4/anasuya/Rushikesh/ALScreen/data/graph_database/trail_lmdb"
    file_paths = glob("/Computational3/anasuya/ZINC20-ML_smiles/library_prepared/*.txt")
    #make_predictions(file_paths, lmdb_path, NUM_WORKERS=40)
    make_predictions(file_paths=file_paths,NUM_WORKERS=40,lmdb_path=lmdb_path)