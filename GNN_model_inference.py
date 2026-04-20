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

class GraphInMemoryDataset(InMemoryDataset):
        def __init__(self, data_list):
            super().__init__(".")
            self.data, self.slices = self.collate(data_list)

# Multiprocessing for multiple files with the huge dataset ============================
def make_predictions(file_paths:list,loaded_model_list:list, NUM_WORKERS:int,result_save_dir:str):
    """ this function predicts the docking score for the given file path
    :params file_paths: Paths to the files you want to infer on
    :params loaded_model_list: List of the loaded GNN models which are going to be used for the prediction
    :params NUM_WORKERS: Number of CPU workers to be utilized
    :params result_save_dir: Directory to save the results
    """
    
    schema = pa.schema([
        pa.field("file_id", pa.int16()),                 # 1–100
        pa.field("compound_id", pa.string()),            # ZINC ID
        pa.field("smiles", pa.string()),                 # canonical SMILES
        pa.field("predicted_score", pa.float32()),       # model output
        pa.field("prediction_deviation", pa.float32()),  # uncertainty / std
        ])
    
    writer = pq.ParquetWriter(
        result_save_dir,
        schema,
        compression="zstd"
        )
    total_files = len(file_paths)
    st = time.time()
    for n, path in enumerate(file_paths):
        print(f"Predicting for {n+1}/{total_files}\tpath:{path}")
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
            # print(f"  Chunk {batch_idx+1}: {start} → {end}")
            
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
            graph_list = []
            for raw_output in raw_graph_list:
                graph_list.append(
                    Data(
                        x = torch.from_numpy(raw_output["x"]).float(),
                        edge_index=torch.from_numpy(raw_output["edge_index"]).long(),
                        edge_attr=torch.from_numpy(raw_output["edge_attr"]).float(),
                        smiles=raw_output["smiles"],
                        Comp_ID=raw_output["Comp_ID"]
                        )
                    )
            # create in memory dataset to save further 
            dataset = GraphInMemoryDataset(graph_list)
            
            ## making predictions on the dataset
            predicted_score,std = predict_GNN(loaded_model_list,dataset,batch_size=BATCH_SIZE, device=device)
            
            # filtering all values which are less than -8
            mask = predicted_score < -8
            filterd_id = np.array(dataset.Comp_ID)[mask]
            filterd_smiles = np.array(dataset.smiles)[mask]
            filterd_score = predicted_score[mask]
            filterd_std = std[mask]
            
            table = pa.Table.from_arrays(
                [
                    pa.array([n+1] * len(filterd_id), type=pa.int16()),
                    pa.array(filterd_id, type=pa.string()),
                    pa.array(filterd_smiles, type=pa.string()),
                    pa.array(filterd_score, type=pa.float32()),
                    pa.array(filterd_std, type=pa.float32()),
                    ],schema=schema
            )
            
            writer.write_table(table)
            
            # remove all unnecessory variables to save space 
            del graph_list, dataset, worker_args, predicted_score,std
            gc.collect()
            torch.cuda.empty_cache()
            # print(f"  Chunk {batch_idx+1}: Done")
            is_last = (batch_idx + 1) == total_batches
            if (batch_idx+1)%10==0 or is_last:
                print(f"  Chunk {batch_idx+1}/{total_batches}: {start} → {end}: : Done")
        
        print(f"{n+1}/{total_files} processed...")
        elapsed = time.time() - fst
        print(f"\nTime required to process file {n+1}: {time.strftime('%H:%M:%S', time.gmtime(elapsed))}")
        # break
    writer.close()
    elapsed = time.time() - st
    print(f"\nPredictions from DNN Model complete in time: {time.strftime('%H:%M:%S', time.gmtime(elapsed))}")
    print(f"predictions saved at: ",result_save_dir)
        
if __name__ == "__main__":
    
    # getting the input params
    parser = argparse.ArgumentParser(
    description="Makes prediction on the compound library where molecules with their IDs saved in different small files")
    
    parser.add_argument("--project", required=True,
    help="A project name under which all outputs will be saved (Always remember)")
    
    parser.add_argument("--path", required=True,
    help="path to the compound library where .txt files containing molecules and their IDs are stored")
    
    parser.add_argument("--iteration", type=int, default=1,choices=[1, 2],
    help="Number of iteration for the active learning (must be 1 or 2)")
    
    parser.add_argument("--n_jobs", type=int, default=32,
    help="Number of CPU workers to use (default: 32)")
    
    args = parser.parse_args()
    
    ## assigning device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using machine: ",device)
    
    PROJECT_DIR = f"./data/{str(args.project)}/iteration_{str(args.iteration)}"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    
    parquet_out_path = f"{PROJECT_DIR}/GNN_Library_predictions.parquet"
    
    ## getting the list of file for which predictions ar to be done
    file_paths = glob(f"{args.path}/*.txt")
    total_files = len(file_paths)
    if total_files==0:
        raise FileNotFoundError(f"No .txt file found at: {args.path}")
    else:
        print("Total files for prediction: ",total_files)
    
    # getting pretrained weight paths
    try:
        weights_paths = glob(f"{PROJECT_DIR}/GNN_Trained_models/*.pt")
        if len(weights_paths)==0:
            raise FileNotFoundError(f"No trained models found at: {PROJECT_DIR}/GNN_Trained_models")
        else:
            weights = [torch.load(p,map_location=device) for p in weights_paths]
    
            # loading all models one by one
            model_1 = GAT_predictor(attention_heads=1)
            model_1.to(device)
            model_1.load_state_dict(weights[0])
            model_1.eval()
            model_2 = GAT_predictor(attention_heads=1)
            model_2.to(device)
            model_2.load_state_dict(weights[1])
            model_2.eval()
            model_3 = GAT_predictor(attention_heads=1)
            model_3.to(device)
            model_3.load_state_dict(weights[2])
            model_3.eval()
            model_4 = GAT_predictor(attention_heads=1)
            model_4.to(device)
            model_4.load_state_dict(weights[3])
            model_4.eval()
            model_5 = GAT_predictor(attention_heads=1)
            model_5.to(device)
            model_5.load_state_dict(weights[4])
            model_5.eval()
            LISTED_MODELS = [model_1,model_2,model_3,model_4,model_5]
            print(f"{len(LISTED_MODELS)} GNN Models loaded successfully")
        
    except:
        raise RuntimeError("Unable to load trained ML models")
        
    make_predictions(
        file_paths=file_paths,
        loaded_model_list=LISTED_MODELS,
        NUM_WORKERS = args.n_jobs,
        result_save_dir=parquet_out_path
        )
    
    sys.exit()
