import pandas as pd
import numpy as np 
import os
import argparse
import sys
import pyarrow as pa
import pyarrow.parquet as pq
import time 
from tqdm import tqdm 
from glob import glob
import gc
import torch
from torch.utils.data import Dataset, DataLoader

import warnings
warnings.filterwarnings('ignore')

from source.models import DNN
from source.data_loaders import DNN_inference_loader
from source.ML_DL_utils import predict_DNN

## function to make and save predictions

def make_predictions(file_paths:list,loaded_dl_models:list,out_path:str,batch_size):
    """
    :params file_paths: Paths to the files you want to infer on
    :params loaded_dl_models: Loaded DL models which are going to be used for the prediction
    :params out_path: Path to save the predictions
    :params batch_size: batch size for the batched data loading for the predictions
    """
    # making schema to save predictions in parquet format
    schema = pa.schema([
            pa.field("file_id", pa.int16()),
            pa.field("compound_id", pa.string()),
            pa.field("smiles", pa.string()),
            pa.field("predicted_score", pa.float32()),
            pa.field("prediction_deviation", pa.float32()),
            ])

    ## setting up the writer
    writer = pq.ParquetWriter(
            out_path,
            schema,
            compression="zstd"
            )
    total_files = len(file_paths)
    st = time.time()
    for n, path in enumerate(file_paths):
        print(f"Predicting for {n+1}/{total_files}\tpath:{path}")
        fst = time.time()
        
        try:
            file = pd.read_parquet(path)
        except:
            print(f"Unable to read file: {path}")
            continue

        # print(file.shape)
        ## handelling invalid smiles which are MARKED BY 3 in the 0th FP
        file = file[file['fp_0'] !=3]
        ## resetting indexes to avoid any conflicts
        file.reset_index(drop=True,inplace=True)
        # file = file.head(100)
        
        ## Assigning X variable to make predictions on
        comp_ID = file.iloc[:,0].values
        smiles = file.iloc[:,1].values
        X = file.iloc[:,2:].values
    
        dataset = DNN_inference_loader(X)
        inference_loader = DataLoader(dataset,batch_size=batch_size, shuffle=False)
    
        predictions = []
        std_deviation = []
        for batch in inference_loader:
            preds,std = predict_DNN(loaded_dl_models,batch,device=device)
            predictions.append(preds)
            std_deviation.append(std)

        ## reshaping predictions and std_deviations
        predictions = np.concatenate(predictions)
        std_deviation = np.concatenate(std_deviation)
        ## filtering those where predictions are less than -8
        mask = predictions < -8

        ## getting values according to the mask only
        filtered_predictions = predictions[mask]
        filtered_std = std_deviation[mask]
        filtere_comp_id = comp_ID[mask]
        filtered_smiles = smiles[mask]

        ## writting outputs
        table = pa.Table.from_arrays(
                    [
                        pa.array([n+1] * len(filtere_comp_id), type=pa.int16()),
                        pa.array(filtere_comp_id, type=pa.string()),
                        pa.array(filtered_smiles, type=pa.string()),
                        pa.array(filtered_predictions, type=pa.float32()),
                        pa.array(filtered_std, type=pa.float32()),
                        ],schema=schema
                )
            
        writer.write_table(table)

        elapsed = time.time() - fst
        print(f"\nTime required to process file {n+1}: {time.strftime('%H:%M:%S', time.gmtime(elapsed))}")
    
        del file,comp_ID,smiles,X,dataset,inference_loader,preds,std,predictions,std_deviation,filtered_predictions,filtered_std,filtere_comp_id,filtered_smiles,table
        gc.collect()
        torch.cuda.empty_cache()
        # break
    writer.close()
    et = time.time()
    tt = et-st
    formatted_time = time.strftime("%H:%M:%S", time.gmtime(tt))
    print("\nPredictions from DNN Model complete in time: ",formatted_time)
    print(f"predictions saved at: ",out_path)
    
if __name__ == "__main__":
    # getting the input params
    parser = argparse.ArgumentParser(
    description="Makes prediction on the compound library where molecules with their features are saved in different small files")
    
    parser.add_argument("--project", required=True,
    help="A project name under which all outputs will be saved (Always remember)")
    
    parser.add_argument("--path", required=True,
    help="path to the compound library where .parquet files containing molecules and their features are stored")
    
    parser.add_argument("--iteration", type=int, default=1,choices=[1, 2],
    help="Number of iteration for the active learning (must be 1 or 2)")
    
    args = parser.parse_args()
    
    # getting the device name
    device = ('cuda' if torch.cuda.is_available() else 'cpu')
    print("using machine: ",device)
    BATCH_SIZE = 500000
    
    ## getting the list of file for which predictions ar to be done
    file_paths = glob(f"{args.path}/*.parquet")
    total_files = len(file_paths)
    if total_files==0:
        raise FileNotFoundError(f"No parquet file found at: {args.path}")
    else:
        print("Total files for prediction: ",total_files)
    
    ## directory to save the predictions
    PROJECT_DIR = f"./data/{str(args.project)}/iteration_{str(args.iteration)}"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    parquet_out_path = f"{PROJECT_DIR}/DL_Library_predictions.parquet"
    
    # ## getting the list of file for which predictions are to be done
    # file_paths = glob(f"{args.path}/*.parquet")
    # total_files = len(file_paths)
    # if total_files==0:
    #     raise FileNotFoundError(f"No parquet file found at: {args.path}")
    # else:
    #     print("Total files for prediction: ",total_files)

    try:
        dl_model_paths = glob(f"{PROJECT_DIR}/DL_Trained_models/DNN_Model*")
        if len(dl_model_paths) == 0:
            raise FileNotFoundError(f"No trained models found at: {PROJECT_DIR}/DL_Trained_models")
        else:
            loaded_DNN_weights = [torch.load(p,map_location=device) for p in dl_model_paths]
            
            model_1 = DNN()
            model_1.to(device)
            model_1.load_state_dict(loaded_DNN_weights[0])
            model_1.eval()
            model_2 = DNN()
            model_2.to(device)
            model_2.load_state_dict(loaded_DNN_weights[1])
            model_2.eval()
            model_3 = DNN()
            model_3.to(device)
            model_3.load_state_dict(loaded_DNN_weights[2])
            model_3.eval()
            model_4 = DNN()
            model_4.to(device)
            model_4.load_state_dict(loaded_DNN_weights[3])
            model_4.eval()
            model_5 = DNN()
            model_5.to(device)
            model_5.load_state_dict(loaded_DNN_weights[4])
            model_5.eval()
            LISTED_MODELS = [model_1,model_2,model_3,model_4,model_5]
            print(f"{len(LISTED_MODELS)} DL Models loaded successfully!...")
            
    except:
        raise RuntimeError("Unable to load trained ML models")
    
    make_predictions(
        file_paths=file_paths,
        loaded_dl_models=LISTED_MODELS,
        out_path=parquet_out_path,
        batch_size=BATCH_SIZE
    )
sys.exit()