import pandas as pd
import numpy as np 
import os
import sys
import argparse
import pyarrow as pa
import pyarrow.parquet as pq
import time
from glob import glob 
import torch

from source.ML_DL_utils import load_trained_ml_model, predict_ml

# device = ('cuda' if torch.cuda.is_available() else 'cpu')
# print("using machine: ",device)

## making and saving prdictions
def make_predictions(file_paths:list,loaded_ml_models:list,out_path:str,n_jobs):
    """
    :params file_paths: Paths to the files you want to infer on
    :params loaded_ml_models: Loaded ML models which are going to be used for the prediction
    :params out_path: Path to save the predictions
    :params n_jobs: Number of CPUs to utilize
    """
    ## making schema to save predictions in parquet format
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
        
        ## handelling invalid smiles which are MARKED BY 3 in the 0th FP
        file = file[file['fp_0'] !=3]
        ## resetting indexes to avoid any conflicts
        file.reset_index(drop=True,inplace=True)
        # file = file.head(100)
        
        ## Assigning X variable to make predictions on
        comp_ID = file.iloc[:,0].values
        smiles = file.iloc[:,1].values
        X = file.iloc[:,2:].values
    
        preds,std = predict_ml(model_list=loaded_ml_models,input=X,n_jobs=n_jobs)

        ## filtering those where predictions are less than -8
        mask = preds < -8

        ## getting values according to the mask only
        filtered_predictions = preds[mask]
        filtered_std = std[mask]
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
        # break
    writer.close()
    et = time.time()
    tt = et-st
    formatted_time = time.strftime("%H:%M:%S", time.gmtime(tt))
    print("\nPredictions from XGBoost Model complete in time: ",formatted_time)
    print("\nPredictions saved at: ",out_path)
    
if __name__=="__main__":
    
    # getting the input params
    parser = argparse.ArgumentParser(
    description="Makes prediction on the compound library where molecules with their features are saved in different small files")
    
    parser.add_argument("--project", required=True,
    help="A project name under which all outputs will be saved (Always remember)")
    
    parser.add_argument("--path", required=True,
    help="path to the compound library where .parquet files containing molecules and their features are stored")
    
    parser.add_argument("--iteration", type=int, default=1,choices=[1, 2],
    help="Number of iteration for the active learning (must be 1 or 2)")
    
    parser.add_argument("--n_jobs", type=int, default=32,
    help="Number of CPU workers to use (default: 32)")
    
    args = parser.parse_args()
    
    ## getting the list of file for which predictions are to be done
    file_paths = glob(f"{args.path}/*.parquet")
    total_files = len(file_paths)
    if total_files==0:
        raise FileNotFoundError(f"No parquet file found at: {args.path}")
    else:
        print("Total files for prediction: ",total_files)
    
    ## directory to save the predictions
    PROJECT_DIR = f"./data/{str(args.project)}/iteration_{str(args.iteration)}"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    parquet_out_path = f"{PROJECT_DIR}/ML_Library_predictions.parquet"
    
    try:
        ml_model_paths = glob(f"{PROJECT_DIR}/ML_Trained_models/*.joblib")
        if len(ml_model_paths) == 0:
            raise FileNotFoundError(f"No trained models found at: {PROJECT_DIR}/ML_Trained_models")
        else:
            loaded_ml_models = [load_trained_ml_model(i,args.n_jobs) for i in ml_model_paths]
            print(f"{len(loaded_ml_models)} ML Models loaded successfully!...")
    except:
        raise RuntimeError("Unable to load trained ML models")
    
    make_predictions(
        file_paths=file_paths,
        loaded_ml_models=loaded_ml_models,
        out_path=parquet_out_path,
        n_jobs=args.n_jobs
    )
    
sys.exit()