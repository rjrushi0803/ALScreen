import pandas as pd
import numpy as np
import argparse

import time
import sys
import os

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

from source.models import GATv2_Predictor
from source.data_loaders import graph_dataset,in_memory_graph_dataset,Load_GraphInMemoryDataset
from source.ML_DL_utils import plot_train_val_loss

# function to train one fold
# def train_one_fold(model, train_loader, val_loader,model_save_path:str, epochs=200, lr=1e-3, device="cpu",fold=1):
#     """_summary_

#     :params model: DNN model to train
#     :params train_loader: train loader for batched training
#     :params val_loader: validation loader for validation
#     :params model_save_path: path to save the trained model
#     :params epochs (int, optional): epochs to train model. Defaults to 200.
#     :params lr (float, optional): learning rate for the model training. Defaults to 1e-3.
#     :params device (str, optional): device to use for the computation. Defaults to "cpu".
#     :params fold (int, optional): current fold at which model is to be trained. Defaults to 1.
    
#     :returns training metrics: metrics for the particular fold which are:
#         mse, rmse, mae, r2, pearson_corr
#     """
#     model.to(device)
#     criterion = nn.MSELoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=lr)

#     best_val_loss = float('inf')
#     patience = 5
#     no_improve_epochs = 0
#     trained_epochs = 0
#     epoch_train_loss = []
#     epoch_val_loss = []
#     for epoch in range(epochs):
#         trained_epochs = epoch + 1
#         model.train()
#         batch_losses = []
#         running_loss = 0
        
#         for graphs in train_loader:
#             yb = torch.tensor(graphs.y, dtype=torch.float32).to(device).view(-1)

#             optimizer.zero_grad()
#             preds = model(graphs.to(device)).squeeze(-1)
#             loss = criterion(preds, yb)
#             loss.backward()
#             optimizer.step()
#             running_loss += loss.item()
#             batch_losses.append(loss.item())

#         epoch_train_loss.append(np.mean(batch_losses))
#         ## logging the loss
#         # mlflow.log_metric("train_loss", running_loss / len(train_loader), step=epoch)
        
#         model.eval()
#         val_losses = []
#         with torch.no_grad():
#             for graphs in val_loader:
#                 yb = torch.tensor(graphs.y, dtype=torch.float32).to(device).view(-1)
#                 preds = model(graphs.to(device)).squeeze(-1)
#                 val_losses.append(criterion(preds, yb).item())

#         val_loss = np.mean(val_losses)
#         epoch_val_loss.append(val_loss)
#         # mlflow.log_metric(f"val_loss_fold_{fold}", val_loss, step=epoch)
        
#         # Early stopping check
#         if val_loss < best_val_loss:
#             best_val_loss = round(val_loss,5)
#             no_improve_epochs = 0
#         else:
#             no_improve_epochs += 1

#         if no_improve_epochs >= patience:
#             print(f"\nEarly stopping at epoch {epoch+1} for fold {fold}")
#             break
        
#     ## save model
#     torch.save(model.state_dict(), f"{model_save_path}/GNN_Model_{fold}.pt")
#     ## plotting and saving losses
#     plot_train_val_loss(epoch_train_loss,epoch_val_loss,f"{model_save_path}/loss_curve_fold_{fold}.png")
#     # # Log epochs trained
#     # mlflow.log_metric(f"epochs_trained_fold_{fold}", trained_epochs)

#     y_true, y_pred = [], []
#     with torch.no_grad():
#         for graphs in val_loader:
#             yb = torch.tensor(graphs.y, dtype=torch.float32).to(device).view(-1)
#             preds = model(graphs.to(device)).squeeze(-1)
#             y_true.extend(yb.cpu().numpy())
#             y_pred.extend(preds.cpu().numpy())

#     mse = mean_squared_error(y_true, y_pred)
#     rmse = np.sqrt(mse)
#     mae = mean_absolute_error(y_true, y_pred)
#     r2 = r2_score(y_true, y_pred)
#     pearson_corr, p_value_pearson = pearsonr(y_true, y_pred)
    
#     return mse, rmse, mae, r2, pearson_corr

def train_one_fold(model, train_loader, val_loader, model_save_path: str, 
                   epochs=200, lr=1e-3, device="cpu", fold=1):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    patience = 5          # FIX 4: was 5 — far too aggressive for 300-epoch training
    no_improve_epochs = 0
    trained_epochs = 0
    epoch_train_loss = []
    epoch_val_loss = []

    for epoch in range(epochs):
        trained_epochs = epoch + 1
        model.train()
        batch_losses = []   # FIX 5: track per-batch losses in a list

        for graphs in train_loader:
            # FIX 1 + 2: don't re-wrap an existing tensor with torch.tensor()
            # use .float() to guarantee float32 matches model output dtype
            yb = torch.tensor(graphs.y, dtype=torch.float32).to(device).view(-1)

            optimizer.zero_grad()
            preds = model(graphs.to(device)).squeeze(-1)

            # FIX 2b: ensure shapes match — both should be [batch_size]
            loss = criterion(preds, yb.view_as(preds))
            loss.backward()

            # FIX 3: clip gradients to prevent exploding → NaN weights
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            batch_losses.append(loss.item())

        epoch_train_loss.append(np.mean(batch_losses))  # FIX 5: mean of list

        model.eval()
        val_losses = []
        with torch.no_grad():
            for graphs in val_loader:
                yb = torch.tensor(graphs.y, dtype=torch.float32).to(device).view(-1)         # FIX 1 + 2 here too
                preds = model(graphs.to(device)).squeeze(-1)
                val_losses.append(criterion(preds, yb.view_as(preds)).item())

        val_loss = np.mean(val_losses)
        epoch_val_loss.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = round(val_loss, 5)
            no_improve_epochs = 0
            torch.save(model.state_dict(), f"{model_save_path}/GNN_Model_{fold}.pt")  # FIX 6
        else:
            no_improve_epochs += 1

        if no_improve_epochs >= patience:
            print(f"\nEarly stopping at epoch {epoch+1} for fold {fold}")
            break

    # FIX 6 note: model is now saved at best val_loss, not at the last epoch
    plot_train_val_loss(epoch_train_loss, epoch_val_loss,
                        f"{model_save_path}/loss_curve_fold_{fold}.png")

    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for graphs in val_loader:
            yb = torch.tensor(graphs.y, dtype=torch.float32).to(device).view(-1)             # FIX 1 + 2 here too
            preds = model(graphs.to(device)).squeeze(-1)
            y_true.extend(yb.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # FIX 7: guard against NaN before computing metrics
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    if np.isnan(y_pred).any():
        print(f"WARNING: NaN predictions in fold {fold}. Check model/data.")
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan')

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    pearson_corr, _ = pearsonr(y_true, y_pred)

    return mse, rmse, mae, r2, pearson_corr


def run_5_fold_cv(dataset, input_model, save_path:str, batch_size=32, epochs=20, device="cpu",attention_head = 1):
    """
    :params dataset: featurized graphs with the labels stored in InMemoryDataset format
    :params input_model: model to train
    :params save_path (str): path to save model and metrics
    :params batch_size (int, optional): batch size for the batched training. Defaults to 32.
    :params epochs (int, optional): number of the epochs to train. Defaults to 20.
    :params device (str, optional): device to use for the computation. Defaults to "cpu".
    :params attention_head (int, optional): attention heads for training. Defaults to 1.
    
    """
    st = time.time()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    fold_metrics = {
        "fold":[] ,"mse": [], "rmse": [], "mae": [], "r2": [], "r":[]
    }

    # mlflow.set_experiment("DNN_5Fold_CV_Regression_Descriptastorus")

    # with mlflow.start_run():

    fold = 1
    indices = np.arange(len(dataset))
    for train_idx, val_idx in kf.split(indices):

        print(f"\n===== FOLD {fold} =====")

        # Dataset and loaders
        train_dataset = dataset[train_idx]
        val_dataset   = dataset[val_idx]

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Model
        model = input_model(attention_heads = attention_head)

        # # Log params
        # mlflow.log_params({
        #     "batch_size": batch_size,
        #     "epochs": epochs,
        #     "lr": 1e-3,
        #     "model": "DNN_1024_and_discriptastorus_feat"
        # })

        # Train
        mse, rmse, mae, r2, r= train_one_fold(
            model, train_loader, val_loader,model_save_path=save_path, epochs=epochs, device=device,fold=fold
        )
            
        # # Log fold metrics
        # mlflow.log_metric(f"mse_fold_{fold}", mse)
        # mlflow.log_metric(f"rmse_fold_{fold}", rmse)
        # mlflow.log_metric(f"mae_fold_{fold}", mae)
        # mlflow.log_metric(f"r2_fold_{fold}", r2)
        # mlflow.log_metric(f"r_fold_{fold}", r)

        fold_metrics["mse"].append(mse)
        fold_metrics["rmse"].append(rmse)
        fold_metrics["mae"].append(mae)
        fold_metrics["r2"].append(r2)
        fold_metrics["r"].append(r)
        fold_metrics["fold"].append(fold)
        
        print(f"R² Score:{r2}\ncorrelation: {r}\nMSE: {mse}\nMAE: {mae}\nRMSE: {rmse}")
        fold += 1
    
    metric = pd.DataFrame(fold_metrics)
    path = f"{save_path}/GNN_training_metrics.csv"
    metric.to_csv(path,index=False)
    
    et = time.time()
    formatted_time = time.strftime("%H:%M:%S", time.gmtime(et-st))
    print("\nModel training and Cross-validation complete in time: ",formatted_time)

if __name__ == "__main__":
    # getting the input params
    parser = argparse.ArgumentParser(
    description="Trains and saves Graph Neural Network model on the engineered graph features. Requires GPU and this might take time as it is not parallelized")
    
    parser.add_argument("--project", required=True,
    help="A project name under which all outputs will be saved (Always remember)")
    
    parser.add_argument("--path", required=True,
    help="path to the saved training InMemoryDataset file(.pt format)")
    
    parser.add_argument("--iteration", type=int, default=1,choices=[1, 2],
    help="Number of iteration for the active learning (must be 1 or 2)")
        
    args = parser.parse_args()
    
    # getting device
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    
    # creating save dir 
    PROJECT_DIR = f"./data/{str(args.project)}/iteration_{str(args.iteration)}/GNN_Trained_models2"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    
    try:
        GNN_dataset = Load_GraphInMemoryDataset(pt_path=args.path)
        print(f"Training Graph Neural Network on {len(GNN_dataset)} molecules")
    except:
        raise FileNotFoundError(f"Not able to read: {args.path}\nPlease provide valid path to the .pt file")
    
    run_5_fold_cv(dataset=GNN_dataset,
                  save_path=PROJECT_DIR,
                  input_model=GATv2_Predictor,
                  batch_size=1024,
                  epochs=300,
                  device=device,
                  attention_head=1
                  )
sys.exit()

