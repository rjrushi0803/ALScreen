from rdkit import Chem
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import torch
from torch_geometric.loader import DataLoader

from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from descriptastorus.descriptors import rdNormalizedDescriptors

import warnings
warnings.filterwarnings("ignore")

def get_chunk_params(n_jobs, total_rows):
    """ this function decides the batch_size and chunk_size provided n_jobs and total rows in the dataframe

    :params n_jobs: Number of cores you want to utilize
    :params total_rows: Number of rows in the dataframe
    
    :returns batch_size: Number of rows to process at a time
    :returns chunk_size: Number of items to assign to each worker
    """
    batch_size = min(150000, max(50000, total_rows // 5))
    chunk_size = max(500, min(2000, batch_size // (n_jobs * 2)))
    return batch_size, chunk_size

def feature_gen_worker():
    global fp_generator, desc_generator, desc_cols

    fp_generator = GetMorganGenerator(radius=2, fpSize=1024)
    desc_generator = rdNormalizedDescriptors.RDKit2DNormalized()
    desc_cols = [c[0] for c in desc_generator.columns]
    
def featurize_one(row):
    """
    :params row: (ID, smiles)
    :returns: [ID, smiles, *morgan_fp, *desc_features]
    """
    ID, smiles = row

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Morgan FP
        fp = list(fp_generator.GetFingerprint(mol))

        # Descriptastorus
        desc_out = desc_generator.process(smiles)
        if desc_out is None or desc_out[0] is False:
            return None
        desc = desc_out[1:]  # drop success flag

        return [ID, smiles, *fp, *desc]

    except Exception:
        return None

# function to load pretrained models
def load_trained_ml_model(path:str,n_jobs:int):
    """ 
    __args__:
    path: path to the pretrained ML model stored in .joblib format
    """
    if not os.path.exists(path):
        raise ValueError(f"{path} does not exists")
    else:
        model = joblib.load(path)
        model.set_params(n_jobs=n_jobs)
        return model
   
# function to make predictions using ML
def predict_ml(model_list:list,input,n_jobs:int):
    """
    :param model_list: list of pretrained and loded models
    :param input: molecule features to predict the docking score
    :param n_jobs: number of CPU workers to predict

    :returns avg_predictions: avrage of predictions from 5 different models
    :returns predictions_std: standard deviation of predictions from different models
    """
    ## getting the predictions from the model
    predictions = np.array([model.predict(input) for model in model_list])

    ## taking average of the all model predictions
    avg_predictions = np.mean(predictions,axis=0)

    ## getting the standard deviation in the predictions of the different models
    predictions_std = np.std(predictions,axis=0)

    return avg_predictions, predictions_std

# def plot_train_val_loss(train_loss, val_loss, save_path="loss_curve.png"):
#     """
#     Plot training and validation loss curves and save as a publication-grade PNG.
    
#     Parameters
#     ----------
#     train_loss : list or array
#         Training loss values per epoch
#     val_loss : list or array
#         Validation loss values per epoch
#     save_path : str
#         Path to save the .png file
#     """

#     epochs = range(1, len(train_loss) + 1)

#     plt.figure(figsize=(6, 4))  # journal-friendly size

#     plt.plot(epochs, train_loss, label="Training Loss")
#     plt.plot(epochs, val_loss, label="Validation Loss")

#     plt.xlabel("Epoch")
#     plt.ylabel("Loss")
#     plt.title("Training and Validation Loss")

#     plt.legend()
#     plt.grid(alpha=0.3)
#     plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=300)
#     plt.close()

## function to make predictions using DNN 
def predict_DNN(model_list:list,input,device =None):
    """
    :param model_list: list of pretrained and loaded models
    :param input: molecule features to predict the docking score

    :returns avg_predictions: average of predictions from 5 different models
    :returns predictions_std: standard deviation of predictions from different models
    """
    ## handeling device
    if not device:
        device = "cpu"
    ## getting the predictions from the model
    with torch.no_grad():
        predictions = torch.stack([model(input.to(device)) for model in model_list],dim=0)

    ## taking average of the all model predictions
    avg_predictions = torch.mean(predictions,axis=0)

    ## getting the standard deviation in the predictions of the different models
    predictions_std = torch.std(predictions,axis=0)

    return avg_predictions.detach().cpu().numpy(), predictions_std.detach().cpu().numpy()

## making function to make predictions from the GNN model
def predict_GNN(model_list:list,input_dataset,batch_size = 1024, device =None):
    """
    :param model_list: list of pretrained and loaded models
    :param input_dataset: PyG InMemoryDataset object

    :returns avg_predictions: average of predictions from 5 different models
    :returns predictions_std: standard deviation of predictions from different models
    """
    ## creating dataloader
    inference_loader = DataLoader(input_dataset, batch_size=batch_size,shuffle=False)
    ## handeling device
    if not device:
        device = "cpu"
    ## getting the predictions from the model
    all_means = []
    all_stds = []
    with torch.no_grad():
        for batch in inference_loader:
            batch = batch.to(device)
            batch_preds_list = []
            
            for model in model_list:
                out = model(batch)
                batch_preds_list.append(out)
        
            batch_stack = torch.stack(batch_preds_list, dim=0)
            batch_mean = torch.mean(batch_stack, dim=0)
            batch_std = torch.std(batch_stack, dim=0)
            
            all_means.append(batch_mean.cpu())
            all_stds.append(batch_std.cpu())
            
    ## taking average of the all model predictions
    avg_predictions = torch.cat(all_means, dim=0)

    ## getting the standard deviation in the predictions of the different models
    predictions_std = torch.cat(all_stds, dim=0)

    return avg_predictions.detach().cpu().numpy().flatten(), predictions_std.detach().cpu().numpy().flatten()


import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.ticker import MaxNLocator

def plot_train_val_loss(train_loss, val_loss, save_path="loss_curve.png"):
    """
    Plot training and validation loss curves.

    Parameters
    ----------
    train_loss : list or array  - per-epoch training loss (mean over batches)
    val_loss   : list or array  - per-epoch validation loss
    save_path  : str            - output .png path
    """
    train_loss = np.array(train_loss)
    val_loss   = np.array(val_loss)

    # --- Guard: use separate x-axes if lengths differ (e.g. early stopping edge case)
    train_epochs = np.arange(1, len(train_loss) + 1)
    val_epochs   = np.arange(1, len(val_loss)   + 1)

    # --- Find best validation epoch
    best_epoch = int(np.argmin(val_loss)) + 1      # 1-indexed
    best_val   = val_loss[best_epoch - 1]

    # ── Figure setup ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Main curves
    ax.plot(train_epochs, train_loss, color="#2563EB", linewidth=1.8,
            label="Training loss",   zorder=3)
    ax.plot(val_epochs,   val_loss,   color="#F97316", linewidth=1.8,
            label="Validation loss", zorder=3)

    # Best val epoch — vertical dashed line + annotated dot
    ax.axvline(best_epoch, color="#F97316", linestyle="--",
               linewidth=1.0, alpha=0.6, zorder=2)
    ax.scatter([best_epoch], [best_val], color="#F97316",
               s=60, zorder=5, label=f"Best val epoch {best_epoch} ({best_val:.4f})")

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE Loss", fontsize=11)
    ax.set_title("Training and Validation Loss", fontsize=12, fontweight="bold")

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Show y from 0 or just below the min — don't let matplotlib auto-zoom cut context
    y_min = min(train_loss.min(), val_loss.min())
    y_max = max(train_loss[:3].max(), val_loss[:3].max())   # use first 3 epochs for ceiling
    ax.set_ylim(bottom=max(0, y_min * 0.9), top=y_max * 1.05)

    ax.grid(True, alpha=0.25, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(fontsize=9, framealpha=0.9, loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)