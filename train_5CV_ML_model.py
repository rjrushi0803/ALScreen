"""This script is to train a ML model with 5 fold cross validation"""

import pandas as pd 
import numpy as np
import argparse
import time 
import joblib
import os
import sys
from scipy import stats

from xgboost import XGBRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, root_mean_squared_error

def train_5CV(X,Y,PARAMS:dict,Model_save_dir):
    """
    :params X: features for the molecules (FP 1024 + Descriptastorus Normalized descriptors)
    :params Y: Labels for the molecules
    :params PARAMS: Parameters for the model
    :params Model_save_dir: Directory to save the trained models
    """
    metrics = {"fold":[],"R2_Score":[],"corr": [], "MSE": [], "RMSE": []}

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold = 1
    st = time.time()
    for train_idx, valid_idx in kf.split(X):
    
        print(f"\n{'#'*5} Training Fold {fold} {'#'*5}")
    
        X_train, X_valid = X[train_idx], X[valid_idx]
        y_train, y_valid = Y[train_idx], Y[valid_idx]

        model = XGBRegressor(**PARAMS,
                            objective='reg:squarederror',
                            eval_metric='rmse')
        model.fit(
            X_train, y_train,
            eval_set=[(X_valid, y_valid)],
            verbose=False
        )
        y_pred = model.predict(X_valid)
        r2 = r2_score(y_valid, y_pred)
        mse = mean_squared_error(y_valid, y_pred)
        rmse = root_mean_squared_error(y_valid, y_pred)
        corr, p_val = stats.pearsonr(y_valid, y_pred)

        print(f"R² Score:{r2}\nMSE: {mse}\nRMSE: {rmse}\ncorrelation: {corr}")
        metrics['fold'].append(fold)
        metrics['R2_Score'].append(r2)
        metrics['MSE'].append(mse)
        metrics['RMSE'].append(rmse)
        metrics['corr'].append(corr)

        ## save model
        save_path = f"{Model_save_dir}/xgb_fold_{fold}.joblib"
        joblib.dump(model, save_path)
    
        fold += 1

    ## save metrics
    fold_metrics = pd.DataFrame(metrics)
    metric_path = f"{Model_save_dir}/xgb_training_metrics.csv"
    fold_metrics.to_csv(metric_path,index=False)
    et = time.time()
    tt = et-st
    formatted_time = time.strftime("%H:%M:%S", time.gmtime(tt))
    print("\nModel training and Cross-validation complete in time: ",formatted_time)
    
if __name__ == "__main__":
    # getting the input params
    parser = argparse.ArgumentParser(
    description="Trains and saves xgboost model on the Fingerprint 1024 and Normalized Descriptors. this might take more RAM and time as it is not parallelized")
    
    parser.add_argument("--project", required=True,
    help="A project name under which all outputs will be saved (Always remember)")
    
    parser.add_argument("--path", required=True,
    help="path to the training data file(.parquet format)")
    
    parser.add_argument("--iteration", type=int, default=1,choices=[1, 2],
    help="Number of iteration for the active learning (must be 1 or 2)")
    
    parser.add_argument("--n_jobs", type=int, default=32,
    help="Number of CPU workers to use (default: 32)")
    
    args = parser.parse_args()
    
    ## Parameters to train XGBoost can be tunned accordingly
    PARAMS = {'colsample_bytree': 0.7,
                    'gamma': 0.1,
                    'learning_rate': 0.15,
                    'max_depth': 4,
                    'min_child_weight': 1,
                    'n_estimators': 550,
                    'reg_alpha': 1,
                    'reg_lambda': 1,
                    'subsample': 0.7,
                    'tree_method':"hist",
                    'n_jobs':args.n_jobs
    }
    # making project name directory inside data folder
    PROJECT_DIR = f"./data/{str(args.project)}/iteration_{str(args.iteration)}/ML_Trained_models"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    
    try:
        data = pd.read_parquet(args.path)
        print(f"Training XGBoost regressor on {data.shape[0]} molecules")
        X = data.iloc[:,3:].values
        Y = data['docking_score'].values
    except:
        raise FileNotFoundError(f"Not able to read: {args.path}\nPlease provide valid path to the .parquet file")
    
    ## deleting the useless variables
    del data
    
    train_5CV(
            X=X,
            Y=Y,
            PARAMS=PARAMS,
            Model_save_dir=PROJECT_DIR
        )
sys.exit()