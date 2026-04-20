# ALScreen

## About project

This is the AI-Powered virtual screening tool that uses active learning to screen compounds.
This tool is not fully automated but most of the parts are brought to the command line and user just have to execute the commands.
To execute all commands it requires CPU as well as GPU(built using RTX 4090 and CUDA Version: 12.2)

## Input preparation

To run this tool we need very few inputs which are as follows:
 - **Compound library to screen:** compound library should be stored inside a folder in .txt format and should have smiles and compound IDs inside it.(sample data is provided at- ALScreen/data/dummy_comp_lib/dummy_data.txt)

 - **Training data:** We need few sample to train AI models, training sample should be in .txt format and should have smiles, compound IDs and docking score. docking score can be a taken by docking training data to the target site using any docking algorithm but same algorithm should be used for further iterations as well.(sample data is provided at- ALScreen/data/dummy_train_data_2.txt)

## Installation

 - Clone codebase to your machine 
```sh
 git clone https://github.com/some_github_URL
 cd ALScreen
 ```
 - Create conda environment using .yml
```sh
 conda env create -f environment.yml
 conda activate ALScreen
 ```
 - Manually create conda env
 ```sh
 conda create -n ALScreen python==3.10
 conda activate ALScreen
 pip install -r requirements.txt
 ```

## **How to use the tool**

this tool works in 2 iterations and most tasks are done using command line. to get more information about any script user can do as shown in the following example
```sh
python get_hits.py -h
```

- ### **1) Iteration 1**

in this iteration tool will train different models to get most scoring as well as most uncertain molecules from the compound library.

- **1.1) generating feature for the compound library and storing it in .parquet format so that ML and DL model can predict for the library**

This is time and memory taking process as tool will process whole compound library. These features are stored and can be reused for further iteration as well as some other project as well.

```sh
nohup python -u get_ML_DL_features.py --project=<project_name> --in_dir=<Path/to/compounds_library> --n_jobs=<default=32> > ./logs/get_ML_DL_features.log 2>&1 &
```
- **1.2) generating features for the training data**

1. This will generate features for the training data on which predictive ML and DL models will be trained

```sh
nohup python -u ML_DL_featurize_training_data.py --project=<project_name> --path=<Path/to/training_data.txt> --n_jobs=<default=32> --iteration=1 > ./logs/get_train_data_features.log 2>&1 &
```


2. This will generate features for the training data on which predictive Graph Neural Network models will be trained

```sh
nohup python -u GNN_featurize_training_data.py --project=<project_name> --path=<Path/to/training_data.txt> --n_jobs=<default=32> --iteration=1 > ./logs/get_train_data_features.log 2>&1 &
```

- **1.3) As features for the training data have generated, below are the commands to train various models:**

1. Command to train ML model: This will train and save the model along with the training metrics.

```sh
nohup python -u train_5CV_ML_model.py --project=<project_name> --path=<Path/to/training_data.parquet> --iteration=1 --n_jobs=<default=32> > ./logs/train_ML_model.log 2>&1 &
```

2. Command to train DL model: This will train and save the model along with the training metrics and learning curve plots.

```sh
nohup python -u train_5CV_DL_model.py --project=<project_name> --path=<Path/to/training_data.parquet> --iteration=1 > ./logs/train_DL_model.log 2>&1 &
```

3. Command to train GNN model: This will train and save the model along with the training metrics and learning curve plots.

```sh
nohup python -u train_5CV_DL_model.py --project=<project_name> --path=<Path/to/training_data.pt> --iteration=1 > ./logs/train_GNN_model.log 2>&1 &
```

- **1.4) As models are trained, below are the commands to get predictions for the compounds library:**

1. Command to get predictions from the ML model: This will load trained ML models and save the predictions in .parquet file.

```sh
nohup python -u ML_model_inference.py --project=<project_name> --path=<Path/to/Compound_library_features> --iteration=1 --n_jobs=<default=32> > ./logs/ML_model_inference.log 2>&1 &
```

2. Command to get predictions from the DL model: This will load trained DL models and save the predictions in .parquet file.

```sh
nohup python -u DL_model_inference.py --project=<project_name> --path=<Path/to/Compound_library_features> --iteration=1 > ./logs/ML_model_inference.log 2>&1 &
```

3. Command to get predictions from the GNN model: This will load trained GNN models and save the predictions in .parquet file.
- This script takes input path of the folder where all compound files are stored in .txt

```sh
nohup python -u GNN_model_inference.py --project=<project_name> --path=<Path/to/Compound_library_features> --iteration=1 --n_jobs=<default=32> > ./logs/ML_model_inference.log 2>&1 &
```
- **1.5) Run following command to get the final hits**

- If iteration=1 this will give top molecules based on the the uncertainty score

```sh
nohup python -u get_hits.py --project=<project_name> --iteration=1 > ./logs/get_iteration_1_hits.log 2>&1 &
```