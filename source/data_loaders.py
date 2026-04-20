"""This scrip contains the dataloader class for the project"""

import pandas as pd
#import cudf
import numpy as np 
import torch 
from torch.utils.data import Dataset
from torch_geometric.data import InMemoryDataset
import pickle

class FP_rdkit_feat_dataset(Dataset):
    """
    Dataset for molecular fingerprints.
    X: numpy array of shape (N, 1024fp + 217 rdkit feat)
    y: numpy array of shape (N,)
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    
## dataset to load data
from glob import glob
class graph_dataset(Dataset):
    def __init__(self,graph_list:list):
        """Takes input a list of path of graphs which are stored in pickle format and returns graph in PyG Data object format
        
        :param graph_folder: list of path of graphs which are stored in pickle format
        :returns graph: PyG Data object
        """
        self.graph_list = graph_list
        #self.all_graphs = glob(f"{self.graph_folder}/*.pkl")
    def __len__(self):
        return len(self.graph_list)
    def __getitem__(self, idx):
        try:
            with open(self.graph_list[idx],'rb') as f:
                graph = pickle.load(f)
            return graph
        except:
            raise ValueError(f"Invalid entry at {idx} ! Provide valid pickle file which contains PyG Data object")
        
class in_memory_graph_dataset(InMemoryDataset):
    def __init__(self, graph_paths: list, root=None, transform=None, pre_transform=None):
        self.graph_paths = graph_paths
        super().__init__(root, transform, pre_transform)
        # Load data immediately
        self.data, self.slices = self.process_data()

    def process_data(self):
        data_list = []
        print("Converting pickles to PyG InMemory format...")
        for path in self.graph_paths:
            with open(path, 'rb') as f:
                data_list.append(pickle.load(f))

        # This collapses thousands of small graphs into one big optimized tensor
        return self.collate(data_list)

class Load_GraphInMemoryDataset(InMemoryDataset):
    def __init__(self, pt_path):
        """
        :params pt_path: Path to the saved InMemoryDataset in .pt format
        """
        super().__init__(".")
        self.data, self.slices = torch.load(pt_path)

class DNN_inference_loader(Dataset):
    """
    Dataset for molecular fingerprints.
    X: numpy array of shape (N, 1226)
    """
    def __init__(self, input):
        self.input = torch.tensor(input, dtype=torch.float32)

    def __len__(self):
        return len(self.input)

    def __getitem__(self, idx):
        return self.input[idx]