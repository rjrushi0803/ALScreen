import torch 
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torch.nn as nn
import torch.nn.functional as f
from torch_geometric.data import Data

from torch_geometric.nn import SAGEConv,GATConv,global_mean_pool,global_max_pool
from torch.nn import Linear, BatchNorm1d

class DNN(nn.Module):
    """_summary_: takes the input of 1024 morgan fingerprint and 217 rdkit fingerprint
    
    Args:
        x (torch.tensor): input feature vector of 1224

    """
    def __init__(self):
        super(DNN,self).__init__()
        # Fully connected NN
        #self.FC1 = nn.Linear(in_features=1241,out_features=3000) ## for 1024 FP and 217 rdkit features 
        self.FC1 = nn.Linear(in_features=1224,out_features=3000) ## for 1024 FP and 200 Descriptastorus features
        self.FC2 = nn.Linear(in_features=3000,out_features=3000)
        self.FC3 = nn.Linear(in_features=3000,out_features=3000)
        self.FC4 = nn.Linear(in_features=3000,out_features=3000)
        self.FC5 = nn.Linear(in_features=3000,out_features=3000)
        self.FC6 = nn.Linear(in_features=3000,out_features=3000)
        self.FC7 = nn.Linear(in_features=3000,out_features=500)
        self.FC_out = nn.Linear(in_features=500,out_features=1)
        
        ## Batch Norm Layers
        self.BN1 = nn.BatchNorm1d(3000)
        self.BN2 = nn.BatchNorm1d(3000)
        self.BN3 = nn.BatchNorm1d(3000)
        self.BN4 = nn.BatchNorm1d(3000)
        self.BN5 = nn.BatchNorm1d(3000)
        self.BN6 = nn.BatchNorm1d(3000)
        self.BN7 = nn.BatchNorm1d(500)

        
        ## dropouts
        self.dropout = nn.Dropout(0.5)
        ## Activation
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = F.relu(self.BN1(self.FC1(x)))
        x = F.relu(self.BN2(self.FC2(x)))
        x = F.relu(self.BN3(self.FC3(x)))
        x = self.dropout(x)
        x = F.relu(self.BN4(self.FC4(x)))
        x = F.relu(self.BN5(self.FC5(x)))
        x = F.relu(self.BN6(self.FC6(x)))
        x = F.relu(self.BN7(self.FC7(x)))
        out = self.FC_out(x)
        return out.squeeze(-1)                       ## regression output  

class DNN2(nn.Module):
    """_summary_: takes the input of 1024 morgan fingerprint and 217 rdkit fingerprint
    
    Args:
        x (torch.tensor): input feature vector of 1224

    """
    def __init__(self):
        super(DNN2,self).__init__()
        # Fully connected NN
        #self.FC1 = nn.Linear(in_features=1241,out_features=3000) ## for 1024 FP and 217 rdkit features 
        self.FC1 = nn.Linear(in_features=1224,out_features=3000) ## for 1024 FP and 200 Descriptastorus features
        self.FC8 = nn.Linear(in_features=3000,out_features=3000)
        self.FC2 = nn.Linear(in_features=3000,out_features=3000)
        self.FC3 = nn.Linear(in_features=3000,out_features=2500)
        self.FC4 = nn.Linear(in_features=2500,out_features=2000)
        self.FC5 = nn.Linear(in_features=2000,out_features=1500)
        self.FC6 = nn.Linear(in_features=1500,out_features=1000)
        self.FC7 = nn.Linear(in_features=1000,out_features=500)
        self.FC_out = nn.Linear(in_features=500,out_features=1)
        
        ## Batch Norm Layers
        self.BN1 = nn.BatchNorm1d(3000)
        self.BN2 = nn.BatchNorm1d(3000)
        self.BN8 = nn.BatchNorm1d(3000)
        self.BN3 = nn.BatchNorm1d(2500)
        self.BN4 = nn.BatchNorm1d(2000)
        self.BN5 = nn.BatchNorm1d(1500)
        self.BN6 = nn.BatchNorm1d(1000)
        self.BN7 = nn.BatchNorm1d(500)

        
        ## dropouts
        self.dropout = nn.Dropout(0.5)
        ## Activation
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = F.relu(self.BN1(self.FC1(x)))
        x = F.relu(self.BN8(self.FC8(x)))
        x = F.relu(self.BN2(self.FC2(x)))
        x = F.relu(self.BN3(self.FC3(x)))
        x = self.dropout(x)
        x = F.relu(self.BN4(self.FC4(x)))
        x = F.relu(self.BN5(self.FC5(x)))
        x = F.relu(self.BN6(self.FC6(x)))
        x = F.relu(self.BN7(self.FC7(x)))
        out = self.FC_out(x)
        return out.squeeze(-1)                       ## regression output  

## graph based model to predict the docking score

class GAT_predictor(nn.Module):
    """Graph based model to predict the docking score
    
    1. Inputs to initialize model
    :params graph_node_feats: number of feature at each node
    :params graph_edge_feats: number of features at each edge
    :params hidden_dim: number of hidden neurons at each layer
    :params attention_heads: Attention heads 
    
    2. Inputs to the forward function
    :params graph: graph in PyG Data format
    
    :returns x_out: graph level predictions
    
    """
    def __init__(self, graph_node_feats=77,graph_edge_feats = 6,hidden_dim=256,attention_heads = 1):
        super(GAT_predictor,self).__init__()
        
        ## GNN layers
        self.layer_1 = GATConv(in_channels=graph_node_feats, out_channels= hidden_dim,edge_dim=graph_edge_feats,heads=attention_heads)
        self.layer_2 = GATConv(in_channels=hidden_dim* attention_heads, out_channels= hidden_dim,edge_dim=graph_edge_feats,heads=attention_heads)
        self.layer_3 = GATConv(in_channels=hidden_dim*attention_heads , out_channels= hidden_dim,edge_dim=graph_edge_feats,heads=1,concat=False)
        self.out = Linear(in_features=hidden_dim,out_features=1)
        
        ## normalizations at each layer
        self.norm_l1 = BatchNorm1d(hidden_dim*attention_heads)
        self.norm_l2 = BatchNorm1d(hidden_dim*attention_heads)
        self.norm_l3 = BatchNorm1d(hidden_dim)
        
        ## Dropout
        self.dropout = nn.Dropout(p=0.3)
        
    def forward(self,graph:Data):
        nodes = graph.x
        edges = graph.edge_attr
        edge_index = graph.edge_index
        
        x= f.relu(self.norm_l1(self.layer_1(nodes,edge_index,edge_attr=edges)))
        x= f.relu(self.norm_l2(self.layer_2(x,edge_index,edge_attr=edges)))
        x = self.dropout(x)
        x= f.relu(self.norm_l3(self.layer_3(x,edge_index,edge_attr=edges)))
        x = global_mean_pool(x, graph.batch)
        x_out = self.out(x)
        return x_out
    
class GAT_predictor2(nn.Module):
    """Graph based model to predict the docking score
    
    1. Inputs to initialize model
    :params graph_node_feats: number of feature at each node
    :params graph_edge_feats: number of features at each edge
    :params hidden_dim: number of hidden neurons at each layer
    :params attention_heads: Attention heads 
    
    2. Inputs to the forward function
    :params graph: graph in PyG Data format
    
    :returns x_out: graph level predictions
    
    """
    def __init__(self, graph_node_feats=77,graph_edge_feats = 6,hidden_dim=256,attention_heads = 1):
        super(GAT_predictor2,self).__init__()
        
        ## GNN layers
        self.layer_1 = GATConv(in_channels=graph_node_feats, out_channels= hidden_dim,edge_dim=graph_edge_feats,heads=attention_heads)
        self.layer_2 = GATConv(in_channels=hidden_dim* attention_heads, out_channels= hidden_dim,edge_dim=graph_edge_feats,heads=attention_heads)
        self.layer_3 = GATConv(in_channels=hidden_dim*attention_heads , out_channels= hidden_dim,edge_dim=graph_edge_feats,heads=1,concat=False)
        self.layer_4 = SAGEConv(in_channels=hidden_dim, out_channels= hidden_dim)
        self.out = Linear(in_features=hidden_dim,out_features=1)
        
        ## normalizations at each layer
        self.norm_l1 = BatchNorm1d(hidden_dim*attention_heads)
        self.norm_l2 = BatchNorm1d(hidden_dim*attention_heads)
        self.norm_l3 = BatchNorm1d(hidden_dim)
        self.norm_l4 = BatchNorm1d(hidden_dim)
        
        ## Dropout
        self.dropout = nn.Dropout(p=0.3)
        
    def forward(self,graph:Data):
        nodes = graph.x
        edges = graph.edge_attr
        edge_index = graph.edge_index
        
        x= f.relu(self.norm_l1(self.layer_1(nodes,edge_index,edge_attr=edges)))
        x= f.relu(self.norm_l2(self.layer_2(x,edge_index,edge_attr=edges)))
        x = self.dropout(x)
        x= f.relu(self.norm_l3(self.layer_3(x,edge_index,edge_attr=edges)))
        x= f.relu(self.norm_l4(self.layer_4(x,edge_index)))
        x = global_mean_pool(x, graph.batch)
        x_out = self.out(x)
        return x_out

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool
from torch_geometric.data import Data
from torch.nn import Linear, LayerNorm


class GATv2_Predictor(nn.Module):
    """
    Improved GNN for docking score prediction.
    
    Key changes over GAT_predictor2:
      1. GATv2Conv  — fixes static attention problem (Brody et al., 2021)
      2. Residual connections — linear projections for skip-connections across layers
      3. LayerNorm  — more stable than BatchNorm for variable-size molecular graphs
      4. ELU        — avoids dying-neuron issue of ReLU in deep GAT stacks
      5. mean||max readout — retains both average and extreme structural signals
      6. Two-layer MLP head — deeper predictor on the graph-level embedding
      7. Dropout in two places — regularises both message-passing and final prediction
    
    :param graph_node_feats: node feature dimensionality (default 77)
    :param graph_edge_feats: edge feature dimensionality (default 6)
    :param hidden_dim: per-head output dimension (default 128)
    :param attention_heads: number of attention heads for layers 1 & 2 (default 4)
    :param dropout: dropout probability (default 0.3)
    """

    def __init__(
        self,
        graph_node_feats: int = 77,
        graph_edge_feats: int = 6,
        hidden_dim: int = 128,
        attention_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()

        concat_dim = hidden_dim * attention_heads  # 512 with defaults

        # --- Message-passing layers (GATv2Conv) ---
        # GATv2 applies W to the concatenation [x_i || x_j] before computing
        # attention, making the weight query-dependent (dynamic attention).
        # This fixes the rank-1 limitation of GATv1 that hurts expressivity.
        self.conv1 = GATv2Conv(
            in_channels=graph_node_feats,
            out_channels=hidden_dim,
            edge_dim=graph_edge_feats,
            heads=attention_heads,
            concat=True,
        )
        self.conv2 = GATv2Conv(
            in_channels=concat_dim,
            out_channels=hidden_dim,
            edge_dim=graph_edge_feats,
            heads=attention_heads,
            concat=True,
        )
        # Final layer collapses to hidden_dim via head-averaging (concat=False)
        self.conv3 = GATv2Conv(
            in_channels=concat_dim,
            out_channels=hidden_dim,
            edge_dim=graph_edge_feats,
            heads=attention_heads,
            concat=False,      # averages heads → output shape is (N, hidden_dim)
        )

        # --- Residual projections ---
        # Maps previous-layer dim to current-layer dim for the skip connection.
        # Linear with no bias is standard practice for residual projections.
        self.res_proj_1 = Linear(graph_node_feats, concat_dim, bias=False)
        self.res_proj_2 = Linear(concat_dim, concat_dim, bias=False)
        self.res_proj_3 = Linear(concat_dim, hidden_dim, bias=False)

        # --- Normalisation (LayerNorm per node, not across the batch) ---
        # BatchNorm1d can be noisy when batch sizes are small or graphs
        # have highly variable node counts — LayerNorm avoids this.
        self.norm1 = LayerNorm(concat_dim)
        self.norm2 = LayerNorm(concat_dim)
        self.norm3 = LayerNorm(hidden_dim)

        # --- Graph-level MLP predictor ---
        # mean||max pooling doubles the embedding dimension
        readout_dim = hidden_dim * 2
        self.mlp = nn.Sequential(
            Linear(readout_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(p=dropout),
            Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            Linear(hidden_dim // 2, 1),
        )

        self.dropout = nn.Dropout(p=dropout)
        self._init_weights()

    def _init_weights(self):
        """Kaiming init for Linear layers; standard for ELU networks."""
        for m in self.modules():
            if isinstance(m, Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, graph: Data) -> torch.Tensor:
        x          = graph.x
        edge_index = graph.edge_index
        edge_attr  = graph.edge_attr
        batch      = graph.batch

        # Layer 1 — GATv2 + residual + LayerNorm + ELU
        h = self.conv1(x, edge_index, edge_attr=edge_attr)
        h = self.norm1(h + self.res_proj_1(x))
        h = F.elu(h)

        # Layer 2 — GATv2 + residual + LayerNorm + ELU + dropout
        h2 = self.conv2(h, edge_index, edge_attr=edge_attr)
        h2 = self.norm2(h2 + self.res_proj_2(h))
        h2 = F.elu(h2)
        h2 = self.dropout(h2)

        # Layer 3 — GATv2 (head-averaged) + residual + LayerNorm + ELU
        h3 = self.conv3(h2, edge_index, edge_attr=edge_attr)
        h3 = self.norm3(h3 + self.res_proj_3(h2))
        h3 = F.elu(h3)

        # Readout: concatenate mean and max pooling across nodes
        # mean captures average chemical environment; max retains extremal signals
        g_mean = global_mean_pool(h3, batch)
        g_max  = global_max_pool(h3, batch)
        g      = torch.cat([g_mean, g_max], dim=-1)  # (B, hidden_dim * 2)

        return self.mlp(g)