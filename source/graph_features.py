import numpy as np 
import torch 
from rdkit import Chem
from torch_geometric.data import Data

from rdkit import RDLogger
RDLogger.DisableLog('rdApp.warning')   # suppress only warnings
# RDLogger.DisableLog('rdApp.error')   # suppress errors too
RDLogger.DisableLog('rdApp.info')    # suppress info

## predefining allowed values
# list of allowed atom symbols
allowed_atoms_symbols = ['C','N','O','S','F','Si','P','Cl','Br','Mg','Na','Ca','Fe','As','Al','I','B','V','K','Tl','Yb','Sb','Sn',
                 'Ag','Pd','Co','Se','Ti','Zn','H','Li','Ge','Cu','Au','Ni','Cd','In','Mn','Zr','Cr','Pt','Hg','Pb','Unknown']

# list of possible atoms
possible_atom_list = ['C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Mg', 'Na','Br', 'Fe',
                      'Ca', 'Cu','Mc', 'Pd', 'Pb', 'K', 'I', 'Al', 'Ni', 'Mn']

# other possibilities in the feature lists
possible_numH_list = [0, 1, 2, 3, 4]

possible_valence_list = [0, 1, 2, 3, 4, 5, 6]

possible_implicit_valnce_list = [0, 1, 2, 3, 4, 5, 6]

possible_formal_charge_list = [-3, -2, -1, 0, 1, 2, 3]

# list of possible hybridization
possible_hybridization_list = [
    Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2
]

# list of possible bond types
possible_bond_type_list = [Chem.rdchem.BondType.SINGLE,Chem.rdchem.BondType.DOUBLE,
                           Chem.rdchem.BondType.TRIPLE,Chem.rdchem.BondType.AROMATIC]

## function when unknown element is not allowed
def one_hot_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception(f"input {x} not in allowable set {allowable_set}:")
    return list(map(lambda s: x == s, allowable_set))

## function when unknown element is allowed
def one_hot_encoding_unk(x, allowable_set):
    """encodes the input from the allowed_set 
    if x is not the part of allowed_set it returns the 'Unknown(last element of the allowed_set)'"""
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))

## class for featurizing smiles

class featurize_smile():
    """
    This class generates the atomic lavel features for the smiles and generate graph
    
    :param smiles: smiles string which you want to featurize
    :returns feature_graph: PyG graph object"""
    def __init__(self):
        pass
    
    def get_atom_chirality(self,atom):
        """ calculates the chirality of the provided atom 
        
        :param atom: atom from the rdkit mol object
        :returns chirality: array of 3 where it tells R or S and is chirality possible
        
        """
        chirality = [False, False] ## Default
        if atom.HasProp('_CIPCode'):
            cip = atom.GetProp('_CIPCode')
            if cip in ('R', 'S'):
                chirality = [cip == 'R', cip == 'S']
        is_chiral_possible = atom.HasProp('_ChiralityPossible')
        chirality + [is_chiral_possible]
        return chirality

    def get_node_features(self, mol):
        """
        following atom features are calculated
        1. Atom symbols (44)
        2. Atom degree (11)
        3. Implicit valance (7)
        4. formal charge (scaler: 1)
        5. Radical Electrons (scaler: 1)
        6. Hybridization (5)
        7. Aromaticity (scaler:1)
        8. Total Hydrogens (5)
        9. Chirality 
        
        :param mol: rdkit mol object of a smile
        :returns node_features: each atom as a node and its features
        """
        all_atom_feats = []
        for atom in mol.GetAtoms():
            atom_feat = one_hot_encoding_unk(atom,allowed_atoms_symbols)+\
                one_hot_encoding_unk(atom.GetDegree(),list(range(11)))+\
                    one_hot_encoding_unk(atom.GetImplicitValence(),possible_implicit_valnce_list) +\
                        [atom.GetFormalCharge(),atom.GetNumRadicalElectrons()]+\
                            one_hot_encoding_unk(atom.GetHybridization(),possible_hybridization_list)+\
                                [atom.GetIsAromatic()] +\
                                    one_hot_encoding_unk(atom.GetTotalNumHs(),possible_numH_list) +\
                                        self.get_atom_chirality(atom)
            all_atom_feats.append(atom_feat)
        node_features = np.vstack(all_atom_feats)
        return node_features
    
    def get_edge_features(self,mol):
        """
        following bond features are calculated
        1. bond type(4)
        2. is bond conjugated(1)
        3. is bond in ring(1)
        
        :param mol: rdkit mol object of a smile
        :returns edge_features: each bond as edge and its features
        """
        all_edge_feats = []
        for bond in mol.GetBonds():
            bond_type = bond.GetBondType()
            bond_feat = one_hot_encoding(bond_type, possible_bond_type_list) + \
                [bond.GetIsConjugated()]+\
                    [bond.IsInRing()]
            all_edge_feats.append(bond_feat)
            all_edge_feats.append(bond_feat) # bidirectional connections
        edge_features = np.vstack(all_edge_feats)
        return edge_features
    
    def get_edge_indexes(self,mol):
        """
        gives the indexes of bonded atoms (connection between 2 nodes)
        
        :param mol: rdkit mol object of a smile
        :returns edge_indexes: Undirected connections between nodes
                
        """
        edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
        if len(edges) == 0:
            edge_indexes = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_indexes = torch.tensor(edges, dtype=torch.long).T
            edge_indexes = torch.cat([edge_indexes, edge_indexes.flip(0)], dim=1)
        return edge_indexes
    def create_graph(self,smile:str,label=None,Comp_ID = None):
        """
        creats PyG graph 
        
        :param smile: Valid smiles to generate graph
        :param label: label for the smile (Optional)
        :returns mol_graph: A PyG Data object with node and edge features with edge indexes 
        """
        # converting the smiles to the mol format
        try:
            self.mol = Chem.MolFromSmiles(smile)
        except:
            raise ValueError("Invalid smiles!... Please provide valid smiles")
        if label is not None:
            self.label = torch.tensor([label], dtype=torch.float32)
        else:
            self.label = None
            
        # self.nodes = torch.tensor(self.get_node_features(self.mol),dtype=torch.float32)
        # self.edges = torch.tensor(self.get_edge_features(self.mol),dtype=torch.float32)
        # self.edge_indexes = self.get_edge_indexes(self.mol)
        
        raw_graph = {
            "x": self.get_node_features(self.mol),
            "edge_index" : self.get_edge_indexes(self.mol).numpy(),
            "edge_attr": self.get_edge_features(self.mol),
            "smiles" :smile,
            "Comp_ID" : Comp_ID
        }
        if self.label is not None:
            raw_graph["y"] = self.label
        return raw_graph
        
        # mol_graph = Data(x=self.nodes,
        #                  edge_attr=self.edges,
        #                  edge_index=self.edge_indexes,
        #                  y=self.label
        #                  )
        # mol_graph.smiles = smile
        # if Comp_ID is not None:
        #     mol_graph.Comp_ID = Comp_ID
        # return mol_graph