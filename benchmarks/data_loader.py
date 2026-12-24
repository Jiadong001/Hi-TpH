import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data.distributed import DistributedSampler
import torch.utils.data as Data


class level_1_Dataset(torch.utils.data.Dataset):

    def __init__(self,
                 df_tcr_pmhc,
                 pep_max_len,
                 tcr_max_len,
                 padding=True):
        super(level_1_Dataset, self).__init__()
        """
        tcr_seq_list: list, size: N
        pep_seq_list: list, size: N
        """
        self.tcr_seq_list = df_tcr_pmhc.beta.to_list() 
        self.pep_seq_list = df_tcr_pmhc.pep.to_list()  
        self.labels = torch.LongTensor(df_tcr_pmhc.label.to_list())
        self.pep_max_len = pep_max_len
        self.tcr_max_len = tcr_max_len
        self.padding = padding

    def __getitem__(self, index):
        tcr_seq, pep_seq, label = (
            self.tcr_seq_list[index],
            self.pep_seq_list[index],
            self.labels[index]
        )

        if self.padding == True:
            tcr_seq = tcr_seq.ljust(self.tcr_max_len, 'X')
            pep_seq = pep_seq.ljust(self.pep_max_len, 'X')
        '''
        tcr_seq: str
        pep_seq: str
        '''
        return tcr_seq, pep_seq, label

    def __len__(self):
        return len(self.pep_seq_list)


class level_1_Dataset_RN(torch.utils.data.Dataset):
    """RN: Random Negative sample generation"""

    def __init__(self,
                 df_tcr_pmhc,
                 neg_tcr_candidate_list, # stores the negative tcr sequences for peptides
                 pep_max_len,
                 tcr_max_len,
                 padding=True):

        super(level_1_Dataset_RN, self).__init__()

        self.pep_seq_list = df_tcr_pmhc.pep.to_list()
        self.tcr_seq_list = df_tcr_pmhc.beta.to_list()  
        self.pep_tcr_mapping = df_tcr_pmhc.groupby('pep')['beta'].unique().to_dict()

        self.pep_max_len = pep_max_len
        self.tcr_max_len = tcr_max_len
        self.padding = padding
        self.neg_tcr_candidates = neg_tcr_candidate_list

    def __getitem__(self, index):
        pos_tcr_seq, pep_seq = (
            self.tcr_seq_list[index],
            self.pep_seq_list[index],
        )

        binding_true_set = set(self.pep_tcr_mapping.get(pep_seq))
        neg_tcr_seq = random.choice(self.neg_tcr_candidates)
        while neg_tcr_seq in binding_true_set:
            neg_tcr_seq = random.choice(self.neg_tcr_candidates)
        if self.padding == True:
            pos_tcr_seq = pos_tcr_seq.ljust(self.tcr_max_len, 'X')
            pep_seq = pep_seq.ljust(self.pep_max_len, 'X')
            neg_tcr_seq = neg_tcr_seq.ljust(self.tcr_max_len, 'X')

        return pos_tcr_seq, neg_tcr_seq, pep_seq

    def __len__(self):
        return len(self.tcr_seq_list)


class level_2_Dataset(torch.utils.data.Dataset):

    def __init__(self,
                 df_beta_phla,
                 phla_max_len,
                 tcr_max_len,
                 padding=True):
        super(level_2_Dataset, self).__init__()
        """
        tcr_seq_list: list, size: N
        pep_seq_list: list, size: N
        hla_seq_list: list, size: N
        """
        self.tcr_seq_list = df_beta_phla.beta.to_list() 
        self.pep_seq_list = df_beta_phla.pep.to_list()  
        # self.hla_seq_list = df_beta_phla.hla.to_list()
        # self.phla_seq_list = [pep + hla for pep, hla in zip(self.pep_seq_list, self.hla_seq_list)]
        if "hla" in df_beta_phla.columns:
            self.hla_seq_list = df_beta_phla.hla.to_list()
            self.phla_seq_list = [pep + hla for pep, hla in zip(self.pep_seq_list, self.hla_seq_list)]
        else:
            self.phla_seq_list = self.pep_seq_list
            print('no hla information')
            print(self.phla_seq_list[:2], self.pep_seq_list[:2])
        self.labels = torch.LongTensor(df_beta_phla.label.to_list())
        self.tcr_max_len = tcr_max_len
        self.phla_max_len = phla_max_len

        self.padding = padding

    def __getitem__(self, index):
        tcr_seq, phla_seq, label = (
            self.tcr_seq_list[index],
            self.phla_seq_list[index],
            self.labels[index]
        )

        if self.padding == True:
            tcr_seq = tcr_seq.ljust(self.tcr_max_len, 'X')
            phla_seq = phla_seq.ljust(self.phla_max_len, 'X')
        '''
        tcr_seq: str
        phla_seq: str
        '''
        return tcr_seq, phla_seq, label

    def __len__(self):
        return len(self.tcr_seq_list)

class level_2_Dataset_RN(torch.utils.data.Dataset):

    def __init__(self,
                 df_beta_phla,
                 neg_tcr_candidate_list,
                 phla_max_len,
                 tcr_max_len,
                 padding=True):
        super(level_2_Dataset_RN, self).__init__()

        self.tcr_seq_list = df_beta_phla.beta.to_list() 
        self.pep_seq_list = df_beta_phla.pep.to_list()  
        self.pep_tcr_mapping = df_beta_phla.groupby('pep')['beta'].unique().to_dict()

        if "hla" in df_beta_phla.columns:
            self.hla_seq_list = df_beta_phla.hla.to_list()
            self.phla_seq_list = [pep + hla for pep, hla in zip(self.pep_seq_list, self.hla_seq_list)]
        else:
            self.phla_seq_list = self.pep_seq_list
            print('no hla information')
            print(self.phla_seq_list[:2], self.pep_seq_list[:2])

        self.neg_tcr_candidates = neg_tcr_candidate_list
        self.tcr_max_len = tcr_max_len
        self.phla_max_len = phla_max_len

        self.padding = padding
        # print(self.tcr_max_len, self.phla_max_len)

    def __getitem__(self, index):
        pos_beta_seq, pep_seq, phla_seq = (
            self.tcr_seq_list[index],
            self.pep_seq_list[index],
            self.phla_seq_list[index],
        )

        binding_true_set = set(self.pep_tcr_mapping.get(pep_seq))
        neg_beta_seq = random.choice(self.neg_tcr_candidates)
        while neg_beta_seq in binding_true_set:
            neg_beta_seq = random.choice(self.neg_tcr_candidates)
        if self.padding == True:
            pos_beta_seq = pos_beta_seq.ljust(self.tcr_max_len, 'X')
            phla_seq = phla_seq.ljust(self.phla_max_len, 'X')
            neg_beta_seq = neg_beta_seq.ljust(self.tcr_max_len, 'X')

        return pos_beta_seq, neg_beta_seq, phla_seq

    def __len__(self):
        return len(self.tcr_seq_list)


class level_3_Dataset(torch.utils.data.Dataset):

    def __init__(self,
                 df_phla_ab,
                 pep_max_len,
                 ab_max_len,
                 padding=True,
                 hla_max_len=34):
        super(level_3_Dataset, self).__init__()

        self.pep_seq_list = df_phla_ab.pep.to_list()  

        if "ab" in df_phla_ab.columns:
            self.tcr_seq_list = df_phla_ab.ab.to_list() 
            self.pep_tcr_mapping = df_phla_ab.groupby('pep')['ab'].unique().to_dict()
        elif "ab_cdr3" in df_phla_ab.columns:
            self.tcr_seq_list = df_phla_ab.ab_cdr3.to_list() 
            self.pep_tcr_mapping = df_phla_ab.groupby('pep')['ab_cdr3'].unique().to_dict()
            print('no full_seq information')
            print(self.tcr_seq_list[:2])
        elif "beta" in df_phla_ab.columns:
            self.tcr_seq_list = df_phla_ab.beta.to_list() 
            self.pep_tcr_mapping = df_phla_ab.groupby('pep')['beta'].unique().to_dict()
            print('no alpha information')
            print(self.tcr_seq_list[:2])
        elif "beta_cdr3" in df_phla_ab.columns:
            self.tcr_seq_list = df_phla_ab.beta_cdr3.to_list() 
            self.pep_tcr_mapping = df_phla_ab.groupby('pep')['beta_cdr3'].unique().to_dict()
            print('no alpha & full_seq information')
            print(self.tcr_seq_list[:2])
        else:
            raise ValueError(f"TCR components are not provided: {df_phla_ab.columns}")

        if "hla" in df_phla_ab.columns:
            self.hla_seq_list = df_phla_ab.hla.to_list()
            self.phla_seq_list = [pep+'/'+hla for pep, hla in zip(self.pep_seq_list, self.hla_seq_list)]
        else:
            self.phla_seq_list = self.pep_seq_list
            print('no hla information')
            print(self.phla_seq_list[:2], self.pep_seq_list[:2])

        self.labels = torch.LongTensor(df_phla_ab.label.to_list())
        self.ab_max_len = ab_max_len
        self.pep_max_len = pep_max_len
        self.hla_max_len = hla_max_len

        self.padding = padding

    def __getitem__(self, index):
        tcr_seq, pep_seq, phla_seq, label = (
            self.tcr_seq_list[index],
            self.pep_seq_list[index],
            self.phla_seq_list[index],
            self.labels[index]
        )

        if self.padding == True:                        # pad then cat
            if len(phla_seq.split('/')) > 1:
                phla_seq = pep_seq.ljust(self.pep_max_len, 'X') + phla_seq.split('/')[-1].ljust(self.hla_max_len, 'X')
            else:
                phla_seq = pep_seq.ljust(self.pep_max_len, 'X')
            tcr_seq = ''.join([s.ljust(self.ab_max_len, 'X') for s in tcr_seq.split('/')])
        '''
        tcr_seq: str
        phla_seq: str
        '''
        return tcr_seq, phla_seq, label

    def __len__(self):
        return len(self.tcr_seq_list)


class level_3_Dataset_RN(torch.utils.data.Dataset):

    def __init__(self,
                 df_phla_ab,
                 neg_tcr_candidate_list, 
                 pep_max_len,
                 ab_max_len,
                 padding=True,
                 hla_max_len=34):
        super(level_3_Dataset_RN, self).__init__()

        self.pep_seq_list = df_phla_ab.pep.to_list()  

        if "ab" in df_phla_ab.columns:
            self.tcr_seq_list = df_phla_ab.ab.to_list() 
            self.pep_tcr_mapping = df_phla_ab.groupby('pep')['ab'].unique().to_dict()
            self.beta_only = False
        elif "ab_cdr3" in df_phla_ab.columns:
            self.tcr_seq_list = df_phla_ab.ab_cdr3.to_list() 
            self.pep_tcr_mapping = df_phla_ab.groupby('pep')['ab_cdr3'].unique().to_dict()
            self.beta_only = False
            print('no full_seq information')
            print(self.tcr_seq_list[:2])
        elif "beta" in df_phla_ab.columns:
            self.tcr_seq_list = df_phla_ab.beta.to_list() 
            self.pep_tcr_mapping = df_phla_ab.groupby('pep')['beta'].unique().to_dict()
            self.beta_only = True
            print('no alpha information')
            print(self.tcr_seq_list[:2])
        elif "beta_cdr3" in df_phla_ab.columns:
            self.tcr_seq_list = df_phla_ab.beta_cdr3.to_list() 
            self.pep_tcr_mapping = df_phla_ab.groupby('pep')['beta_cdr3'].unique().to_dict()
            self.beta_only = True
            print('no alpha & full_seq information')
            print(self.tcr_seq_list[:2])
        else:
            raise ValueError(f"TCR components are not provided: {df_phla_ab.columns}")
        
        if "hla" in df_phla_ab.columns:
            self.hla_seq_list = df_phla_ab.hla.to_list()
            self.phla_seq_list = [pep+'/'+hla for pep, hla in zip(self.pep_seq_list, self.hla_seq_list)]
        else:
            self.phla_seq_list = self.pep_seq_list
            print('no hla information')
            print(self.phla_seq_list[:2], self.pep_seq_list[:2])

        self.neg_tcr_candidates = neg_tcr_candidate_list
        self.ab_max_len = ab_max_len
        self.pep_max_len = pep_max_len
        self.hla_max_len = hla_max_len

        self.padding = padding
        self.print_tag = 1

    def __getitem__(self, index):
        pos_tcr_seq, pep_seq, phla_seq = (
            self.tcr_seq_list[index],
            self.pep_seq_list[index],
            self.phla_seq_list[index]
        )

        if self.print_tag == 1:
            print(phla_seq, pos_tcr_seq)

        binding_true_set = set(self.pep_tcr_mapping.get(pep_seq))
        neg_tcr_seq = random.choice(self.neg_tcr_candidates)
        
        if self.beta_only:
            neg_tcr_seq = neg_tcr_seq.split('/')[-1]
        while neg_tcr_seq in binding_true_set:
            neg_tcr_seq = random.choice(self.neg_tcr_candidates)
            if self.beta_only:
                neg_tcr_seq = neg_tcr_seq.split('/')[-1]
        
        if self.padding == True:                        # pad then cat
            if len(phla_seq.split('/')) > 1:
                phla_seq = pep_seq.ljust(self.pep_max_len, 'X') + phla_seq.split('/')[-1].ljust(self.hla_max_len, 'X')
            else:
                phla_seq = pep_seq.ljust(self.pep_max_len, 'X')
            pos_tcr_seq = ''.join([s.ljust(self.ab_max_len, 'X') for s in pos_tcr_seq.split('/')])
            neg_tcr_seq = ''.join([s.ljust(self.ab_max_len, 'X') for s in neg_tcr_seq.split('/')])

        ### cat then pad for tcr
        # pos_tcr_seq = ''.join(pos_tcr_seq.split('/')).ljust(self.ab_max_len*len(pos_tcr_seq.split('/')), 'X')
        # neg_tcr_seq = ''.join(neg_tcr_seq.split('/')).ljust(self.ab_max_len*len(neg_tcr_seq.split('/')), 'X')

        if self.print_tag == 1:     # print once
            print(phla_seq, pos_tcr_seq, neg_tcr_seq)
            self.print_tag = 0
        return pos_tcr_seq, neg_tcr_seq, phla_seq

    def __len__(self):
        return len(self.tcr_seq_list)


def seq2token(tokenizer, tcr_seq_list, pep_seq_list, plm_type, plm_input_type, device):
    '''
    plm_type : "tape" "protbert/protalbert" "esm" "AMPLIFY"
    plm_input_type: "sep", "cat"
    '''

    tcr_pep_inputs = []  # the input of model is token

    if plm_type == "tape":
        for tcr, pep in zip(tcr_seq_list, pep_seq_list):
            tcr_pmhc = tcr + pep
            token = tokenizer.encode(tcr_pmhc)  # array
            if plm_input_type == "sep":
                token = np.insert(token, (len(tcr_pmhc) + 1),
                                  3)  # insert 3(<sep>) in position len(hla)+1
            tcr_pep_inputs.append(token)

    elif plm_type in ['protbert', 'protalbert']:
        for tcr, pep in zip(tcr_seq_list, pep_seq_list):
            tcr_pmhc = tcr + pep
            tcr_pmhc = ' '.join(tcr_pmhc)
            token = tokenizer.encode(tcr_pmhc)  # array
            if plm_input_type == "sep":
                token = np.insert(token, (len(tcr_pmhc) + 1),
                                  3)  # insert 3(<sep>) in position len(hla)+1
            tcr_pep_inputs.append(token)

    elif "esm2" in plm_type:
        for tcr, pep in zip(tcr_seq_list, pep_seq_list):
            tcr_pmhc = tcr + pep
            token = tokenizer.encode(tcr_pmhc)  # array
            if plm_input_type == "sep":
                token = np.insert(token, (len(tcr_pmhc) + 1),
                                  2)  # insert 2(<eos>) in position len(hla)+1
            tcr_pep_inputs.append(token)

    elif "AMPLIFY" in plm_type:
        for tcr, pep in zip(tcr_seq_list, pep_seq_list):
            tcr_pmhc = tcr + pep
            token = tokenizer.encode(tcr_pmhc)  # array
            if plm_input_type == "sep":
                token = np.insert(token, (len(tcr_pmhc) + 1),
                                  4)  # insert 4(<eos>) in position len(hla)+1
            tcr_pep_inputs.append(token)

    tcr_pep_inputs = np.array(tcr_pep_inputs)
    # print(f'numpy shape {tcr_pep_inputs.shape}') #!
    tcr_pep_inputs_tensor = torch.from_numpy(tcr_pep_inputs)
    tcr_pep_inputs_tensor = tcr_pep_inputs_tensor.to(device)
    return tcr_pep_inputs_tensor


# Dataloder seed
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def data_loader(data_path, batch_size, fold, rand_neg, num_workers, pep_max_len, tcr_max_len, level,
                comp_cols):
    # Extract base level without any suffix (e.g., "2_basic" -> "2")
    base_level = level.split('_')[0]

    # train_df = pd.read_csv(os.path.join(data_path,"train_data_fold{}.csv".format(fold)))
    # valid_df = pd.read_csv(os.path.join(data_path,"valid_data_fold{}.csv".format(fold)))
    if base_level == "4":   # no overlap, no filtering
        train_df = pd.read_csv(os.path.join(data_path,"train_data_fold{}.csv".format(fold)))
        valid_df = pd.read_csv(os.path.join(data_path,"valid_data_fold{}.csv".format(fold)))
    else:
        train_df = pd.read_csv(os.path.join(data_path,"filtered_train_data_fold{}.csv".format(fold)))
        valid_df = pd.read_csv(os.path.join(data_path,"filtered_valid_data_fold{}.csv".format(fold)))
    test_df = pd.read_csv(os.path.join(data_path,"test_data_fold{}.csv".format(fold)))
    
    # Extract required components
    train_df = train_df[comp_cols+['label']]
    valid_df = valid_df[comp_cols+['label']]
    test_df = test_df[comp_cols+['label']]
    # train_df = train_df.drop_duplicates(ignore_index=True)
    # valid_df = valid_df.drop_duplicates(ignore_index=True)
    # test_df = test_df.drop_duplicates(ignore_index=True)
    print(train_df.columns, test_df.columns)

    if os.path.exists(os.path.join(data_path,"unseen_data.csv")):
        print("Found external data (unseen set)")
        external_df = pd.read_csv(os.path.join(data_path,"unseen_data.csv"))
        external_df = external_df[comp_cols+['label']]
        # external_df = external_df.drop_duplicates(ignore_index=True)
    else:
        print("Not found external data (unseen set)")
        external_df = None
    
    if (('ab_cdr3' in comp_cols) or ('beta_cdr3' in comp_cols)) and os.path.exists(os.path.join(data_path, "tcr2candidates_pools_ab_cdr3.npy")):
        print(f'Read TCR candidates from {os.path.join(data_path, "tcr2candidates_pools_ab_cdr3.npy")}')
        tcr2candidates = np.load(os.path.join(data_path, "tcr2candidates_pools_ab_cdr3.npy"), allow_pickle=True,).tolist()
    else:
        print(f'Read TCR candidates from {os.path.join(data_path, "tcr2candidates_pools.npy")}')
        tcr2candidates = np.load(os.path.join(data_path, "tcr2candidates_pools.npy"), allow_pickle=True,).tolist()
    print(f"TCR pool size: {len(tcr2candidates)}")
    
    dataset_rn_map = {
        "1": level_1_Dataset_RN,
        "2": level_2_Dataset_RN,
        "3": level_3_Dataset_RN,
        "4": level_3_Dataset_RN,
    }
    dataset_map = {
        "1": level_1_Dataset,
        "2": level_2_Dataset,
        "3": level_3_Dataset,
        "4": level_3_Dataset,
    }

    if rand_neg:
        print(f"RN in level{level}")
        DatasetClass = dataset_rn_map.get(base_level)
        print(DatasetClass)

        train_pos_df = train_df[train_df.label == 1]    # Keep only positive data
        train_dataset = DatasetClass(train_pos_df, tcr2candidates, pep_max_len, tcr_max_len)
        valid_pos_df = valid_df[valid_df.label == 1]
        val_dataset = DatasetClass(valid_pos_df, tcr2candidates, pep_max_len, tcr_max_len)
        test_pos_df = test_df[test_df.label == 1]
        test_dataset = DatasetClass(test_pos_df, tcr2candidates, pep_max_len, tcr_max_len)

        if external_df is not None:
            external_pos_df = external_df[external_df.label == 1]
            external_dataset = DatasetClass(external_pos_df, tcr2candidates, pep_max_len, tcr_max_len)
    else:
        print(f"NoRN in level{level}")
        DatasetClass = dataset_map.get(base_level)

        train_dataset = DatasetClass(train_df, pep_max_len, tcr_max_len)
        val_dataset = DatasetClass(valid_df, pep_max_len, tcr_max_len)
        test_dataset = DatasetClass(test_df, pep_max_len, tcr_max_len)

        if external_df is not None:
            external_dataset = DatasetClass(external_df, pep_max_len, tcr_max_len)

    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)
    test_sampler = DistributedSampler(test_dataset, shuffle=False)

    train_loader = Data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=train_sampler,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
    )
    val_loader = Data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
    )
    test_loader = Data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=test_sampler,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
    )

    if external_df is None:
        external_loader = None
    else:
        external_sampler = DistributedSampler(external_dataset, shuffle=False)
        external_loader = Data.DataLoader(
            external_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=external_sampler,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
        )

    return train_loader, train_sampler, val_loader, test_loader, external_loader


def immrep2023_data_loader(data_path, batch_size, fold, rand_neg, num_workers, pep_max_len, tcr_max_len, level,
                           comp_cols):
    
    # Extract base level without any suffix (e.g., "2_basic" -> "2")
    base_level = level.split('_')[0]

    if base_level == "4":   # no overlap, no filtering
        train_df = pd.read_csv(os.path.join(data_path,"train_data_fold{}.csv".format(fold)))
        valid_df = pd.read_csv(os.path.join(data_path,"valid_data_fold{}.csv".format(fold)))
    else:
        train_df = pd.read_csv(os.path.join(data_path,"filtered_train_data_fold{}.csv".format(fold)))
        valid_df = pd.read_csv(os.path.join(data_path,"filtered_valid_data_fold{}.csv".format(fold)))
    test_df = pd.read_csv(os.path.join(data_path,f"immrep2023_level{base_level}_components.csv".format(fold)))

    # Extract required components
    train_df = train_df[comp_cols+['label']]
    valid_df = valid_df[comp_cols+['label']]
    test_df = test_df[comp_cols+['label']]
    # train_df = train_df.drop_duplicates(ignore_index=True)
    # valid_df = valid_df.drop_duplicates(ignore_index=True)
    test_df = test_df.drop_duplicates(ignore_index=True)    # for basic components
    print(train_df.columns, test_df.columns)
    
    if (('ab_cdr3' in comp_cols) or ('beta_cdr3' in comp_cols)) and os.path.exists(os.path.join(data_path, "tcr2candidates_pools_ab_cdr3.npy")):
        print(f'Read TCR candidates from {os.path.join(data_path, "tcr2candidates_pools_ab_cdr3.npy")}')
        tcr2candidates = np.load(os.path.join(data_path, "tcr2candidates_pools_ab_cdr3.npy"), allow_pickle=True,).tolist()
    else:
        print(f'Read TCR candidates from {os.path.join(data_path, "tcr2candidates_pools.npy")}')
        tcr2candidates = np.load(os.path.join(data_path, "tcr2candidates_pools.npy"), allow_pickle=True,).tolist()
    print(f"TCR pool size: {len(tcr2candidates)}")
    
    dataset_rn_map = {
        "1": level_1_Dataset_RN,
        "2": level_2_Dataset_RN,
        "3": level_3_Dataset_RN,
        "4": level_3_Dataset_RN,
    }
    dataset_map = {
        "1": level_1_Dataset,
        "2": level_2_Dataset,
        "3": level_3_Dataset,
        "4": level_3_Dataset,
    }

    if rand_neg:
        print(f"RN in level{level}")
        DatasetClass = dataset_rn_map.get(base_level)
        print(DatasetClass)

        train_pos_df = train_df[train_df.label == 1]    # Keep only positive data
        train_dataset = DatasetClass(train_pos_df, tcr2candidates, pep_max_len, tcr_max_len)
        valid_pos_df = valid_df[valid_df.label == 1]
        val_dataset = DatasetClass(valid_pos_df, tcr2candidates, pep_max_len, tcr_max_len)
        test_pos_df = test_df[test_df.label == 1]
        test_dataset = DatasetClass(test_pos_df, tcr2candidates, pep_max_len, tcr_max_len)
    else:
        print(f"NoRN in level{level}")
        DatasetClass = dataset_map.get(base_level)

        train_dataset = DatasetClass(train_df, pep_max_len, tcr_max_len)
        val_dataset = DatasetClass(valid_df, pep_max_len, tcr_max_len)
        test_dataset = DatasetClass(test_df, pep_max_len, tcr_max_len)

    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)
    test_sampler = DistributedSampler(test_dataset, shuffle=False)

    train_loader = Data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=train_sampler,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
    )
    val_loader = Data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
    )
    test_loader = Data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=test_sampler,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
    )

    return train_loader, train_sampler, val_loader, test_loader, None   # None for external

