from PIL import Image
import pandas as pd
import torch
import numpy as np  # 新增：导入numpy用于生成位置索引
from torch.utils.data import Dataset
from imblearn.over_sampling import SMOTE


class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_seq_len=128, is_train=True):
        self.df = df
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.is_train = is_train

        self.class_counts = self.df['fraudulent'].value_counts().sort_index()
        print(f"类别样本数（0、1）：0={self.class_counts[0]}, 1={self.class_counts[1]}")

        if is_train:
            self.class_weights = torch.FloatTensor([1.0, 1.0])
        else:
            total_samples = len(self.df)
            base_weight_0 = total_samples / self.class_counts[0]
            base_weight_1 = total_samples / self.class_counts[1]
            self.class_weights = torch.FloatTensor([base_weight_0, base_weight_1])

        print(f"类别权重：0={self.class_weights[0]:.3f}, 1={self.class_weights[1]:.3f}")



    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        text = self.df.iloc[idx]['description']
        label = self.df.iloc[idx]['fraudulent']


        encoding = self.tokenizer(
            text,
            max_length=self.max_seq_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

def oversample_data(train_df):
    df = train_df
    n_samples = len(df)


    X = np.arange(n_samples).reshape(-1, 1)
    y = df['fraudulent'].values


    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)


    resampled_df = df.iloc[X_resampled.flatten()].copy()
    resampled_df['fraudulent'] = y_resampled
    return resampled_df