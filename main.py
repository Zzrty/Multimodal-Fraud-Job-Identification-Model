from PIL import Image
import torch
from torch.utils.data import DataLoader, random_split
from transformers import DistilBertTokenizer
from DataLoad import TextDataset, oversample_data
from text import TextClassifier
from train import train_model

def main():
    # 配置路径和设备
    CSV_PATH = r"G:\PythonProject\training_data_descriptions.csv"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")


    tokenizer = DistilBertTokenizer.from_pretrained(r"G:\PythonProject\distilbert-local")


    full_df = pd.read_csv(CSV_PATH)

    train_df = full_df.sample(frac=0.8, random_state=42)
    val_df = full_df.drop(train_df.index)

    train_df_resampled = oversample_data(train_df)

    train_dataset = TextDataset(train_df_resampled, tokenizer, is_train=True)
    val_dataset = TextDataset(val_df, tokenizer, is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    val_dataset = TextDataset(val_df, tokenizer, is_train=False)
    val_labels = val_df['fraudulent'].values
    print(f"验证集标签分布：0={sum(val_labels == 0)}, 1={sum(val_labels == 1)}")
    model = TextClassifier()
    print("Model initialized. Using device:", DEVICE)
    print("\nStarting training...")
    best_f1 = train_model(model, train_loader, val_loader, DEVICE, epochs=15)
    print(f"\nTraining finished. Best Val F1: {best_f1:.4f}")

if __name__ == "__main__":
    import pandas as pd
    main()