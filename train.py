from PIL import Image
import torch
import torch.optim as optim
from torch.nn import CrossEntropyLoss
import time
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def train_model(model, train_loader, val_loader, device, epochs=15, lr=3e-5):

    criterion = CrossEntropyLoss(weight=train_loader.dataset.class_weights.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2, factor=0.5)

    best_val_f1 = 0.0
    no_improve_epochs = 0
    patience = 3
    model.to(device)

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        train_loss = 0.0

        # 训练循环
        for batch in train_loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
            labels = batch['label'].to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)

        val_loss, val_f1, val_acc, all_labels, all_preds = validate_model(model, val_loader, criterion, device)

        train_loss /= len(train_loader.dataset)

        epoch_time = time.time() - start_time
        print(f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val F1: {val_f1:.4f} | Val Acc: {val_acc:.4f} | Time: {epoch_time:.2f}s")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            no_improve_epochs = 0
            torch.save(model.state_dict(), "best_text_classifier_model.pt")
            print(f"Best model saved (Val F1: {best_val_f1:.4f})")

            plot_confusion_matrix(all_labels, all_preds, epoch + 1)
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"早停于第{epoch + 1}轮（连续{patience}轮无提升）")
                break

        scheduler.step(val_f1)

    return best_val_f1


def validate_model(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
            labels = batch['label'].to(device)

            logits = model(inputs)
            loss = criterion(logits, labels)
            val_loss += loss.item() * labels.size(0)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())


    val_loss /= len(val_loader.dataset)
    val_f1 = f1_score(all_labels, all_preds, average='weighted')
    val_acc = accuracy_score(all_labels, all_preds)
    return val_loss, val_f1, val_acc, all_labels, all_preds


def plot_confusion_matrix(labels, preds, epoch):

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["非欺诈(0)", "欺诈(1)"],
                yticklabels=["非欺诈(0)", "欺诈(1)"])
    plt.xlabel("预测标签")
    plt.ylabel("真实标签")
    plt.title(f"Best Model Confusion Matrix (Epoch {epoch})")
    plt.savefig("confusion_matrix.png")
    plt.close()