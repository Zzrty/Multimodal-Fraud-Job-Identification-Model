import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------------- 1. 导入自定义模块（与训练时一致） ----------------------
# 确保TextDataset类的定义与DataLoad.py中完全一致（复制过来避免路径问题）
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer, max_seq_len=128, is_train=False):  # 测试集is_train=False
        self.df = df
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.is_train = is_train

        # 测试集无需计算权重（仅用于验证），此处保留代码以兼容类结构
        if self.is_train:
            self.class_counts = self.df['fraudulent'].value_counts().sort_index()
            self.class_weights = torch.FloatTensor([1.0, 1.0])
        else:
            self.class_counts = self.df['fraudulent'].value_counts().sort_index()
            self.class_weights = None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 注意：文本列名需与你的测试集CSV一致（此处为'description'，若为'text'需修改）
        text = self.df.iloc[idx]['description']
        label = self.df.iloc[idx]['fraudulent']  # 标签列名（fraudulent=0/1）

        # Tokenize（与训练时参数完全一致）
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

# ---------------------- 2. 配置参数（需根据你的环境修改） ----------------------
def get_config():
    return {
        "test_csv_path": r"G:/PythonProject/test_data.csv",  # 你的测试集CSV路径
        "model_path": r"G:/PythonProject/best_text_classifier_model.pt",  # 训练好的最佳模型路径
        "tokenizer_path": r"G:/PythonProject/distilbert-local",  # 本地Tokenizer路径
        "max_seq_len": 128,  # 与训练时一致
        "batch_size": 32,  # 测试集批次大小（可根据GPU内存调整）
        "device": torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动适配设备
    }

# ---------------------- 3. 加载测试集数据 ----------------------
def load_test_data(config, tokenizer):
    # 读取测试集CSV（确保格式与训练集一致：含'description'和'fraudulent'列）
    test_df = pd.read_csv(config["test_csv_path"])
    
    # 打印测试集基本信息（确认数据加载正确）
    print(f"测试集总样本数：{len(test_df)}")
    print(f"测试集标签分布：0（非欺诈）={sum(test_df['fraudulent']==0)}, 1（欺诈）={sum(test_df['fraudulent']==1)}")
    
    # 创建测试集Dataset和DataLoader（shuffle=False，避免打乱顺序）
    test_dataset = TextDataset(
        df=test_df,
        tokenizer=tokenizer,
        max_seq_len=config["max_seq_len"],
        is_train=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=2,  # 若报错可改为0（Windows系统兼容性）
        pin_memory=True
    )
    return test_loader, test_df

# ---------------------- 4. 加载训练好的模型 ----------------------
def load_trained_model(config):
    # 导入模型类（与text.py中一致）
    class TextClassifier(torch.nn.Module):
        def __init__(self, text_emb_dim=768, num_classes=2):
            super().__init__()
            self.text_encoder = DistilBertModel.from_pretrained(config["tokenizer_path"])
            # 与训练时一致：冻结部分参数+分类头结构
            for param in list(self.text_encoder.parameters())[:-6]:
                param.requires_grad = False
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(text_emb_dim, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.5),
                torch.nn.Linear(256, 128),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(128, num_classes)
            )

        def forward(self, inputs):
            outputs = self.text_encoder(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )
            cls_emb = outputs.last_hidden_state[:, 0, :]
            logits = self.classifier(cls_emb)
            return logits

    # 加载模型权重
    model = TextClassifier()
    model.load_state_dict(torch.load(config["model_path"], map_location=config["device"]))
    model.to(config["device"])
    model.eval()  # 切换到评估模式（禁用Dropout）
    print(f"\n模型已加载至 {config['device']}，状态：eval")
    return model

# ---------------------- 5. 测试集验证（计算指标+混淆矩阵） ----------------------
def evaluate_test_set(model, test_loader, config):
    all_labels = []  # 真实标签
    all_preds = []   # 预测标签
    all_logits = []  # 预测概率（可选，用于后续分析）

    with torch.no_grad():  # 禁用梯度计算，加速验证
        for batch in test_loader:
            # 数据移至目标设备
            inputs = {k: v.to(config["device"]) for k, v in batch.items() if k != 'label'}
            labels = batch['label'].cpu().numpy()  # 标签存于CPU（避免GPU内存占用）
            
            # 模型预测
            logits = model(inputs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()  # 取概率最大的类别
            
            # 收集结果
            all_labels.extend(labels)
            all_preds.extend(preds)
            all_logits.extend(logits.cpu().numpy())

    # ---------------------- 计算核心指标（针对二分类场景优化） ----------------------
    # 整体指标
    overall_f1 = f1_score(all_labels, all_preds, average='weighted')  # 加权F1（适配类别不平衡）
    overall_acc = accuracy_score(all_labels, all_preds)
    # 类别级指标（重点关注少数类1：欺诈样本）
    precision_0 = precision_score(all_labels, all_preds, labels=[0], zero_division=0)  # 非欺诈精确率
    precision_1 = precision_score(all_labels, all_preds, labels=[1], zero_division=0)  # 欺诈精确率
    recall_0 = recall_score(all_labels, all_preds, labels=[0], zero_division=0)        # 非欺诈召回率
    recall_1 = recall_score(all_labels, all_preds, labels=[1], zero_division=0)        # 欺诈召回率（漏检率=1-recall_1）

    # ---------------------- 打印详细报告 ----------------------
    print("\n" + "="*60)
    print("测试集验证报告")
    print("="*60)
    print(f"整体加权F1：{overall_f1:.4f}")
    print(f"整体准确率：{overall_acc:.4f}")
    print("-"*60)
    print(f"非欺诈（0）- 精确率：{precision_0:.4f} | 召回率：{recall_0:.4f}")
    print(f"欺  诈（1）- 精确率：{precision_1:.4f} | 召回率：{recall_1:.4f}")
    print(f"欺诈漏检率：{1 - recall_1:.4f} | 欺诈误判率：{1 - precision_1:.4f}")
    print("="*60)

    # ---------------------- 绘制混淆矩阵（中文适配） ----------------------
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
    plt.rcParams['axes.unicode_minus'] = False
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,        # 显示数值
        fmt="d",           # 数值格式（整数）
        cmap="Blues",      # 颜色映射
        xticklabels=["非欺诈(0)", "欺诈(1)"],  # 预测标签
        yticklabels=["非欺诈(0)", "欺诈(1)"]   # 真实标签
    )
    plt.xlabel("预测标签", fontsize=12)
    plt.ylabel("真实标签", fontsize=12)
    plt.title(f"测试集混淆矩阵（F1={overall_f1:.4f}）", fontsize=14)
    plt.tight_layout()
    plt.savefig(r"G:/PythonProject/test_confusion_matrix.png")  # 保存混淆矩阵图片
    plt.close()
    print(f"\n混淆矩阵已保存至：G:/PythonProject/test_confusion_matrix.png")



# ---------------------- 6. 主函数（一键运行） ----------------------
if __name__ == "__main__":
    # 1. 获取配置
    config = get_config()
    # 2. 加载Tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained(config["tokenizer_path"])
    # 3. 加载测试集
    test_loader, test_df = load_test_data(config, tokenizer)
    # 4. 加载模型
    model = load_trained_model(config)
    # 5. 评估测试集
    test_results = evaluate_test_set(model, test_loader, config)

    # 最终判断是否过拟合（核心标准：测试集F1与验证集F1差距≤5%）
    val_f1_best = 0.9483  # 训练时的最佳验证集F1
    test_f1 = test_results["overall_f1"]
    f1_gap = abs(val_f1_best - test_f1) / val_f1_best * 100
    print(f"\n过拟合判断：验证集F1={val_f1_best:.4f}，测试集F1={test_f1:.4f}，差距={f1_gap:.2f}%")
    if f1_gap <= 5:
        print("结论：无过拟合，模型泛化能力优秀，可落地使用！")
    else:
        print("结论：存在轻微过拟合，建议优化正则化或补充数据！")