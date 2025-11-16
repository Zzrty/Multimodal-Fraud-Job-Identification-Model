一、项目介绍
核心功能
基于文本的自动化欺诈岗位识别，可快速区分招聘信息中的欺诈样本（如 “高薪日结无需经验”“无门槛高提成” 等虚假信息）与正常样本，输出分类结果及关键指标（F1 分数、召回率、混淆矩阵等）。
项目亮点
解决类别不平衡问题：采用 SMOTE 过采样 + 自适应类别权重，欺诈样本召回率超 83%，漏检率低于 17%；
高性能与高效兼顾：基于 DistilBert 轻量预训练模型，验证集加权 F1 达 0.9483，测试集 F1 达 0.9127，推理速度快；
强泛化能力：通过双 Dropout 正则化、早停策略和权重衰减，有效避免过拟合，适配不同场景的招聘文本。

二、环境配置
1. 依赖库安装
推荐使用 Python 3.8+，先创建虚拟环境（可选），再执行以下命令安装依赖：
bash
# 创建虚拟环境（Windows）
conda create -n fraud_detection python=3.9
conda activate fraud_detection

# 安装依赖
pip install -r model/requirements.txt

2. 依赖清单（requirements.txt）
txt
torch>=1.17.0
transformers>=4.30.0
pandas>=1.5.3
numpy>=1.24.3
scikit-learn>=1.2.2
imbalanced-learn>=0.10.1
seaborn>=0.12.2
matplotlib>=3.7.1
tqdm>=4.65.0

3. 硬件要求
推荐配置：GPU（支持 CUDA），训练时间≈22 分钟，测试集推理≈90 秒；
兼容配置：CPU，训练时间≈3 小时，测试集推理≈15 分钟（无需修改代码，自动适配）。

无需重新训练，直接使用预训练权重测试自定义测试集，3 步完成：

1. 准备测试集
格式要求：CSV 文件，必须包含 2 列：
description：招聘文本描述；
fraudulent：标签（整数，0 = 非欺诈，1 = 欺诈）；

1. 配置测试集路径
打开 model/test_model.py，修改 get_config() 中的 test_csv_path，指向你的测试集文件：
python
运行
def get_config():
    return {
        # 关键：替换为你的测试集CSV路径（Windows加r前缀，Linux/Mac用/分隔）
        "test_csv_path": r"G:\PythonProject\test_data.csv",
        "model_path": r"model/best_text_classifier_model.pt",  # 权重路径（无需修改）
        "tokenizer_path": r"model/distilbert-local",  # 本地预训练模型路径
        "max_seq_len": 128,  # 文本最大长度（与训练一致，无需修改）
        "batch_size": 32,     # 批次大小（可根据硬件调整）
        "device": torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动适配设备
    }

1. 执行测试脚本
打开终端，进入压缩包根目录，执行以下命令：
bash
python model/test_model.py

1. 查看测试结果
控制台输出：直接显示整体 F1、准确率、欺诈精确率 / 召回率 / 漏检率；
生成文件（保存于压缩包根目录）：
test_confusion_matrix.png：测试集混淆矩阵（可视化各类别预测结果）；
test_metrics.txt：详细指标文本文件（便于存档和对比）。
场景 2：重新训练（可选）
若需基于自定义数据集重新训练，执行以下步骤：

1. 准备训练数据
格式要求：CSV 文件，含 description（文本列）和 fraudulent（标签列）；
数据路径配置：打开 model/main.py，修改 CSV_PATH 为你的训练数据路径：
python
运行
CSV_PATH = r"G:\PythonProject\all_data.csv"  # 你的完整训练数据CSV路径

1. 执行训练脚本
bash
python model/main.py

1. 训练输出
控制台输出：每轮训练的损失、F1、准确率，自动打印最佳模型保存信息；
生成文件：
best_text_classifier_model.pt：训练过程中验证集 F1 最高的模型权重；
训练过程中的混淆矩阵（保存于压缩包根目录）。
五、关键说明

1. 路径适配规则
Windows 系统：路径需加 r 前缀（如 r"G:\test_data.csv"），避免转义错误；
Linux/Mac 系统：路径用 / 分隔（如 "/home/user/test_data.csv"），无需加 r 前缀。

1. 预训练模型适配
若本地无 distilbert-local 文件夹，可将 tokenizer_path 改为 "distilbert-base-uncased"，模型会自动下载预训练权重（需联网）；
下载慢解决方案：手动下载 DistilBert 权重文件，解压后放入 model/distilbert-local 目录。

1. 超参数调整（可选）
若需优化模型性能，可修改 model/train.py 中的关键超参数：
python
运行
epochs=15,          # 训练轮次（默认15，早停自动终止）
lr=2e-5,            # 学习率（推荐范围1e-5~3e-5）
patience=3,         # 早停耐心值（连续3轮无提升终止）
weight_decay=1e-4   # L2权重衰减（防过拟合）

六、常见问题排查

1. 报错 “FileNotFoundError: No such file or directory”
原因：测试集 / 训练集路径配置错误，或文件不存在；
解决：确认文件路径正确，文件名（含后缀.csv）无误，可直接复制文件 “属性” 中的完整路径粘贴到配置中。

1. 模型预测效果差（F1 低、漏检率高）
原因：测试集类别分布与训练集差异大，或文本格式不一致；
解决：确保测试集文本风格（如招聘描述长度、用词习惯）与训练集一致，类别分布尽量均衡（可采用分层抽样拆分数据）。

1. 训练时 GPU 内存不足
解决：降低 batch_size（如从 16 改为 8），或减小 max_seq_len（如从 128 改为 64），修改位置：
python
运行
# model/DataLoad.py 中 TextDataset 类
max_seq_len=64  # 减小文本最大长度
# model/main.py 中 DataLoader 配置
batch_size=8    # 减小批次大小

七、模型性能参考
数据集	加权 F1	   准确率	欺诈精确率	欺诈召回率	欺诈漏检率
验证集	0.9483	   0.9449	 0.9326	   0.8647	   0.1353
测试集	0.9127	   0.9205	 0.9018	   0.8324	   0.1676