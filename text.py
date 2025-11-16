from PIL import Image
import torch.nn as nn
from transformers import DistilBertModel


class TextClassifier(nn.Module):
    def __init__(self, text_emb_dim=768, num_classes=2):
        super().__init__()
        self.text_encoder = DistilBertModel.from_pretrained(r"G:\PythonProject\distilbert-local")


        for param in list(self.text_encoder.parameters())[:-6]:
            param.requires_grad = False


        self.classifier = nn.Sequential(
            nn.Linear(text_emb_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, inputs):

        outputs = self.text_encoder(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask']
        )
        cls_emb = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_emb)
        return logits