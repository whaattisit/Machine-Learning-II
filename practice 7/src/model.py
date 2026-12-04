"""DistilBERT + classification layer (same class as in practice7.ipynb)."""
import torch.nn as nn
from transformers import DistilBertModel, DistilBertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class DistilBertWithClassifier(DistilBertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.distilbert = DistilBertModel(config)              # pretrained encoder (fine-tuned too)
        self.classifier = nn.Sequential(                       # classification layer (head)
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(config.dim, 256),
            nn.ReLU(),
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(256, config.num_labels),
        )
        self.post_init()                                       # init weights of the new head

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        cls_token = outputs.last_hidden_state[:, 0]            # [CLS] token representation
        logits = self.classifier(cls_token)

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits)
