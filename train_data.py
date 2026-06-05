import json
import re
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, help='dataset: car_topic, car_sentiment', default="None")

args = parser.parse_args()

data_set = args.dataset

os.makedirs("model_storage", exist_ok=True)

def clean_text(text_input):
    # 1. Kiểm tra kiểu dữ liệu đầu vào an toàn
    if not isinstance(text_input, str) or not text_input.strip():
        return ""
    text_str = text_input.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text_str = re.sub(r"<.*?>", "", text_str)
    text_str = re.sub(r"http\S+|www\S+", "", text_str)
    text_str = re.sub(r'[^\w\s\.,\?!\-\(\);:\'\"“”]', '', text_str)
    text_str = re.sub(r'\s+', ' ', text_str)

    return text_str.strip()

# =====================================================
# 1. LOAD DATA
# =====================================================

with open(f"data/{data_set}.json","r",encoding="utf-8") as f:
    raw_data = json.load(f)

with open("data_generation.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)
list_labels = CONFIG[data_set]['labels']
label_mapping = {label: index for index, label in enumerate(list_labels)}

texts = []
labels = []
empty_count = 0

for item in raw_data:
    text = clean_text(item["comment"])

    if text.strip() == "":
        empty_count += 1
        continue

    texts.append(text)
    labels.append(label_mapping[item["label"]])

print(f"Filtered empty texts: {empty_count}")

# =====================================================
# 2. TRAIN / VALIDATION SPLIT
# =====================================================
train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print(f"Train size: {len(train_texts)}")
print(f"Validation size: {len(val_texts)}")

# =====================================================
# 3. LOAD PHOBERT
# =====================================================
MODEL_NAME = "vinai/phobert-base-v2"
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(list_labels)
)

# =====================================================
# 4. TOKENIZATION
# =====================================================
def tokenize_function(texts, labels):
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=128
    )
    return Dataset.from_dict(
        {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "label": labels
        }
    )

train_dataset = tokenize_function(
    train_texts,
    train_labels
)

val_dataset = tokenize_function(
    val_texts,
    val_labels
)

# =====================================================
# 5. METRICS
# =====================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(
        logits,
        axis=1
    )
    accuracy = accuracy_score(
        labels,
        preds
    )
    f1_macro = f1_score(
        labels,
        preds,
        average="macro"
    )
    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro
    }

# =====================================================
# 6. TRAINING CONFIG
# =====================================================
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    save_total_limit=3,
    logging_steps=10
)

# =====================================================
# 7. TRAINER
# =====================================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# =====================================================
# 8. TRAIN
# =====================================================
print(
    "\n=== START TRAINING PHOBERT TOPIC CLASSIFIER ===\n"
)
trainer.train()

# =====================================================
# 9. BEST CHECKPOINT
# =====================================================
print(
    "\nBest checkpoint:"
)
print(
    trainer.state.best_model_checkpoint
)

# =====================================================
# 10. SAVE BEST MODEL FOR DEPLOYMENT
# =====================================================
MODEL_SAVE_PATH = (
    f"./model_storage/{data_set}"
)
os.makedirs(
    MODEL_SAVE_PATH,
    exist_ok=True
)
trainer.save_model(
    MODEL_SAVE_PATH
)
tokenizer.save_pretrained(
    MODEL_SAVE_PATH
)
print(
    f"\nModel saved to: {MODEL_SAVE_PATH}"
)

# =====================================================
# 11. EVALUATION
# =====================================================
print(
    "\n=== VALIDATION RESULT ===\n"
)
predictions = trainer.predict(
    val_dataset
)
preds = np.argmax(
    predictions.predictions,
    axis=1
)
accuracy = accuracy_score(
    val_labels,
    preds
)
f1_macro = f1_score(
    val_labels,
    preds,
    average="macro"
)
print(
    f"Accuracy : {accuracy:.4f}"
)
print(
    f"F1 Macro : {f1_macro:.4f}"
)
print(
    "\nClassification Report:\n"
)
print(
    classification_report(
        val_labels,
        preds,
        target_names=list_labels
    )
)
