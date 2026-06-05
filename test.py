import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 1. Đường dẫn tới mô hình bạn tự train
MODEL_PATH = "./model_storage/car_sentiment"

print("--- Đang tải mô hình PhoBERT lên bộ nhớ... ---")

# 2. SỬA Ở ĐÂY: Load Tokenizer thẳng từ VinAI gốc, ép dùng bản slow để không bị lỗi backend
tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2", use_fast=False)

# Model thì vẫn load từ thư mục kết quả của bạn
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

# (Giữ nguyên đoạn code label_mapping và hàm predict_sentiment phía dưới...)
label_mapping = {0: "Negative (Chê)", 1: "Neutral (Trung tính)", 2: "Positive (Khen)"}


def predict_sentiment(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        outputs = model(**inputs)
    probabilities = F.softmax(outputs.logits, dim=1).squeeze().tolist()
    pred_label_idx = probabilities.index(max(probabilities))
    final_label = label_mapping[pred_label_idx]
    confidence = max(probabilities) * 100

    print("\n" + "=" * 50)
    print(f"📝 Câu test: '{text}'")
    print(f"📊 Kết quả: {final_label} ({confidence:.2f}%)")
    print("=" * 50)


if __name__ == "__main__":
    # predict_sentiment("Xe đi ồn vãi chưởng, tôn vỏ mỏng dính đi cao tốc ù hết cả tai")
    # predict_sentiment("Bản cao cấp lăn bánh ở tỉnh tầm bao nhiêu tiền thế các bác?")
    # predict_sentiment("Máy êm, nội thất rộng rãi sang xịn mịn, đáng đồng tiền bát gạo")
    predict_sentiment("Xe này rộng, nhưng cao quá ")