import os
import json
import time
from typing import List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
import argparse
from dotenv import load_dotenv
load_dotenv()

os.makedirs("data", exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError(
        "Missing GEMINI_API_KEY. Please set it in environment or .env file"
    )

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, help='dataset: car_topic, car_sentiment', default="None")

args = parser.parse_args()

data_set = args.dataset
print(f"Gen data: {data_set = }")
with open("data_generation.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)
with open(f"prompt/{data_set}.txt", "r", encoding='utf8') as f:
    prompt = f.read()
data_set_config = CONFIG[data_set]

# 1. Định nghĩa cấu trúc JSON mong muốn bằng Pydantic
list_labels = data_set_config['labels']
class DataSetItem(BaseModel):
    # comment: str = Field(
    #     description="Bình luận tiếng Việt tự nhiên về xe ô tô (khen, chê, hỏi han, so sánh, teencode...)")
    # sentiment: str = Field(description="Cảm xúc của bình luận, chỉ nhận 1 trong 3 giá trị: positive, negative, neutral")

    comment: str = Field(
        description=(data_set_config['description'])
    )
    print(f"Chủ đề của bình luận. Chỉ được phép nhận 1 trong {len(list_labels)} giá trị chính xác: {' | '.join(list_labels)}")
    label: str = Field(
        description=f"Chủ đề của bình luận. Chỉ được phép nhận 1 trong {len(list_labels)} giá trị chính xác: {' | '.join(list_labels)}"
    )

class Dataset(BaseModel):
    data: List[DataSetItem]
client = genai.Client()

def generate_batch(batch_index: int, num_samples: int = 200) -> list:
    print(f"--- Đang sinh Batch {batch_index} ({num_samples} câu)... ---")

    # Prompt cực kỳ ngắn gọn vì cấu trúc đã được định nghĩa trong Pydantic Schema ở trên
    try:
        # Gọi Gemini và ép cấu trúc đầu ra theo Pydantic Schema
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt.format(
                num_samples=num_samples,
                batch_index=batch_index
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=Dataset,
                temperature=1.0  # Tăng độ sáng tạo để câu thoại đa dạng, không bị rập khuôn
            ),
        )

        # Parse kết quả JSON trả về
        result_json = json.loads(response.text)
        return result_json.get("data", [])
    except Exception as e:
        print(f"Lỗi xảy ra tại Batch {batch_index}: {e}")
        return []


# 3. Tiến hành chạy vòng lặp sinh đủ 1.000 câu (5 batches x 200 câu)
all_data = []
total_batches = data_set_config['total_batches']
samples_per_batch = data_set_config['samples_per_batch']
print(f'{total_batches = } {samples_per_batch = }')
for i in range(1, total_batches + 1):
    batch_data = generate_batch(batch_index=i, num_samples=samples_per_batch)
    all_data.extend(batch_data)

    # Nghỉ 5-10 giây giữa các batch để tránh bị bóp băng thông API (Rate Limit)
    if i < total_batches:
        print(f"Đang nghỉ ngắn trước khi sang batch tiếp theo... Have {len(all_data)}s comments")
        time.sleep(8)

# 4. Lưu toàn bộ 1.000 câu vào file JSON
output_file = data_set_config['output_file']
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(all_data, f, ensure_ascii=False, indent=4)

print(f"\n✅ Hoàn thành! Đã tạo thành công {len(all_data)} comment và lưu tại '{output_file}'")