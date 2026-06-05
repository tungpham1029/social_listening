import re

def clean_input_text(text_input):
    # 1. Kiểm tra kiểu dữ liệu đầu vào an toàn
    if not isinstance(text_input, str) or not text_input.strip():
        return ""
    text_str = text_input.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text_str = re.sub(r"<.*?>", "", text_str)
    text_str = re.sub(r"http\S+|www\S+", "", text_str)
    text_str = re.sub(r'[^\w\s\.,\?!\-\(\);:\'\"“”]', '', text_str)
    text_str = re.sub(r'\s+', ' ', text_str)

    return text_str.strip()