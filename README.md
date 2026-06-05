# Social Listening API

## Overview

Hệ thống Social Listening tiếng Việt sử dụng mô hình PhoBERT để:

1. Xác định bình luận có thuộc lĩnh vực ô tô hay không.
   - cars
   - others
2. Nếu thuộc lĩnh vực ô tô, thực hiện phân tích cảm xúc:
   - Positive
   - Neutral
   - Negative

Hệ thống được triển khai dưới dạng REST API bằng FastAPI.

## Architecture

          Client
            |
            v
        FastAPI
            |
            v
    PhoBERT Topic Classifier
            |
        +--> others -> return
            |
        +--> cars
              |
              v
      PhoBERT Sentiment Classifier
              |
              v
           Response

## I. Chiến lược xây dựng dữ liệu để huấn luyện
### I.1. Nguồn gốc dữ liệu huấn luyện
- Do không có sẵn tập dữ liệu được gán nhãn cho bài toán Social Listening tiếng Việt trong phạm vi bài test 
- Dữ liệu huấn luyện được tạo theo hướng Synthetic Data Generation sử dụng Large Language Model (LLM).

### I.2. Dataset 1: Car Topic
### I.2.1 Mục tiêu:
    Xác định bình luận có thuộc lĩnh vực ô tô hay không.
    Mục đích của bước này là xây dựng tầng định tuyến (Routing Layer) trước khi thực hiện phân tích cảm xúc.
### I.2.2 Các nhãn:
    cars
    others
### I.2.3. Dữ liệu được sinh với tỷ lệ cân bằng:
    50% bình luận liên quan đến ô tô
    50% bình luận thuộc các lĩnh vực khác
### I.2.4. Ví dụ:
    Xe này cách âm khá tốt              -> cars
    Hôm nay giá vàng tăng mạnh          -> others

### I.3. Dataset 2: Car Sentiment Classification
### I.3.1. Mục tiêu:
    Phân loại cảm xúc của các bình luận đã được xác định thuộc lĩnh vực ô tô.
    Dữ liệu được sinh với phân phối tương đối cân bằng giữa các nhóm cảm xúc nhằm giảm hiện tượng lệch nhãn trong quá trình huấn luyện.
### I.3.2. Các nhãn:
    negative
    neutral
    positive
### I.3.3. Ví dụ:
    Xe chạy rất đầm và tiết kiệm xăng     -> positive
    Hao nhiên liệu hơn kỳ vọng            -> negative
    Ai biết giá lăn bánh bản này không    -> neutral
### I.3.4. Lý do tách thành hai mô hình
    Thay vì huấn luyện một mô hình duy nhất cho tất cả các lĩnh vực, bài toán được chia thành hai tầng:
    Topic Classification → Sentiment Classification
    Lý do:
        Giảm nhiễu dữ liệu giữa các ngành.

## II. Train Data
### II.1. Dataset
#### Topic Dataset
    
    | Label | Samples |
    |---------|---------|
    | cars | 250 |
    | others | 250 |
    
#### Sentiment Dataset
    
    | Label | Samples |
    |---------|---------|
    | positive | 500 |
    | neutral | 500 |
    | negative | 500 |
### II.2. Fine-tune PhoBERT
### II.2.1. Tại sao chọn PhoBERT Fine-tuning
#### Thay vì huấn luyện mô hình từ đầu (Train From Scratch), dự án sử dụng mô hình PhoBERT đã được pretrain cho tiếng Việt và thực hiện Fine-tuning trên tập dữ liệu của bài toán.

    Comment tiếng Việt
            ↓
    Topic Classification
            ↓
    Sentiment Classification

Pipeline:

    Comment
        ↓
    PhoBERT
        ↓
    Classification Head
Phương Pháp:

    AutoModelForSequenceClassification + vinai/phobert-base-v2 

Ưu điểm:

    - PhoBERT được huấn luyện trên lượng lớn văn bản tiếng Việt và đã học được:
        - Ngữ pháp tiếng Việt
            - Từ ghép
            - Từ viết tắt
            - Ngữ cảnh
    - PhoBERT thường hiểu tốt hơn BERT tiếng Anh.
    - Chỉ cần vài trăm đến vài nghìn mẫu.
    - Không cần GPU mạnh
Nhược điểm:

    - Train chậm
    - Cần nhiều RAM

### II.3. Tại sao dùng Train / Validation Split
    - 80% train
    - 20% validation
Mục đích của việc tách Validation là để đánh giá khả năng tổng quát hóa (Generalization) của mô hình trên dữ liệu chưa từng xuất hiện trong quá trình huấn luyện.
### II.4. Tại Sao MaxLength = 128
    Lý do:
    Comment mạng xã hội thường ngắn:
        - Xe đẹp thật
        - Bản này giá bao nhiêu vậy
        - Hao xăng quá
        - ít khi vượt 128 token
        - Giảm: 256 → 128
    Giúp:
        - Train nhanh hơn
        - Giảm RAM
        - Giảm CPU

    Mà gần như không mất thông tin.
### II.5. Tại sao dùng F1 Macro
Accuracy có thể gây hiểu nhầm khi dữ liệu mất cân bằng.

    Ví dụ:
        - Positive = 90%
        - Negative = 10%
    Nếu Model dự đoán toàn bộ là Positive 
        - Accuracy = 90%
    nhưng thực tế vô dụng.
F1 Macro:

    Tính F1 riêng từng class
    Lấy trung bình
    -> nên phản ánh tốt hơn chất lượng mô hình.
### II.6. Best Checkpoint Selection
    load_best_model_at_end=True

    Trong quá trình train:
        - Epoch 1
        - Epoch 2
        - Epoch 3
    không phải epoch cuối luôn tốt nhất.

    Ví dụ:
        - Epoch 1 : F1 = 0.89
        - Epoch 2 : F1 = 0.94
        - Epoch 3 : F1 = 0.92
    
    Model tốt nhất là:
        - Epoch 2
    
    nên Trainer sẽ tự động restore checkpoint đó.
### II.7. Hardware Constraint

Mô hình được huấn luyện trên:

    - CPU: Intel Core i5-8250U, 8GB RAM, OS Ubuntu 22.04.5 LTS
    - Không sử dụng GPU

Do giới hạn tài nguyên:

    - Epoch được giới hạn ở mức 3.
    - Max Length giảm từ 256 xuống 128.
    - Dataset được giữ ở quy mô nhỏ.

Nếu có GPU, có thể:

    - Tăng kích thước dataset.
    - Tăng số epoch.
    - Thử các mô hình lớn hơn.
    - Tối ưu chất lượng mô hình.

## III. Những cách khác có thể train
### III.1. Check String
    if "xe" in text:
    hoặc:
    if "hao xăng" in text:
    Ưu điểm:
        - Rất nhanh
        - Không cần train
    Nhược điểm:
        - Khó mở rộng
        - Độ chính xác thấp
### III.2. TF-IDF + Machine Learning
    Pipeline:
        Comment
            ↓
        TF-IDF
            ↓
        Logistic Regression
    hoặc:
        Comment
            ↓
        TF-IDF
            ↓
        SVM
    
    Ưu điểm:
        - Train cực nhanh trên CPU
        - Dễ triển khai
    
    Nhược điểm:
        - Không hiểu ngữ cảnh

### III.3. FastText
    Pipeline:
        Comment
            ↓
        FastText
            ↓
        Classifier
    Ưu điểm:
        - Nhanh
        - Ít tài nguyên
    Nhược điểm:
        - Kém Transformer
### III.4. LLM Classification
    Ví dụ:
        - Gemini
        - GPT
        - Claude
    Prompt:
        - Classify this comment:
        ...
    Ưu điểm:
        - Không cần train
    Nhược điểm:
        - Tốn API cost
        - Độ trễ cao
        - Không phù hợp realtime

## IV. RestAPI
### IV.1. Tổng quan
    - Hệ thống cung cấp REST API phục vụ bài toán Social Listening trên dữ liệu tiếng Việt.
    - API nhận một bình luận đầu vào, thực hiện phân loại chủ đề (Topic Classification) trước
    - Sau đó định tuyến tới mô hình cảm xúc tương ứng để trả về kết quả phân tích.

### IV.1.1. Công nghệ sử dụng
    - FastAPI
    - Pydantic
    - PyTorch
    - Transformers (PhoBERT)
    - Uvicorn

    Lý do lựa chọn FastAPI:
        - Hiệu năng cao nhờ ASGI
        - Tự động sinh tài liệu Swagger/OpenAPI
        - Validation dữ liệu đầu vào bằng Pydantic
        - Dễ mở rộng sang nhiều mô hình NLP khác nhau
### IV.1.2. Endpoint
#### Method: POST 
#### Endpoint: /predict
    url = "127.0.0.1:8000/predict"
    
    payload = json.dumps({
        "text": "Xe này chạy rất êm và tiết kiệm nhiên liệu"
    })
    headers = {
      'x-api-key': 'api-key',
      'Content-Type': 'application/json'
    }
    
    response = requests.request("POST", url, headers=headers, data=payload)
#### Response
    {
      "comment": "Xe này chạy rất êm và tiết kiệm nhiên liệu",
      "detected_topic": "Ô tô",
      "sentiment": "Positive",
      "confidence": 97.42
    }

### IV.2. Luồng xử lý:
#### Client → FastAPI → Authentication -> Topic Classifier → Routing Layer → Sentiment Classifier → Response

### IV.2.1. Authentication
    - API được bảo vệ bằng API Key.
    - Header yêu cầu:
        X-API-Key: <your_api_key>
    - Nếu API Key không hợp lệ, hệ thống trả về:
        HTTP 403 Forbidden
### IV.2.2. Input Validation
    Kiểm tra:
        - Không rỗng
        - Độ dài tối đa 5000 ký tự
        - Loại bỏ ký tự điều khiển
        - Chuẩn hóa khoảng trắng
    Ví dụ:
        "Xe này ngon quá!!!!\n\n"
        được chuẩn hóa thành:
        "Xe này ngon quá!!!!"

### IV.2.3. Topic Classification
    Mô hình PhoBERT Topic Classifier xác định bình luận thuộc:
        - car
        - others
    Ví dụ:
        "Xe này hao xăng quá"
            → car
        "Hôm nay trời mưa quá"
            → others
### IV.2.4. Routing Layer
    Nếu:
        topic = car -> hệ thống chuyển tiếp sang mô hình Sentiment Classification.
    Nếu:
        topic = others -> hệ thống trả kết quả mặc định và kết thúc xử lý.
    Mục tiêu:
        - Giảm tài nguyên tính toán
        - Dễ mở rộng nhiều ngành trong tương lai

### IV.2.5. Sentiment Classification
    Mô hình PhoBERT Sentiment Classifier phân loại:
        - Positive
        - Neutral
        - Negative
    và trả về xác suất dự đoán cao nhất.

### IV.3. Error Handling
### IV.3.1. 400 Bad Request
    Dữ liệu đầu vào không hợp lệ.
        Ví dụ:
        {
          "detail": "Invalid input text"
        }
### IV.3.2. 403 Forbidden
    Sai API Key. 
        {
          "detail": "Authentication failed"
        }
### IV.3.3. 500 Internal Server Error
    Lỗi xử lý hệ thống.
        {
          "detail": "Internal error"
        }
### IV.3.4. 503 Service Unavailable
    Mô hình chưa được tải hoặc gặp lỗi khởi tạo.
        {
          "detail": "Model unavailable"
        }
### IV.4. Swagger Documentation
    Sau khi khởi động:
        uvicorn app.main:app --reload
        Tài liệu API có thể truy cập tại: http://localhost:8000/docs
        FastAPI tự động sinh giao diện Swagger UI để kiểm thử endpoint.

## V. Build & Run
### V.1. Installation
### V.1.1. Environment
    Tested on:
        - Python 3.10.12
        - Ubuntu 22.04 LTS
### V.1.2. Install Dependencies
    pip3 install -r requirement_dict/requirements_all.txt
### V.1.3. Configure Environment Variables
    Create .env file:
        - API_KEY=your_api_key
        - GEMINI_API_KEY=your_gemini_api_key
### V.2. Generate Training Data
    Topic Classification Dataset
        - python3 gen_data.py --dataset car_topic
        - Output:
            data/car_topic.json
    Sentiment Classification Dataset
        - python3 gen_data.py --dataset car_sentiment
        - Output:
            data/car_sentiment.json
### V.3. Train Models
    Topic Classifier
        - python3 train_data.py --dataset car_topic
        - Model output:
            model_storage/car_topic/
    Sentiment Classifier
        - python3 train_data.py --dataset car_sentiment
        - Model output:
            model_storage/car_sentiment/

    Quá trình huấn luyện được tự động hóa hoàn toàn. Hệ thống sẽ:
        - Chia tập dữ liệu thành tập huấn luyện (Train) và tập đánh giá (Validation) theo tỷ lệ 80/20
        - Thực hiện Fine-tuning mô hình PhoBERT trên tập Train
        - Đánh giá chất lượng mô hình bằng các chỉ số Accuracy và F1-Macro trên tập Validation
        - Tự động lựa chọn checkpoint có hiệu năng tốt nhất
        - Lưu mô hình đã chọn vào thư mục `model_storage` để phục vụ triển khai và suy luận (Inference)
### V.4. Run Locally
    uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
    Swagger UI:
        http://127.0.0.1:8000/docs
### V.5. Run With Docker
    Build & Start
        sudo docker compose up -d --build
    View Logs
        sudo docker compose logs -f
    Stop Service
        sudo docker compose down
    Remove Containers, Networks and Volumes
        sudo docker compose down -v
    
    Swagger UI:
        http://localhost:8000/docs
    Notes
    Các model sau khi huấn luyện (train) xong sẽ được gắn kết (mount) trực tiếp thông qua Docker
        volumes:
          - ./model_storage:/app/model_storage
    Nhờ cơ chế này:
        - Mô hình không bị đóng gói (bundle) trực tiếp vào bên trong Docker image.
        - Việc tái huấn luyện (re-train) mô hình hoàn toàn không yêu cầu phải build lại Docker image.
        - Kích thước của Docker image luôn được tối ưu ở mức siêu nhẹ, giúp quá trình triển khai (deployment) diễn ra nhanh hơn rất nhiều.

    Ưu điểm về mặt vận hành (Ops Benefits):
        - Tuân thủ nghiêm ngặt nguyên lý thiết kế Microservices. 
        - Thư mục model_storage đóng vai trò là một kho lưu trữ độc lập.
        - Khi các mô hình phân loại ngành hoặc mô hình cảm xúc được cập nhật phiên bản mới (fine-tune lại), hệ thống chỉ cần ghi đè file vào thư mục này trên Host Machine mà không gây ra bất kỳ thời gian chết (Zero Downtime) nào cho API đang chạy trong Container.
