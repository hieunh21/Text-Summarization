# Dự án Tóm tắt Văn bản Tiếng Việt với Llama 3.2

## Mô tả Dự án

Dự án này thực hiện **fine-tune mô hình Llama 3.2-1B-Instruct** để tóm tắt các bài báo tiếng Việt. Mô hình được huấn luyện trên tập dữ liệu tin tức tiếng Việt và có khả năng tạo ra các tóm tắt ngắn gọn, súc tích giữ được ý chính của bài báo gốc.

## Mục tiêu

- Fine-tune mô hình ngôn ngữ lớn (Llama 3.2-1B-Instruct) cho tác vụ tóm tắt văn bản tiếng Việt
- Tối ưu hóa mô hình bằng kỹ thuật LoRA (Low-Rank Adaptation) để giảm chi phí tính toán
- Đánh giá hiệu quả của mô hình thông qua các chỉ số ROUGE và BLEU
- Tạo ra công cụ tóm tắt tin tức tiếng Việt tự động

## Dữ liệu

### Nguồn dữ liệu
- **Link**: [https://huggingface.co/datasets/nam194/vietnews](https://huggingface.co/datasets/nam194/vietnews)
- **Mô tả**: Tập dữ liệu tin tức tiếng Việt với cặp văn bản gốc và tóm tắt tương ứng

### Cấu trúc dữ liệu
Dữ liệu được chia thành 3 tập:
- **Training set**: `train_llama_3500.csv` - 3,500 mẫu
- **Validation set**: `val_llama_500.csv` - 500 mẫu  
- **Test set**: `test_llama_500.csv` - 500 mẫu

Mỗi file CSV có 3 cột:
- `instruction`: Hướng dẫn tóm tắt ("Tóm tắt bài báo sau")
- `input`: Văn bản bài báo gốc
- `output`: Tóm tắt chuẩn

## Cấu trúc Dự án

```
Text Summarization/
│
├── Finetune_Llama.ipynb         # Notebook fine-tune mô hình
├── TestLlamaFinetune.ipynb      # Notebook kiểm tra và đánh giá mô hình
├── README.md                     # File mô tả dự án này
│
└── data/                         # Thư mục chứa dữ liệu
    ├── train_llama_3500.csv     # Dữ liệu huấn luyện
    ├── val_llama_500.csv        # Dữ liệu validation
    └── test_llama_500.csv       # Dữ liệu kiểm tra
```

## Công nghệ Sử dụng

### Framework & Thư viện
- **Unsloth**: Tối ưu hóa quá trình fine-tune LLM
- **Transformers** (Hugging Face): Làm việc với mô hình ngôn ngữ
- **TRL** (Transformer Reinforcement Learning): SFTTrainer cho supervised fine-tuning
- **PEFT**: Parameter-Efficient Fine-Tuning với LoRA
- **PyTorch**: Framework deep learning

### Mô hình cơ sở
- **Model**: `unsloth/Llama-3.2-1B-Instruct`
- **Max sequence length**: 2048 tokens
- **Quantization**: 4-bit loading để tối ưu VRAM

### Metrics đánh giá
- **ROUGE-1**: Đo độ chồng lấp unigram
- **ROUGE-2**: Đo độ chồng lấp bigram
- **ROUGE-L**: Đo chuỗi con chung dài nhất
- **BLEU**: Đo độ chính xác n-gram

## Cấu hình Fine-tuning

### LoRA Configuration
```python
r = 16                          # Rank của LoRA
lora_alpha = 32
lora_dropout = 0.05
target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]
```

### Training Configuration
```python
per_device_train_batch_size = 4
gradient_accumulation_steps = 4
learning_rate = 1e-4
num_train_epochs = 3
lr_scheduler_type = "cosine"
warmup_ratio = 0.05
weight_decay = 0.01
max_grad_norm = 0.3
optimizer = "adamw_8bit"
```

## Hướng dẫn Sử dụng

### 1. Fine-tune Mô hình

Mở và chạy notebook `Finetune_Llama.ipynb`:

```bash
# Cài đặt dependencies
!pip install -q "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install -q transformers sentence-transformers rouge-score sacrebleu nltk datasets accelerate
```

**Các bước chính**:
1. Load mô hình Llama 3.2-1B-Instruct
2. Chuẩn bị dữ liệu từ CSV
3. Áp dụng chat template cho định dạng instruction
4. Cấu hình LoRA adapter
5. Huấn luyện với SFTTrainer
6. Lưu mô hình đã fine-tune

### 2. Kiểm tra và Đánh giá

Mở và chạy notebook `TestLlamaFinetune.ipynb`:

**Tính năng**:
- Load mô hình đã fine-tune
- Tóm tắt từng văn bản đơn lẻ
- Đánh giá trên toàn bộ test set
- Tính toán các metrics: ROUGE-1, ROUGE-2, ROUGE-L, BLEU
- Hiển thị bảng kết quả đánh giá

**Ví dụ sử dụng**:
```python
# Khởi tạo model
llama = LlamaFineTunedSummarizer(
    model_path="/path/to/finetuned/model",
    use_gpu=True
)

# Tóm tắt một văn bản
summary = llama.summarize(text, max_length=100)

# Đánh giá trên test set
results, model = run_tests_from_csv(
    model_path=MODEL_PATH,
    csv_path=CSV_PATH,
    max_length=100,
    max_samples=None
)
```

## Prompt Engineering

Mô hình được huấn luyện với prompt template sau:

```
Tóm tắt bài báo sau bằng tiếng Việt, giữ đầy đủ ý chính, 
diễn đạt lại tự nhiên và ngắn gọn:

[Văn bản gốc]
```

Định dạng chat sử dụng Llama 3.2 chat template:
```
<|start_header_id|>user<|end_header_id|>
[User prompt]

<|start_header_id|>assistant<|end_header_id|>
[Model response]
```

## Kết quả Đạt được

### Kết quả trên Test Set (500 mẫu)

Mô hình sau khi fine-tune đạt được các chỉ số sau trên tập test:

| Chỉ số | Điểm số | Mô tả |
|--------|---------|-------|
| **ROUGE-1 F1** | **0.5387** | Độ chồng lấp unigram - Đo khả năng giữ lại từ khóa quan trọng |
| **ROUGE-2 F1** | **0.2344** | Độ chồng lấp bigram - Đo khả năng giữ lại cụm từ |
| **ROUGE-L F1** | **0.3316** | Chuỗi con chung dài nhất - Đo tính mạch lạc |
| **BLEU** | **0.1097** | Độ chính xác n-gram - Đo sự tương đồng tổng thể |

### Phân tích Kết quả

✅ **ROUGE-1 (0.54)**: Kết quả khá tốt, cho thấy mô hình giữ được hơn 50% từ khóa quan trọng từ văn bản gốc

✅ **ROUGE-2 (0.23)**: Mức độ trung bình tốt, mô hình bắt đầu hiểu được ngữ cảnh và các cụm từ

✅ **ROUGE-L (0.33)**: Cho thấy mô hình tạo ra các chuỗi có tính mạch lạc, giữ được trật tự thông tin

✅ **BLEU (0.11)**: Điểm BLEU thấp là bình thường cho tác vụ tóm tắt vì mô hình được khuyến khích paraphrase chứ không sao chép y nguyên

### Khả năng của Mô hình

Mô hình sau khi fine-tune có khả năng:
- ✅ Tóm tắt các bài báo tiếng Việt dài thành đoạn ngắn gọn
- ✅ Giữ được các thông tin chính, ý quan trọng
- ✅ Diễn đạt tự nhiên, mạch lạc theo phong cách tiếng Việt
- ✅ Xử lý được các văn bản có độ dài khác nhau (tối đa 2048 tokens)
- ✅ Tạo ra tóm tắt có độ dài linh hoạt (có thể điều chỉnh tham số max_length)

### Ví dụ Tóm tắt

**Văn bản gốc** (đoạn tin tức về giáo dục):
> Sáng 24/11, Bộ Giáo dục và Đào tạo công bố kế hoạch triển khai chương trình nâng cao kỹ năng số cho học sinh bậc THCS và THPT trên toàn quốc. Chương trình nhấn mạnh vào các nội dung như an toàn thông tin, tư duy thuật toán và ứng dụng trí tuệ nhân tạo trong học tập hằng ngày. Bộ cho biết việc bổ sung kiến thức số là cần thiết trong bối cảnh chuyển đổi số đang diễn ra mạnh mẽ ở nhiều lĩnh vực...

**Tóm tắt do mô hình tạo ra**:
> Bộ Giáo dục và Đào tạo công bố kế hoạch triển khai chương trình nâng cao kỹ năng số cho học sinh THCS và THPT. Chương trình tập trung vào an toàn thông tin, tư duy thuật toán và ứng dụng AI, sẽ được thí điểm tại 30 trường ở Hà Nội, Đà Nẵng và TP.HCM trước khi triển khai rộng rãi từ năm học 2026-2027.

## Cài đặt Thư viện

```bash
pip install transformers
pip install sentence-transformers
pip install rouge-score
pip install sacrebleu
pip install nltk
pip install datasets
pip install accelerate
pip install huggingface_hub
pip install trl
pip install pandas
```


## License
Dự án sử dụng:
- Mô hình Llama 3.2 (tuân theo Llama 3 Community License)
- Dữ liệu từ [nam194/vietnews](https://huggingface.co/datasets/nam194/vietnews)

