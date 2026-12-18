import os
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel
from shekar import Normalizer

# -----------------------------
# 1. Config
# -----------------------------
MODEL_DIR = "/home/ehsan/Mount/AITextDetection/models/Qwen/persian-ai-detector-qwen"       # Folder copied from Google Drive
BASE_MODEL_ID = "/home/ehsan/Mount/AITextDetection/models/Qwen/qwen3.5_0.8b_base"       # Or local path if offline

MAX_LEN = 512
THRESHOLD = 0.570                           # Replace with your printed best_threshold!

# Pick best device & dtype automatically
if torch.cuda.is_available():
    device = torch.device("cuda")
    AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    device = torch.device("cpu")
    AMP_DTYPE = torch.float32  # CPU needs float32 for full op compatibility

print(f"Using device={device}, dtype={AMP_DTYPE}")

# -----------------------------
# 2. Load Tokenizer, Backbone + LoRA & Classifier
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

base_backbone = AutoModel.from_pretrained(BASE_MODEL_ID, dtype=AMP_DTYPE)
backbone = PeftModel.from_pretrained(
    base_backbone,
    os.path.join(MODEL_DIR, "lora_adapter"),
)
# Optional: merge LoRA weights into base model for faster inference
backbone = backbone.merge_and_unload()

hidden_size = getattr(
    getattr(backbone.config, "text_config", None),
    "hidden_size",
    getattr(backbone.config, "hidden_size", None),
)
assert hidden_size is not None

class PersianAIDetector(nn.Module):
    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.classifier(pooled.float())

model = PersianAIDetector(backbone, hidden_size)

# Load trained classification head
cls_state = torch.load(
    os.path.join(MODEL_DIR, "classifier.pt"),
    map_location="cpu",
    weights_only=True,
)
model.classifier.load_state_dict(cls_state)
model.to(device)
model.eval()

normalizer = Normalizer()

# -----------------------------
# 4. Predict Function (Single or Batch)
# -----------------------------
@torch.inference_mode()
def predict(texts, threshold=THRESHOLD, batch_size=16):
    if isinstance(texts, str):
        texts = [texts]

    # Must match training normalization!
    norm_texts = list(normalizer(texts))
    results = []

    for i in range(0, len(norm_texts), batch_size):
        chunk = norm_texts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            max_length=MAX_LEN,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(input_ids, attention_mask)
        else:
            logits = model(input_ids, attention_mask)

        probs = torch.softmax(logits.float(), dim=-1)
        p_ai_list = probs[:, 1].cpu().tolist()

        for orig_text, p_ai in zip(texts[i : i + batch_size], p_ai_list):
            label = "ai" if p_ai >= threshold else "human"
            results.append({
                "label": label,
                "prob_ai": round(p_ai, 4),
                "prob_human": round(1.0 - p_ai, 4),
                "text_preview": orig_text[:60],
            })

    return results

