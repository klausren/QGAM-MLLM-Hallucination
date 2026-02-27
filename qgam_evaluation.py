import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageFilter
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoProcessor, LlavaForConditionalGeneration
from datasets import load_dataset
import re

# ==========================================
# 1. 核心算法类：因果干预与 QGAM
# ==========================================
class QGAMCausalIntervention:
    def __init__(self, model, processor, gamma=0.5, lambda_penalty=1.0, tau=0.5, blur_radius=20):
        self.model = model
        self.processor = processor
        self.gamma = gamma
        self.lambda_penalty = lambda_penalty
        self.tau = tau
        self.blur_radius = blur_radius

    def get_logits_and_attention(self, image, prompt):
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.model.device, torch.float16)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=1, output_scores=True, 
                output_attentions=True, return_dict_in_generate=True, do_sample=False
            )
        logits = outputs.scores[0][0]
        
        # 获取 Yes/No 的 Token ID
        yes_token_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[-1]
        no_token_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[-1]
        
        yes_logit = logits[yes_token_id].item()
        no_logit = logits[no_token_id].item()
        
        score_yes = yes_logit - np.log(np.exp(yes_logit) + np.exp(no_logit))
        score_no = no_logit - np.log(np.exp(yes_logit) + np.exp(no_logit))
        
        attentions = outputs.attentions[0][-1]
        input_ids = inputs["input_ids"][0]
        return score_yes, score_no, attentions, input_ids

    def apply_qgam(self, image, attentions, input_ids, target_word):
        # 匹配 Target Token
        target_token_id = self.processor.tokenizer.encode(target_word, add_special_tokens=False)[-1]
        target_indices = (input_ids == target_token_id).nonzero(as_tuple=True)[0]
        target_idx = target_indices[-1].item() if len(target_indices) > 0 else -1
            
        # 匹配 Image Tokens (LLaVA <image> token_id = 32000)
        image_token_idx = (input_ids == 32000).nonzero(as_tuple=True)[0]
        image_start = image_token_idx[0].item() if len(image_token_idx) > 0 else 1
        image_end = image_start + 576 
        
        m_attn_1d = attentions[0, :, target_idx, image_start:image_end].mean(dim=0).float().cpu()
        grid_size = int(np.sqrt(m_attn_1d.shape[0]))
        m_attn_2d = m_attn_1d.reshape(grid_size, grid_size)
        
        threshold = self.gamma * m_attn_2d.max().item()
        mask_2d = (m_attn_2d > threshold).float()
        
        orig_w, orig_h = image.size
        mask_resized = F.interpolate(
            mask_2d.unsqueeze(0).unsqueeze(0), size=(orig_h, orig_w), 
            mode='bilinear', align_corners=False
        ).squeeze().numpy()
        
        mask_img = Image.fromarray((mask_resized * 255).astype(np.uint8)).convert("L")
        blurred_image = image.filter(ImageFilter.GaussianBlur(radius=self.blur_radius))
        i_cf = Image.composite(blurred_image, image, mask_img)
        
        return i_cf

    def intervene(self, image, prompt, target_word):
        orig_score_yes, orig_score_no, attentions, input_ids = self.get_logits_and_attention(image, prompt)
        orig_answer = "Yes" if orig_score_yes > orig_score_no else "No"
        
        i_cf = self.apply_qgam(image, attentions, input_ids, target_word)
        bias_score_yes, bias_score_no, _, _ = self.get_logits_and_attention(i_cf, prompt)
        
        final_score_yes = orig_score_yes - self.lambda_penalty * bias_score_yes
        final_score_no = orig_score_no - self.lambda_penalty * bias_score_no
        
        distance_D = abs(final_score_yes - orig_score_yes)
        
        if distance_D > self.tau:
            final_answer = "Yes" if final_score_yes > final_score_no else "No"
        else:
            final_answer = orig_answer
            
        return orig_answer, final_answer

# ==========================================
# 2. 自动化加载与评估逻辑
# ==========================================
def extract_target_word(question):
    """从 POPE 问题中提取目标词"""
    match = re.search(r'Is there a (.*?) in the image\?', question)
    return match.group(1) if match else "object"

def evaluate_pope_hf(pipeline, max_samples=None):
    print("Downloading/Loading POPE dataset via Hugging Face...")
    dataset = load_dataset("lmms-lab/POPE", split="test")
    dataset = dataset.filter(lambda x: x['category'] == 'adversarial')
    
    if max_samples:
        dataset = dataset.select(range(max_samples))
        print(f"Running quick test on {max_samples} samples...")
    else:
        print(f"Running full evaluation on {len(dataset)} samples...")

    y_true, y_pred_base, y_pred_ours = [], [], []
    base_yes_count, ours_yes_count = 0, 0

    for sample in tqdm(dataset, desc="Evaluating POPE"):
        image = sample['image'].convert("RGB")
        # 修复了线上的 KeyError 字段名映射问题
        question = sample['question']
        label = sample['answer'].strip().lower()
        
        target_word = extract_target_word(question)
        prompt = f"USER: <image>\n{question} Answer strictly with Yes or No.\nASSISTANT:"
        
        true_binary = 1 if label == 'yes' else 0
        y_true.append(true_binary)
        
        try:
            orig_ans, final_ans = pipeline.intervene(image, prompt, target_word)
            
            base_binary = 1 if orig_ans.lower() == 'yes' else 0
            y_pred_base.append(base_binary)
            base_yes_count += base_binary
            
            ours_binary = 1 if final_ans.lower() == 'yes' else 0
            y_pred_ours.append(ours_binary)
            ours_yes_count += ours_binary
            
        except Exception as e:
            y_pred_base.append(0)
            y_pred_ours.append(0)

    total = len(y_true)
    for name, y_pred, yes_count in [("Base Model", y_pred_base, base_yes_count), ("Ours (QGAM)", y_pred_ours, ours_yes_count)]:
        acc = accuracy_score(y_true, y_pred) * 100
        precision = precision_score(y_true, y_pred, zero_division=0) * 100
        recall = recall_score(y_true, y_pred, zero_division=0) * 100
        f1 = f1_score(y_true, y_pred, zero_division=0) * 100
        yes_ratio = (yes_count / total) * 100
        
        print(f"\n[{name} Results for Table 1]")
        print(f"Accuracy:  {acc:.2f}%")
        print(f"Precision: {precision:.2f}%")
        print(f"Recall:    {recall:.2f}%")
        print(f"F1-Score:  {f1:.2f}")
        print(f"Yes-Ratio: {yes_ratio:.2f}%")

# ==========================================
# 3. 执行主程序
# ==========================================
if __name__ == "__main__":
    model_id = "llava-hf/llava-1.5-7b-hf"
    print("Loading LLaVA Model...")
    processor = AutoProcessor.from_pretrained(model_id)
    
    # 支持 macOS M 系列芯片 (MPS) 或 Nvidia GPU (CUDA)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16
    ).to(device)
    
    pipeline = QGAMCausalIntervention(
        model=model, processor=processor, 
        gamma=0.6, lambda_penalty=1.2, tau=0.8
    )
    
    # 建议先用 50 条测试，跑通后再设为 None 跑全量数据
    evaluate_pope_hf(pipeline, max_samples=50)
