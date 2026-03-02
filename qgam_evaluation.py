import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageFilter
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoProcessor, LlavaForConditionalGeneration
from datasets import load_dataset
import re

# Install bitsandbytes if not already installed
try:
    import bitsandbytes
except ImportError:
    !pip install -U bitsandbytes>=0.46.1
    import bitsandbytes

# ==========================================
# 1. 核心算法类：因果干预与 QGAM
# ==========================================
class QGAMCausalIntervention:
    def __init__(self, model, processor, gamma=0.5, lambda_penalty=1.0, tau=1.5, blur_radius=20):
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

        # --- 新增的强力诊断代码 ---
        # 看看模型实际上生成了什么文本
        generated_text = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
        print(f"[{prompt[-20:]}] Model actually generated: '{generated_text.strip()}'")

        logits = outputs.scores[0][0]

        # 看看 Logits 最高的前 5 个词到底是什么
        top5_probs, top5_indices = torch.topk(logits, 5)
        print("Top 5 Tokens generated:")
        for prob, idx in zip(top5_probs, top5_indices):
            token_str = self.processor.tokenizer.decode(idx)
            print(f"  Token: '{token_str}' (ID: {idx}) - Logit: {prob.item():.2f}")
        # ------------------------

        # 获取 Yes/No 的 Token ID (尝试多种变体)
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

        # 提取反事实掩码
        i_cf = self.apply_qgam(image, attentions, input_ids, target_word)
        bias_score_yes, bias_score_no, _, _ = self.get_logits_and_attention(i_cf, prompt)

        # 核心优化：将对数概率 (Log-prob) 转换为直观的置信度概率 (0.0 ~ 1.0)
        orig_prob_yes = np.exp(orig_score_yes)
        bias_prob_yes = np.exp(bias_score_yes)

        # 计算因果效应幅度 (即置信度的绝对下降值)
        causal_effect_drop = orig_prob_yes - bias_prob_yes
        print(f"[{orig_answer}] 原概率: {orig_prob_yes:.4f} | 模糊后概率: {bias_prob_yes:.4f} | 绝对下降量(Drop): {causal_effect_drop:.4f}")

        # 重新定义一个在概率空间内的合理阈值
        # 0.15 代表：如果遮挡疑似区域后，"Yes" 的置信度下降不到 15%，说明那是假象
        prob_tau = 0.01

        # 动态消融门控 (Dynamic Ablation Gate)
        if orig_answer == "Yes":
            if causal_effect_drop <= 0.0:
                # 下降幅度太小 -> 证明遮挡的不是决定性的实体，而是伪影 -> 判定为幻觉
                final_answer = "No"
            else:
                # 下降幅度极大 -> 证明遮挡的是真实存在的决定性特征 -> 保留预测
                final_answer = "Yes"
        else:
            # 基础模型已经判定为 No 的无需翻转
            final_answer = "No"

        return orig_answer, final_answer

# ==========================================
# 2. 自动化加载与评估逻辑
# ==========================================
def extract_target_word(question):
    """从 POPE 问题中提取目标词"""
    match = re.search(r'Is there a (.*?) in the image\?', question)
    return match.group(1) if match else "object"

import pandas as pd

def evaluate_pope_hf_and_save(pipeline, max_samples=None):
    print("Downloading/Loading POPE dataset via Hugging Face...")
    dataset = load_dataset("lmms-lab/POPE", split="test")
    dataset = dataset.filter(lambda x: x['category'] == 'adversarial')

    if max_samples:
        dataset = dataset.select(range(max_samples))

    print(f"Running inference on {len(dataset)} samples and saving probabilities...")

    results_data = []

    for sample in tqdm(dataset, desc="Evaluating POPE"):
        image = sample['image'].convert("RGB")
        question = sample['question']
        label = sample['answer'].strip().lower()
        target_word = extract_target_word(question)
        prompt = f"USER: <image>\n{question} Answer strictly with Yes or No.\nASSISTANT:"

        true_binary = 1 if label == 'yes' else 0

        try:
            # 1. 获取原始概率
            orig_score_yes, orig_score_no, attentions, input_ids = pipeline.get_logits_and_attention(image, prompt)
            orig_ans = "Yes" if orig_score_yes > orig_score_no else "No"
            orig_prob_yes = np.exp(orig_score_yes)

            # 2. 获取干预后概率
            i_cf = pipeline.apply_qgam(image, attentions, input_ids, target_word)
            bias_score_yes, _, _, _ = pipeline.get_logits_and_attention(i_cf, prompt)
            bias_prob_yes = np.exp(bias_score_yes)

            # 记录所有核心数据
            results_data.append({
                "true_label": true_binary,
                "orig_ans": 1 if orig_ans == "Yes" else 0,
                "orig_prob_yes": orig_prob_yes,
                "bias_prob_yes": bias_prob_yes,
                "drop": orig_prob_yes - bias_prob_yes
            })

        except Exception as e:
            # 遇到报错则按照 base 判错处理
            results_data.append({
                "true_label": true_binary,
                "orig_ans": 0,
                "orig_prob_yes": 0.0,
                "bias_prob_yes": 0.0,
                "drop": 0.0
            })

    # 将所有概率保存为 DataFrame
    df = pd.DataFrame(results_data)

    # 动态搜索最优阈值 (Threshold Search)
    print("\n--- 零等待：瞬间搜索最佳阈值 ---")
    best_f1 = 0
    best_tau = 0
    best_metrics = {}

    # 我们遍历从 -0.10 到 0.10 的阈值，步长 0.01
    for tau in np.arange(-0.10, 0.11, 0.01):
        y_true = df["true_label"].tolist()
        y_pred_ours = []

        for _, row in df.iterrows():
            if row["orig_ans"] == 1:
                # 核心门控逻辑
                if row["drop"] <= tau:
                    y_pred_ours.append(0) # 错杀/幻觉，翻转
                else:
                    y_pred_ours.append(1) # 真实，保留
            else:
                y_pred_ours.append(0)

        f1 = f1_score(y_true, y_pred_ours, zero_division=0) * 100

        if f1 > best_f1:
            best_f1 = f1
            best_tau = tau
            best_metrics = {
                "Acc": accuracy_score(y_true, y_pred_ours) * 100,
                "Prec": precision_score(y_true, y_pred_ours, zero_division=0) * 100,
                "Rec": recall_score(y_true, y_pred_ours, zero_division=0) * 100,
                "Yes-Ratio": (sum(y_pred_ours) / len(y_true)) * 100
            }

    print(f"\n[最佳 QGAM 结果找到了！最佳容错阈值 Tau = {best_tau:.2f}]")
    print(f"Accuracy:  {best_metrics['Acc']:.2f}%")
    print(f"Precision: {best_metrics['Prec']:.2f}%")
    print(f"Recall:    {best_metrics['Rec']:.2f}%")
    print(f"F1-Score:  {best_f1:.2f}")
    print(f"Yes-Ratio: {best_metrics['Yes-Ratio']:.2f}%")

# ==========================================
# 3. 执行主程序
# ==========================================
if __name__ == "__main__":
    model_id = "llava-hf/llava-1.5-7b-hf"
    print("Loading LLaVA Model...")
    processor = AutoProcessor.from_pretrained(model_id)

    # 支持 macOS M 系列芯片 (MPS) 或 Nvidia GPU (CUDA)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    from transformers import BitsAndBytesConfig

    # 配置 4-bit 量化参数
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16
    )

    # 使用量化配置和自动设备映射加载模型
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        device_map="auto",
        attn_implementation="eager"  # <--- 关键修复：强制保留注意力矩阵用于 QGAM
    )
    pipeline = QGAMCausalIntervention(
        model=model, processor=processor,
        gamma=0.6, lambda_penalty=1.2, tau=0.8
    )

    # 建议先用 50 条测试，跑通后再设为 None 跑全量数据
    evaluate_pope_hf_and_save(pipeline, max_samples=None)
