#example\14_2_evaluate_models.py

import json

import importlib
module = importlib.import_module('14_1_get_training_data')
SYSTEM_PROMPT = getattr(module, "SYSTEM_PROMPT")
validate_label = getattr(module, "validate_label")
client = getattr(module, "client")

def compute_intent_f1(pred_intents, true_intents):
    """计算意图列表的 F1 值"""
    pred_set = set(pred_intents)
    true_set = set(true_intents)
    if len(pred_set) == 0 and len(true_set) == 0:
        return 1.0
    if len(pred_set) == 0 or len(true_set) == 0:
        return 0.0
    precision = len(pred_set & true_set) / len(pred_set)
    recall = len(pred_set & true_set) / len(true_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def evaluate_predictions(predictions, ground_truths):
    """
    评测结构化提取结果，返回原始数值 dict：
    - json_valid: JSON 合规的样本数
    - intent_f1: 平均意图 F1（0~1）
    - route_accuracy: 路由正确的样本数
    - total: 样本总数
    """
    n = len(ground_truths)
    json_valid = 0
    intent_f1_sum = 0
    route_correct = 0

    for pred, truth in zip(predictions, ground_truths):
        parsed = pred["parsed"]
        if parsed is None:
            continue

        json_valid += 1

        # 意图 F1
        f1 = compute_intent_f1(parsed.get("intents", []), truth["intents"])
        intent_f1_sum += f1

        # 路由准确率
        if parsed.get("route") == truth["route"]:
            route_correct += 1

    return {
        "json_valid": json_valid,
        "intent_f1": intent_f1_sum / n if n > 0 else 0,
        "route_accuracy": route_correct,
        "total": n
    }


def print_eval_results(results, model_name):
    """格式化打印评测结果"""
    r = results
    n = r["total"]
    print(f"\n=== {model_name} 评测结果 ===")
    print(f"  JSON 合规率: {r['json_valid']}/{n} ({r['json_valid']/n*100:.0f}%)")
    print(f"  intents F1: {r['intent_f1']*100:.1f}%")
    print(f"  route 准确率: {r['route_accuracy']}/{n} ({r['route_accuracy']/n*100:.0f}%)")

def predict_batch(model_name, test_data, system_prompt=SYSTEM_PROMPT):
    """用指定模型对测试集批量预测"""
    predictions = []
    for item in test_data:
        query = item["query"]
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                extra_body={"enable_thinking": False},
                temperature=0.1
            )
            raw = response.choices[0].message.content
        except Exception as e:
            raw = str(e)
        parsed = validate_label(raw)
        predictions.append({"raw": raw, "parsed": parsed})
    return predictions

print("评测函数已定义")

test_data = [json.loads(line) for line in open('./training/testdata/test.jsonl', encoding='utf-8') if line.strip()]

ground_truths = [item["ground_truth"] for item in test_data]

from modelscope import AutoModelForCausalLM, AutoTokenizer
import torch
model_path = '../models/Qwen/Qwen3-0.6B'

# 教师模型评测
# print("正在评测教师模型（deepseek-v4-flash）...")
# teacher_preds = predict_batch("deepseek-v4-flash", test_data)
# teacher_results = evaluate_predictions(teacher_preds, ground_truths)
# print_eval_results(teacher_results, "教师模型（deepseek-v4-flash）")


# # 基座模型评测
# tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
# base_model = AutoModelForCausalLM.from_pretrained(
#     model_path, dtype=torch.float16, device_map='auto',
#     trust_remote_code=True
# )

# print("正在评测基座模型（Qwen3-0.6B 本地推理）...")
# base_preds = []
# for i, item in enumerate(test_data):
#     messages = [
#         {"role": "system", "content": SYSTEM_PROMPT},
#         {"role": "user", "content": item["query"]}
#     ]
#     text = tokenizer.apply_chat_template(
#         messages, tokenize=False, add_generation_prompt=True,
#         enable_thinking=False
#     )
#     inputs = tokenizer(text, return_tensors="pt").to(base_model.device)
#     with torch.no_grad():
#         outputs = base_model.generate(
#             **inputs, max_new_tokens=512,
#             temperature=0.1, do_sample=True
#         )
#     response = tokenizer.decode(
#         outputs[0][inputs.input_ids.shape[1]:],
#         skip_special_tokens=True
#     )
#     parsed = validate_label(response)
#     base_preds.append({"raw": response, "parsed": parsed})
#     status = "OK" if parsed else "FAIL"
#     print(f"  [{i+1}/{len(test_data)}] {status} | {item['query'][:50]}...")

# ground_truths = [item["ground_truth"] for item in test_data]
# base_results = evaluate_predictions(base_preds, ground_truths)
# print_eval_results(base_results, "基座模型（Qwen3-0.6B）")


# 蒸馏模型评测
import glob
import os
import shutil

# 1. 释放显存
if 'base_model' in dir():
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("已释放基座模型显存")

# 2. 查找合并模型路径
merged_dirs = sorted(glob.glob("../output/Qwen3-0.6B/*/checkpoint-*-merged"))
print(merged_dirs)
if not merged_dirs:
    raise FileNotFoundError("未找到合并后的 checkpoint，请先运行 swift export。")

student_path = merged_dirs[-1]
print(f"目标蒸馏模型路径：{student_path}")

# 3. 【核心修复】从基座模型复制 Tokenizer 文件到合并模型目录
print("正在修复 Tokenizer 文件...")
tokenizer_files_to_copy = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",      # Qwen2/3 通常有
    "merges.txt",      # Qwen2/3 通常有
    "added_tokens.json" # 如果有
]

for filename in tokenizer_files_to_copy:
    src_file = os.path.join(model_path, filename)
    dst_file = os.path.join(student_path, filename)
    
    if os.path.exists(src_file):
        # 强制覆盖，确保使用基座模型的干净配置
        shutil.copy2(src_file, dst_file)
        print(f"  ✅ 已复制: {filename}")
    else:
        print(f"  ⚠️ 基座模型中未找到: {filename} (跳过)")

# 4. 加载 Tokenizer (现在应该能正常加载了)
print("正在加载 Tokenizer...")
try:
    student_tokenizer = AutoTokenizer.from_pretrained(
        student_path, 
        trust_remote_code=True,
        use_fast=True  # 优先使用 fast tokenizer
    )
    print("✅ Tokenizer 加载成功")
except Exception as e:
    print(f"❌ 加载失败: {e}")
    print("尝试强制指定 Qwen2Tokenizer...")
    from transformers import Qwen2Tokenizer
    student_tokenizer = Qwen2Tokenizer.from_pretrained(
        model_path, # 如果合并目录还是不行，直接加载基座模型的 tokenizer
        trust_remote_code=True
    )
    print("✅ 已从基座模型直接加载 Tokenizer")

# 5. 加载 Model
print("正在加载模型权重...")
student_model = AutoModelForCausalLM.from_pretrained(
    student_path, 
    dtype=torch.float16, 
    device_map='auto',
    trust_remote_code=True
)
student_model.eval()
print("✅ 模型加载完成")

# 6. 加载测试数据
if 'test_data' not in dir():
    test_data = []
    with open("training/testdata/test.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_data.append(json.loads(line))
    print(f"加载测试数据: {len(test_data)} 条")

# 7. 推理评测
print("开始评测...")
student_preds = []

for i, item in enumerate(test_data):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": item["query"]}
    ]
    
    # 应用模板
    text = student_tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True,
        enable_thinking=False
    )
    
    inputs = student_tokenizer(text, return_tensors="pt").to(student_model.device)
    
    with torch.no_grad():
        outputs = student_model.generate(
            **inputs, 
            max_new_tokens=512,
            temperature=0.1, 
            do_sample=True,
            pad_token_id=student_tokenizer.eos_token_id
        )
    
    response = student_tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    
    parsed = validate_label(response)
    student_preds.append({"raw": response, "parsed": parsed})
    print(f'{i+1} : {response} : {parsed}')
    if (i + 1) % 5 == 0:
        print(f"  进度: [{i+1}/{len(test_data)}]")
        
student_results = evaluate_predictions(student_preds, ground_truths)
print_eval_results(student_results, "蒸馏模型（Qwen3-0.6B）")

print("评测完成。")