import torch
import os
import time
from hunyuan_image_3 import HunyuanImage3ForCausalMM

model_path = os.environ.get("MODEL_PATH", "/data/models/Hunyuan-3.0-Instruct-Distil")

print("🔄 正在加载模型...")
model = HunyuanImage3ForCausalMM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True
)
model.load_tokenizer(model_path)

prompts = ["一个红苹果", "一个青苹果"]

for i, p in enumerate(prompts):
    print(f"📸 正在生成第 {i+1} 张: {p}")
    
    # 【核心修复：务必完全禁用 system_prompt】
    cot_text, samples = model.generate_image(
        prompt=p,
        image_size="1024x1024",
        use_system_prompt=None, # 👈 设为 None，跳过那段长长的中文“思维过程”
        bot_task="image",           # 👈 设为 None
        diff_infer_steps=8,      # 步数设小点，先跑通再说
        verbose=1
    )
    
    save_name = f"test_out_{int(time.time())}_{i}.png"
    samples[0].save(save_name)
    print(f"✅ 第 {i+1} 张保存成功: {save_name}")
    
    torch.cuda.empty_cache()
