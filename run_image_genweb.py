import argparse
import os
import time
import torch
import gradio as gr
from PIL import Image

# 尝试导入混元官方组件
try:
    from hunyuan_image_3 import HunyuanImage3ForCausalMM
except ImportError:
    print("❌ 错误：请确保在项目根目录下运行此脚本。")
    exit(1)

# ======================== 1. 参数解析 ========================
def parse_args():
    parser = argparse.ArgumentParser(description="HunyuanImage3 Batch Pro UI")
    # 默认路径建议通过环境变量或在此修改为你的真实路径
    default_path = os.environ.get("MODEL_PATH", "/data/models/Hunyuan-3.0-Instruct-Distil")
    parser.add_argument("--model_id", type=str, default=default_path)
    parser.add_argument("--save", type=str, default="output")
    parser.add_argument("--server_name", type=str, default="0.0.0.0")
    parser.add_argument("--server_port", type=int, default=7860)
    parser.add_argument("--moe_impl", type=str, default="eager")
    parser.add_argument("--attn_impl", type=str, default="sdpa")
    return parser.parse_known_args()[0]

# ======================== 2. 模型初始化 (4卡并行) ========================
def init_model():
    global model, args
    args = parse_args()
    print(f"🔄 正在初始化多显卡环境 (4卡模式)，路径: {args.model_id}")
    
    # 优化显存分配碎片
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    try:
        model = HunyuanImage3ForCausalMM.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",        # 自动分布到 4 张显卡
            moe_impl=args.moe_impl,
            attn_implementation=args.attn_impl,
            local_files_only=True
        )
        model.load_tokenizer(args.model_id)
        
        print("📊 显卡负载分配成功：")
        for i in range(torch.cuda.device_count()):
            used = torch.cuda.memory_allocated(i) / 1024**3
            print(f" - GPU {i}: {used:.2f} GB")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        exit(1)

# ======================== 3. 批量生成核心逻辑 ========================
def generate_batch_fn(prompt_text, selected_size, steps, seed_val, num_images):
    global model, args
    
    if not prompt_text.strip():
        return None, "⚠️ 提示词不能为空"

    # 1. 基础种子处理
    try:
        base_seed = int(seed_val) if (seed_val is not None and seed_val != -1) else int(time.time() % 1000000)
    except:
        base_seed = 42

    # 2. 比例纠正逻辑 (720x1280 纠正为竖图)
    try:
        w_in, h_in = selected_size.split('x')
        # 交换宽高传给底层模型
        target_size = f"{h_in}x{w_in}"
        print(f"🔄 比例纠正：前端 {selected_size} -> 模型输入 {target_size}")
    except:
        target_size = selected_size

    generated_paths = []
    print(f"🚀 开始批量生成任务 | 总计: {num_images} 张")

    for i in range(int(num_images)):
        current_seed = base_seed + i
        print(f"📸 正在推理第 {i+1}/{num_images} 张 (Seed: {current_seed})...")
        
        try:
            # 使用验证成功的黄金参数组合
            cot_text, samples = model.generate_image(
                prompt=prompt_text,
                seed=current_seed,
                image_size=target_size,
                bot_task="image",         # 👈 核心修复：必须为 image 任务
                use_system_prompt=None,   # 允许 LLM 增强提示词
                diff_infer_steps=int(steps),
                max_new_tokens=2048,
                verbose=1
            )

            # 保存图片
            os.makedirs(args.save, exist_ok=True)
            save_path = os.path.abspath(os.path.join(args.save, f"batch_{int(time.time())}_{i}.png"))
            samples[0].save(save_path)
            generated_paths.append(save_path)
            
            # 及时清理显存碎片
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"❌ 第 {i+1} 张生成失败: {e}")
            continue

    return generated_paths, f"✅ 已成功生成 {len(generated_paths)} 张图片"

# ======================== 4. WebUI 界面布局 ========================
def main():
    init_model()

    with gr.Blocks(title="Hunyuan 3.0 Batch Pro") as demo:
        gr.Markdown("# 🏮 HunyuanImage3 批量高清看板 (多卡版)")
        
        with gr.Row():
            # 左侧控制面板
            with gr.Column(scale=1):
                prompt_input = gr.Textbox(label="提示词", lines=5, value="一个JK美女")
                
                with gr.Row():
                    size_dropdown = gr.Dropdown(
                        label="分辨率 (宽x高)", 
                        choices=["1024x1024", "720x1280", "1280x720", "2048x2048"], 
                        value="1024x1024"
                    )
                    steps_slider = gr.Slider(label="推理步数", minimum=1, maximum=50, value=8, step=1)
                
                num_images = gr.Slider(label="生成张数", minimum=1, maximum=10, value=1, step=1)
                seed_input = gr.Number(label="随机种子 (-1随机)", value=-1, precision=0)
                
                run_btn = gr.Button("🎨 开始批量生成", variant="primary")
                status_box = gr.Markdown("状态: 就绪")

            # 右侧画廊展示区
            with gr.Column(scale=2):
                result_gallery = gr.Gallery(
                    label="生成结果", 
                    columns=2, 
                    rows=[2], 
                    height=800, 
                    object_fit="contain",
                    preview=True
                )
        
        # 绑定点击事件
        run_btn.click(
            fn=generate_batch_fn,
            inputs=[prompt_input, size_dropdown, steps_slider, seed_input, num_images],
            outputs=[result_gallery, status_box]
        )

    # 启动 Web 服务 (必须开启 queue 以处理长时任务)
    print(f"🌐 服务启动于 http://{args.server_name}:{args.server_port}")
    demo.queue().launch(server_name=args.server_name, server_port=args.server_port)

if __name__ == "__main__":
    main()
