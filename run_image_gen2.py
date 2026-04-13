# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanImage-3.0/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import argparse
import os
from pathlib import Path
from hunyuan_image_3 import HunyuanImage3ForCausalMM
from PIL import Image
from PE.deepseek import DeepSeekClient
from PE.system_prompt import system_prompt_universal, system_prompt_text_rendering
import time

def parse_args():
    parser = argparse.ArgumentParser("Commandline arguments for running HunyuanImage-3 locally")
    parser.add_argument("--prompt", type=str, default="", help="Prompt to run (ignored in interactive mode)")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help=(
            "Image to run. For multiple images, use comma-separated paths "
            "(e.g., 'img1.png,img2.png,img3.png')"
        )
    )
    parser.add_argument("--max_new_tokens", type=int, default=2048, help="Maximum number of new tokens to generate")
    parser.add_argument("--model-id", type=str, default="./HunyuanImage-3", help="Path to the model")
    parser.add_argument("--attn-impl", type=str, default="sdpa", choices=["sdpa", "flash_attention_2"],
                        help="Attention implementation. 'flash_attention_2' requires flash attention to be installed.")
    parser.add_argument("--moe-impl", type=str, default="eager", choices=["eager", "flashinfer"],
                        help="MoE implementation. 'flashinfer' requires FlashInfer to be installed.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed. Use None for random seed.")
    parser.add_argument("--diff-infer-steps", type=int, default=50, help="Number of inference steps.")
    parser.add_argument("--image-size", type=str, default="auto",
                        help="'auto' means image size is determined by the model. Alternatively, it can be in the "
                             "format of 'HxW' or 'H:W', which will be aligned to the set of preset sizes.")
    parser.add_argument(
        "--use-system-prompt",
        type=str,
        choices=["None", "dynamic", "en_vanilla", "en_recaption", "en_think_recaption", "en_unified", "custom"],
        help=(
            "Use system prompt. 'None' means no system prompt; 'dynamic' means "
            "the system prompt is determined by --bot-task; 'en_vanilla', "
            "'en_recaption', 'en_think_recaption' and 'en_unified' are four "
            "predefined system prompts; 'custom' means using the custom system "
            "prompt. When using 'custom', --system-prompt must be provided. "
            "Default to load from the model generation config."
        )
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        help="Custom system prompt. Used when --use-system-prompt is 'custom'."
    )
    parser.add_argument(
        "--bot-task",
        type=str,
        choices=["image", "auto", "recaption", "think_recaption"],
        help=(
            "Type of task for the model. 'image' for direct image generation; "
            "'auto' for text generation; 'recaption' for re-write->image; "
            "'think_recaption' for think->re-write->image. "
            "Default to load from the model generation config."
        )
    )
    parser.add_argument("--save", type=str, default="output/", help="Folder to save the generated images")
    parser.add_argument("--verbose", type=int, default=2, help="Verbose level")
    parser.add_argument("--rewrite", type=int, default=0, help="Whether to rewrite the prompt with DeepSeek")

    parser.add_argument("--reproduce", action="store_true", help="Whether to reproduce the results")
    parser.add_argument(
        "--infer-align-image-size",
        action="store_true",
        help="Whether to align the target image size to the src image size."
    )

    # ======================== Taylor Cache ========================
    parser.add_argument("--use-taylor-cache", action="store_true", help="Use Taylor Cache when sampling.")
    parser.add_argument("--taylor-cache-interval", type=int, default=5, help="Interval of Taylor Cache.")
    parser.add_argument("--taylor-cache-order", type=int, default=2, help="Order of Taylor Cache.")
    parser.add_argument(
        "--taylor-cache-enable-first-enhance",
        action="store_true",
        help="Enable first enhance when using Taylor Cache."
    )
    parser.add_argument(
        "--taylor-cache-first-enhance-steps",
        type=int,
        default=3,
        help="First enhance steps when using Taylor Cache (>2)."
    )
    parser.add_argument(
        "--taylor-cache-enable-tailing-enhance",
        action="store_true",
        help="Enable tailing enhance when using Taylor Cache."
    )
    parser.add_argument(
        "--taylor-cache-tailing-enhance-steps",
        type=int,
        default=1,
        help="Tailing enhance steps when using Taylor Cache."
    )
    parser.add_argument(
        "--taylor-cache-low-freqs-order",
        type=int,
        default=2,
        help="Low freqs order when using Taylor Cache."
    )
    parser.add_argument(
        "--taylor-cache-high-freqs-order",
        type=int,
        default=2,
        help="High freqs order when using Taylor Cache."
    )
    
    parser.add_argument(
        "--sys-deepseek-prompt",
        type=str,
        default="universal",
        choices=["universal", "text_rendering"],
        help="System prompt type for DeepSeek prompt rewrite. Default: universal"
    )

    return parser.parse_args()


def set_reproducibility(enable, global_seed=None, benchmark=None):
    import torch
    if enable:
        import random
        random.seed(global_seed)
        import numpy as np
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)
    if enable:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = (not enable) if benchmark is None else benchmark
    torch.backends.cudnn.deterministic = enable
    torch.use_deterministic_algorithms(enable)


def main(args):
    if args.reproduce:
        set_reproducibility(args.reproduce, global_seed=args.seed)

    if not Path(args.model_id).exists():
        raise ValueError(f"Model path {args.model_id} does not exist")
    
    # 创建输出文件夹
    Path(args.save).mkdir(parents=True, exist_ok=True)

    # ====================== 核心：模型只加载 1 次 ======================
    print("="*60)
    print("🔥 正在加载模型，仅加载一次，请稍候...")
    kwargs = dict(
        attn_implementation=args.attn_impl,
        torch_dtype="auto",
        device_map="auto",
        moe_impl=args.moe_impl,
        moe_drop_tokens=True,
    )
    model = HunyuanImage3ForCausalMM.from_pretrained(args.model_id,** kwargs)
    model.load_tokenizer(args.model_id)
    print("✅ 模型加载完成！进入交互式生成模式")
    print("ℹ️ 输入提示词生成图片，输入 exit/quit 退出程序")
    print("="*60)

    # 初始化DeepSeek客户端（如果开启rewrite）
    deepseek_client = None
    if args.rewrite:
        deepseek_key_id = os.getenv("DEEPSEEK_KEY_ID")
        deepseek_key_secret = os.getenv("DEEPSEEK_KEY_SECRET")
        if not deepseek_key_id or not deepseek_key_secret:
            raise ValueError(f"DeepSeek API key is not set!!!")
        deepseek_client = DeepSeekClient(deepseek_key_id, deepseek_key_secret)

    # ====================== 永久交互循环 ======================
    generate_count = 0
    while True:
        print("\n" + "-"*60)
        user_input = input("🎯 请输入提示词：").strip()
        
        # 退出条件
        if user_input.lower() in ["exit", "quit"]:
            print("👋 退出程序，模型已卸载")
            break
        
        # 空输入过滤
        if not user_input:
            print("❌ 提示词不能为空，请重新输入！")
            continue

        # 重写提示词（如果开启）
        prompt = user_input
        if args.rewrite and deepseek_client:
            if args.sys_deepseek_prompt == "universal":
                system_prompt = system_prompt_universal
            elif args.sys_deepseek_prompt == "text_rendering":
                system_prompt = system_prompt_text_rendering
            else:
                raise ValueError(f"Invalid system prompt: {args.sys_deepseek_prompt}")
            prompt, _ = deepseek_client.run_single_recaption(system_prompt, user_input)
            print(f"✅ 重写后提示词：{prompt}")

        generate_count += 1
        print(f"\n🚀 开始生成第 {generate_count} 张图片...")
        
        # 生成图片（复用已加载模型）
        cot_text, samples = model.generate_image(
            prompt=prompt,
            seed=args.seed,
            image_size=args.image_size,
            use_system_prompt=args.use_system_prompt,
            system_prompt=args.system_prompt,
            bot_task=args.bot_task,
            diff_infer_steps=args.diff_infer_steps,
            verbose=args.verbose,
            max_new_tokens=args.max_new_tokens,
            image=args.image,
            infer_align_image_size=args.infer_align_image_size,
            use_taylor_cache=args.use_taylor_cache,
            taylor_cache_interval=args.taylor_cache_interval,
            taylor_cache_order=args.taylor_cache_order,
            taylor_cache_enable_first_enhance=args.taylor_cache_enable_first_enhance,
            taylor_cache_first_enhance_steps=args.taylor_cache_first_enhance_steps,
            taylor_cache_enable_tailing_enhance=args.taylor_cache_enable_tailing_enhance,
            taylor_cache_tailing_enhance_steps=args.taylor_cache_tailing_enhance_steps,
            taylor_cache_low_freqs_order=args.taylor_cache_low_freqs_order,
            taylor_cache_high_freqs_order=args.taylor_cache_high_freqs_order,
        )

        # 自动保存图片（不覆盖，按序号命名）
        save_path = os.path.join(args.save, f"image_{generate_count}_{int(time.time())}.png")
        samples[0].save(save_path)
        print(f"✅ 生成完成！图片已保存至：{save_path}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
