# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License"); 
# you may not use this file except in compliance with the License. 
# You may obtain a copy of the License at 
# 
# https://github.com/Tencent-Hunyuan/HunyuanImage-3.0/blob/main/LICENSE 
# 
# Unless required by applicable law or agreed to in writing, software 
# distributed under the License is distributed on an "AS IS" BASIS, 
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. 
# See the License for the specific language governing permissions and 
# limitations under the License. 
# ==============================================================================
import re
import time
import torch # <-- 这一行是新增的，非常重要
from copy import deepcopy
from threading import Thread
from typing import List, Dict, Any, Optional

import gradio
from PIL import Image
from transformers import TextIteratorStreamer
from io import BytesIO
import base64

from hunyuan_image_3.modeling_hunyuan_image_3 import HunyuanImage3ForCausalMM
from hunyuan_image_3.tokenization_hunyuan_image_3 import ImageInfo
from hunyuan_image_3.system_prompt import t2i_system_prompts


class HunyuanImage3AppPipeline(object):
    def __init__(self, args):
        kwargs = dict(
            attn_implementation=args.attn_impl,
            torch_dtype="auto",
            device_map="auto",
            moe_impl=args.moe_impl,
        )
        self.model = HunyuanImage3ForCausalMM.from_pretrained(args.model_id, **kwargs)
        self.model.load_tokenizer(args.model_id)
        self.image_processor = self.model.image_processor
        print("Loaded HunyuanImage3 pipeline")

    @staticmethod
    def standardize_message_list(message_list, context_mode="single_round"):
        processed_message_list = []
        # We always keep system message if available
        for message in message_list:
            if message["role"] == "system":
                processed_message_list.append(deepcopy(message))
            else:
                break
                
        if context_mode == "single_round":
            # Traverse the message list in reverse order to find all the last successive user messages.
            reversed_user_messages = []
            for message in reversed(message_list):
                if message["role"] == "user":
                    reversed_user_messages.append(deepcopy(message))
                else:
                    break
            processed_message_list.extend(reversed(reversed_user_messages))
        elif context_mode == "unlimited":
            processed_message_list = deepcopy(message_list)
        else:
            raise ValueError(f"Unknown message strategy: {context_mode}")
        return processed_message_list

    @torch.no_grad()
    def _generate(
        self,
        message_list: List[Dict[str, Any]],
        seed: Optional[int] = None,
        image_size: str = "auto",
        verbose: int = 1,
        **kwargs,
    ):
        """
        A uniform interface for all the t2i, general editing, lm, and mmu tasks. Only batch_size 1 is supported.
        Args:
            message_list (List[Dict[str, Any]]): A list of dictionaries containing the history messages and new questions.
            [
                dict(role='system', type='text', content='xxxx', content_type='str')
                dict(role='user', type='text', content='xxxx', content_type='str'),
                dict(role='user', type='joint_image', content='xxxx', content_type='image_info'),
                dict(role='assistant', type='text', content='xxxx', content_type='str')
                dict(role='assistant', type='joint_image', content='xxxx', content_type='image_info')
            ]
            seed (Optional[int]): The random seed for deterministic results.
            image_size (str): The size of the generated images, can be "auto" or specified size.
            verbose (int): The verbosity level. 0 for silent, 1 for detailed info.
            kwargs: 
                context_mode (str): The context mode for processing the message_list, can be "single_round" or "unlimited".
                bot_task (str): The task for the model, can be "image", "think", "recaption", or "auto". 
                    "image": text-to-image generation, maybe predict image size first if image_size="auto".
                    "think": chain-of-thought text-to-image generation, predict image size first if image_size="auto".
                    "recaption": image editing with new caption, maybe predict image size first if image_size="auto".
                    "auto": text generation.
                drop_think (bool): Whether to drop the<|im_channel|> part in the context when generating image.
        """
        try:
            context_mode = kwargs.pop("context_mode")
            message_list = self.standardize_message_list(message_list, context_mode=context_mode)
        except Exception as e:
            yield {"role": "assistant", "value": f"Error: {e}", "type": "text", "error": 100}

        streamer = TextIteratorStreamer(self.model.tokenizer, skip_prompt=True, skip_special_tokens=False)
        bot_task = kwargs.get("bot_task")
        stop_token = ""
        bot_answer = ""
        
        # ================================================================
        # gen_text: plain text
        if bot_task != "image":
            model_inputs = self.model.prepare_model_inputs(
                message_list=message_list,
                seed=seed,
                image_size=image_size,
                **kwargs,
            )
            model_inputs.update({"streamer": streamer, "verbose": verbose})
            
            thread = Thread(
                target=self.model.generate, # noqa
                kwargs={**model_inputs, **kwargs},
            )
            thread.start()
            
            # Start token will not be returned by streamer, so we add it here if needed
            if bot_task in ["think", "recaption"]:
                bot_answer = f"<{bot_task}>"
                yield {"role": "system", "value": f"<{bot_task}>", "type": "text"}
            else:
                bot_answer = ""
            stop_token = None
            
            for text_token in streamer:
                stop_token = text_token
                print(text_token, end="", flush=True)
                if text_token.startswith("<boi>") or text_token.startswith("<img"):
                    continue
                bot_answer += text_token
                yield dict(role="assistant", value=text_token, type="text")
            print()
            
            # Ensure the generation thread completes
            thread.join()
            
            if stop_token.endswith("</recaption>"):
                message_list.append(dict(
                    role="assistant",
                    type="text",
                    content=bot_answer,
                    content_type="text", # cot_text
                ))
                
                # Switch system_prompt to `en_recaption` if needed
                if kwargs.get("drop_think") and message_list[0]["role"] == "system":
                    message_list[0]["content"] = t2i_system_prompts["en_recaption"][0]
                    
        # ================================================================
        # There are two paths to this branch:
        # Assistant:<|im_channel|> -><|im_channel|><recaption>xxx</recaption>
        # Assistant: <recaption> -> xxx</recaption>
        if stop_token.endswith("</recaption>"):
            kwargs.update({"bot_task": "img_ratio"})
            model_inputs = self.model.prepare_model_inputs(
                message_list=message_list,
                seed=seed,
                image_size=image_size,
                **kwargs,
            )
            model_inputs.update({"streamer": streamer, "verbose": verbose})
            
            # Use a separate thread to catch the output text from streamer in the main thread
            thread = Thread(
                target=self.model._generate, # noqa
                kwargs={**model_inputs, **kwargs},
            )
            thread.start()
            
            # Start token will not be returned by streamer, so we add it here if needed
            bot_answer = "<img_ratio>"
            yield {"role": "system", "value": "<img_ratio>", "type": "text"}
            stop_token = None
            
            for text_token in streamer:
                stop_token = text_token
                print(text_token, end="", flush=True)
                if text_token.startswith("<boi>") or text_token.startswith("<img"):
                    continue
                bot_answer += text_token
                yield dict(role="assistant", value=text_token, type="text")
            print()
            
            # Ensure the generation thread completes
            thread.join()
            
            if stop_token.endswith("</img_ratio>"):
                message_list.append(dict(
                    role="assistant",
                    type="text",
                    content=bot_answer,
                    content_type="text", # cot_text
                ))
                
                # Switch system_prompt to `en_recaption` if needed
                if kwargs.get("drop_think") and message_list[0]["role"] == "system":
                    message_list[0]["content"] = t2i_system_prompts["en_recaption"][0]
                    
        # ================================================================
        # gen_image: image
        if bot_task in ["image", "img_ratio"]:
            kwargs.update({"bot_task": "image"})
            model_inputs = self.model.prepare_model_inputs(
                message_list=message_list,
                seed=seed,
                image_size=image_size,
                **kwargs,
            )
            
            # Use a separate thread to catch the output text from streamer in the main thread
            thread = Thread(
                target=self.model.generate, # noqa
                kwargs={**model_inputs, **kwargs},
            )
            thread.start()
            
            for image in streamer:
                print(image, end="", flush=True)
                if image.startswith("<boi>"):
                    continue
                yield dict(role="assistant", value=image, type="joint_image")
                
            # Ensure the generation thread completes
            thread.join()
            
        # ================================================================
        # gen_text: final text generation after image generation
        if bot_task in ["image", "img_ratio"]:
            kwargs.update({"bot_task": "final_text"})
            model_inputs = self.model.prepare_model_inputs(
                message_list=message_list,
                seed=seed,
                image_size=image_size,
                **kwargs,
            )
            model_inputs.update({"streamer": streamer, "verbose": verbose})
            
            thread = Thread(
                target=self.model._generate, # noqa
                kwargs={**model_inputs, **kwargs},
            )
            thread.start()
            
            for text_token in streamer:
                print(text_token, end="", flush=True)
                if text_token.startswith("<boi>") or text_token.startswith("<img"):
                    continue
                yield dict(role="assistant", value=text_token, type="text")
            print()
            
            # Ensure the generation thread completes
            thread.join()

    def gradio_image_to_image_info(self, image: gradio.components.image.Image) -> ImageInfo:
        img_path = image.value["path"]
        pil_image = Image.open(img_path).convert("RGB")
        # image_info = self.image_processor.preprocess(pil_image)
        image_info = self.image_processor(pil_image)
        return image_info

    def history2messages(self, history):
        message_list = []
        
        # System message should only appear at the beginning of the conversation.
        for msg in history:
            if msg["role"] == "system":
                message_list.append(dict(
                    role="system",
                    type="text",
                    content=msg["content"],
                    content_type='str'
                ))
            else:
                break
        
        for msg in history:
            if msg["role"] == "system":
                # Ignore system message in the middle of the conversation.
                continue
            elif msg["role"] in ["user", "assistant"]:
                content = msg["content"]
                
                # --- 修改点：支持 OpenAI 格式的 List，但不再转换为 ImageInfo ---
                if isinstance(content, str):
                    message_list.append(dict(
                        role=msg["role"],
                        type="text",
                        content=content,
                        content_type='str'
                    ))
                elif isinstance(content, list):
                    # 处理 OpenAI 风格的多模态列表
                    for item in content:
                        if isinstance(item, dict):
                            if item.get("type") == "text":
                                message_list.append(dict(
                                    role=msg["role"],
                                    type="text",
                                    content=item["text"],
                                    content_type='str'
                                ))
                            elif item.get("type") == "image_url":
                                # --- 修改点：不再转换为 ImageInfo ---
                                # 我们保留原始的 URL 或者转换为 PIL Image 供模型内部处理
                                # 这里取决于模型内部的 preprocess_inputs 期望什么格式
                                # 常见的做法是传入 PIL Image 或 文件路径
                                url = item["image_url"]["url"]
                                
                                # 如果是 base64 格式，转换为 PIL Image
                                if url.startswith("data:"):
                                    # 提取 Base64 数据
                                    base64_data = url.split(",", 1)[1]
                                    image_data = base64.b64decode(base64_data)
                                    pil_image = Image.open(BytesIO(image_data)).convert("RGB")
                                    # 方案 A：直接存 PIL Image 对象 (推荐，如果模型支持)
                                    message_list.append(dict(
                                        role=msg["role"],
                                        type="image", # 或者 "joint_image" 根据实际情况
                                        content=pil_image,
                                        # 注意：这里不再存 ImageInfo，而是存原始 Image
                                    ))
                                else:
                                    # 方案 B：如果是网络链接或本地路径，直接存字符串
                                    message_list.append(dict(
                                        role=msg["role"],
                                        type="image",
                                        content=url,
                                    ))
                # --- 修改点：处理 Gradio Image 组件 ---
                elif hasattr(content, 'path'): # Gradio Image 通常有 path 属性
                    try:
                        pil_image = Image.open(content.path).convert("RGB")
                        message_list.append(dict(
                            role=msg["role"],
                            type="image", # 根据模型要求调整
                            content=pil_image, # 只传 PIL Image，不传 ImageInfo
                        ))
                    except Exception as e:
                        print(f"Error loading image from Gradio: {e}")
                else:
                    # 如果是纯字符串或其他文本类型
                    message_list.append(dict(
                        role=msg["role"],
                        type="text",
                        content=str(content),
                        content_type='str'
                    ))
            else:
                raise NotImplementedError(f"Unsupported role: {msg['role']}")

        # Make sure the last message is from user
        if len(message_list) == 0 or message_list[-1]["role"] != "user":
            raise ValueError("The last message must be from user")
        
        return message_list

    def generate(self, history, **kwargs):
        message_list = self.history2messages(history)
        # Feed the message_list to the model and yield stream results
        yield from self._generate(message_list, **kwargs)