#!/bin/bash

# T2I （文字生成图片）
python3 run_image_gen.py \
    --model-id $MODEL_PATH \
    --verbose 2 \
    --prompt "生成图片：斗兽场里，一个女人和一头熊展开搏斗竞技，场内被火把映照。画面以3D风格展现。" \
    --seed 41 \
    --reproduce \
    --bot-task image \
    --image-size "1024x1024" \
    --save ./image_t2i_distill.png \
    --moe-impl eager \
    --attn-impl sdpa \
    --diff-infer-steps 8

# TI2I （参考图生成）
python3 run_image_gen.py \
    --model-id $MODEL_PATH  \
    --verbose 2 \
    --prompt "新年宠物海报，Q版圆润的可爱标题“新年快乐汪”，副标题“HAPPY NEW YEAR”。 鱼眼镜头，背景是房间门口，近景，上传的主体歪头笑，围着红色围巾，戴着红色毛线帽，高清，绒毛细节，面部特写。 宝丽莱相纸，超现实主义，写实主义，胶片摄影，打印颗粒感肌理。肌理，超写实，复古感。" \
    --seed 42 \
    --reproduce \
    --bot-task image \
    --image-size auto \
    --use-system-prompt None \
    --infer-align-image-size \
    --image ./assets/demo_instruct_imgs/input_0_0.png \
    --save ./image_edit_0_distill.png \
    --moe-impl eager \
    --attn-impl sdpa \
    --diff-infer-steps 8
