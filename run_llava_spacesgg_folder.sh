#!/bin/bash

set -e  # 에러 발생 시 중단

SCENE_NAME="scene0000_00"

IMAGE_FILES=$(ls /SSD1/dataset/pose/scannet/tasks/scannet_gs/${SCENE_NAME}/images/)

for IMAGE_FILE in $IMAGE_FILES; do
    python run_llava_spacesgg.py     --image-file /SSD1/dataset/pose/scannet/tasks/scannet_gs/${SCENE_NAME}/images/${IMAGE_FILE}     --query "Describe this image in detail."
done