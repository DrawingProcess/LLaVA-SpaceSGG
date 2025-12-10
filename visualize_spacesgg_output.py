#!/usr/bin/env python
"""
Visualization script for LLaVA-SpaceSGG outputs
Based on all-seeing/all-seeing-v2/scripts_asmv2/visualize_rec.py
"""
import sys
sys.path.insert(0, 'all-seeing/all-seeing-v2/scripts_asmv2')

import re
import os
import json
from PIL import Image, ImageDraw
from collections import defaultdict
import argparse

BOX_SCALE = 999
REF_START_TAG = '<ref>'
REF_END_TAG = '</ref>'
BOX_START_TAG = '<box>'
BOX_END_TAG = '</box>'
REL_START_TAG = '<pred>'
REL_END_TAG = '</pred>'

colors = [(255, 6, 27), (94, 163, 69), (50, 103, 185), (255, 184, 44), (244, 114, 54), (120, 121, 180), (249, 30, 136), (60, 228, 208), (91, 36, 197), (0, 85, 24)]

def draw_box(image, bbox, bbox2category, bbox2cid, width=8, alpha=32, square_pad=False):
    # bbox2cid is used to ensure that the specific box is always drawed with the same color
    x1, y1, x2, y2 = bbox
    category = bbox2category[json.dumps(bbox)]

    if square_pad:
        bbox = bbox.copy()
        bbox = [
            bbox[0] / BOX_SCALE * max(image.height, image.width),
            bbox[1] / BOX_SCALE * max(image.height, image.width),
            bbox[2] / BOX_SCALE * max(image.height, image.width),
            bbox[3] / BOX_SCALE * max(image.height, image.width),
        ]

        if image.height == image.width:
            pass
        elif image.height < image.width:
            delta = (image.width - image.height) // 2
            bbox[1] -= delta
            bbox[3] -= delta
        else:
            delta = (image.height - image.width) // 2
            bbox[0] -= delta
            bbox[2] -= delta

        for i in range(len(bbox)):
            if bbox[i] < 0:
                bbox[i] = 0

        bbox = tuple(bbox)

    else:
        bbox = (
            x1 / BOX_SCALE * image.width,
            y1 / BOX_SCALE * image.height,
            x2 / BOX_SCALE * image.width,
            y2 / BOX_SCALE * image.height,
        )

    if bbox not in bbox2cid:
        bbox2cid[bbox] = len(bbox2cid) % len(colors)

    # draw box
    ImageDraw.Draw(image).rectangle(bbox, outline=colors[bbox2cid[bbox]], width=width)

    # fill box
    overlay = Image.new('RGBA', image.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    rectangle_position = bbox
    rectangle_color = (*colors[bbox2cid[bbox]], alpha)
    draw.rectangle(rectangle_position, fill=rectangle_color)
    image = Image.alpha_composite(image.convert('RGBA'), overlay)

    return image

def extract_objects(
    grounded_caption: str,
    grounded_pattern: str = r'<.*?>.*?<.*?>',
):
    objects = defaultdict(list)
    relations = defaultdict(list)

    clean_caption = grounded_caption
    clean_caption = clean_caption.replace(REF_START_TAG, '').replace(REF_END_TAG, '')
    clean_caption = clean_caption.replace(REL_START_TAG, '').replace(REL_END_TAG, '')
    res = re.findall(grounded_pattern, grounded_caption)

    last_tag = None
    last_tag_value = None
    for item in res:
        clean_item = re.sub(r'<.*?>', '', item)

        if item.startswith(BOX_START_TAG):
            clean_caption = clean_caption.replace(item, '')
            try:
                clean_item = json.loads(clean_item)
            except Exception as e:
                print('Invalid format:', clean_item)
                raise e
            if last_tag == REF_START_TAG:
                objects[last_tag_value].extend(clean_item)
            elif last_tag == REL_START_TAG:
                relations[last_tag_value].append(clean_item)
            else:
                raise NotImplementedError(grounded_caption)
        else:
            last_tag = REF_START_TAG if item.startswith(REF_START_TAG) else REL_START_TAG
            last_tag_value = clean_item

    bbox2category = defaultdict(list)
    for k, v in objects.items():
        for bbox in v:
            bbox2category[json.dumps(bbox)].append(k)

    return objects, relations, bbox2category, clean_caption

def visualize(image, grounded_caption, save_path, square_pad):
    image.save(save_path.format('origin'))
    objects, relations, bbox2category, clean_caption = extract_objects(grounded_caption)

    # vis objects
    print()
    print('parsed objects:')
    bbox2cid = {}
    for tag, bbox_list in objects.items():
        print(f"  {tag}: {bbox_list}")
        image_to_draw = image.copy()
        for bbox in bbox_list:
            image_to_draw = draw_box(image=image_to_draw, bbox=bbox, bbox2category=bbox2category, bbox2cid=bbox2cid, width=3, square_pad=square_pad)
        output_path = save_path.format(f'object_{tag}')
        image_to_draw.save(output_path)
        print(f"  Saved: {output_path}")

    # extract scene graph
    scene_graph = []
    for rel_name, bbox_list in relations.items():
        assert len(bbox_list) % 2 == 0
        for i in range(0, len(bbox_list), 2):
            subject_bboxes = bbox_list[i]
            object_bboxes = bbox_list[i+1]

            if len(subject_bboxes) == 1:
                subject_bboxes = subject_bboxes * len(object_bboxes)

            if len(object_bboxes) == 1:
                object_bboxes = object_bboxes * len(subject_bboxes)

            assert len(subject_bboxes) == len(object_bboxes)
            for subj_bbox, obj_bbox in zip(subject_bboxes, object_bboxes):
                subj = bbox2category[json.dumps(subj_bbox)]
                obj = bbox2category[json.dumps(obj_bbox)]
                scene_graph.append((subj, subj_bbox, obj, obj_bbox, rel_name))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print()
    print('parsed scene graph tuples:')
    for t in scene_graph:
        print(f"  {t}")

    print()
    print('clean caption:')
    print(clean_caption)
    print()
    print('scene graph caption:')
    print(grounded_caption)
    print()

    # vis objects occured in the scene graph
    bbox2cid = {}
    image_to_draw = image.copy()
    for rel_name, bbox_list in relations.items():
        for bboxes in bbox_list:
            for bbox in bboxes:
                image_to_draw = draw_box(image=image_to_draw, bbox=bbox, bbox2category=bbox2category, bbox2cid=bbox2cid, square_pad=square_pad)
    output_path = save_path.format('relation')
    image_to_draw.save(output_path)
    print(f"Saved relation visualization: {output_path}")

    # vis relations
    image_cnt = 0
    for rel_name, bbox_list in relations.items():
        relation_cnt = 0
        for bboxes in bbox_list:
            if relation_cnt % 2 == 0:
                image_to_draw = image.copy()

            for bbox in bboxes:
                image_to_draw = draw_box(image=image_to_draw, bbox=bbox, bbox2category=bbox2category, bbox2cid=bbox2cid, alpha=64, square_pad=square_pad)

            relation_cnt += 1
            if relation_cnt % 2 == 0:
                output_path = save_path.format(f'relation_{rel_name}_{image_cnt}')
                image_to_draw.save(output_path)
                print(f"Saved: {output_path}")
                image_cnt += 1

        if relation_cnt % 2 != 0:
            print(f"Format Warning: {rel_name}, {relation_cnt}")


def main():
    parser = argparse.ArgumentParser(description='Visualize LLaVA-SpaceSGG outputs')
    parser.add_argument('--image', type=str, required=True, help='Path to the input image')
    parser.add_argument('--caption-file', type=str, required=True, help='Path to the scene graph caption file')
    parser.add_argument('--output-dir', type=str, default='./visualization_output', help='Output directory for visualizations (will be placed under visualization/ parent folder)')
    parser.add_argument('--square-pad', action='store_true', help='Use square padding for bounding boxes')
    args = parser.parse_args()

    # Read the scene graph caption
    with open(args.caption_file, 'r') as f:
        scene_graph_caption = f.read().strip()

    # Load the image
    image = Image.open(args.image)

    # Ensure output directory is under visualization/ parent folder
    # If the path doesn't start with 'visualization/', prepend it
    output_dir = args.output_dir
    if not output_dir.startswith('visualization/') and not output_dir.startswith('./visualization/'):
        # Extract the last component of the path to use as the subfolder name
        base_name = os.path.basename(output_dir.rstrip('/'))
        output_dir = os.path.join('visualization', base_name)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Create save path template
    save_path = os.path.join(output_dir, '{}.png')

    print(f"Visualizing scene graph from {args.caption_file}")
    print(f"Input image: {args.image}")
    print(f"Output directory: {output_dir}")
    print()

    # Visualize
    visualize(image, scene_graph_caption, save_path, args.square_pad)

    print()
    print("Visualization complete!")
    print(f"Check the output directory: {output_dir}")


if __name__ == '__main__':
    main()
