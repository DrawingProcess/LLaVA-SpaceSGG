# LLaVA-SpaceSGG Inference and Visualization

This repository contains scripts for running inference with the LLaVA-SpaceSGG model and visualizing the generated spatial scene graphs.

## Overview

LLaVA-SpaceSGG is a vision-language model that generates detailed scene descriptions with:
- **Objects**: Detected entities with bounding boxes
- **Spatial Relationships**: Predicates describing how objects relate spatially (e.g., "on", "beside", "over")
- **Scene Graphs**: Structured representations of the scene

## Repository Structure

```
.
├── LLaVA/                              # LLaVA codebase
│   ├── checkpoints/
│   │   └── LLaVA-SpaceSGG/            # Model checkpoint (~26GB)
│   └── llava/                          # LLaVA module
├── all-seeing/                         # All-Seeing-v2 codebase
│   └── all-seeing-v2/
├── run_llava_spacesgg.py              # Main inference script
├── visualize_spacesgg_output.py       # Visualization script
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

## Requirements

### System Requirements
- CUDA-compatible GPU (tested with CUDA 12.1)
- ~26GB disk space for model checkpoint
- ~16GB GPU memory for inference

### Software Dependencies
- Python 3.10+
- Git LFS (for downloading model weights)

## Installation

### 1. Install Git LFS
```bash
git lfs install
```

### 2. Download Model Checkpoint
The checkpoint should be located at `LLaVA/checkpoints/LLaVA-SpaceSGG/`. If the model files are Git LFS pointers, pull them:

```bash
mkdir checkpoints
git clone https://huggingface.co/wumengyangok/LLaVA-SpaceSGG
cd LLaVA-SpaceSGG
git lfs pull
cd ../../../
```

Verify the files are downloaded (should be ~5GB each):
```bash
ls -lh LLaVA/checkpoints/LLaVA-SpaceSGG/*.safetensors
```

### 3. Install Python Dependencies: Tested in CUDA 12.1
```bash
conda create -n llava python=3.10 -y
conda activate llava

cd LLaVA
pip install --upgrade pip  # enable PEP 660 support
pip install -e .
cd ..

pip install -r requirements.txt
```

## Usage

### Running Inference

The main inference script is `run_llava_spacesgg.py`. It takes an image and a text query as input and generates a scene graph caption.

#### Basic Usage
```bash
python run_llava_spacesgg.py \
    --image-file /path/to/image.jpg \
    --query "Describe this image in detail." \
    --output-file output.txt
```
or

basic output path: /path/to/image.jpg > /path/to/output.txt
```bash
python run_llava_spacesgg.py \
    --image-file /path/to/image.jpg \
    --query "Describe this image in detail."
```

#### Parameters
- `--model-path`: Path to the model checkpoint (default: `/home/work/sjchoi/semantic/LLaVA/checkpoints/LLaVA-SpaceSGG`)
- `--image-file`: Path to input image (required)
- `--query`: Text prompt/question (required)
- `--output-file`: Path to save the output text (optional)
- `--max_new_tokens`: Maximum tokens to generate (default: 512)
- `--temperature`: Sampling temperature (default: 0.2)
- `--top_p`: Nucleus sampling parameter (default: None)
- `--num_beams`: Number of beams for beam search (default: 1)

#### Example Queries
- "Describe this image in detail."
- "Describe this image with detailed scene graph including objects and their spatial relationships."
- "What are the main objects in this image and how are they positioned?"

### Visualizing Scene Graphs

After generating scene graph captions, use `visualize_spacesgg_output.py` to create bounding box visualizations.

```bash
python visualize_spacesgg_output.py \
    --image /path/to/image.jpg \
    --caption-file output.txt \
    --output-dir visualization/scene_name \
    --square-pad
```

#### Parameters
- `--image`: Path to the original input image (required)
- `--caption-file`: Path to the scene graph caption file (required)
- `--output-dir`: Output directory for visualizations (default: `./visualization_output`)
- `--square-pad`: Use square padding for bounding boxes (recommended)

## Output Format

### Scene Graph Caption Format

The model generates captions with special tags:

```
<ref>object_name</ref><box>[[x1, y1, x2, y2]]</box>
```
- `<ref>...</ref>`: Object reference tag
- `<box>[[x1, y1, x2, y2]]</box>`: Bounding box in normalized coordinates (0-999)

Spatial relationships:
```
<pred>relationship</pred><box>[[coords1]]</box><box>[[coords2]]</box>
```
- `<pred>...</pred>`: Predicate/relationship tag
- First box: Subject object coordinates
- Second box: Object coordinates

### Example Output

```
The image features a <ref>wooden pier</ref><box>[[199, 527, 810, 831]]</box>
that extends out into a <ref>body of water</ref><box>[[0, 503, 999, 831]]</box>.
The <ref>sky</ref><box>[[0, 165, 999, 471]]</box> is
<pred>over</pred><box>[[0, 165, 999, 471]]</box><box>[[199, 527, 810, 831]]</box>
the pier.
```

### Visualization Outputs

The visualization script generates:
1. `origin.png`: Original input image
2. `object_*.png`: Individual object visualizations with bounding boxes
3. `relation.png`: All spatial relationships visualized
4. `relation_*_*.png`: Individual relationship visualizations

Each object is drawn with:
- Colored bounding box (unique color per object)
- Semi-transparent fill
- Consistent colors across visualizations

## Example Usage

### Example 1: Waterview Scene

```bash
# Run inference
PYTHONPATH=/home/work/sjchoi/semantic/LLaVA:$PYTHONPATH \
python run_llava_spacesgg.py \
    --image-file LLaVA/llava/serve/examples/waterview.jpg \
    --query "Describe this image in detail." \
    --max_new_tokens 1024 \
    --output-file output_waterview.txt

# Visualize
python visualize_spacesgg_output.py \
    --image LLaVA/llava/serve/examples/waterview.jpg \
    --caption-file output_waterview.txt \
    --output-dir visualization/waterview \
    --square-pad
```

**Generated objects**: wooden pier, body of water, sky, trees, mountain

**Generated relationships**:
- sky → over → pier
- sky → over → water
- trees → beside → water

### Example 2: Urban Scene

```bash
# Run inference
PYTHONPATH=/home/work/sjchoi/semantic/LLaVA:$PYTHONPATH \
python run_llava_spacesgg.py \
    --image-file LLaVA/llava/serve/examples/extreme_ironing.jpg \
    --query "Describe this image with detailed scene graph including objects and their spatial relationships." \
    --max_new_tokens 1024 \
    --output-file output_urban.txt

# Visualize
python visualize_spacesgg_output.py \
    --image LLaVA/llava/serve/examples/extreme_ironing.jpg \
    --caption-file output_urban.txt \
    --output-dir visualization/urban \
    --square-pad
```

**Generated objects**: man, chair, truck, road, car, tree, building, pavement

**Generated relationships**:
- man → standing on → chair
- chair → on → truck
- truck → driving on → road
- car → beside → truck

## Generated Files

After running the examples above, you will have:

```
.
├── output_waterview.txt               # Scene graph caption for waterview
├── output_urban.txt                   # Scene graph caption for urban scene
└── visualization/                     # All visualization outputs
    ├── waterview/                     # Waterview visualizations
    │   ├── origin.png
    │   ├── object_wooden pier.png
    │   ├── object_body of water.png
    │   ├── object_sky.png
    │   ├── object_trees.png
    │   ├── object_mountain.png
    │   ├── relation.png
    │   ├── relation_over_0.png
    │   ├── relation_beside_1.png
    │   └── relation_attached to_2.png
    └── urban/                         # Urban scene visualizations
        ├── origin.png
        ├── object_*.png               # 8 object visualizations
        ├── relation.png
        └── relation_*.png             # 6 relationship visualizations
```

## Troubleshooting

### Issue: Model files are only 135 bytes

**Problem**: Git LFS pointers instead of actual files

**Solution**:
```bash
cd LLaVA/checkpoints/LLaVA-SpaceSGG
git lfs install
git lfs pull
```

### Issue: ModuleNotFoundError: No module named 'llava'

**Problem**: PYTHONPATH not set correctly

**Solution**: Always use PYTHONPATH when running the inference script:
```bash
PYTHONPATH=/home/work/sjchoi/semantic/LLaVA:$PYTHONPATH python run_llava_spacesgg.py ...
```

### Issue: ImportError: protobuf library not found

**Problem**: Missing protobuf dependency

**Solution**:
```bash
pip install protobuf
```

### Issue: CUDA out of memory

**Problem**: Not enough GPU memory

**Solutions**:
- Reduce `--max_new_tokens`
- Use a smaller batch size
- Use a GPU with more memory
- Consider model quantization (not implemented in this script)

## Model Information

- **Model**: LLaVA-SpaceSGG
- **Architecture**: LlavaLlamaForCausalLM
- **Base Model**: Llama (40 layers, 5120 hidden size)
- **Vision Tower**: CLIP ViT-Large-Patch14-336
- **Parameters**: ~13B
- **Precision**: FP16

## Citation

If you use this code or model, please cite the original LLaVA and All-Seeing papers:

```bibtex
@article{llava,
  title={Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Wu, Qingyang and Lee, Yong Jae},
  journal={NeurIPS},
  year={2023}
}

@article{allseeing,
  title={The All-Seeing Project: Towards Panoptic Visual Recognition and Understanding of the Open World},
  author={Wang, Weiyun and Shi, Min and Li, Qingyun and others},
  journal={arXiv preprint},
  year={2023}
}
```

## License

Please refer to the original LLaVA and All-Seeing repositories for license information.

## Contact

For issues and questions, please open an issue in the repository.
