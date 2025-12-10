# How LLaVA-SpaceSGG Generates Scene Graph Outputs

## Architecture Overview

LLaVA-SpaceSGG is built on top of LLaVA-v1.5-13b and uses a multi-modal architecture:

```
Input Image → Vision Encoder → Projection → Language Model → Scene Graph Output
              (CLIP ViT)        (MLP)        (Llama 13B)
```

### Components:

1. **Vision Encoder**: CLIP ViT-Large-Patch14-336
   - Processes 336×336 images
   - Extracts visual features from image patches
   - Outputs: 1024-dimensional visual features

2. **Multimodal Projector**: 2-layer MLP with GELU activation
   - Maps vision features (1024-dim) to language space (5120-dim)
   - Trainable component that aligns vision and language

3. **Language Model**: Llama-based decoder (13B parameters)
   - 40 layers, 5120 hidden size
   - Generates text autoregressively
   - Trained to output special scene graph tags

## Training Approach: Yes, It's Fine-tuned!

**You're exactly right!** The model is fine-tuned LLaVA trained on scene graph data.

### Training Process:

#### Stage 1: Pre-training (from ASMv2)
The model starts from "ASMv2-Stage2-Pretrain" which is the All-Seeing Model v2:
- Pre-trained on large-scale image-text-region data
- Learns to associate visual regions with text descriptions
- Foundation for understanding spatial relationships

#### Stage 2: Scene Graph Fine-tuning
The model is fine-tuned specifically for scene graph generation:

**Training Data Format:**
```
Input:
  Image + Query: "Describe this image in detail."

Target Output:
  "The image features a <ref>wooden pier</ref><box>[[199, 527, 810, 831]]</box>
   that extends into a <ref>body of water</ref><box>[[0, 503, 999, 831]]</box>.
   The <ref>sky</ref><box>[[0, 165, 999, 471]]</box> is
   <pred>over</pred><box>[[0, 165, 999, 471]]</box><box>[[199, 527, 810, 831]]</box>
   the pier..."
```

**Key Training Objectives:**
1. Generate natural language descriptions
2. Identify objects and output `<ref>object_name</ref>` tags
3. Predict bounding boxes in normalized coordinates (0-999)
4. Identify spatial relationships with `<pred>relationship</pred>` tags
5. Maintain coherent sentence structure while embedding structured data

## How Scene Graph Generation Works

### Step 1: Image Processing
```python
# Image → Vision Encoder
images = Image.open('photo.jpg')
image_tensor = image_processor.preprocess(images)  # → [1, 3, 336, 336]
vision_features = vision_encoder(image_tensor)      # → [1, 576, 1024]
```

### Step 2: Multimodal Projection
```python
# Vision features → Language space
language_features = mm_projector(vision_features)   # → [1, 576, 5120]
```

### Step 3: Text Generation with Special Tokens
```python
# Combine with text prompt
prompt = "<image>\nDescribe this image in detail."
input_ids = tokenizer(prompt)

# Model generates tokens autoregressively
# It has learned to output special tags through fine-tuning:
output = model.generate(input_ids, images=language_features)

# Decoding produces:
# "The image features a <ref>wooden pier</ref><box>[[199, 527, 810, 831]]</box>..."
```

### Step 4: Special Token Generation

The model learns to generate **special formatting tokens** through training:
- `<ref>` and `</ref>`: Object reference tags
- `<box>` and `</box>`: Bounding box tags
- `<pred>` and `</pred>`: Relationship/predicate tags
- `[[x1, y1, x2, y2]]`: Normalized coordinates (0-999 scale)

**These are learned tokens!** The model was trained on datasets where:
- Objects are annotated with bounding boxes
- Scene graphs provide relationship labels
- Text descriptions are interleaved with structured tags

## Training Data Characteristics

The model was likely trained on data combining:

1. **Object Detection Data**: Images with bounding boxes
   - COCO, Visual Genome, Objects365
   - Provides object locations

2. **Scene Graph Data**: Images with relationship annotations
   - Visual Genome Scene Graphs
   - Provides predicates like "on", "beside", "over"

3. **Dense Captions**: Detailed image descriptions
   - All-Seeing Project data
   - Provides natural language fluency

4. **Formatted Training Examples**:
   ```
   Image: [photo of a park]
   Text: "A <ref>person</ref><box>[[100, 200, 300, 600]]</box> is
         <pred>sitting on</pred><box>[[100, 200, 300, 600]]</box>
         <box>[[50, 400, 400, 650]]</box> a
         <ref>bench</ref><box>[[50, 400, 400, 650]]</box>."
   ```

## Why This Approach Works

### 1. **Autoregressive Generation**
The language model generates output token-by-token:
```
"The" → "image" → "features" → "a" → "<ref>" → "wooden" → "pier" → "</ref>" → ...
```

### 2. **Learned Coordinate Prediction**
The model learns to output valid coordinates through:
- Attention to image regions
- Training on annotated bounding boxes
- Learning spatial reasoning from vision features

### 3. **Structured Output via Prompting**
During training, the model learns:
- When to insert `<ref>` tags (when mentioning objects)
- How to format coordinates (as `[[x1, y1, x2, y2]]`)
- When to use `<pred>` tags (when describing relationships)

### 4. **Joint Vision-Language Understanding**
The multimodal projector aligns vision and language:
- Vision features guide coordinate generation
- Language model maintains fluency
- Special tokens structure the output

## Comparison with Standard LLaVA

| Feature | Standard LLaVA | LLaVA-SpaceSGG |
|---------|---------------|----------------|
| Text generation | ✓ | ✓ |
| Natural descriptions | ✓ | ✓ |
| Object detection | ✗ | ✓ (via `<box>` tags) |
| Bounding boxes | ✗ | ✓ (normalized 0-999) |
| Spatial relationships | ✗ | ✓ (via `<pred>` tags) |
| Scene graph output | ✗ | ✓ (structured format) |
| Training data | Image-text pairs | Image-text + scene graphs |

## Example: How Output is Generated

### Input:
- **Image**: Photo of a pier by water
- **Query**: "Describe this image in detail."

### Processing:
1. **Vision Encoder** extracts image features
2. **Projector** maps to language space
3. **Language Model** generates:
   - Sees pier region → generates "wooden pier"
   - Knows to tag objects → adds `<ref>` tags
   - Attends to pier region → predicts coordinates `[[199, 527, 810, 831]]`
   - Sees spatial relationship → generates "over"
   - Tags relationship → adds `<pred>` tags
   - Outputs related object coordinates

### Output:
```
"The image features a <ref>wooden pier</ref><box>[[199, 527, 810, 831]]</box>
that extends into a <ref>body of water</ref><box>[[0, 503, 999, 831]]</box>.
The <ref>sky</ref><box>[[0, 165, 999, 471]]</box> is
<pred>over</pred><box>[[0, 165, 999, 471]]</box><box>[[199, 527, 810, 831]]</box>
the pier..."
```

## Key Insights

1. **It IS fine-tuned LLaVA** - You're correct! The model takes LLaVA and fine-tunes it on scene graph data.

2. **Special tokens are learned** - The `<ref>`, `<box>`, `<pred>` tags are learned during training, not hard-coded logic.

3. **Coordinates are predicted** - The model learns to output valid coordinates by training on ground-truth bounding boxes.

4. **End-to-end training** - The entire pipeline (vision encoder, projector, language model) is trained together to generate structured scene graphs.

5. **Single model does everything** - Unlike pipeline approaches (detect→classify→relate), this is one unified model that does detection, classification, and relationship prediction simultaneously through text generation.

## Reference

- **Paper**: LLaVA-SpaceSGG (https://arxiv.org/abs/2412.06322v1)
- **Base Model**: LLaVA-v1.5-13b
- **Code**: https://github.com/Endlinc/LLaVA-SpaceSGG
