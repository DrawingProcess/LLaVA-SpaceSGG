# Generated Files Structure

This document shows the complete structure of generated files after running LLaVA-SpaceSGG inference and visualization.

## Main Directory Structure

```
semantic/
├── LLaVA/
│   ├── checkpoints/
│   │   └── LLaVA-SpaceSGG/              # Model checkpoint (~26GB)
│   │       ├── config.json
│   │       ├── tokenizer.model
│   │       ├── model-00001-of-00006.safetensors
│   │       ├── model-00002-of-00006.safetensors
│   │       ├── model-00003-of-00006.safetensors
│   │       ├── model-00004-of-00006.safetensors
│   │       ├── model-00005-of-00006.safetensors
│   │       └── model-00006-of-00006.safetensors
│   └── llava/                           # LLaVA Python module
│
├── all-seeing/
│   └── all-seeing-v2/                   # All-Seeing-v2 codebase
│
├── run_llava_spacesgg.py               # Main inference script
├── run_allseeing_spacesgg.py           # Alternative inference script (all-seeing)
├── visualize_spacesgg_output.py        # Visualization script
│
├── requirements.txt                     # Python dependencies
├── README.md                            # Main documentation
├── FILE_STRUCTURE.md                    # This file
│
├── output_llava_waterview.txt          # Generated scene graph for waterview
├── output_llava_ironing.txt            # Generated scene graph for extreme_ironing
│
└── visualization/                       # All visualization outputs
    ├── waterview/                       # Waterview scene visualizations
    │   ├── origin.png                   # Original input image
    │   ├── object_wooden pier.png       # Individual object visualizations
    │   ├── object_body of water.png
    │   ├── object_sky.png
    │   ├── object_trees.png
    │   ├── object_mountain.png
    │   ├── relation.png                 # All relationships visualized
    │   ├── relation_over_0.png          # Individual relationship visualizations
    │   ├── relation_beside_1.png
    │   └── relation_attached to_2.png
    │
    └── extreme_ironing/                 # Extreme ironing scene visualizations
        ├── origin.png                   # Original input image
        ├── object_man.png               # Individual object visualizations
        ├── object_chair.png
        ├── object_truck.png
        ├── object_road.png
        ├── object_car.png
        ├── object_tree.png
        ├── object_building.png
        ├── object_pavement.png
        ├── relation.png                 # All relationships visualized
        ├── relation_standing on_0.png   # Individual relationship visualizations
        ├── relation_on_1.png
        ├── relation_driving on_2.png
        ├── relation_driving on_3.png
        ├── relation_beside_4.png
        └── relation_beside_5.png
```

## File Descriptions

### Scripts
- **run_llava_spacesgg.py**: Main inference script that loads the LLaVA-SpaceSGG model and generates scene graph captions from images
- **visualize_spacesgg_output.py**: Visualization script that parses scene graph captions and creates bounding box visualizations

### Generated Outputs

#### Scene Graph Text Files
- **output_llava_waterview.txt**: Scene graph caption with special tags (`<ref>`, `<box>`, `<pred>`) describing objects and relationships in the waterview image
- **output_llava_ironing.txt**: Scene graph caption for the extreme ironing image

#### Visualization Images

Each visualization directory contains:
1. **origin.png**: Copy of the original input image
2. **object_*.png**: Individual object visualizations showing bounding boxes for specific objects
3. **relation.png**: Combined visualization showing all spatial relationships
4. **relation_*_N.png**: Individual relationship visualizations for each predicate

### Visualization Organization

All visualizations are automatically organized under the `visualization/` parent directory. When you run:

```bash
python visualize_spacesgg_output.py --output-dir my_scene
```

The output will be created at `visualization/my_scene/`, ensuring all visualization outputs are centrally organized.

## File Sizes

- Model checkpoint: ~26GB (6 safetensors files)
- Each visualization PNG: ~300-600KB
- Scene graph text files: ~1-2KB each

## Total Storage Requirements

- Model checkpoint: ~26GB
- Generated visualizations: ~10-20MB per scene (depending on number of objects and relationships)
- Python environment: ~5-10GB
