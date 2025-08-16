# Visual Rug Placement Tool

An interactive tool for visualizing rug placement in room images using SAM (Segment Anything Model) segmentation and perspective transformation.

## Features

- Floor detection using SAM segmentation
- Interactive corner point selection
- Perspective transformation for realistic rug placement
- Automatic lighting adjustment
- Visual feedback during placement process

## Prerequisites

- Python 3.8+

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/VisualPlacementprototype.git
cd VisualPlacementprototype
```

2. Install requirements:
```bash
pip install -r requirements.txt
```

3. Download the default SAM model checkpoint here:
```bash
https://github.com/facebookresearch/segment-anything?tab=readme-ov-file#model-checkpoints
```

## Project Structure

```
VisualPlacementprototype/
├── app.py                  # Main application file
├── requirements.txt        # Package dependencies
├── sam_vit_h_4b8939.pth   # SAM model checkpoint
└── images/                # Input images directory
    ├── room             # Room image
    └── rugs             # Rug image
```

## Usage

1. Place your room image and rug image in the appropriate directories
2. Run the application:
```bash
python app.py
```

3. Follow the interactive steps:
   - Click once on the floor area for segmentation
   - Click four corners in order (top-left, top-right, bottom-right, bottom-left)
   - View the results showing original, mask, and final placement

## Error Handling

The application includes comprehensive error logging. Check the console output for debugging information and error messages.

## Example Results

The tool will generate three views:
1. Original room image
2. Floor segmentation mask
3. Final result with placed rug

Results are automatically saved as 'result.jpg' in the project directory.

## Limitations
- Multiple floor types in same image is a problem
- Reliance on manual input: need user to click the floor point & four corners.
- Lighting correction is basic (average brightness only). No consideration of Light Direction/Local shadows/Multiple light sources/Reflections 

## Future Enhancements
- Instead of manual corner clicks, we can automate rug detection
- Advanced lighting adjustment with multiple light source handeling, shadow detection etc.
- Batch processing, automatically produce all combinations
