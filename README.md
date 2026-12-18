# Offline Inference with RF-DETR Medium

A Python script that runs offline object detection on PPE (Personal Protective Equipment) images using a fine-tuned RF-DETR Medium model, then draws bounding boxes and labels the results.

## MD file was made by AI!!!!!!

## Requirements

- `opencv-python` (`cv2`)
- `roboflow`
- `rfdetr`
- `supervision`

## Overview

The script performs the following steps:

1. **Downloads model weights** from Roboflow using an API key, workspace, and project.
2. **Loads the fine-tuned model** offline from a local `.pt` weights file with `RFDETRMedium`.
3. **Runs inference** on a single image and maps class IDs to custom PPE labels.
4. **Annotates the image** with bounding boxes and confidence labels using `supervision`.
5. **Saves the output** as `outcome.jpg`.

## Custom Classes

| ID | Label |
|----|-------|
| 1 | boots |
| 2 | construction_vest |
| 3 | 3 |
| 4 | gloves |
| 5 | googles |
| 6 | helmet |
| 7 | no_boots |
| 8 | no_gloves |
| 9 | no_googles |
| 10 | no_helmet |
| 11 | no_construction_vest |
| 12 | Person |

## Usage

1. Insert your Roboflow `API_KEY`, workspace, and project name.
2. Point `pretrained_weights` to the location of your `.pt` file.
3. Set `image_path` to the image you want to test.
4. Run the script. The annotated result is saved to `outcome.jpg`.

## Notes

- The script is designed for **offline inference**, so the model is loaded from a local weights file rather than pulled from the cloud at prediction time.
- The detection threshold is set to `0.5` and can be adjusted in the `predict()` call.
