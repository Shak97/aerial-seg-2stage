import numpy as np
import cv2
import torch
import torch.nn.functional as F

colors = [
        np.uint8([[[255, 0, 0]]]),
        np.uint8([[[0, 255, 0]]]),
        np.uint8([[[0, 0, 255]]]),
        np.uint8([[[255, 255, 0]]]),
        np.uint8([[[0, 255, 255]]]),
        np.uint8([[[255, 0, 255]]]),
        np.uint8([[[255, 255, 255]]]),
        np.uint8([[[139, 69, 19]]]),
        np.uint8([[[128, 128, 128]]]),
    ]

colorsRGB = [(0,0,0), (255,0,0), (0,255,0), (0,0,255), (255,255,0), (0,255,255), (255,0,255), (255,255,255), (139,69,19), (128,128,128)]


def postprocessing(mask, original_size=(512,512)):
    mask_tensor = torch.from_numpy(mask).float()
    probabilities = F.softmax(mask_tensor, dim=0)
    probabilities = probabilities.numpy()
    cropped_probabilities = probabilities[:, :original_size[0], :original_size[1]]

    return cropped_probabilities

def process_contours(contours, strategy):
    if not contours:
        return np.zeros((0, 2))
    if strategy == 'concat':
        return np.concatenate([c.reshape(-1, 2) for c in contours])
    elif strategy == 'largest':
        largest = max(contours, key=cv2.contourArea)
        return largest.reshape(-1, 2)
    return [c.reshape(-1, 2) for c in contours]

def masks_to_segments(masks, strategy=None):
    segments = []
    for mask in masks.astype('uint8'):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_contours = [contour for contour in contours if cv2.contourArea(contour) >= 10]
        segments.append(process_contours(filtered_contours, strategy))
    return segments

def colorMask_to_labelMask(mask, colors = colors, shape=(512, 512)):
    mask = cv2.cvtColor(mask, cv2.COLOR_RGB2HSV)
    result = np.zeros(shape, dtype=np.uint8)

    for i in range(len(colors)):
        curr_color = cv2.cvtColor(colors[i], cv2.COLOR_RGB2HSV).squeeze()
        h,s,v = curr_color[0], curr_color[1], curr_color[2]
        lower_bound = np.array([h - 10, max(s - 40, 0), max(v - 40, 0)])
        upper_bound = np.array([h + 10, min(s + 40, 255), min(v + 40, 255)])
        color_mask = cv2.inRange(mask, lower_bound, upper_bound)

        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for j in range(len(contours)):
            rgb_image = np.zeros(shape, dtype=np.uint8)
            cv2.drawContours(rgb_image, contours, j, 255, thickness=cv2.FILLED)
            coords = np.where(rgb_image == 255)
            result[coords[0], coords[1]] = i+1
    
    return result

def labelMask_to_colorMask(mask, colors = colorsRGB, shape = (512, 512, 3)):
    rgb_image = np.zeros(shape, dtype=np.uint8)

    for i in range(10):
        if i == 0:
            continue
        rgb_image[mask == i] = colors[i]
    return rgb_image

def combine_masks(diffusion_mask, deeplab_mask, target_classes = [4,8,9]):
    mask_A = np.isin(deeplab_mask, target_classes)
    result = diffusion_mask.copy()
    result[mask_A] = deeplab_mask[mask_A]
    return result
