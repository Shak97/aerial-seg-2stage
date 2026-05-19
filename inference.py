import os
import argparse
import time
import cv2
import numpy as np
from PIL import Image
import torch
# import torch.nn.functional as F
from torchvision import transforms
import torchvision.transforms.functional as F

# deeplabv3 model
import network
from utils import postprocessing, labelMask_to_colorMask

std = time.time()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_image', type=str, required=True, help='path to the input image')
    parser.add_argument('--output_dir', type=str, default='output', help='the directory to save the output')
    parser.add_argument('--deeplabv3_model', type=str, default='deeplabmodel.pt', help='path to the deeplabv3 model state dict to be used')
    args = parser.parse_args()

    img_path = args.input_image
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, os.path.basename(img_path))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    deeplab_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    model_map = {
    'deeplabv3_resnet50': network.deeplabv3_resnet50,
    'deeplabv3plus_resnet50': network.deeplabv3plus_resnet50,
    'deeplabv3_resnet101': network.deeplabv3_resnet101,
    'deeplabv3plus_resnet101': network.deeplabv3plus_resnet101,
    'deeplabv3_mobilenet': network.deeplabv3_mobilenet,
    'deeplabv3plus_mobilenet': network.deeplabv3plus_mobilenet
    }
    deeplab_model = model_map['deeplabv3plus_resnet50'](num_classes = 10, output_stride = 16).to(device)
    deeplab_model = deeplab_model.to(device)

    weights_path = args.deeplabv3_model
    state_dict = torch.load(weights_path, map_location=device)
    deeplab_model.load_state_dict(state_dict, strict = True)
    deeplab_model.eval()


    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)



    im_deepl = deeplab_transform(image)
    deeplab_mask = deeplab_model(im_deepl[None, :, :, :].to(device)).squeeze().cpu().detach().numpy()
    deeplab_mask = postprocessing(deeplab_mask)
    deeplab_mask = np.where(deeplab_mask > 0.5, 1, 0)
    deeplab_mask = torch.argmax(torch.tensor(deeplab_mask), dim=0).numpy()
    result = labelMask_to_colorMask(deeplab_mask)

    cv2.imwrite(output_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

    print('Time taken:', time.time() - std)