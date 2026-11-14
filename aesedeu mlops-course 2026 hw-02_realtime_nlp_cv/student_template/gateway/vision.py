import numpy as np
from PIL import Image
from torchvision.models import ConvNeXt_Tiny_Weights


preprocess = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()


def preprocess_image(image: Image.Image) -> np.ndarray:
    tensor = preprocess(image.convert("RGB"))
    return tensor.unsqueeze(0).contiguous().numpy()