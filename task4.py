import numpy as np
import cv2
from torchvision import transforms
from augmentations_basics.datasets import CustomImageDataset
import augmentations_basics.extra_augs as extra

class AugmentationPipeline():
    def __init__(self):
        self.augs = {}
        self._update_augs()

    def add_augmentation(self, name, aug):
        self.augs[name] = aug
        self._update_augs()
    
    def remove_augmentation(self, name):
        del self.augs[name]
        self._update_augs()

    def apply(self, image):
        return self.combined_augs(image)

    def get_augmentations(self):
        return self.augs.copy()
    
    def _update_augs(self):
        self.combined_augs = transforms.Compose([aug for aug in self.augs.values()])

light_augs = [
    ("ColorJitter", transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)),
    ("Posterize", extra.Posterize()),
]

medium_augs = [
    ("RandomCrop", transforms.RandomCrop(200, padding=5)),
    ("CutOut", extra.CutOut(p=0.5, size=(4, 4))),
    ("ColorJitter", transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)),
    ("Posterize", extra.Posterize()),
]

heavy_augs = [
    ("RandomHorizontalFlip", transforms.RandomHorizontalFlip(p=1.0)),
    ("RandomCrop", transforms.RandomCrop(200, padding=20)),
    ("ColorJitter", transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)),
    ("RandomRotation", transforms.RandomRotation(degrees=30)),
    ("ElasticTransform", extra.ElasticTransform(p=0.5, alpha=1, sigma=50)),
    ("CutOut", extra.CutOut(p=0.7, size=(8, 8))),
    ("Posterize", extra.Posterize())
]

root = './data/train'
dataset = CustomImageDataset(root, transform=None, target_size=(224, 224))

light_save_dir = './results/task4/train/light'
medium_save_dir = './results/task4/train/medium'
heavy_save_dir = './results/task4/train/heavy'

def transform_dataset(dataset, augs, save_dir):
    pipeline = AugmentationPipeline()
    for name, aug in augs:
        pipeline.add_augmentation(name, aug)

    class_names = dataset.get_class_names()
    counters = {}

    for i in range(len(dataset)):
        img, label = dataset[i]
        out = pipeline.apply(transforms.ToTensor()(img)).detach().cpu()

        out_np = (out.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        class_name = class_names[label]
        n = counters.get(class_name, 0)
        counters[class_name] = n + 1

        cv2.imwrite(f"{save_dir}/{class_name}/image{n}.jpg", cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR))

if __name__ == "__main__":
    transform_dataset(dataset, light_augs, light_save_dir)
    transform_dataset(dataset, medium_augs, medium_save_dir)
    transform_dataset(dataset, heavy_augs, heavy_save_dir)