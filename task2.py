import torch
import random
import numpy as np
import cv2
from torchvision import transforms
from augmentations_basics.datasets import CustomImageDataset
from augmentations_basics.utils import show_images, show_multiple_augmentations

root = './data/val'
dataset = CustomImageDataset(root, transform=None, target_size=(224, 224))

class RandomBlur:
    def __init__(self, kernel_size=5, p=0.5):
        self.kernel_size = kernel_size
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        img_np = img.detach().cpu().numpy().transpose(1, 2, 0)
        k = random.choice(range(1, self.kernel_size + 1, 2))
        img_np = cv2.GaussianBlur(img_np, (k, k), 0)
        img_np = np.ascontiguousarray(img_np.transpose(2, 0, 1))
        return torch.from_numpy(img_np)

class RandomBrightness:
    def __init__(self, delta=0.2, p=0.5):
        self.delta = delta
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = img.numpy()
        shift = random.uniform(-self.delta, self.delta)
        img_np = np.clip(img_np + shift, 0.0, 1.0)
        return torch.from_numpy(img_np)

class RandomContrast:
    def __init__(self, strength=0.5, p=0.5):
        self.strength = strength
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = img.numpy()
        factor = 1.0 + random.uniform(-self.strength, self.strength)
        mean = img_np.mean()
        img_np = np.clip((img_np - mean) * factor + mean, 0.0, 1.0)
        return torch.from_numpy(img_np)

custom_augs = [
        ("RandomBlur", RandomBlur(kernel_size=10, p=0.8)),
        ("RandomBrightness", RandomBrightness(delta=0.5, p=0.8)),
        ("RandomContrast", RandomContrast(strength=0.9, p=0.8)),
    ]

class_names = dataset.get_class_names()

for i in range(0, len(dataset)):
    original_img, label = dataset[i]
    original_tensor = transforms.ToTensor()(original_img)
    print(f"Оригинальное изображение, класс: {class_names[label]}")

    titles = []
    augmented_imgs = []
    for name, aug in custom_augs:
        aug_transform = transforms.Compose([
            transforms.ToTensor(),
            aug,
        ])
        aug_img = aug_transform(original_img)
        augmented_imgs.append(aug_img)
        titles.append(name)
    
    show_multiple_augmentations(original_tensor, augmented_imgs, titles)

