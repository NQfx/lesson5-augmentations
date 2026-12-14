from torchvision import transforms
from augmentations_basics.datasets import CustomImageDataset
from augmentations_basics.utils import show_images, show_multiple_augmentations

root = './data/val'
dataset = CustomImageDataset(root, transform=None, target_size=(224, 224))

standard_augs = [
        ("RandomHorizontalFlip", transforms.RandomHorizontalFlip(p=1.0)),
        ("RandomCrop", transforms.RandomCrop(200, padding=20)),
        ("ColorJitter", transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)),
        ("RandomRotation", transforms.RandomRotation(degrees=30)),
        ("RandomGrayscale", transforms.RandomGrayscale(p=1.0))
    ]

def visualize_transforms(dataset, augs):
    class_names = dataset.get_class_names()

    for i in range(0, len(dataset)):
        original_img, label = dataset[i]
        original_tensor = transforms.ToTensor()(original_img)
        print(f"Оригинальное изображение, класс: {class_names[label]}")

        titles = []
        augmented_imgs = []
        for name, aug in standard_augs:
            aug_transform = transforms.Compose([
                aug,
                transforms.ToTensor()
            ])
            aug_img = aug_transform(original_img)
            augmented_imgs.append(aug_img)
            titles.append(name)
        
        show_multiple_augmentations(original_tensor, augmented_imgs, titles)
    
    visualize_pipeline_result(dataset, augs)


def visualize_pipeline_result(dataset, augs):
    combined_imgs = []
    labels = []

    combined_aug = transforms.Compose([aug[1] for aug in augs])
    for i in range(0, len(dataset)):
        original_img, name = dataset[i]
        labels.append(name)

        combined_img = combined_aug(transforms.ToTensor()(original_img))
        combined_imgs.append(combined_img)

    show_images(combined_imgs, labels)

visualize_transforms(dataset, standard_augs)