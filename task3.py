from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

train_root = 'data/train'
test_root = 'data/test'

def get_sizes(root):
    result = {}
    for class_dir in sorted(Path(root).iterdir()):
        if not class_dir.is_dir():
            continue

        result[class_dir.name] = [
            Image.open(img_path).size
            for img_path in sorted(class_dir.iterdir())
        ]
    
    return result

def print_stats(result):
    print(f"{'Class':<15}{'N':>6}{'min W':>8}{'max W':>8}{'mean W':>9}{'min H':>8}{'max H':>8}{'mean H':>9}")

    for cls, sizes in result.items():
        widths = [w for w, _ in sizes]
        heights = [h for _, h in sizes]

        print(
            f"{cls:<15}{len(sizes):>6}"
            f"{min(widths):>8}{max(widths):>8}{sum(widths) / len(widths):>9.1f}"
            f"{min(heights):>8}{max(heights):>8}{sum(heights) / len(heights):>9.1f}"
        )

def visualize_sizes(sizes_by_class):
    classes = list(sizes_by_class.keys())

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    for cls, sizes in sizes_by_class.items():
        if not sizes:
            continue
        w, h = zip(*sizes)
        ax.scatter(w, h, alpha=0.5, s=20, label=cls)
    ax.set_xlabel('Width (px)')
    ax.set_ylabel('Height (px)')
    ax.set_title('Distribution of image sizes (W x H)')
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    all_w = [w for sizes in sizes_by_class.values() for (w, _) in sizes]
    if all_w:
        ax.hist(all_w, bins=30)
    ax.set_xlabel('Width (px)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of widths')

    ax = axes[1, 0]
    all_h = [h for sizes in sizes_by_class.values() for (_, h) in sizes]
    if all_h:
        ax.hist(all_h, bins=30)
    ax.set_xlabel('Height (px)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of heights')

    ax = axes[1, 1]
    counts = [len(sizes_by_class[c]) for c in classes]
    ax.bar(classes, counts)
    ax.set_xlabel('Class')
    ax.set_ylabel('Number of images')
    ax.set_title('Images per class')
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.show()

results = get_sizes(train_root)
print_stats(results)
visualize_sizes(results)

results = get_sizes(test_root)
print_stats(results)
visualize_sizes(results)