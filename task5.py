import gc
import os
import time
import matplotlib.pyplot as plt
import psutil
from torchvision import transforms
from augmentations_basics.datasets import CustomImageDataset
from task4 import AugmentationPipeline

root = './data/test'
augs = [
    ("RandomRotation", transforms.RandomRotation(degrees=30)),
    ("ColorJitter", transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)),
    ("GaussianBlur", transforms.GaussianBlur(kernel_size=3))
]
sizes = [(64, 64), (128, 128), (224, 224), (512, 512)]


def build_pipeline():
    pipeline = AugmentationPipeline()
    for name, aug in augs:
        pipeline.add_augmentation(name, aug)
    return pipeline


def warmup(pipeline, root):
    to_tensor = transforms.ToTensor()
    ds = CustomImageDataset(root, target_size=(8, 8))
    for i in range(min(3, len(ds))):
        img, _ = ds[i]
        pipeline.apply(to_tensor(img)).detach().cpu()
    del ds
    gc.collect()


def get_sizes_stat(sizes, pipeline, max_images=None):
    to_tensor = transforms.ToTensor()
    proc = psutil.Process(os.getpid())
    results = []

    for size in sizes:
        gc.collect()
        base = proc.memory_info().rss
        peak = base

        t0 = time.perf_counter()
        dataset = CustomImageDataset(root, target_size=size)
        peak = max(peak, proc.memory_info().rss)

        n = len(dataset) if max_images is None else min(max_images, len(dataset))
        for i in range(n):
            img, _ = dataset[i]
            pipeline.apply(to_tensor(img)).detach().cpu()
            peak = max(peak, proc.memory_info().rss)
        dt = time.perf_counter() - t0

        results.append({
            "size": f"{size[0]}x{size[1]}",
            "n": n,
            "time_s": dt,
            "extra_mb": (peak - base) / 1024 ** 2,
        })

        del dataset
        gc.collect()

    return results

def plot_stat(results, save_path="stat_plot.png"):
    labels = [r["size"] for r in results]
    sides = [int(r["size"].split("x")[0]) for r in results]
    time_s = [r["time_s"] for r in results]
    extra_mb = [r["extra_mb"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(sides, time_s, marker="o", color="tab:blue")
    ax.set_title("Время обработки")
    ax.set_xlabel("Размер стороны, px")
    ax.set_ylabel("Время, с")
    ax.set_xticks(sides)
    ax.set_xticklabels(labels)
    ax.grid(True, alpha=0.3)
    for x, y in zip(sides, time_s):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)

    ax = axes[1]
    ax.plot(sides, extra_mb, marker="s", color="tab:orange")
    ax.set_title("Дополнительная память")
    ax.set_xlabel("Размер стороны, px")
    ax.set_ylabel("Память, МБ")
    ax.set_xticks(sides)
    ax.set_xticklabels(labels)
    ax.grid(True, alpha=0.3)
    for x, y in zip(sides, extra_mb):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"График сохранён: {save_path}")


pipeline = build_pipeline()
warmup(pipeline, root)
results = get_sizes_stat(sizes, pipeline, max_images=100)
plot_stat(results)

header = f"{'size':>8} | {'n':>3} | {'total s':>8} | {'extra MB':>9}"
print(header)
print("-" * len(header))
for r in results:
    print(
        f"{r['size']:>8} | {r['n']:>3} | {r['time_s']:>8.2f} | "
        f"{r['extra_mb']:>9.2f}"
    )
