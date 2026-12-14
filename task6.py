import torch
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision import transforms, models
from torch.utils.data import DataLoader
from augmentations_basics.datasets import CustomImageDataset
import matplotlib.pyplot as plt

def plot_result(train_loss, val_loss, train_acc, val_acc):
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(train_loss, label='train')
    ax1.plot(val_loss, label='val')
    ax1.set_title('loss')
    ax1.legend()
    ax2.plot(train_acc, label='train')
    ax2.plot(val_acc, label='val')
    ax2.set_title('accuracy')
    ax2.legend()
    plt.show()

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_dataset = CustomImageDataset('data/train', transform=train_transform)
val_dataset = CustomImageDataset('data/test', transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
fc_in_features = model.classifier[-1].in_features
model.classifier[-1] = torch.nn.Linear(fc_in_features, len(train_dataset.get_class_names()))

optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-3)

train_history = []
val_history = []
train_accuracy_history = []
val_accuracy_history = []

loss_fn = torch.nn.CrossEntropyLoss()
for epoch in range(8):
    model.train()
    sum_train_loss = 0
    n_batches = 0    
    train_correct = 0
    train_total = 0
    for x, y in train_loader:
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()

        sum_train_loss += loss.item()
        n_batches += 1

        train_correct += (out.argmax(dim=1) == y).sum().item()
        train_total += y.size(0)

    train_history.append(sum_train_loss/n_batches)
    train_accuracy_history.append(train_correct/train_total)

    model.eval()
    sum_val_loss = 0
    n_batches = 0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for x, y in val_loader:
            out = model(x)
            loss = loss_fn(out, y)
            sum_val_loss += loss.item()
            n_batches += 1

            val_correct += (out.argmax(dim=1) == y).sum().item()
            val_total += y.size(0)

    val_history.append(sum_val_loss/n_batches)
    val_accuracy_history.append(val_correct/val_total)

    print(
        f'Epoch {epoch+1} done! '
        f'train_loss={train_history[-1]:.4f} train_acc={train_accuracy_history[-1]:.4f} | '
        f'val_loss={val_history[-1]:.4f} val_acc={val_accuracy_history[-1]:.4f}'
    )

best_train_loss_ep = min(range(len(train_history)), key=lambda i: train_history[i])
best_val_loss_ep   = min(range(len(val_history)),   key=lambda i: val_history[i])
best_train_acc_ep  = max(range(len(train_accuracy_history)), key=lambda i: train_accuracy_history[i])
best_val_acc_ep    = max(range(len(val_accuracy_history)),   key=lambda i: val_accuracy_history[i])

print(f'Best train loss: {train_history[best_train_loss_ep]:.4f} (epoch {best_train_loss_ep+1})')
print(f'Best val loss:   {val_history[best_val_loss_ep]:.4f} (epoch {best_val_loss_ep+1})')
print(f'Best train acc:  {train_accuracy_history[best_train_acc_ep]:.4f} (epoch {best_train_acc_ep+1})')
print(f'Best val acc:    {val_accuracy_history[best_val_acc_ep]:.4f} (epoch {best_val_acc_ep+1})')
plot_result(train_history, val_history, train_accuracy_history, val_accuracy_history)

