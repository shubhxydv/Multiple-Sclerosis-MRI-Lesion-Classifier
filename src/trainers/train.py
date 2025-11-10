import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from src.dataio.patch_dataset import get_dataloader
from src.models.resnet18 import get_resnet18


def train_model(model, epochs=5, lr=1e-4):
    loader = get_dataloader()
    opt = Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()

    best_loss = float("inf")
    save_path = "outputs/resnet18_final.pth"

    for epoch in range(epochs):
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}", ncols=90)

        for x, y in pbar:
            out = model(x)
            y = y.float().unsqueeze(1)
            loss = loss_fn(out, y)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()

            pbar.set_postfix(loss=float(loss.item()))

        avg_loss = total_loss / len(loader)
        print(f"✅ Epoch {epoch+1} Loss: {avg_loss:.6f}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)
            print(f"💾 Saved best model → {save_path}")

    print(f"🎯 Training complete! Best loss: {best_loss:.6f}")


def main():
    print("🔥 Training ResNet18 on Lesion + NAWM patches")
    model = get_resnet18()
    train_model(model)


if __name__ == "__main__":
    main()
