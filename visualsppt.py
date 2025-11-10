import matplotlib.pyplot as plt

# Replace these lists with your real logs if needed
epochs = list(range(1, 6))

train_loss = [0.52, 0.41, 0.35, 0.31, 0.28]
val_loss   = [0.53, 0.45, 0.36, 0.34, 0.32]
train_acc  = [0.70, 0.75, 0.78, 0.80, 0.82]
val_acc    = [0.72, 0.76, 0.79, 0.80, 0.81]

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(epochs, train_loss, label="Train Loss")
plt.plot(epochs, val_loss, label="Val Loss")
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(epochs, train_acc, label="Train Accuracy")
plt.plot(epochs, val_acc, label="Val Accuracy")
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("training_results.png")
plt.show()
