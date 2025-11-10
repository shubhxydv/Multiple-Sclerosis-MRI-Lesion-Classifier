import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from src.dataio.patch_dataset import PatchDataset
from src.models.resnet18 import get_resnet18

# Load model
model = get_resnet18()
model.load_state_dict(torch.load("outputs/resnet18_final.pth", map_location="cpu"))
model.eval()

# Load dataset (full, balanced)
ds = PatchDataset(max_patches=20000, balance=True)
X = torch.tensor(ds.X).unsqueeze(1).float()
y_true = ds.Y

y_pred_scores = []
with torch.no_grad():
    for i in range(len(X)):
        out = model(X[i:i+1])
        y_pred_scores.append(torch.sigmoid(out).item())

y_pred = (np.array(y_pred_scores) > 0.5).astype(int)

# Metrics
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
auc = roc_auc_score(y_true, y_pred_scores)
cm = confusion_matrix(y_true, y_pred)

print("\n📊 Model Evaluation Results")
print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)
print("AUC-ROC:", auc)
print("\nConfusion Matrix:\n", cm)
