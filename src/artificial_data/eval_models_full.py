import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os

from model_art import BackBone, Head, ClassificationModel

def load_dataset(csv_path):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    X = data[:, :-1].astype(np.float32)
    y = data[:, -1].astype(np.int64)
    return torch.tensor(X), torch.tensor(y)

def build_model(checkpoint_path, input_dim, num_classes):
# Logar as keys do checkpoint para depuração
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    print(f"[DEBUG] Keys carregadas do checkpoint {checkpoint_path}: {list(checkpoint.keys())}")
    backbone = BackBone(input_dim=input_dim).to("cpu")
    backbone.load_state_dict(checkpoint['state_dict'])
    head = Head(input_dim=backbone.get_output_dim(), output_dim=num_classes).to("cpu")
    head.load_state_dict(checkpoint['head_state_dict'])
    model = ClassificationModel(backbone, head).to("cpu")
# Combine backbone and head into a single model
    #model = MLP(checkpoint['model_config']['input_dim'], checkpoint['model_config']['output_dim'])
    #model.load_state_dict(checkpoint)
    model.eval()
    #backbone = BackBone(input_dim)
    #head = Head(backbone.get_output_dim(), num_classes)
    #model = ClassificationModel(backbone, head)
    #model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    #model.eval()
    return model

def evaluate(model, X, y, batch_size=128):
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size)
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            outputs = model(xb)
            preds = outputs.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    return correct / total if total > 0 else 0.0

def main():
    # Paths
    base_dir = os.path.dirname(__file__)
    ckpt_dir = os.path.join(base_dir, "artificial_checkpoints")
    data_dir = os.path.join(base_dir, "artificial_datasets_2")

    checkpoints = [
        "mlp_model.pth",
        "mlp_model_task1_dataset.pth",
        "mlp_model_task2_dataset.pth",
        "mlp_model_task3_dataset.pth"
    ]
    datasets = [
        "base_dataset_test.csv",
        "task1_dataset_test.csv",
        "task2_dataset_test.csv",
        "task3_dataset_test.csv"
    ]

    # Load datasets
    data_dict = {}
    for ds in datasets:
        X, y = load_dataset(os.path.join(data_dir, ds))
        data_dict[ds] = (X, y)
    input_dim = next(iter(data_dict.values()))[0].shape[1]
    num_classes = int(torch.max(torch.cat([y for _, y in data_dict.values()])) + 1)

    # Evaluate
    results = []
    for ckpt in checkpoints:
        try: 
            model = build_model(os.path.join(ckpt_dir, ckpt), input_dim, num_classes)
            for ds in datasets:
                X, y = data_dict[ds]
                acc = evaluate(model, X, y)
                results.append({
                    "Model": ckpt,
                    "Dataset": ds,
                    "Accuracy": acc
                })
        except Exception as e:
            print(f"Error evaluating model {ckpt} {e}")
            continue

    df = pd.DataFrame(results)
    print(df.pivot(index="Model", columns="Dataset", values="Accuracy"))

if __name__ == "__main__":
    main()
