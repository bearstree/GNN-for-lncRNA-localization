import os
import matplotlib.pyplot as plt

def save_learning_curves(prefix_path, history):
    os.makedirs(os.path.dirname(prefix_path), exist_ok=True)
    epochs = history["epoch"]

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.legend(); plt.xlabel("epoch"); plt.ylabel("loss")
    plt.tight_layout()
    plt.savefig(prefix_path + "_loss.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["val_auc"], label="val_auc")
    plt.legend(); plt.xlabel("epoch"); plt.ylabel("AUC")
    plt.tight_layout()
    plt.savefig(prefix_path + "_auc.png", dpi=200)
    plt.close()
