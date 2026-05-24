# Error analysis and visualization utilities for Part C.
# Examples:
#   python codes/analysis_visualization.py --model mlp --model_path best_models/mlp/best_model.pickle
#   python codes/analysis_visualization.py --model cnn --model_path best_models/cnn/best_model.pickle
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import mynn as nn
from data_utils import load_mnist_images, load_mnist_labels


def plot_confusion_matrix(mat, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat)
    fig.colorbar(im, ax=ax)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(mat[i, j]), ha='center', va='center', fontsize=7)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)


def plot_misclassified(images_flat, labels, preds, save_path, max_num=25):
    wrong = np.where(labels != preds)[0][:max_num]
    if len(wrong) == 0:
        print('No misclassified samples found.')
        return
    rows = int(np.ceil(len(wrong) / 5))
    fig, axes = plt.subplots(rows, 5, figsize=(10, 2 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis('off')
    for ax, idx in zip(axes, wrong):
        ax.imshow(images_flat[idx].reshape(28, 28), cmap='gray')
        ax.set_title(f'T:{labels[idx]} P:{preds[idx]}')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)


def plot_mlp_first_layer(model, save_path, max_num=64):
    first_linear = None
    for layer in model.layers:
        if layer.optimizable and layer.params['W'].shape[0] == 784:
            first_linear = layer
            break
    if first_linear is None:
        return
    W = first_linear.params['W']
    n = min(max_num, W.shape[1])
    rows = int(np.ceil(n / 8))
    fig, axes = plt.subplots(rows, 8, figsize=(10, 1.25 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis('off')
    for i in range(n):
        axes[i].imshow(W[:, i].reshape(28, 28), cmap='gray')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)


def plot_cnn_kernels(model, save_path):
    conv = None
    for layer in model.layers:
        if layer.__class__.__name__ == 'conv2D':
            conv = layer
            break
    if conv is None:
        return
    W = conv.params['W'][:, 0]
    n = W.shape[0]
    fig, axes = plt.subplots(1, n, figsize=(1.5 * n, 1.5))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis('off')
    for i in range(n):
        axes[i].imshow(W[i], cmap='gray')
        axes[i].set_title(f'K{i}')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_dir', type=str, default='./dataset/MNIST')
    parser.add_argument('--fig_dir', type=str, default='./figs')
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    flat_imgs = load_mnist_images(os.path.join(args.data_dir, 't10k-images-idx3-ubyte.gz'), flatten=True)
    labels = load_mnist_labels(os.path.join(args.data_dir, 't10k-labels-idx1-ubyte.gz'))
    model_imgs = flat_imgs if args.model == 'mlp' else flat_imgs.reshape(-1, 1, 28, 28)
    model = nn.models.Model_MLP() if args.model == 'mlp' else nn.models.Model_CNN()
    model.load_model(args.model_path)
    model.eval()
    logits = model(model_imgs)
    preds = np.argmax(logits, axis=1)
    mat = nn.metric.confusion_matrix(logits, labels, num_classes=10)
    plot_confusion_matrix(mat, os.path.join(args.fig_dir, f'{args.model}_confusion_matrix.png'))
    plot_misclassified(flat_imgs, labels, preds, os.path.join(args.fig_dir, f'{args.model}_misclassified.png'))
    if args.model == 'mlp':
        plot_mlp_first_layer(model, os.path.join(args.fig_dir, 'mlp_first_layer_weights.png'))
    else:
        plot_cnn_kernels(model, os.path.join(args.fig_dir, 'cnn_first_layer_kernels.png'))
    print('Saved analysis figures to', args.fig_dir)


if __name__ == '__main__':
    main()
