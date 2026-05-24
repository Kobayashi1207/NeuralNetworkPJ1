# Train MLP or CNN on MNIST.
# Example:
#   python codes/test_train.py --model mlp --epochs 5 --optimizer momentum
#   python codes/test_train.py --model cnn --epochs 3 --batch_size 16 --lr 0.02
import argparse
import os
import numpy as np
import mynn as nn
from data_utils import load_mnist_images, load_mnist_labels, train_valid_split
from draw_tools.plot import plot
import matplotlib.pyplot as plt


def build_model(args):
    if args.model == 'mlp':
        return nn.models.Model_MLP([784, args.hidden, 10], 'ReLU', [args.weight_decay, args.weight_decay], dropout_p=args.dropout)
    if args.model == 'cnn':
        return nn.models.Model_CNN(num_classes=10, lambda_list=[args.weight_decay] * 4)
    raise ValueError(f'Unknown model: {args.model}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.06)
    parser.add_argument('--hidden', type=int, default=600)
    parser.add_argument('--optimizer', choices=['sgd', 'momentum'], default='sgd')
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--scheduler', choices=['none', 'multistep', 'exp'], default='multistep')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=309)
    parser.add_argument('--log_iters', type=int, default=100)
    parser.add_argument('--data_dir', type=str, default='./dataset/MNIST')
    parser.add_argument('--save_dir', type=str, default='./best_models')
    parser.add_argument('--fig_dir', type=str, default='./figs')
    args = parser.parse_args()

    np.random.seed(args.seed)
    flatten = args.model == 'mlp'
    train_images_path = os.path.join(args.data_dir, 'train-images-idx3-ubyte.gz')
    train_labels_path = os.path.join(args.data_dir, 'train-labels-idx1-ubyte.gz')
    images = load_mnist_images(train_images_path, flatten=flatten)
    labels = load_mnist_labels(train_labels_path)
    train_imgs, train_labs, valid_imgs, valid_labs = train_valid_split(images, labels, valid_size=10000, seed=args.seed, idx_path='idx.pickle')

    model = build_model(args)
    if args.optimizer == 'momentum':
        optimizer = nn.optimizer.MomentGD(init_lr=args.lr, model=model, mu=args.momentum)
    else:
        optimizer = nn.optimizer.SGD(init_lr=args.lr, model=model)

    if args.scheduler == 'multistep':
        scheduler = nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[800, 2400, 4000], gamma=0.5)
    elif args.scheduler == 'exp':
        scheduler = nn.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.999)
    else:
        scheduler = None

    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    runner = nn.runner.RunnerM(model, optimizer, nn.metric.accuracy, loss_fn, batch_size=args.batch_size, scheduler=scheduler)
    model_save_dir = os.path.join(args.save_dir, args.model)
    runner.train([train_imgs, train_labs], [valid_imgs, valid_labs], num_epochs=args.epochs, log_iters=args.log_iters, save_dir=model_save_dir)

    os.makedirs(args.fig_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot(runner, axes)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, f'{args.model}_learning_curve.png'), dpi=150)
    print(f'Best validation accuracy: {runner.best_score:.5f}')


if __name__ == '__main__':
    main()
