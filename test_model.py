# Evaluate a saved MLP or CNN model on the MNIST test set.
# Example:
#   python codes/test_model.py --model cnn --model_path best_models/cnn/best_model.pickle
import argparse
import os
import numpy as np
import mynn as nn
from data_utils import load_mnist_images, load_mnist_labels, add_gaussian_noise, translate_images_flat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
    parser.add_argument('--model_path', type=str, default='./best_models/mlp/best_model.pickle')
    parser.add_argument('--data_dir', type=str, default='./dataset/MNIST')
    parser.add_argument('--robustness', choices=['none', 'noise', 'translate'], default='none')
    parser.add_argument('--noise_sigma', type=float, default=0.1)
    args = parser.parse_args()

    flatten = args.model == 'mlp'
    test_images_path = os.path.join(args.data_dir, 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(args.data_dir, 't10k-labels-idx1-ubyte.gz')
    test_imgs = load_mnist_images(test_images_path, flatten=flatten)
    test_labs = load_mnist_labels(test_labels_path)

    if args.robustness == 'noise':
        test_imgs = add_gaussian_noise(test_imgs, sigma=args.noise_sigma)
    elif args.robustness == 'translate':
        test_imgs = translate_images_flat(test_imgs, shift_y=1, shift_x=1)

    model = nn.models.Model_MLP() if args.model == 'mlp' else nn.models.Model_CNN()
    model.load_model(args.model_path)
    if hasattr(model, 'eval'):
        model.eval()
    logits = model(test_imgs)
    print('accuracy:', nn.metric.accuracy(logits, test_labs))


if __name__ == '__main__':
    main()
