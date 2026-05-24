import numpy as np


def accuracy(preds, labels):
    assert preds.shape[0] == labels.shape[0]
    predict_label = np.argmax(preds, axis=-1)
    return float((predict_label == labels).sum() / preds.shape[0])


def confusion_matrix(preds, labels, num_classes=10):
    pred_labels = np.argmax(preds, axis=-1)
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for y, p in zip(labels, pred_labels):
        mat[int(y), int(p)] += 1
    return mat
