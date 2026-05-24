import numpy as np
import os
from tqdm import tqdm


class RunnerM:
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size
        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []
        self.eval_steps = []
        self.best_score = 0.0

    def _set_train(self):
        if hasattr(self.model, 'train'):
            self.model.train()

    def _set_eval(self):
        if hasattr(self.model, 'eval'):
            self.model.eval()

    def train(self, train_set, dev_set, **kwargs):
        num_epochs = kwargs.get('num_epochs', 1)
        log_iters = kwargs.get('log_iters', 100)
        save_dir = kwargs.get('save_dir', 'best_models')
        eval_full_dev = kwargs.get('eval_full_dev', True)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        global_step = 0
        best_score = -1.0
        X, y = train_set
        assert X.shape[0] == y.shape[0]

        for epoch in range(num_epochs):
            idx = np.random.permutation(X.shape[0])
            X_shuf = X[idx]
            y_shuf = y[idx]
            num_batches = int(np.ceil(X.shape[0] / self.batch_size))
            self._set_train()
            for iteration in tqdm(range(num_batches), desc=f'epoch {epoch}'):
                start = iteration * self.batch_size
                end = min((iteration + 1) * self.batch_size, X.shape[0])
                train_X = X_shuf[start:end]
                train_y = y_shuf[start:end]
                if train_X.shape[0] == 0:
                    continue

                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                trn_score = self.metric(logits, train_y)
                self.train_loss.append(trn_loss)
                self.train_scores.append(trn_score)

                self.loss_fn.backward()
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                if global_step % log_iters == 0:
                    dev_score, dev_loss = self.evaluate(dev_set if eval_full_dev else [dev_set[0][:1000], dev_set[1][:1000]])
                    self.dev_scores.append(dev_score)
                    self.dev_loss.append(dev_loss)
                    self.eval_steps.append(global_step)
                    print(f'epoch: {epoch}, iteration: {iteration}, step: {global_step}, lr: {self.optimizer.init_lr:.6f}')
                    print(f'[Train] loss: {trn_loss:.6f}, score: {trn_score:.5f}')
                    print(f'[Dev]   loss: {dev_loss:.6f}, score: {dev_score:.5f}')
                    if dev_score > best_score:
                        best_score = dev_score
                        save_path = os.path.join(save_dir, 'best_model.pickle')
                        self.save_model(save_path)
                        print(f'best accuracy updated to {best_score:.5f}, saved to {save_path}')
                global_step += 1

            dev_score, dev_loss = self.evaluate(dev_set)
            self.dev_scores.append(dev_score)
            self.dev_loss.append(dev_loss)
            self.eval_steps.append(global_step)
            if dev_score > best_score:
                best_score = dev_score
                self.save_model(os.path.join(save_dir, 'best_model.pickle'))
        self.best_score = best_score

    def evaluate(self, data_set):
        self._set_eval()
        X, y = data_set
        logits = self.model(X)
        loss = self.loss_fn(logits, y)
        score = self.metric(logits, y)
        self._set_train()
        return score, loss

    def save_model(self, save_path):
        self.model.save_model(save_path)
