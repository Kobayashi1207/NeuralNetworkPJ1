import matplotlib.pyplot as plt


def plot(runner, axes):
    train_x = list(range(len(runner.train_loss)))
    dev_x = runner.eval_steps if getattr(runner, 'eval_steps', None) else list(range(len(runner.dev_loss)))
    axes[0].plot(train_x, runner.train_loss, label='Train loss')
    axes[0].plot(dev_x, runner.dev_loss, linestyle='--', label='Dev loss')
    axes[0].set_ylabel('loss')
    axes[0].set_xlabel('iteration')
    axes[0].legend(loc='upper right')

    axes[1].plot(train_x, runner.train_scores, label='Train accuracy')
    axes[1].plot(dev_x, runner.dev_scores, linestyle='--', label='Dev accuracy')
    axes[1].set_ylabel('score')
    axes[1].set_xlabel('iteration')
    axes[1].legend(loc='lower right')
