"""What training shows in the terminal: a progress bar for the epoch, and the results written above it."""

import time

from tqdm import tqdm


class TrainingDisplay:
    def __init__(self, epochs, start_epoch, steps_per_epoch):
        self.epochs = epochs
        self.epoch = start_epoch
        self.first_epoch = start_epoch
        self.started = time.monotonic()
        # disable=None hides the bar when the output goes to a file, which leaves just the results.
        self.bar = tqdm(total=steps_per_epoch, desc=f"epoch {start_epoch}/{epochs} train", bar_format="{desc} |{bar:20}| {percentage:3.0f}%{postfix}", leave=False, dynamic_ncols=True, disable=None if steps_per_epoch else True)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.bar.close()

    def write(self, text):
        tqdm.write(text)

    def start_epoch(self, epoch):
        self.epoch = epoch
        # The label changes before the reset redraws the bar, so the old one never shows at 0%.
        self.set_stage("train", refresh=False)
        self.bar.reset()

    def set_stage(self, stage, refresh=True):
        self.bar.set_description_str(f"epoch {self.epoch}/{self.epochs} {stage:<5}", refresh=refresh)

    def batch_done(self, loss):
        status = f"loss {loss:.3f}"
        finished = self.epoch - self.first_epoch
        # The time left is known once one epoch of this session has finished.
        if finished:
            seconds_per_epoch = (time.monotonic() - self.started) / (finished + self.bar.n / self.bar.total)
            seconds_left = seconds_per_epoch * (self.epochs - self.epoch + 1 - self.bar.n / self.bar.total)
            status += f", {seconds_left / 60:.0f} min left"
        self.bar.set_postfix_str(status, refresh=False)
        self.bar.update()
