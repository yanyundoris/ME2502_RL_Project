from contextlib import AbstractContextManager


class SwanTracker(AbstractContextManager):
    def __init__(self, mode, project, workspace, name, logdir, config):
        self.sdk = None
        self.options = dict(mode=mode, project=project, workspace=workspace,
                            name=name, log_dir=str(logdir), config=config)

    def __enter__(self):
        if self.options['mode'] != 'disabled':
            import swanlab
            settings = swanlab.Settings(
                interactive=False, terminal=swanlab.Settings.Terminal(proxy_type='none'),
                probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False,
                                            git=False, monitor=False))
            swanlab.init(**self.options, public=False, settings=settings)
            self.sdk = swanlab
        return self

    def step(self, record):
        if self.sdk is None:
            return
        metrics = {'train/' + key: value for key, value in record.items()
                   if isinstance(value, (int, float)) and key != 'update'}
        if record['seconds'] > 0:
            metrics['train/tokens_per_second'] = record['tokens'] / record['seconds']
            metrics['train/decisions_per_second'] = record['decisions'] / record['seconds']
        self.sdk.log(metrics, step=record['update'])

    def epoch(self, epoch, mean_ce, step):
        if self.sdk is not None:
            self.sdk.log({'epoch/index': epoch, 'epoch/mean_ce': mean_ce}, step=step)

    def __exit__(self, exc_type, exc, traceback):
        if self.sdk is not None:
            self.sdk.finish(state='success' if exc_type is None else 'crashed')
        return False
