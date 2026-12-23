import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from glass import train
from test_glass import batch


def check():
    torch.manual_seed(42)
    scene, future, valid = batch()
    rng = torch.get_rng_state()
    data = [({k: v[i % 2] for k, v in scene.items()}, future[i % 2], valid[i % 2]) for i in range(5)]
    val = [(row, (f'00000000-0000-0000-0000-{i:012}', ['a','b','c'])) for i, row in enumerate(data)]
    device = torch.device('cpu')
    with tempfile.TemporaryDirectory() as root, patch.multiple(train, WORKERS=0, BATCH=4, MICRO=2, EPOCHS=1):
        out = Path(root)
        net = train.GlassBase()
        train.fit(net, data, val, [0, 1], device, out)
        expected = train.load(out/'latest.pt')
        assert expected['step'] == 2
        original = train.save_checkpoint

        def stop(*args):
            original(*args)
            raise InterruptedError

        torch.set_rng_state(rng)
        net = train.GlassBase()
        out = out/'resumed'
        with patch.object(train, 'save_checkpoint', stop):
            try:
                train.fit(net, data, val, [0, 1], device, out)
            except InterruptedError:
                pass
        assert train.load(out/'latest.pt')['step'] == 1
        net = train.GlassBase()
        train.fit(net, data, val, [0, 1], device, out)
        state = train.load(out/'latest.pt')
        for key in ('model', 'optimizer', 'step', 'best', 'cpu'):
            torch.testing.assert_close(state[key], expected[key], atol=0, rtol=0)
        train.report(net, val, [0, 1], device, out)
        for name in ('glass', 'euler'):
            rows = train.load(out/f'{name}-full.pt')['values']
            assert rows.shape == (5, 9) and torch.isfinite(rows).all()
            assert (rows[:, 0] <= rows[:, 4]+1e-5).all()
        print('PASS exact resume, last batch, paired evaluation')


if __name__ == '__main__':
    check()
