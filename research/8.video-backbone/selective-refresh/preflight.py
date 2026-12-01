"""Finite CPU fixtures for actual patch boundaries and causal cache semantics."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
import time
import traceback

from io_c1 import BASE, identity, stamp, verify, write
from motion_transport_r74 import load_spatial
from refresh import Refresh
import torch


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = BASE/'process/preflight001'
    out.mkdir(parents=True, exist_ok=False)
    began, normal = time.perf_counter(), False
    write(out/'config.json', dict(at=stamp(), process=identity(), source_freeze=verify(),
                                 artificial_fixture_only=True, GPU_used=False))
    try:
        net, source = load_spatial(0)
        weights = {k: v.clone() for k, v in net.state_dict().items()}
        rng = torch.Generator().manual_seed(1961)
        frames = torch.rand((3, 1, 3, 64, 96), generator=rng)
        errors, works = {}, []
        with torch.inference_mode():
            raw = [net(x) for x in frames]
            split = Refresh(net)
            bodies = [split.prefix(x) for x in frames]
            composed = [split.readout(b) for b in bodies]
            errors['dense_split'] = max(float((a-b).abs().max()) for a, b in zip(raw, composed))
            assert all(torch.allclose(a, b, atol=2e-5, rtol=2e-5) for a, b in zip(raw, composed))
            works.append(dict(kind='dense_split', **split.work))
            tiled = Refresh(net)
            tiled.body = torch.zeros_like(bodies[0])
            differences = []
            for x, body in zip(frames, bodies):
                tiled.refresh(x, list(range(6)))
                differences.append(float((tiled.body-body).abs().max()))
                assert torch.allclose(tiled.body, body, atol=2e-5, rtol=2e-5)
            errors['all_tiles_body'] = max(differences)
            tiled.body = bodies[0].clone()
            tiled.refresh(frames[1], [0, 3])
            expected = bodies[0].clone()
            for i in (0, 3):
                y, x, y1, x1 = tiled.tiles(frames[1])[i]
                expected[:, :, y:y1, x:x1] = bodies[1][:, :, y:y1, x:x1]
            errors['partial_selected_body'] = float((tiled.body-expected).abs().max())
            assert torch.allclose(tiled.body, expected, atol=2e-5, rtol=2e-5)
            works.append(dict(kind='explicit_tiled_refresh', **tiled.work))
            for route in ('delta', 'cycle'):
                stream = Refresh(net, route)
                first = [stream.step(x)[0] for x in frames]
                errors[route+'_first_frame'] = float((first[0]-raw[0]).abs().max())
                assert torch.equal(first[0], raw[0])
                works.append(dict(kind=route+'_sequence', **stream.work))
                stream.reset()
                second = [stream.step(x)[0] for x in frames]
                assert all(torch.equal(a, b) for a, b in zip(first, second))
                works.append(dict(kind=route+'_reset_replay', **stream.work))
                stream.reset()
                changed = torch.cat([frames[:2], frames[2:]*0])
                third = [stream.step(x)[0] for x in changed]
                assert all(torch.equal(a, b) for a, b in zip(first[:2], third[:2]))
                works.append(dict(kind=route+'_future_change', **stream.work))
                stream.reset()
                repeated = [stream.step(frames[0])[0] for _ in range(3)]
                assert all(torch.allclose(v, raw[0], atol=2e-5, rtol=2e-5) for v in repeated)
                works.append(dict(kind=route+'_repeat_current', **stream.work))
            assert all(torch.equal(weights[k], v) for k, v in net.state_dict().items())
        assert not torch.cuda.is_initialized()
        verify()
        write(out/'qualification.json', dict(at=stamp(), passed=True, F0_source=source,
            errors=errors, first_reset_repeat_future_and_frozen_checks_passed=True,
            full_original_F0_artificial_frames=3, additional_prefix_and_readout_work=works,
            optimization_updates=0, new_real_pixels=False, GPU_used=False,
            scope='Finite implementation checks only, not scientific quality or speed evidence'))
        normal = True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        write(out/'runtime.json', dict(at=stamp(), process=identity(), completed_normally=normal,
                                      seconds=time.perf_counter()-began, GPU_used=False))


if __name__ == '__main__':
    main()
