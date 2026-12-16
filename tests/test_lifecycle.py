import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from video_to_vrma.events import events
from video_to_vrma.input import LatestVideo
from video_to_vrma.rig import BONES
from video_to_vrma.server import Job, Start
from video_to_vrma.vrma import PoseRecording, encode


def test_event_wait_and_cancel_releases_subscriber():
    async def run():
        job = Job(Start())
        stream = events(job, keepalive=10)
        wait = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        assert len(job._subscribers) == 1
        await asyncio.to_thread(job.emit, 'meta', fps=30)
        assert '"type":"meta"' in await asyncio.wait_for(wait, 1)
        wait = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        wait.cancel()
        try:
            await wait
        except asyncio.CancelledError:
            pass
        assert not job._subscribers
    asyncio.run(run())


def test_bounded_events_and_terminal_order():
    async def run():
        job = Job(Start())
        for i in range(30):
            job.emit('chunk', index=i)
        job.finish()
        assert job.state == 'finished'
        assert len(job.events) == 12
        data = [line async for line in events(job)]
        assert '"type": "gap"' in data[0]
        assert '"type":"final"' in data[-3]
        assert '"type":"done"' in data[-2]
        assert data[-1] == 'data: [DONE]\n\n'
        assert not job._subscribers
    asyncio.run(run())


def test_finish_error_closes_stream():
    async def run():
        job = Job(Start())
        job.finish('cleanup failed')
        data = [line async for line in events(job)]
        assert job.state == 'failed' and 'cleanup failed' in data[-1]
        assert not job._subscribers
    asyncio.run(run())


def test_cleanup_is_before_terminal_publication(monkeypatch):
    job = Job(Start(source='browser-camera'))
    job.stop.set()
    observed = []
    original = job.browser.close
    def close():
        observed.append(job.state)
        original()
    monkeypatch.setattr(job.browser, 'close', close)
    # No real model or source is needed when already stopping.
    import sys
    from types import ModuleType
    pkg = ModuleType('instanthmr')
    module = ModuleType('instanthmr.pipeline')
    module.keypoint_box = None
    monkeypatch.setitem(sys.modules, 'instanthmr', pkg)
    monkeypatch.setitem(sys.modules, 'instanthmr.pipeline', module)
    job.run(SimpleNamespace(hmr=SimpleNamespace()))
    assert observed == ['waiting']
    assert job.state == 'finished' and job.browser.closed


def test_reader_close_idempotent():
    from unittest.mock import Mock
    reader = LatestVideo('srt://test', 16, 16, 30)
    proc = Mock()
    proc.poll.return_value = 0
    reader.proc = proc
    reader.frame = object()
    reader.close()
    reader.close()
    assert reader.closed and reader.frame is None and reader.proc is None
    proc.stdout.close.assert_called_once()


def test_packed_recording_byte_equivalent():
    rng = np.random.default_rng(7)
    frames = [(10 + i / 30, {n: rng.normal(size=4) for n in BONES}, rng.normal(size=3))
              for i in range(11)]
    rec = PoseRecording(block_size=3)
    for frame in frames:
        rec.append(frame)
    assert rec.encode() == encode(frames)
    assert len(rec.blocks) == 4


def test_invalid_gpu_model_never_published(monkeypatch):
    import sys
    from types import ModuleType
    from video_to_vrma import server
    manager = server.Manager()
    package = ModuleType('instanthmr')
    class HMR:
        @property
        def provider(self):
            assert manager.pipeline is None
            return 'CPUExecutionProvider'
    package.PosePipeline = lambda *a, **k: SimpleNamespace(hmr=HMR())
    monkeypatch.setitem(sys.modules, 'instanthmr', package)
    monkeypatch.setattr(server, 'DEVICE', 'cuda')
    monkeypatch.setattr(server, 'MODEL', 'medium-commercial')
    manager.load()
    assert manager.pipeline is None and manager.error and not manager.loading


def test_job_init_failure_publishes_terminal_error(monkeypatch):
    from video_to_vrma import server
    def fail():
        raise RuntimeError('initial allocation failed')
    monkeypatch.setattr(server, 'PoseRecording', fail)
    job = Job(Start(source='browser-camera'))
    job.run(SimpleNamespace())
    assert job.state == 'failed' and job.browser.closed
