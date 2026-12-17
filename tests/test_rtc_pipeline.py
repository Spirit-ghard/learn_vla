"""CPU-only RTC contract and local gRPC transport checks (no checkpoint download)."""
import pickle
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import grpc
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from policy.async_client import IsaacLabAsyncPolicyClient, TimedAction
from policy.transport import services_pb2, services_pb2_grpc
from remote_infer.serve_lerobot_policy import configure_runtime, rtc_prefix
# Load the exact official initializer without importing the optional VLM dependencies.
import ast
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
source = Path('/home/a/lerobot_05/src/lerobot/policies/smolvla/modeling_smolvla.py').read_text()
module = ast.parse(source)
policy_class = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == 'SmolVLAPolicy')
initializer = next(n for n in policy_class.body if isinstance(n, ast.FunctionDef) and n.name == 'init_rtc_processor')
namespace = {'RTCProcessor': RTCProcessor}
exec(compile(ast.Module(body=[initializer], type_ignores=[]), '<official initializer>', 'exec'), namespace)


class RuntimePolicy:
    init_rtc_processor = namespace['init_rtc_processor']

    def __init__(self):
        self.config = SimpleNamespace(type='smolvla', adapt_to_pi_aloha=False, rtc_config=None, num_steps=10)
        self.model = SimpleNamespace()

    def predict_action_chunk(self, observation, **kwargs):
        return torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)


def client_for(address='localhost:1'):
    return IsaacLabAsyncPolicyClient(server_address=address, policy_path='test', policy_device='cpu',
        chunk_size_threshold=0.5, aggregate_fn_name='crossfade', timeout_s=2,
        joint_names=['joint'], image_shape=(2, 2, 3), rtc_enabled=True)


class RTCTests(unittest.TestCase):
    def test_initialization_and_normalized_prefix(self):
        policy = RuntimePolicy()
        predict = configure_runtime(policy, dict(rtc_enabled=True, num_steps=3))
        self.assertTrue(policy.config.rtc_config.enabled)
        self.assertIs(policy.rtc_processor, policy.model.rtc_processor)
        self.assertEqual(policy.config.num_steps, 3)
        original = predict({})
        # Physical angles intentionally differ: RTC must ignore these wire values.
        meta = dict(prev_chunk_id=7, prev_chunk_consumed_steps=2, prev_chunk_left_over=[[999]])
        prefix = rtc_prefix((7, original), meta)
        torch.testing.assert_close(prefix, original[:, 2:], rtol=0, atol=0)
        self.assertIsNone(rtc_prefix((8, original), meta))

    def test_queue_offsets_and_metrics(self):
        client = client_for()
        try:
            actions = [TimedAction(time.time(), i, torch.tensor([float(i)])) for i in range(4)]
            client._aggregate_action_queues(actions, 7)
            client.pop_action()
            client.pop_action()
            client._samples['rtt_ms'] = [100, 200]
            meta = client._rtc_metadata()
            self.assertEqual(meta['prev_chunk_consumed_steps'], 2)
            self.assertEqual(meta['prev_chunk_left_over'], [[2.0], [3.0]])
            self.assertEqual(meta['inference_delay'], 1)
            client._aggregate_action_queues(actions, 8)
            self.assertEqual(client.queue_size(), 2)
            summary = client.get_latency_summary()
            self.assertEqual(summary['avg_rtt_ms'], 150)
            self.assertEqual(summary['p95_rtt_ms'], 195)
            self.assertEqual(summary['avg_discarded_frames'], 1)
            while client.pop_action() is not None:
                pass
            self.assertEqual(client._rtc_metadata(), {})
        finally:
            client.stop()

    def test_jpeg_codec(self):
        from policy.async_client import encode_observation
        from remote_infer.serve_lerobot_policy import decode_observation
        y, x = np.mgrid[:480, :640]
        image = np.stack((x * 255 // 640, y * 255 // 480, (x + y) * 255 // 1120), axis=-1).astype(np.uint8)
        raw = {'front': image, 'wrist': image.copy(), 'task': 'test'}
        self.assertIs(encode_observation(raw, 'none', 90), raw)
        wire = encode_observation(raw, 'jpeg', 90)
        decoded = decode_observation(wire)
        for key in ('front', 'wrist'):
            self.assertEqual(decoded[key].shape, (480, 640, 3))
            self.assertEqual(decoded[key].dtype, np.uint8)
            self.assertGreaterEqual(image.nbytes / len(wire[key]['__jpeg__']), 10)
            mse = np.mean((image.astype(float) - decoded[key]) ** 2)
            self.assertGreaterEqual(10 * np.log10(255 ** 2 / mse), 35)
        self.assertIs(decode_observation(raw)['front'], image)

    def test_delay_tracks_actual_frames(self):
        client = client_for()
        try:
            actions = [TimedAction(time.time(), i, torch.tensor([float(i)])) for i in range(100)]
            client._aggregate_action_queues(actions, 1)
            client._samples['discarded_frames'] = []
            client._samples['rtt_ms'] = [1000]
            self.assertEqual(client._rtc_metadata()['inference_delay'], 30)
            for hz in (21, 7):
                client._samples['discarded_frames'] = [99] * 5
                for sample in range(5):
                    client.latest_action = hz - 1
                    client._aggregate_action_queues(actions, sample, obs_timestep=0)
                self.assertEqual(client._rtc_metadata()['inference_delay'], hz)
        finally:
            client.stop()

    def test_native_rtc_denoising(self):
        policy = RuntimePolicy()
        configure_runtime(policy, {'rtc_enabled': True})
        x = torch.zeros(1, 4, 3)
        prefix = torch.ones(1, 2, 3)
        output = policy.rtc_processor.denoise_step(x_t=x, prev_chunk_left_over=prefix,
            inference_delay=1, time=0.5, original_denoise_step_partial=lambda value: value * 0,
            execution_horizon=2)
        self.assertEqual(output.shape, x.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertGreater(output.abs().sum().item(), 0)

    def test_compile_lazy_failure_fallback(self):
        policy = RuntimePolicy()
        with patch('torch.compile', return_value=lambda *a, **k: (_ for _ in ()).throw(RuntimeError('test'))):
            predict = configure_runtime(policy, {'compile_model': True})
            torch.testing.assert_close(predict({}), policy.predict_action_chunk({}))
            torch.testing.assert_close(predict({}), policy.predict_action_chunk({}))

    def test_local_grpc_roundtrip(self):
        # Exercise the actual Adapter/official server inference path with a tiny CPU policy.
        sys.modules['lerobot.transport.services_pb2'] = services_pb2
        sys.modules['lerobot.transport.services_pb2_grpc'] = services_pb2_grpc
        from remote_infer.serve_lerobot_policy import create_policy_server
        from lerobot.async_inference.configs import PolicyServerConfig
        from lerobot.async_inference.policy_server import PolicyServer
        server = grpc.server(ThreadPoolExecutor(max_workers=4))
        adapter = create_policy_server(PolicyServerConfig(fps=30), ckpt_dir=Path('/tmp'), fixed_policy_path=None)
        policy = RuntimePolicy()
        def load(instance, request, context):
            setup = pickle.loads(request.data)
            instance.policy = policy
            instance.device = 'cpu'
            instance.lerobot_features = setup.lerobot_features
            instance.rename_map = {}
            instance.actions_per_chunk = 4
            instance.preprocessor = lambda obs: obs
            instance.postprocessor = lambda action: action * 10 + 100
            return services_pb2.Empty()
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(adapter, server)
        port = server.add_insecure_port('127.0.0.1:0')
        server.start()
        client = client_for(f'127.0.0.1:{port}')
        try:
            with tempfile.TemporaryDirectory() as folder, patch.object(PolicyServer, 'SendPolicyInstructions', load):
                Path(folder, 'config.json').write_text('{"type":"smolvla","chunk_size":4}')
                client.policy_setup['pretrained_name_or_path'] = folder
                client.start()
                client.send_observation({'joint.pos': 0, 'front': torch.zeros(2, 2, 3).numpy(),
                                         'wrist': torch.zeros(2, 2, 3).numpy(), 'task': 'test'})
                deadline = time.perf_counter() + 5
                while client.received_chunks < 1 and time.perf_counter() < deadline:
                    time.sleep(.01)
                self.assertEqual(client.received_chunks, 1, client.last_error)
                self.assertEqual(client.pop_action().tolist(), [100., 110., 120.])
                meta = client._rtc_metadata()
                self.assertEqual(meta['prev_chunk_consumed_steps'], 1)
                torch.testing.assert_close(rtc_prefix(adapter._normalized_cache, meta),
                                           policy.predict_action_chunk({})[:, 1:])
                summary = client.get_latency_summary()
                self.assertEqual(summary['count_server_infer_ms'], 1)
                self.assertEqual(summary['count_rtt_ms'], 1)
                self.assertGreater(summary['avg_rtt_ms'], 0)
                seen = []
                eager = adapter._runtime_predict
                def record(obs, **kwargs):
                    seen.append(kwargs)
                    return eager(obs, **kwargs)
                adapter._runtime_predict = record
                client.send_observation({'joint.pos': 1, 'front': torch.zeros(2, 2, 3).numpy(),
                                         'wrist': torch.zeros(2, 2, 3).numpy(), 'task': 'test'})
                deadline = time.perf_counter() + 5
                while client.received_chunks < 2 and time.perf_counter() < deadline:
                    time.sleep(.01)
                self.assertEqual(client.received_chunks, 2)
                torch.testing.assert_close(seen[0]['prev_chunk_left_over'],
                                           policy.predict_action_chunk({})[:, 1:], rtol=0, atol=0)
        finally:
            client.stop()
            adapter.stop()
            server.stop(0)


if __name__ == '__main__':
    unittest.main()
