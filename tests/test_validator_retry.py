import sys
from types import SimpleNamespace

from niome.config import Config
from niome.validator import neuron


def test_rpc_connection_error_does_not_consume_epoch_attempt(monkeypatch):
    class RpcConnectionError(Exception):
        pass

    class ConnectionNotReady(Exception):
        pass

    monkeypatch.setitem(sys.modules, "bittensor", SimpleNamespace(
        RpcConnectionError=RpcConnectionError, ConnectionNotReady=ConnectionNotReady))
    monkeypatch.setattr(neuron, "publish_key", lambda *args: None)
    monkeypatch.setattr(neuron, "publish_schedule", lambda *args: None)
    monkeypatch.setattr(neuron, "lock_schedule", lambda *args: SimpleNamespace(
        epoch_of=lambda block: 1, seed_block=lambda epoch: 0, doc=lambda block: {}))

    def fail_epoch(*args, **kwargs):
        try:
            raise RpcConnectionError("archive endpoint did not respond")
        except RpcConnectionError as ex:
            raise RuntimeError("historical query failed") from ex

    monkeypatch.setattr(neuron, "run_epoch", fail_epoch)

    class State:
        attempts = {}
        epochs = {}
        last_weights_block = 1_000

        def save(self):
            self.saved = True

    class Chain:
        def current_block(self):
            return 1_000

    logs = []
    state = State()
    neuron.step(
        Chain(), Config(), state, "/tmp/work", "/tmp/public",
        SimpleNamespace(hotkey_ss58="validator"), object(), {}, object(),
        log=lambda message, **kwargs: logs.append(message))

    assert state.attempts == {}
    assert state.saved
    assert any("without consuming an attempt" in message for message in logs)
