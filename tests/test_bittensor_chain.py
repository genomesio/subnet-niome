from types import SimpleNamespace

from niome.chain.bittensor_chain import BittensorChain


def _commit_call(hotkey="miner", value="payload"):
    return {
        "call_module": "Commitments",
        "call_function": "set_commitment_to",
        "call_args": [
            {"name": "hotkey", "value": hotkey},
            {"name": "netuid", "value": 1},
            {"name": "mecid", "value": 2},
            {"name": "channel", "value": 0},
            {"name": "info", "value": {"fields": [{"BigRaw": value}]}},
        ],
    }


def test_decodes_commitment_from_proxy_utility_and_uses_block_hash_keyword():
    malformed = _commit_call(hotkey="0x")
    inner = _commit_call()
    proxy = {
        "call_module": "Proxy",
        "call_function": "proxy",
        "call_args": [{"name": "call", "value": inner}],
    }
    utility = {
        "call_module": "Utility",
        "call_function": "batch",
        "call_args": [{"name": "calls", "value": [malformed, proxy]}],
    }

    class Substrate:
        def get_block(self, *, block_hash):
            assert block_hash == "0xblock"
            return {"extrinsics": [{"call": utility}]}

    chain = object.__new__(BittensorChain)
    chain.netuid, chain.mechid = 1, 2
    substrate = Substrate()
    chain.client = SimpleNamespace(_client=SimpleNamespace(_substrate=substrate), _call=lambda value: value)
    chain.block_hash = lambda block: "0xblock"

    assert chain._commitment_from_extrinsic(123, 0, "miner", 0) == "payload"


def test_first_commit_search_skips_pruned_storage_before_recommit(monkeypatch):
    import niome.chain.bittensor_chain as adapter

    commitment_key = object()
    last_commitment_key = object()
    bt = SimpleNamespace(storage=SimpleNamespace(Commitments=SimpleNamespace(
        ChannelCommitmentOf=commitment_key, ChannelLastCommitment=last_commitment_key)))
    monkeypatch.setattr(adapter, "_bt", lambda: bt)

    class View:
        def __init__(self, block):
            self.block = block
            self.subnets = SimpleNamespace(metagraph=lambda netuid: SimpleNamespace(
                neurons=[SimpleNamespace(uid=7, hotkey="miner")]))

        def query(self, storage, key):
            if storage is commitment_key:
                return {"block": 110, "info": {"fields": [{"BigRaw": "payload"}]}}
            return {95: 90, 120: 110, 110: 110}.get(self.block)

    class Substrate:
        def events(self, block_hash):
            return [{
                "extrinsic_idx": 0,
                "event": {
                    "module_id": "Commitments",
                    "event_id": "CommitmentBurned",
                    "attributes": {"netuid": 1, "mecid": 2, "channel": 0, "hotkey": "miner"},
                },
            }]

    chain = object.__new__(BittensorChain)
    chain.netuid, chain.mechid = 1, 2
    substrate = Substrate()
    chain.client = SimpleNamespace(
        at=lambda block: View(block),
        _client=SimpleNamespace(_substrate=substrate),
        _call=lambda value: value,
    )
    chain.block_hash = lambda block: f"hash-{block}"

    records = chain.commitments_in_window(0, 100, 120, first=True)

    assert [(record.commit_block, record.plaintext) for record in records] == [(110, "payload")]
