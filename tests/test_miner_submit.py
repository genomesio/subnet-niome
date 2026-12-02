from types import SimpleNamespace

import pytest

from niome.chain.base import Submission
from niome.chain.mock import MockChain, MockWallet
from niome.miner.submit import ensure_one_submission
from niome.validator.intake import submissions


class FakeChain:
    def __init__(self, commitments):
        self._commitments = commitments

    def commitments(self, channel):
        return self._commitments

    def commitments_in_window(self, channel, start_block, end_block, first=True):
        return [r for r in self._commitments if start_block <= r.commit_block <= end_block]


class FakeSchedule:
    def accepts(self, epoch, block):
        return epoch == 3 and 100 <= block < 200

    def close(self, epoch):
        return 100 * (epoch - 1)


def commitment(epoch):
    return Submission(epoch, "a" * 64, "b" * 64, "https://example.com/model.env").encode()


def test_rejects_second_submission_for_same_hotkey_and_epoch():
    chain = FakeChain([SimpleNamespace(hotkey="miner", commit_block=120, plaintext=commitment(3))])

    with pytest.raises(SystemExit, match="only one submission per hotkey per epoch"):
        ensure_one_submission(chain, "miner", 3, FakeSchedule(), 201, 200)


def test_rejects_existing_write_even_if_payload_targets_another_epoch():
    chain = FakeChain([SimpleNamespace(hotkey="miner", commit_block=120, plaintext=commitment(2))])

    with pytest.raises(SystemExit, match="only one submission per hotkey per epoch"):
        ensure_one_submission(chain, "miner", 3, FakeSchedule(), 201, 200)


def test_allows_submission_when_previous_commit_is_outside_epoch_window():
    chain = FakeChain([SimpleNamespace(hotkey="miner", commit_block=220, plaintext=commitment(3))])

    ensure_one_submission(chain, "miner", 3, FakeSchedule(), 201, 200)


def test_allows_recommit_through_inclusive_cutoff():
    chain = FakeChain([SimpleNamespace(hotkey="miner", commit_block=120, plaintext=commitment(3))])

    ensure_one_submission(chain, "miner", 3, FakeSchedule(), 200, 200)


def test_mock_chain_keeps_first_commitment_in_window(tmp_path):
    chain = MockChain(str(tmp_path / "chain.json"))
    wallet = MockWallet("miner")
    chain.register("miner")
    chain.set_block(100)
    chain.commit(wallet, "first")
    chain.commit(wallet, "same-block replacement")
    chain.advance()
    chain.commit(wallet, "later replacement")

    records = chain.commitments_in_window(0, 100, 110)

    assert len(records) == 1
    assert records[0].commit_block == 100
    assert records[0].plaintext == "first"


def test_mixed_cutoff_window_uses_latest_legacy_or_first_post_cutoff(tmp_path):
    chain = MockChain(str(tmp_path / "chain.json"))
    wallets = {name: MockWallet(name) for name in ("legacy", "post", "at-cutoff")}
    for name in wallets:
        chain.register(name)

    writes = (
        (120, "legacy", "1"),
        (140, "legacy", "2"),
        (150, "at-cutoff", "7"),
        (150, "at-cutoff", "8"),
        (151, "at-cutoff", "9"),
        (160, "legacy", "3"),
        (160, "post", "5"),
        (170, "legacy", "4"),
        (170, "post", "6"),
    )
    for block, hotkey, model in writes:
        chain.set_block(block)
        chain.commit(wallets[hotkey], commitment(3).replace("a" * 64, model * 64))

    state = SimpleNamespace(observe=lambda hotkey, block: block)
    pairs = submissions(chain, 3, 100, 201, 150, lambda block: True, state, log=lambda *a, **k: None)
    selected = {entry.hotkey: sub.model_hash[0] for entry, sub in pairs}

    assert selected == {"legacy": "2", "post": "5", "at-cutoff": "8"}
