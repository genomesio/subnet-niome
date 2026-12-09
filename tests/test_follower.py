"""Follower validators copy the owner validator's on-chain weight row (MockChain)."""
from __future__ import annotations

import pytest

from niome.chain.mock import MockChain, MockWallet
from niome.config import Config
from niome.validator.neuron import follow, owner_vector
from niome.validator.state import State


@pytest.fixture
def net(tmp_path):
    chain = MockChain(str(tmp_path / "chain.json"))
    for hk in ("owner", "follower", "alice", "bob"):
        chain.register(hk, validator=hk in ("owner", "follower"))
    chain.set_block(100)
    cfg = Config.load(None, epoch={"owner_uid": 0, "weights_interval_blocks": 50})
    return chain, cfg, State.load(str(tmp_path / "follower_state.json"))


def as_dict(row):
    return {u: round(w, 9) for u, w in zip(row["uids"], row["weights"])}


def test_follower_sets_exactly_the_owner_weights(net):
    chain, cfg, state = net
    chain.set_weights(MockWallet("owner"), [2, 3, 0], [0.6, 0.3, 0.1])
    chain.advance(5)
    assert follow(chain, cfg, state, MockWallet("follower"))
    assert as_dict(chain.weights("follower")) == as_dict(chain.weights("owner"))


def test_deregistered_miner_share_goes_to_the_owner_uid(net):
    chain, cfg, state = net
    chain.set_weights(MockWallet("owner"), [2, 3], [0.75, 0.25])      # alice (uid 2), bob (uid 3)
    chain.advance(5)
    chain.replace(2, "newcomer")                                       # alice leaves, uid 2 changes hands
    chain.advance(5)
    uids, w, at = owner_vector(chain, cfg)
    assert at == 100
    assert dict(zip(uids, w)) == pytest.approx({0: 0.75, 3: 0.25})    # not to the newcomer on uid 2
    follow(chain, cfg, state, MockWallet("follower"))
    assert as_dict(chain.weights("follower")) == {0: 0.75, 3: 0.25}


def test_empty_owner_row_burns_to_the_owner(net):
    chain, cfg, state = net
    assert owner_vector(chain, cfg)[:2] == ([0], [1.0])
    follow(chain, cfg, state, MockWallet("follower"))
    assert as_dict(chain.weights("follower")) == {0: 1.0}


def test_follower_copies_on_change_and_reasserts_on_interval(net):
    chain, cfg, state = net
    wallet = MockWallet("follower")
    chain.set_weights(MockWallet("owner"), [2], [1.0])
    assert follow(chain, cfg, state, wallet)
    chain.advance(10)
    assert not follow(chain, cfg, state, wallet)                       # nothing changed, interval not reached
    chain.set_weights(MockWallet("owner"), [3], [1.0])                 # new king
    assert follow(chain, cfg, state, wallet)
    assert as_dict(chain.weights("follower")) == {3: 1.0}
    chain.advance(50)
    assert follow(chain, cfg, state, wallet)                           # re-assert after weights_interval_blocks


def test_follower_keeps_weights_when_history_is_pruned(net, monkeypatch):
    chain, cfg, state = net
    chain.set_weights(MockWallet("owner"), [2], [1.0])
    chain.advance(5)
    monkeypatch.setattr(chain, "state_available", lambda block: False)
    assert not follow(chain, cfg, state, MockWallet("follower"))
    assert chain.weights("follower") is None
