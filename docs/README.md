# niome documentation

| doc | read it for |
|---|---|
| [benchmark.md](benchmark.md) | how hidden tasks are generated (windows, SV planting, reads, pinned alignment); matching, strata, the composite and the bootstrap; `scripts/benchmark.py`; **measured fine-tune vs stock DeepVariant** and the headroom ceiling |
| [model.md](model.md) | the `.dvw` format, the pinned DeepVariant base, the model hash, validation rules, copy control |
| [training.md](training.md) | `scripts/finetune_dv.py`: training examples, the frozen-backbone fine-tune, where the headroom is |
| [validation.md](validation.md) | commitment → envelope → intake statuses → DeepVariant evaluation; epochs, task source, decision, weights; every `EpochSpec`, `DVSpec`, parameter |
| [miner.md](miner.md) | step by step: export base, train, pack, validate, eval, seal, host, submit |
| [validator.md](validator.md) | running a validator: requirements, flags, directories, key publishing, dev mode |
| [scoring.md](scoring.md) | a short reference for the scorer |
| [tools.md](tools.md) | **every CLI, script and in-image helper with all flags; minimap2 2.28 install and pin; DeepVariant rootfs; environment variables** |
| [design.md](design.md) | design rationale, the v3 audit fixes, trust model, known limitations |

## Pipeline at a glance

```mermaid
flowchart LR
  C[channel 0: <COMMIT_PREFIX> commitment] --> E[envelope fetch + decrypt] --> V[.dvw validation + copy checks]
  S[seed block hash] --> T[task: windows + planted SVs + 30x reads + minimap2 2.28]
  T --> ME[make_examples once, SV-sized filter]
  V --> CV[call_variants per model: base, king, challengers]
  ME --> CV --> PP[postprocess -> VCF]
  PP --> SC[truvari-equivalent match -> strata counts -> composite]
  SC --> K{king of the hill: margin + paired bootstrap}
  K --> W[weights by hotkey: king takes all by default]
  K --> PUB[public: submissions list, leaderboard, king .dvw only]
```

## Five-minute tour

```bash
python3 scripts/build_resources.py
python3 scripts/deepvariant/pull_image.py /opt/dv-root 1.10.0
python3 -m pytest -q                                              # unit tests, no DeepVariant needed
python3 scripts/finetune_dv.py examples && python3 scripts/finetune_dv.py train && python3 scripts/finetune_dv.py pack
python3 scripts/benchmark.py work/dv_ref/model.dvw --tasks 4
python3 scripts/run_local_epoch.py --fresh                        # two epochs, real DeepVariant
```
