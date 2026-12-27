"""Prospective paired systems check. See docs/organism_protocol.md for the locked design."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from coherence_llm.foldcore_archive import (
    FoldCoreArchive, FoldCoreArchiveConfig, OrganismEncoding, OrganismFrame,
    OrganismSnapshot, fit_rigid_packet,
)

ROOT = Path(__file__).resolve().parents[1]
ZN = "b0cb065472df746459bf1c963d114af1ad53f1fa"
CORE = "3be1ea8b56435c64bfadb9eea7ab393374e641f7"
SEEDS = {"pilot": range(973100, 973102), "main": range(973200, 973220)}
ORDERS = ("0123", "0213", "3120", "3210")
N, D = 24, 12
I = np.eye(D)
ARMS = {
    "b": OrganismEncoding("offset", "none", bonds="none"),
    "R": OrganismEncoding("rotation", "none", bonds="none"),
    "Rb": OrganismEncoding(residual="none", bonds="none"),
    "rank2": OrganismEncoding(residual="low_rank", rank=2, bonds="none"),
    "int8": OrganismEncoding(residual="int8", bonds="none"),
    "full": OrganismEncoding(bonds="none"),
    "bonds": OrganismEncoding(),
    "live8": OrganismEncoding(bonds="int8"),
    "live": OrganismEncoding(),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args]).strip().decode()


def provenance(peer, split):
    files = ["gates/organism_preservation.py", "docs/organism_protocol.md", "coherence_llm/__init__.py"]
    files.extend(p.relative_to(ROOT).as_posix() for p in (ROOT / "coherence_llm/foldcore_archive").glob("*.py"))
    hashes = {f: sha((ROOT / f).read_bytes()) for f in files}
    require(git(peer, "rev-parse", "HEAD") == ZN, "wrong Track A revision")
    for module in ("__init__", "living_perturbation_sensor", "active_geometric_reader"):
        path = f"zero_nn/{module}.py"
        data = (peer / path).read_bytes()
        require(data == subprocess.check_output(["git", "-C", peer, "show", ZN + ":" + path]),
                "modified Track A source")
        hashes[path] = sha(data)
    dirty = bool(git(ROOT, "status", "--porcelain"))
    require(split == "pilot" or not dirty, "main requires clean HEAD")
    bundle = dict(inputs=hashes, track_a=ZN, core=CORE, head=git(ROOT, "rev-parse", "HEAD"),
                  dirty=dirty, split=split, numpy=np.__version__, python=sys.version.split()[0])
    return dict(bundle=bundle, pre_run_bundle_sha256=sha(canonical(bundle)))


def unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def basis(rng):
    q, r = np.linalg.qr(rng.normal(size=(D, D)))
    return q * np.sign(np.diag(r))


def history(birth, centers, rng, ids):
    tokens = unit(centers[:4, None, :] + .16 * rng.normal(size=(4, 4, D)))
    visits, hashes = {}, {}
    for label, order in zip(ids, ORDERS):
        sequence = np.concatenate([tokens[int(i)] for i in order] * 3)
        bridge = np.tile(centers[4:6], (3, 1))
        hashes[label] = sha(np.vstack((sequence, bridge)).astype("<f8").tobytes())
        s = birth.clone()
        s.stream_sequence(sequence, steps_per_item=5)
        s.stream_sequence(bridge, steps_per_item=2)
        visits[label] = s
    return visits, hashes


def reflected(s, q):
    out = s.clone()
    out.apply_orthogonal_frame(q)
    return out


def advance(s, future):
    out = s.clone()
    for x in future:
        out.stream_step(x)
    for _ in range(4):
        out.stream_step()
    return out


def peak(x, y):
    return float(np.max(np.abs(x - y)))


def rank(query, candidates, reader):
    ranking = reader.rank_candidate_visits(query, candidates, decision_margin_floor=1e-12)
    return dict(choice=ranking.selected_visit_id, scores=ranking.scores_by_visit_id)


def channel(s, reader):
    before = s.state_digest()
    x = reader.read_coupling_channels(s).chiral_A_field
    require(s.state_digest() == before, "coupling read changed sensor")
    return x


def roundtrip(name, snapshots, q):
    """Write two disjoint source archives. Reflect, merge, save and reload independently."""
    def empty():
        return FoldCoreArchive(FoldCoreArchiveConfig(dim=D))

    sources = [empty(), empty()]
    original = {}
    for j, (key, snap) in enumerate(snapshots.items()):
        a = sources[j % 2]
        if name == "bonds":
            snap = replace(snap, continuation=None)
        a.write_organism(key, snap, encoding=ARMS[name])
        original[key] = a.wake_organism(key)
    first, second = (a.export_portable_vault(I)[1] for a in sources)
    target = q.T
    combined = empty()
    combined.import_portable_vault(first, target, reference_frame="reflected")
    combined.merge_organism_vault(second, target, reference_frame="reflected")
    saved = combined.export_portable_vault(target)[1]
    receiver = empty()
    receiver.import_portable_vault(saved, target)
    rng = receiver.rng.bit_generator.state
    before = receiver.export_portable_vault(target)[1]
    restored = {key: receiver.wake_organism(key) for key in receiver.organism_ids}
    require(restored.keys() == snapshots.keys(), "lost or duplicated visits")
    require(before == saved == receiver.export_portable_vault(target)[1] and
            rng == receiver.rng.bit_generator.state, "read changed vault")
    damaged = bytearray(saved)
    damaged[-33] ^= 1
    for fail in (lambda: receiver.merge_organism_vault(second, target, reference_frame="reflected"),
                 lambda: receiver.import_portable_vault(bytes(damaged), target)):
        try:
            fail()
        except ValueError:
            pass
        else:
            raise ValueError("failure control accepted")
        require(receiver.export_portable_vault(target)[1] == saved and
                rng == receiver.rng.bit_generator.state, "failed operation mutated vault")
    storage = dict(saved_bytes=len(saved), sha256=sha(saved),
                   bank_bytes=receiver.memory_byte_accounting()["organism_bank_bytes"],
                   source_bytes=len(first) + len(second), read_only=True, rollback=True)
    return original, restored, storage


def world(seed, sensor, reader):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    init, cues, proto_rng, query_rng, chart, extra = streams
    birth = sensor.LivingZeroNNPerturbationSensor.from_anchor_embeddings(
        unit(init.normal(size=(N, D))), require_converged=False)
    require(birth.config.living_k and birth.config.living_a, "couplings disabled")
    frame = OrganismFrame("birth", tuple(f"site{i:02d}" for i in range(N)), birth.Z, I)
    ids = tuple(f"v{i}" for i in init.permutation(4))
    centers = basis(cues)
    parents, write_hashes = history(birth, centers, proto_rng, ids)
    queries, query_hashes = history(birth, centers, query_rng, ids)
    q = basis(chart)
    if np.linalg.det(q) > 0:
        q[:, 0] *= -1
    future = unit(extra.normal(size=(4, D))) @ q.T
    prior = [s.state_digest() for s in (*parents.values(), *queries.values())]
    snaps = {k: OrganismSnapshot.capture(frame, s) for k, s in parents.items()}
    refs = {k: reflected(s, q) for k, s in parents.items()}
    asks = {k: reflected(s, q) for k, s in queries.items()}
    next_refs = {k: advance(v, future) for k, v in refs.items()}
    next_asks = {k: advance(v, future) for k, v in asks.items()}
    z_ref = {k: s.Z for k, s in refs.items()}
    a_ref = {k: channel(s, reader) for k, s in refs.items()}
    a_next = {k: channel(s, reader) for k, s in next_refs.items()}
    a_query = {k: channel(s, reader) for k, s in asks.items()}
    a_query_next = {k: channel(s, reader) for k, s in next_asks.items()}
    erased = {}
    for k, s in refs.items():
        control = s.clone()
        control.A.fill(0)
        erased[k] = channel(advance(control, future), reader)
    trials = {}
    for k in ids:
        trials[k] = dict(write=write_hashes[k], query=query_hashes[k],
                         direct=rank(asks[k].Z, z_ref, reader),
                         chiral=rank(a_query[k], a_ref, reader),
                         continued=rank(a_query_next[k], a_next, reader),
                         erased=rank(a_query_next[k], erased, reader), arms={})

    storage = {}
    for name in ARMS:
        src, wakes, storage[name] = roundtrip(name, snaps, q)
        features = {k: (o.packet.z if name == "b" else o.coordinates()) for k, o in wakes.items()}
        if name in ("live", "live8"):
            live = {k: o.wake_sensor(sensor.LivingZeroNNPerturbationSensor, sensor.LivingSensorConfig,
                                     allow_lossy=name == "live8") for k, o in wakes.items()}
            later = {k: advance(s, future) for k, s in live.items()}
            now_a = {k: channel(s, reader) for k, s in live.items()}
            later_a = {k: channel(s, reader) for k, s in later.items()}
        for k, o in wakes.items():
            require(o.frame.anchor_ids == frame.anchor_ids and o.frame.reference_frame == "reflected"
                    and o.physical_time == refs[k].sim_time, "site or time drift")
            query = q @ fit_rigid_packet(birth.Z, queries[k].Z).z if name == "b" else asks[k].Z
            row = dict(retrieval=rank(query, features, reader),
                       coord=peak(o.coordinates(), refs[k].Z),
                       transport=peak(o.coordinates(), src[k].coordinates() @ q.T))
            if o.delta_Z is not None:
                row["delta"] = peak(o.delta_Z, snaps[k].delta_Z @ q.T)
            if o.K is not None:
                row.update(K=peak(o.K, refs[k].K), A=peak(o.A, refs[k].A))
            if name in ("live", "live8"):
                s, t, t0 = live[k], later[k], next_refs[k]
                require(s.config == refs[k].config and t.ticks == t0.ticks and t.sim_time == t0.sim_time
                        and t.total_step_caps == t0.total_step_caps, "configuration or clock drift")
                row.update(chiral=rank(a_query[k], now_a, reader),
                           continued=rank(a_query_next[k], later_a, reader),
                           dK=float(np.linalg.norm(t.K - s.K)), dA=float(np.linalg.norm(t.A - s.A)),
                           next_Z=peak(t.Z, t0.Z), next_K=peak(t.K, t0.K), next_A=peak(t.A, t0.A),
                           next_P_hist=peak(t.P_hist, t0.P_hist), next_f_site=peak(t.f_site, t0.f_site),
                           next_s_site=peak(t.s_site, t0.s_site),
                           next_info_gain=abs(t.total_info_gain - t0.total_info_gain))
            trials[k]["arms"][name] = row
    require(prior == [s.state_digest() for s in (*parents.values(), *queries.values())],
            "write or query changed source state")
    return dict(seed=seed, det=float(np.linalg.det(q)), birth_residual=birth.endogenous_equilibrium_residual(),
                physical_time=refs[ids[0]].sim_time, storage=storage, trials=trials)


def choice(result):
    scores = result["scores"]
    top, second = sorted(scores.values(), reverse=True)[:2]
    expected = None if top - second <= 1e-12 else next(k for k, v in scores.items() if v == top)
    require(result["choice"] == expected, "decision inconsistent with scores")
    return expected


def history_hashes(worlds):
    return {t[phase] for w in worlds for t in w["trials"].values() for phase in ("write", "query")}


def summarize(worlds, split):
    require([w["seed"] for w in worlds] == list(SEEDS[split]), "missing or extra world")
    trials = [(k, v) for w in worlds for k, v in w["trials"].items()]
    require(all(len(w["trials"]) == 4 for w in worlds), "incomplete comparison")
    require(len(history_hashes(worlds)) == 2 * len(trials), "history overlap")
    require(all(abs(w["det"] + 1) < 1e-12 for w in worlds), "missing reflection")
    result = dict(trials=len(trials), worlds=len(worlds), arms={})
    for label in ("direct", "chiral", "continued", "erased"):
        result[label] = sum(choice(t[label]) == k for k, t in trials)
    for name in ARMS:
        stores = [w["storage"][name] for w in worlds]
        require(all(s["read_only"] and s["rollback"] for s in stores), "failed controls")
        rows = [(k, t, t["arms"][name]) for k, t in trials]
        out = {key: sum(s[key] for s in stores) / len(stores)
               for key in ("saved_bytes", "bank_bytes", "source_bytes")}
        for label, ref in (("retrieval", "direct"), ("chiral", "chiral"), ("continued", "continued")):
            if label not in rows[0][2]:
                continue
            out[label] = sum(choice(r[label]) == k for k, _, r in rows)
            out[label + "_agreement"] = sum(choice(r[label]) == choice(t[ref]) for _, t, r in rows)
        for key in ("coord", "transport", "delta", "K", "A", "next_Z", "next_K", "next_A",
                    "next_P_hist", "next_f_site", "next_s_site", "next_info_gain"):
            if key in rows[0][2]:
                out["max_" + key] = max(r[key] for _, _, r in rows)
        if name in ("live", "live8"):
            for bond in ("dK", "dA"):
                out["min_" + bond] = min(r[bond] for _, _, r in rows)
        result["arms"][name] = out
    return result


def verify_receipts(receipts):
    seeds, histories = set(), set()
    for data in receipts:
        canonical(data)  # disallow nonfinite fields
        bundle = data["bundle"]
        require(sha(canonical(bundle)) == data["pre_run_bundle_sha256"], "wrong bundle hash")
        worlds = data["worlds"]
        require(summarize(worlds, bundle["split"]) == data["summary"], "summary mismatch")
        batch = {w["seed"] for w in worlds}
        hashes = history_hashes(worlds)
        require(seeds.isdisjoint(batch) and histories.isdisjoint(hashes), "cross-split overlap")
        seeds.update(batch)
        histories.update(hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-nn", type=Path)
    parser.add_argument("--split", choices=SEEDS, default="pilot")
    parser.add_argument("--verify", type=Path, nargs="+")
    args = parser.parse_args()
    if args.verify:
        verify_receipts([json.loads(path.read_text()) for path in args.verify])
        for path in args.verify:
            print(sha(path.read_bytes()), path.name)
        return
    require(args.zero_nn is not None, "supply pinned Track A via --zero-nn")
    peer = args.zero_nn.resolve()
    data = provenance(peer, args.split)
    sys.path.insert(0, str(peer))
    from zero_nn import living_perturbation_sensor as sensor, active_geometric_reader as reader
    require(all(Path(m.__file__).resolve().parent == peer / "zero_nn" for m in (sensor, reader)),
            "wrong sensor import")
    data["worlds"] = [world(seed, sensor, reader) for seed in SEEDS[args.split]]
    data["summary"] = summarize(data["worlds"], args.split)
    require(not ({"torch", "transformers", "scipy", "sklearn"} & sys.modules.keys()), "impure replay")
    require(data["bundle"] == provenance(peer, args.split)["bundle"], "source changed during run")
    print(canonical(data).decode())


if __name__ == "__main__":
    main()
