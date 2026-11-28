"""Run tools.convert, but copy every text/* weight object byte for byte from an existing artifact.

For adding a component (here: the -mtp GGUF's MTP head) to an artifact whose text tower was already
converted from the same sources with the same recipe: the converter plans the full directory
(components, bindings, uses, auxiliaries) as usual, and each text job whose parameters, shape,
format, layout and binding ranges match one object of REUSE is written from that object's bytes
instead of being re-encoded. Every other job (mtp/*, proposal/*) is produced normally.

    python3 -m tools.convert.reuse_text REUSE.ninfer [tools.convert arguments...]
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

from tools.artifact.reader import Artifact

from . import __main__ as cli
from .methods import PreparedMethod
from .recipe import Recipe


def _base_object(binding: dict) -> tuple[str, list | None]:
    if "object" in binding:
        return binding["object"], None
    parts = binding["parts"]
    if len({part["object"] for part in parts}) != 1:
        raise ValueError(f"binding spans several objects: {binding}")
    return parts[0]["object"], [part["range"] for part in parts]


def _ranges(binding: dict) -> list | None:
    return None if "object" in binding else [part["range"] for part in binding["parts"]]


def main(argv: list[str]) -> None:
    reuse = Path(argv[0])
    base = Artifact(reuse)
    base.__enter__()
    bindings = base.directory.bindings
    original = Recipe.prepare
    stats = {"copied": 0, "encoded": 0, "bytes": 0}

    def prepare(self, *args, **kwargs):
        prepared = original(self, *args, **kwargs)
        jobs = []
        for job in prepared.weights:
            if not all(name.startswith("text/") for name in job.parameters):
                stats["encoded"] += 1
                jobs.append(job)
                continue
            ids = set()
            for name in job.parameters:
                object_id, ranges = _base_object(bindings[name])
                if ranges != _ranges(prepared.bindings[name]):
                    raise ValueError(f"{name}: binding ranges differ from {reuse}")
                ids.add(object_id)
            if len(ids) != 1:
                raise ValueError(f"{job.parameters}: parameters span several base objects")
            object_id = ids.pop()
            obj = base.object(object_id)
            spec = job.spec
            if (tuple(obj.shape), obj.format, obj.layout) != (tuple(spec.shape), spec.format, spec.layout):
                raise ValueError(
                    f"{job.parameters}: base {object_id} is {obj.shape} {obj.format} {obj.layout}, "
                    f"job is {spec.shape} {spec.format} {spec.layout}"
                )
            # The base object's other parameters must be exactly this job's.
            owners = {
                name for name, binding in bindings.items() if _base_object(binding)[0] == object_id
            }
            if owners != set(job.parameters):
                raise ValueError(f"{job.parameters}: base {object_id} binds {sorted(owners)}")

            def produce(output, object_id=object_id):
                offset = 0
                for chunk in base.iter_object(object_id):
                    output.write_bytes(offset, chunk)
                    offset += len(chunk)
                stats["bytes"] += offset

            stats["copied"] += 1
            jobs.append(
                dataclasses.replace(
                    job,
                    prepared=PreparedMethod(produce=produce, auxiliaries=job.prepared.auxiliaries),
                    method_name=job.method_name + "+copied",
                )
            )
        print(f"reuse_text: {stats['copied']} text jobs copied from {reuse}, "
              f"{stats['encoded']} encoded", flush=True)
        return dataclasses.replace(prepared, weights=tuple(jobs))

    Recipe.prepare = prepare
    try:
        cli.main(argv[1:])
    finally:
        print(f"reuse_text: copied {stats['bytes']} bytes", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
