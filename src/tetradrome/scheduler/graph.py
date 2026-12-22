# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""A validated graph of jobs."""
from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable
import dataclasses

from .job import Job, Shard


def _producer_of(dep):
    """The job a dependency points at, whether it names the job or one of its shards."""
    return dep.producer if isinstance(dep, Shard) else dep


class JobGraph:
    """A validated DAG of jobs, keyed by ``Job.key``."""

    def __init__(self, jobs: Iterable[Job]):
        self._jobs: dict = {}
        for job in jobs:
            if job.key in self._jobs:
                raise ValueError(f"duplicate job key {job.key!r}")
            self._jobs[job.key] = job
        # Shard dependencies collapsed to their producer; ``job.dependencies`` keeps the shards.
        self._producers: dict = {}
        for job in self._jobs.values():
            producers: set = set()
            for dep in job.dependencies:
                producer = _producer_of(dep)
                if producer not in self._jobs:
                    raise ValueError(f"job {job.key!r} depends on unknown job {producer!r}")
                if isinstance(dep, Shard):
                    target = self._jobs[producer]
                    if target.shards is None:
                        raise ValueError(
                            f"job {job.key!r} depends on shard {dep.key!r} of {producer!r}, "
                            f"which is not a partitioned job")
                    if dep.key not in target.shards:
                        raise ValueError(
                            f"job {job.key!r} depends on shard {dep.key!r} of {producer!r}, whose "
                            f"shards are {set(target.shards)}")
                producers.add(producer)
            self._producers[job.key] = frozenset(producers)
        self._dependents: dict = {key: [] for key in self._jobs}
        for key, producers in self._producers.items():
            for producer in producers:
                self._dependents[producer].append(key)
        self._check_acyclic()

    def _check_acyclic(self) -> None:
        indegree = {key: len(self._producers[key]) for key in self._jobs}
        queue = deque(key for key, deg in indegree.items() if deg == 0)
        seen = 0
        while queue:
            key = queue.popleft()
            seen += 1
            for child in self._dependents[key]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if seen != len(self._jobs):
            raise ValueError("job graph has a dependency cycle")

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._jobs

    def get(self, key: Hashable) -> Job:
        return self._jobs[key]

    def jobs(self) -> tuple[Job, ...]:
        return tuple(self._jobs.values())

    def detach_inputs(self) -> dict:
        """Move every job's inputs out of the graph, so each can be freed on its own."""
        store = {}
        for key, job in self._jobs.items():
            store[key] = job.inputs
            self._jobs[key] = dataclasses.replace(job, inputs=None)
        return store

    def dependents(self, key: Hashable) -> tuple:
        """Keys of the jobs that depend directly on ``key``."""
        return tuple(self._dependents[key])

    def producers(self, key: Hashable) -> frozenset:
        """Keys of the jobs ``key`` depends on directly."""
        return self._producers[key]

    def component(self, key: Hashable) -> frozenset:
        """Every job connected to ``key`` through dependency edges in either direction."""
        seen: set = set()
        stack = [key]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self._producers[current])
            stack.extend(self._dependents[current])
        return frozenset(seen)

    def ready(self, completed: Iterable[Hashable]) -> list[Job]:
        """Jobs whose dependencies are all completed and which are not themselves completed."""
        done = set(completed)
        return [job for job in self._jobs.values()
                if job.key not in done and self._producers[job.key] <= done]
