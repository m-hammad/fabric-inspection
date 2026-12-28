"""The phone page marks faults in JavaScript, the ERP in Python. Both must mark the same places."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from fabric.inspector import Limits
from fabric.regions import find_regions
from fabric.web.stamp import VERSION, stamp

PHONE = Path(__file__).parent.parent / "fabric" / "web" / "phone"
KINDS = ("Hole", "Slub", "Knot")
SCRIPT = """
import { readFileSync } from "node:fs";
import { edges, findRegions } from "%s";
const { fault, names, width, height, limits } = JSON.parse(readFileSync(0, "utf8"));
const maps = [fault, names].map((map) => Float32Array.from(map));
const found = findRegions(...maps, width, height, limits);
console.log(JSON.stringify(found.map((r) => ({
  size: r.places.length, first: Math.min(...r.places), certainty: r.certainty, name: r.name,
  nameCertainty: r.nameCertainty, corners: edges(r.places, width, height).flat().length,
}))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("seed", range(4))
def test_the_phone_marks_what_the_erp_marks(seed: int):
    rng = np.random.default_rng(seed)
    height, width = 96, 128
    noise = cv2.GaussianBlur(rng.random((height, width)).astype(np.float32), (0, 0), 3)
    fault = (noise - noise.min()) / np.ptp(noise)
    names = rng.dirichlet(np.ones(3), (height, width)).astype(np.float32)
    limits = {"mark_from": 0.6, "min_area": 0.002, "names": KINDS}
    data = {"fault": fault.ravel().tolist(), "names": names.ravel().tolist()}
    data |= {"width": width, "height": height, "limits": limits}

    script = SCRIPT % (PHONE / "regions.js").as_uri()
    run = ["node", "--input-type=module", "--eval", script]
    done = subprocess.run(run, input=json.dumps(data), capture_output=True, text=True, check=True)
    phone = json.loads(done.stdout)
    ours = find_regions(fault, 0.6, min_area=0.002, name_maps=np.moveaxis(names, 2, 0), names=KINDS)
    assert len(phone) == len(ours) > 1
    key = lambda size, first: (-size, first)  # noqa: E731 (equal sizes may come in any order)
    phone.sort(key=lambda r: key(r["size"], r["first"]))
    ours.sort(key=lambda r: key(int(r.mask.sum()), int(np.flatnonzero(r.mask)[0])))
    for theirs, mine in zip(phone, ours, strict=True):
        assert theirs["size"] == mine.mask.sum() and theirs["name"] == mine.name
        assert theirs["first"] == np.flatnonzero(mine.mask)[0]
        assert theirs["certainty"] == pytest.approx(mine.certainty, abs=1e-4)
        assert theirs["nameCertainty"] == pytest.approx(mine.name_certainty, abs=1e-4)
        assert theirs["corners"] >= 4


def test_the_version_number_follows_the_files(tmp_path: Path):
    (tmp_path / "sw.js").write_text('const VERSION = "fabric-phone-0";\n')
    (tmp_path / "model.bin").write_bytes(b"one")
    assert stamp(tmp_path, write=True) is False
    first = VERSION.search((tmp_path / "sw.js").read_text()).group(1)
    assert stamp(tmp_path, write=False) is True
    (tmp_path / "model.bin").write_bytes(b"two")
    assert stamp(tmp_path, write=True) is False
    assert VERSION.search((tmp_path / "sw.js").read_text()).group(1) != first


def test_the_committed_page_has_the_right_version_number():
    assert stamp(PHONE, write=False), "run `uv run fabric phone-stamp`"


def test_the_phone_model_and_its_limits_belong_together():
    limits = json.loads((PHONE / "model" / "phone.json").read_text(encoding="utf-8"))
    finder = Limits.load(PHONE.parent.parent.parent / "models" / "finder.json")
    assert tuple(limits["names"]) == finder.names and set(limits["labels"]) == set(finder.names)
