from __future__ import annotations

import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest
from nanoopc import create_canonical_layout, load_layout, run_solver
from nanoopc.web_review import ReviewServer


def test_web_review_reopens_opc_layers_in_oasis_and_gds(tmp_path: Path) -> None:
    source = create_canonical_layout("l_corner", tmp_path / "target.oas")
    result = run_solver(load_layout(source), solver_config={"pixel_nm": 8.0, "max_iters": 4})
    scratch = tmp_path / "uploads"
    scratch.mkdir()

    with ReviewServer(0, scratch) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            with urlopen(server.url + "/", timeout=3) as page:
                assert b'aria-pressed="false"' in page.read()
            for suffix in ("oas", "gds"):
                layout, expected = result.save_opc_review_layout(tmp_path / f"review.{suffix}")
                request = Request(
                    f"{server.url}/api/review?{urlencode({'filename': layout.name})}",
                    data=layout.read_bytes(),
                    headers={"Content-Type": "application/octet-stream", "Origin": server.url},
                )
                with urlopen(request, timeout=3) as reply:
                    scene = json.load(reply)
                layers = {
                    f"{entry['layer']['number']}/{entry['layer']['datatype']}": entry
                    for entry in scene["layers"]
                }
                assert scene["dbu_nm"] == result.dbu_nm
                for role in ("original_target", "optimized_mask", "contour_before", "contour_after"):
                    assert layers[expected[role]]["polygons"]
                if suffix == "oas":
                    assert layers[expected["original_target"]]["name"]
                assert len(list(scratch.iterdir())) == 1

            query = urlencode({"cell": "missing"})
            with pytest.raises(HTTPError) as error:
                urlopen(f"{server.url}/api/review?{query}", timeout=3)
            assert error.value.code == 400
            error.value.close()
            with urlopen(server.url + "/api/review", timeout=3) as reply:
                assert json.load(reply)["filename"] == "review.gds"
        finally:
            server.shutdown()
            worker.join(timeout=3)
